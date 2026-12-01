"""Backend de simulación de la aplicación: de la pose de la sonda a una imagen situada en 3D.

Para cada modalidad, ``plan_study`` decide a partir de la pose (posición y
ejes de la sonda o fuente), la modalidad y sus parámetros **qué caja del
cuerpo** hay que muestrear (centro, ejes, tamaño) y con qué celda ``dx``
(puntos por longitud de onda de cada física), y estima celdas, memoria y
tiempo antes de lanzar; ``run_study`` pide ``body.sample(...)`` y llama a los
solvers que ya existen:

========================  ==================================================
ecografía                 ``ultrasound.simulate_scan`` en el plano de la sonda (2D)
transmisión               ``ultrasound.ElasticSolver`` (emisor y receptores en el plano)
radiografía               ``em.xray3d.acquire3d`` (haz cónico desde la fuente)
TAC                       ``em.xray3d.ct_scan3d`` (FDK) de la región
microondas                ``em.fdtd3d.Maxwell3DSolver`` (onda plana, 3D)
luz                       ``em.montecarlo`` / ``em.optics`` en el plano
RM                        ``mri.mri_scan`` en el corte
EIT                       ``em.quasistatic`` en el corte transversal
========================  ==================================================

El resultado (``Result``) lleva las imágenes en PNG, sus metadatos y la
geometría para dibujarlas en la escena 3D (``overlays``: cuadriláteros con la
imagen, líneas del cono, cajas, puntos), todo en coordenadas del cuerpo.

Convención de las capas ``plane``: ``corners`` son las esquinas del cuadrilátero
en el cuerpo en el orden (arriba-izquierda, arriba-derecha, abajo-derecha,
abajo-izquierda) de la imagen tal como se guarda en el PNG.
"""

from __future__ import annotations

import io
import time
import warnings
from contextlib import contextmanager
from dataclasses import dataclass, field, replace

import numpy as np

from ..body.model import BodyModel, orthonormal_axes
from ..phantoms.limb3d import Phantom3D
from ..phantoms.limb3d_full import Fracture3D, random_fracture_3d
from ..phantoms.phantom import TISSUE_INDEX, Phantom
from .modalities import MODALITIES, resolve_params

#: Tope de memoria por trabajo (bytes): las reglas del proyecto piden < ~3 GB por proceso.
MEMORY_LIMIT = 3.0e9
C_SOFT_MIN = 1450.0  # m/s: el tejido blando más lento (grasa, médula); fija dx de la ecografía
C_MAX = 4100.0  # m/s: cota de la onda P no relajada de la cortical (paso temporal)
_FD4 = 9.0 / 8.0 + 1.0 / 24.0  # suma de los coeficientes del estencil de 4.º orden
#: Kerma en aire por mAs a 1 m de un tubo de W con 2.5 mm Al de filtración total a 80 kVp (µGy/mAs). Valor de
#: orden de magnitud recordado de la literatura de física médica (salidas típicas de 40-100 µGy/mAs a 80 kVp,
#: p. ej. Bushberg, *The Essential Physics of Medical Imaging*; IPEM Report 91): NO se ha podido consultar la
#: fuente en esta sesión. Se escala con kVp² (exponente típico 2-2.5) y con la filtración mediante el espectro.
KERMA_1M_80KVP_UGY_MAS = 50.0
KERMA_REF_FILTER_MM = 2.5


def fluence_per_mas_1m(kvp: float, filtro_al_mm: float) -> float:
    """Fluencia de fotones primarios por mAs a 1 m de la fuente (fotones/mm²/mAs).

    Kerma en aire por mAs (``KERMA_1M_80KVP_UGY_MAS`` escalado con (kVp/80)² y con la transmisión del filtro
    respecto a 2.5 mm Al) dividido por el kerma por fotón/mm² del espectro de ``tube_spectrum``
    (``sum w E mu_en/rho``). A 80 kVp sale ~8·10⁵ fotones/mm²/mAs (~1.6·10⁴ fotones/mm² por µGy: el espectro de
    Kramers es más blando que uno real, que da ~2.5-3·10⁴ por µGy a 80 kVp).
    """
    from ..em.xray import air_kerma_weights, tube_spectrum
    from ..materials import xray as xd

    unf = tube_spectrum(kvp, 0.0)
    kw = air_kerma_weights(unf)
    mu = xd.linear_attenuation("aluminum", unf.energies_kev) * 1e-3  # 1/mm
    t_ref = float((kw * np.exp(-mu * KERMA_REF_FILTER_MM)).sum())
    t_sel = float((kw * np.exp(-mu * filtro_al_mm)).sum())
    kerma_ugy = KERMA_1M_80KVP_UGY_MAS * (kvp / 80.0) ** 2 * t_sel / t_ref
    sel = tube_spectrum(kvp, filtro_al_mm)
    # Gy por (fotón/mm²) = 1e6 fotones/m² · E[keV]·1.602e-16 J/keV · mu_en/rho[cm²/g]·0.1 m²/kg/(cm²/g)
    gy_per_phi = 1e6 * air_kerma_weights(sel).sum() * 1.602e-16 * 0.1
    return kerma_ugy * 1e-6 / gy_per_phi


#: Coste por celda y paso (s) medido en este equipo con Numba y 1-2 hilos (con otros procesos):
#: sirve sólo para la estimación previa; se recalibra con cada trabajo terminado.
COST = {
    "elastic2d": 40e-9, "elastic2d_step": 2e-3, "elastic3d": 80e-9, "maxwell3d": 40e-9, "sample": 1.0e-6,
    "siddon": 15e-9,
    "fdk": 4e-9, "mc_photon": 30e-6, "quasistatic": 3e-6, "mri": 2e-7, "bloch": 2e-4,
}


class Cancelled(Exception):
    """El usuario canceló el trabajo."""


@dataclass
class Pose:
    """Posición de la sonda o fuente: ``position`` (cara de la sonda, en el cuerpo) y ejes (columnas).

    ``axes[:, 2]`` es la dirección del haz (hacia el cuerpo), ``axes[:, 0]`` el
    eje largo de la sonda. ``skin_point``: punto de la piel elegido (la sonda
    queda a ``distance`` metros de él hacia fuera, a lo largo del haz).
    """

    position: np.ndarray
    axes: np.ndarray
    skin_point: np.ndarray
    distance: float = 0.0

    @classmethod
    def from_json(cls, d: dict) -> "Pose":
        def vec(key, default=None):
            v = d.get(key, default)
            if v is None:
                raise ValueError(f"Falta '{key}' en la pose")
            a = np.asarray(v, dtype=float).reshape(3)
            if not np.all(np.isfinite(a)):
                raise ValueError(f"'{key}' no es un vector finito")
            return a

        beam = vec("beam")
        xax = vec("x_axis", [0.0, 0.0, 1.0] if abs(beam[2]) < 0.9 else [1.0, 0.0, 0.0])
        axes = orthonormal_axes(np.stack([xax, np.cross(beam, xax), beam], axis=1))
        skin = vec("skin_point", d.get("position"))
        dist = float(d.get("distance", 0.0))
        pos = d.get("position")
        pos = skin - axes[:, 2] * dist if pos is None else vec("position")
        return cls(pos, axes, skin, dist)


@dataclass
class Plan:
    modality: str
    params: dict
    center: np.ndarray
    axes: np.ndarray
    size: tuple[float, float, float]
    dx: float
    cells: int
    memory: float
    seconds: float
    warnings: list[str] = field(default_factory=list)
    suggestions: list[str] = field(default_factory=list)
    overlays: list[dict] = field(default_factory=list)
    extra: dict = field(default_factory=dict)

    @property
    def fits(self) -> bool:
        return self.memory <= MEMORY_LIMIT

    def to_json(self) -> dict:
        return {"modality": self.modality, "params": self.params, "center": self.center.tolist(),
                "axes": self.axes.tolist(), "size": list(self.size), "dx": self.dx, "cells": int(self.cells),
                "memory_bytes": float(self.memory), "seconds": float(self.seconds), "fits": self.fits,
                "memory_limit": MEMORY_LIMIT, "warnings": self.warnings, "suggestions": self.suggestions,
                "overlays": self.overlays}


@dataclass
class Result:
    images: list[dict]  # {"name", "title", "png": bytes, "colorbar": str}
    overlays: list[dict]
    meta: dict
    summary: str

    def to_json(self, url_prefix: str = "") -> dict:
        imgs = [{k: v for k, v in im.items() if k != "png"} | {"url": f"{url_prefix}{i}.png"}
                for i, im in enumerate(self.images)]
        return {"images": imgs, "overlays": self.overlays, "meta": self.meta, "summary": self.summary}


# --------------------------------------------------------------------------
# Utilidades
# --------------------------------------------------------------------------
def to_body(center, axes, local) -> list[float]:
    return (np.asarray(center) + np.asarray(axes) @ np.asarray(local, float)).tolist()


def _plane_corners(center, axes, x0, x1, z0, z1, y=0.0) -> list[list[float]]:
    """Esquinas (arriba-izq., arriba-der., abajo-der., abajo-izq.) del plano local y = cte."""
    return [to_body(center, axes, p) for p in ((x0, y, z0), (x1, y, z0), (x1, y, z1), (x0, y, z1))]


def _box_corners(center, axes, size) -> list[list[float]]:
    hx, hy, hz = (0.5 * s for s in size)
    return [to_body(center, axes, (sx * hx, sy * hy, sz * hz)) for sz in (-1, 1) for sy in (-1, 1) for sx in (-1, 1)]


def png_bytes(img: np.ndarray, cmap: str = "gray", vmin=None, vmax=None) -> bytes:
    """Imagen 2D a PNG con una paleta de matplotlib (sin ejes)."""
    import matplotlib

    matplotlib.use("Agg", force=False)
    from matplotlib import image as mimg

    buf = io.BytesIO()
    a = np.asarray(img, float)
    a = np.where(np.isfinite(a), a, np.nanmin(a) if np.isfinite(a).any() else 0.0)
    mimg.imsave(buf, a, cmap=cmap, vmin=vmin, vmax=vmax, format="png")
    return buf.getvalue()


def _image(name, title, img, cmap="gray", vmin=None, vmax=None, extent_mm=None, colorbar="") -> dict:
    a = np.asarray(img, float)
    lo = float(np.nanmin(a)) if vmin is None else float(vmin)
    hi = float(np.nanmax(a)) if vmax is None else float(vmax)
    return {"name": name, "title": title, "png": png_bytes(a, cmap, vmin, vmax), "shape": list(a.shape),
            "range": [lo, hi], "cmap": cmap, "extent_mm": extent_mm, "colorbar": colorbar}


def body_span(body: BodyModel, origin, direction, length: float = 0.8, step: float = 2e-3) -> tuple[float, float]:
    """Entrada y salida (m desde ``origin``) del cuerpo a lo largo de ``direction`` (muestreo de una línea)."""
    axes = orthonormal_axes(np.stack([[1.0, 0, 0] if abs(direction[0]) < 0.9 else [0, 1.0, 0],
                                      [0, 0, 0], direction], axis=1))
    center = np.asarray(origin) + axes[:, 2] * (0.5 * length)
    line = body.sample(center, axes, (step, step, length), step)
    inside = ~line.masks.get("exterior", line.labels == TISSUE_INDEX["air"])[:, 0, 0]
    idx = np.flatnonzero(inside)
    if idx.size == 0:
        return 0.0, 0.0
    z = line.grid.z + 0.5 * length
    return float(z[idx[0]]), float(z[idx[-1]])


def _replace_exterior(ph: Phantom3D, tissue: str) -> Phantom3D:
    ext = ph.masks.get("exterior")
    if ext is not None and tissue != "air":
        ph.labels[ext] = TISSUE_INDEX[tissue]
    return ph


def _slice2d(ph: Phantom3D, seed: int = 0) -> Phantom:
    """Corte y = 0 del fantoma local como ``Phantom`` 2D con heterogeneidad (speckle, textura de RM)."""
    p = ph.slice_y(0.0)
    p.heterogeneity = np.random.default_rng(seed).standard_normal(p.labels.shape).astype(np.float32)
    return p


def nearest_bone(body: BodyModel, point) -> tuple[object | None, np.ndarray, float]:
    """Hueso cuyo eje pasa más cerca de ``point``: (hueso, punto del eje más cercano, distancia)."""
    best = (None, np.asarray(point, float), np.inf)
    for b in body.bones():
        a, e = np.asarray(b.axis_start, float), np.asarray(b.axis_end, float)
        d = e - a
        t = float(np.clip(np.dot(point - a, d) / np.dot(d, d), 0.0, 1.0))
        q = a + t * d
        dist = float(np.linalg.norm(point - q))
        if dist < best[2]:
            best = (b, q, dist)
    return best


def build_fractures(items, seed: int = 0) -> list[tuple[str, Fracture3D]]:
    """Fracturas de la petición: ``{"bone", "kind", "position" (m desde el extremo proximal), ...}``.

    Los parámetros no dados salen de ``random_fracture_3d`` con ese tipo (rangos típicos), con semilla fija.
    """
    out = []
    for k, it in enumerate(items or []):
        kind = str(it.get("kind", "transversal"))
        fr = random_fracture_3d(np.random.default_rng([seed, k]), kind)
        upd = {"position": float(it.get("position", 0.0))}
        for key in ("gap", "displacement", "angle_deg", "arc_deg", "arc_center_deg"):
            if it.get(key) is not None:
                upd[key] = float(it[key])
        out.append((str(it["bone"]), replace(fr, **upd)))
    return out


@contextmanager
def step_hooks(callback):
    """Llama a ``callback()`` en cada paso de los solvers de onda (progreso y cancelación cooperativa)."""
    from ..em.fdtd3d import YeeGrid3D
    from ..ultrasound.elastic_fdtd import ElasticSolver

    originals = [(ElasticSolver, "step", ElasticSolver.step), (YeeGrid3D, "step", YeeGrid3D.step)]

    def wrap(fn):
        def hooked(self, *a, **kw):
            callback()
            return fn(self, *a, **kw)
        return hooked

    for cls, name, fn in originals:
        setattr(cls, name, wrap(fn))
    try:
        yield
    finally:
        for cls, name, fn in originals:
            setattr(cls, name, fn)


class _Progress:
    """Progreso por etapas: ``stage(nombre, peso)`` y ``tick()`` en cada paso de un solver."""

    def __init__(self, report, total_steps: float = 0.0):
        self.report = report or (lambda f, s: None)
        self.total = max(float(total_steps), 1.0)
        self.count = 0
        self.base, self.span, self.name = 0.0, 0.05, "Preparando"
        self._last = 0.0

    def stage(self, name: str, start: float, span: float):
        self.base, self.span, self.name = start, span, name
        self.report(start, name)

    def tick(self):
        self.count += 1
        if self.count % 50 == 0:
            f = self.base + self.span * min(self.count / self.total, 0.999)
            self.report(f, self.name)


# --------------------------------------------------------------------------
# Planificación por modalidad
# --------------------------------------------------------------------------
def _sample_cost(cells: float) -> float:
    return 0.5 + cells * COST["sample"]


def _plan_ecografia(body, pose: Pose, p: dict, key: str) -> Plan:
    f = p["frecuencia_mhz"] * 1e6
    dx = C_SOFT_MIN / (f * p["ppw"])
    npml = 20
    pad = (npml + 3) * dx
    A, D = p["apertura_mm"] * 1e-3, p["profundidad_mm"] * 1e-3
    warn, sugg = [], []
    use3d = p["sonda"] == "matricial" and ultrasound_3d_available()
    if p["sonda"] == "matricial" and not use3d:
        warn.append("La sonda matricial (ecografía 3D, wavesim.ultrasound.scan3d) no está disponible en esta "
                    "versión: se simula el corte 2D del plano de la sonda.")
    if use3d:
        return _plan_ecografia_3d(pose, p, key, f, dx, warn, sugg)
    if p["sonda"] == "convexa":
        angles = tuple(np.linspace(-20, 20, max(p["angulos"], 3)))
    else:
        n = p["angulos"]
        angles = tuple(np.linspace(-10, 10, n)) if n > 1 else (0.0,)
    Lx, Lz = A + 2 * pad + 2e-3, D + pose.distance + 2 * pad + 1e-3
    nx, nz = int(round(Lx / dx)), int(round(Lz / dx))
    center = pose.position + pose.axes[:, 2] * (0.5 * Lz - pad)
    dt = 0.9 * dx / (C_MAX * np.sqrt(2.0) * _FD4)
    depth = D + pose.distance
    if p["emision"] == "focalizada":
        n_el = max(int(0.85 * A / (1540 / f / 2)), 8)
        step = max(n_el // 24, 1)
        n_tx = int(np.ceil(n_el / step))
        t_end = 3.0 / f + 2.0 * depth * 1.1 / 1400.0
    else:
        n_tx = len(angles)
        steer = A * np.sin(np.radians(max(abs(a) for a in angles))) / 1540
        t_end = 3.0 / f + steer + (depth + np.hypot(depth, A)) / 1400
        step = 1
    nt = int(np.ceil(t_end / dt))
    cells = nx * nz
    sec = _sample_cost(cells) + n_tx * nt * (cells * COST["elastic2d"] + COST["elastic2d_step"])
    mem = cells * 220.0 + n_tx * nt * 8.0 * max(int(0.85 * A / (1540 / f / 2)), 8)
    if sec > 600:
        sugg.append("Baja la frecuencia, reduce la anchura o la profundidad, o usa menos ángulos.")
    ov = [{"type": "plane", "corners": _plane_corners(center, pose.axes, -A / 2, A / 2, -0.5 * Lz + pad + pose.distance,
                                                         -0.5 * Lz + pad + depth), "color": "#38bdf8", "opacity": 0.25,
           "label": "Plano de imagen"}]
    return Plan(key, p, center, pose.axes, (Lx, dx, Lz), dx, cells, mem, sec, warn, sugg, ov,
                {"f0": f, "npml": npml, "angles": angles, "nt": nt, "n_tx": n_tx, "line_step": step,
                 "max_depth_local": -0.5 * Lz + pad + depth})


def ultrasound_3d_available() -> bool:
    """¿Está la ecografía 3D (``wavesim.ultrasound.scan3d``, sondas de ``transducer3d``)?"""
    import importlib.util

    return importlib.util.find_spec("wavesim.ultrasound.scan3d") is not None


def _plan_ecografia_3d(pose: Pose, p: dict, key: str, f: float, dx: float, warn, sugg) -> Plan:
    """Caja 3D de la sonda matricial: cuadrada en x-y, una onda plana (el coste es el de ``elastic3d``)."""
    npml = 10
    pad = (npml + 3) * dx
    A, D = p["apertura_mm"] * 1e-3, p["profundidad_mm"] * 1e-3
    depth = D + pose.distance
    L, Lz = A + 2 * pad + 2e-3, depth + 2 * pad + 1e-3
    n = [int(round(s / dx)) for s in (L, L, Lz)]
    cells = n[0] * n[1] * n[2]
    dt = 0.9 * dx / (C_MAX * np.sqrt(3.0) * _FD4)
    nt = int(np.ceil((3.0 / f + 2.2 * depth / 1400) / dt))
    sec = _sample_cost(cells) + nt * cells * COST["elastic3d"]
    mem = cells * 260.0
    if mem > MEMORY_LIMIT or sec > 1800:
        sugg.append("La ecografía 3D cuesta ~1000 veces más que el corte 2D: baja la frecuencia, reduce la "
                    "anchura y la profundidad, o usa la sonda lineal (2D).")
    center = pose.position + pose.axes[:, 2] * (0.5 * Lz - pad)
    z0, z1 = -0.5 * Lz + pad + pose.distance, -0.5 * Lz + pad + depth
    ov = [{"type": "box", "corners": _box_corners(center, pose.axes, (L, L, Lz)), "color": "#38bdf8",
           "label": "Volumen 3D"},
          {"type": "plane", "corners": _plane_corners(center, pose.axes, -A / 2, A / 2, z0, z1), "color": "#38bdf8",
           "opacity": 0.25, "label": "Plano de imagen"}]
    return Plan(key, p, center, pose.axes, (L, L, Lz), dx, cells, mem, sec, warn, sugg, ov,
                {"f0": f, "npml": npml, "nt": nt, "n_tx": 1, "3d": True, "max_depth_local": z1})


def _run_ecografia_3d(body, plan: Plan, fractures, prog: _Progress) -> Result:
    """Ecografía 3D con la sonda matricial (``scan3d.simulate_scan_3d``): imagen del plano central x-z.

    Probada de extremo a extremo con el atlas (benchmarks/app_e2e.js --body atlas --todas): 10 mm, 1 MHz y
    20 mm de profundidad, 200×84×84 celdas, ~400 s.
    """
    from ..ultrasound import scan3d

    ex = plan.extra
    prog.stage("Muestreando el cuerpo", 0.0, 0.05)
    ph = _replace_exterior(body.sample(plan.center, plan.axes, plan.size, plan.dx, fractures), "water")
    probe = scan3d.default_probe_3d(ph, ex["f0"], "matrix", npml=ex["npml"])
    prog.total = ex["nt"]
    prog.stage("Propagación elástica (FDTD 3D)", 0.05, 0.9)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        scan = scan3d.simulate_scan_3d(ph, ex["f0"], "plane", probe, ((0.0, 0.0),), image="bplane",
                                       max_depth=ex["max_depth_local"], npml=ex["npml"])
    img = scan.image
    xs, zs = img.x, img.z
    corners = _plane_corners(plan.center, plan.axes, xs[0], xs[-1], zs[0], zs[-1])
    images = [_image("bmode", f"Ecografía 3D (matricial) {ex['f0'] / 1e6:.1f} MHz, plano central", img.db, "gray",
                     -img.dynamic_range_db, 0, colorbar="dB")]
    meta = {"f0_mhz": ex["f0"] / 1e6, "dx_mm": plan.dx * 1e3, "malla": list(ph.grid.shape),
            "fdtd_s": round(scan.elapsed_s, 1)}
    return Result(images, [{"type": "plane", "corners": corners, "image": 0, "opacity": 0.95, "label": "Imagen"}],
                  meta, f"Ecografía 3D, malla {ph.grid.nz}×{ph.grid.ny}×{ph.grid.nx}, FDTD {scan.elapsed_s:.0f} s.")


def _plan_transmision(body, pose: Pose, p: dict, key: str) -> Plan:
    f = p["frecuencia_mhz"] * 1e6
    dx = C_SOFT_MIN / (f * p["ppw"])
    npml = 20
    pad = (npml + 3) * dx
    enter, leave = body_span(body, pose.position, pose.axes[:, 2])
    thick = max(leave, enter + 10e-3) + 5e-3
    Lx, Lz = p["ancho_mm"] * 1e-3 + 2 * pad, thick + 2 * pad
    nx, nz = int(round(Lx / dx)), int(round(Lz / dx))
    center = pose.position + pose.axes[:, 2] * (0.5 * Lz - pad)
    dt = 0.9 * dx / (C_MAX * np.sqrt(2.0) * _FD4)
    nt = int(np.ceil((3.0 / f + 1.6 * thick / 1400.0) / dt))
    cells = nx * nz
    sec = _sample_cost(cells) + nt * (cells * COST["elastic2d"] + COST["elastic2d_step"])
    warn = [] if leave > enter else ["El haz no atraviesa el cuerpo en esa dirección."]
    ov = [{"type": "plane", "corners": _plane_corners(center, pose.axes, -Lx / 2 + pad, Lx / 2 - pad,
                                                         -Lz / 2 + pad, Lz / 2 - pad), "color": "#a78bfa",
           "opacity": 0.2, "label": "Plano de transmisión"}]
    return Plan(key, p, center, pose.axes, (Lx, dx, Lz), dx, cells, cells * 220.0, sec, warn, [], ov,
                {"f0": f, "npml": npml, "nt": nt})


def _plan_radiografia(body, pose: Pose, p: dict, key: str) -> Plan:
    from ..em.xray3d import Geometry3D

    dx = p["dx_mm"] * 1e-3
    F = p["campo_mm"] * 1e-3
    enter, leave = body_span(body, pose.position, pose.axes[:, 2], length=max(pose.distance + 0.7, 1.0))
    warn, sugg = [], []
    if leave <= enter:
        warn.append("El rayo central no atraviesa el cuerpo.")
        enter, leave = pose.distance, pose.distance + 0.1
    T = leave - enter + 20e-3
    sid = enter - 10e-3 + 0.5 * T
    radius = 0.5 * np.hypot(F, T)
    if sid <= radius * 1.05:
        sid = radius * 1.05 + 1e-3
        warn.append("La fuente está demasiado cerca del cuerpo: se aleja lo justo para cubrir el campo.")
    center = pose.position + pose.axes[:, 2] * sid
    sdd = sid + 0.5 * T + 30e-3
    n = [max(int(round(s / dx)), 1) for s in (F, F, T)]
    cells = n[0] * n[1] * n[2]
    from ..core.grid3d import Grid3D

    g = Grid3D(n[0], n[1], n[2], dx, -0.5 * (n[0] - 1) * dx, -0.5 * (n[1] - 1) * dx, -0.5 * (n[2] - 1) * dx)
    geo = Geometry3D.covering(g, sid, sdd, axis="x", oversample=1.0)
    rays = geo.n_u * geo.n_v
    sec = _sample_cost(cells) + 2 * rays * n[2] * 1.5 * COST["siddon"]
    mem = cells * 40.0 + rays * 64.0
    if mem > MEMORY_LIMIT:
        sugg.append("Aumenta el vóxel o reduce el campo.")
    half_u, half_v = 0.5 * geo.n_u * geo.du, 0.5 * geo.n_v * geo.dv
    det_c = sdd - sid
    # Imagen: filas = v (x local), columnas = u (y local); arriba-izquierda = (u-, v-)
    corners = [to_body(center, pose.axes, (sv * half_v, su * half_u, det_c))
               for su, sv in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    src = pose.position.tolist()
    lines = [[src, c] for c in corners]
    ov = [{"type": "lines", "segments": lines, "color": "#facc15", "label": "Cono de rayos X"},
          {"type": "plane", "corners": corners, "color": "#facc15", "opacity": 0.15, "label": "Detector"}]
    return Plan(key, p, center, pose.axes, (F, F, T), dx, cells, mem, sec, warn, sugg, ov,
                {"sid": sid, "sdd": sdd, "geometry": geo, "corners": corners, "source": src})


def _region_frame(body, pose: Pose):
    """Centro y ejes de una región alrededor del punto elegido: x = eje del hueso más cercano."""
    bone, q, dist = nearest_bone(body, pose.skin_point)
    beam = pose.axes[:, 2]
    if bone is not None and dist < 0.1:
        d = np.asarray(bone.axis_end, float) - np.asarray(bone.axis_start, float)
        x = d / np.linalg.norm(d)
        if abs(np.dot(x, beam)) > 0.95:
            beam = pose.axes[:, 0]
        axes = orthonormal_axes(np.stack([x, np.cross(beam, x), beam], axis=1))
        return q, axes, bone
    return pose.skin_point + beam * 0.05, pose.axes.copy(), None


def _plan_tac(body, pose: Pose, p: dict, key: str) -> Plan:
    from ..core.grid3d import Grid3D
    from ..em.xray3d import Geometry3D

    dx = p["dx_mm"] * 1e-3
    center, axes, bone = _region_frame(body, pose)
    L, D = p["longitud_mm"] * 1e-3, p["diametro_mm"] * 1e-3
    n = [max(int(round(s / dx)), 2) for s in (L, D, D)]
    cells = n[0] * n[1] * n[2]
    g = Grid3D(n[0], n[1], n[2], dx)
    radius = 0.5 * float(np.hypot(n[1], n[2])) * dx
    sid = 4.0 * radius
    geo = Geometry3D.covering(g, sid, 1.4 * sid)
    na = p["proyecciones"]
    sec = _sample_cost(cells) + na * (2 * geo.n_u * geo.n_v * n[2] * 1.5 * COST["siddon"] + cells * COST["fdk"])
    mem = cells * 60.0 + na * geo.n_u * geo.n_v * 8.0 * 4
    warn = [] if bone is not None else ["No hay un hueso largo cerca: el volumen se centra bajo el punto elegido."]
    sugg = ["Aumenta el vóxel, acorta el volumen o usa menos proyecciones."] if mem > MEMORY_LIMIT else []
    size = (L, D, D)
    ov = [{"type": "box", "corners": _box_corners(center, axes, size), "color": "#facc15", "label": "Volumen TAC"}]
    return Plan(key, p, center, axes, size, dx, cells, mem, sec, warn, sugg, ov,
                {"bone": None if bone is None else bone.name})


def _n_max(f: float, tissues) -> float:
    from ..materials import dielectric

    return max(abs(np.sqrt(complex(dielectric.complex_permittivity(k, f)))) for k in tissues)


def _plan_microondas(body, pose: Pose, p: dict, key: str) -> Plan:
    from ..materials.dielectric import C0

    f = p["frecuencia_ghz"] * 1e9
    nmax = _n_max(f, ["skin", "muscle", "blood"] + (["water"] if p["medio"] == "agua" else []))
    dx = C0 / (f * nmax * p["ppw"])
    npml = 10
    pad = (npml + 5) * dx
    F = p["campo_mm"] * 1e-3
    enter, leave = body_span(body, pose.position, pose.axes[:, 2], length=0.6)
    Lz = min(max(leave, enter + 20e-3) + 20e-3, 0.4) + 2 * pad
    Lx = Ly = F + 2 * npml * dx
    n = [max(int(round(s / dx)), 8) for s in (Lx, Ly, Lz)]
    cells = n[0] * n[1] * n[2]
    center = pose.position + pose.axes[:, 2] * (0.5 * Lz - pad)
    dt = 0.95 * dx / (C0 * np.sqrt(3.0))
    settle = 3 / f + 3.0 * (Lz + max(Lx, Ly)) * nmax / C0
    nt = int(np.ceil((settle + 4 / f) / dt))
    sec = _sample_cost(cells) + nt * cells * COST["maxwell3d"]
    mem = cells * 150.0
    sugg = []
    if mem > MEMORY_LIMIT or sec > 900:
        sugg.append("Baja la frecuencia, reduce la caja o los puntos por longitud de onda.")
    hx, hz = 0.5 * Lx, 0.5 * Lz
    ov = [{"type": "box", "corners": _box_corners(center, pose.axes, (Lx, Ly, Lz)), "color": "#f97316",
           "label": "Caja FDTD"},
          {"type": "plane", "corners": _plane_corners(center, pose.axes, -hx, hx, -hz, hz), "color": "#f97316",
           "opacity": 0.12, "label": "Plano del mapa"}]
    return Plan(key, p, center, pose.axes, (Lx, Ly, Lz), dx, cells, mem, sec, [], sugg, ov,
                {"f0": f, "npml": npml, "nt": nt, "n_max": nmax})


def _plan_luz(body, pose: Pose, p: dict, key: str) -> Plan:
    dx = p["dx_mm"] * 1e-3
    F = p["campo_mm"] * 1e-3
    Lz = F + pose.distance
    center = pose.position + pose.axes[:, 2] * (0.5 * Lz)
    n = int(round(F / dx)) * int(round(Lz / dx))
    if p["metodo"] == "montecarlo":
        sec = _sample_cost(n) + p["fotones"] * COST["mc_photon"]
    else:
        sec = _sample_cost(n) + n * 2e-4
    ov = [{"type": "plane", "corners": _plane_corners(center, pose.axes, -F / 2, F / 2, -Lz / 2, Lz / 2),
           "color": "#f43f5e", "opacity": 0.2, "label": "Plano de la luz"}]
    return Plan(key, p, center, pose.axes, (F, dx, Lz), dx, n, n * 120.0, sec, [], [], ov, {})


def _slice_axes(body, pose: Pose, orient: str):
    """Centro y ejes del corte de RM: x = horizontal de la imagen, z = vertical (hacia abajo), y = normal."""
    bone, q, dist = nearest_bone(body, pose.skin_point)
    center = q if (bone is not None and dist < 0.1) else pose.skin_point + pose.axes[:, 2] * 0.05
    ex, ey, ez = np.eye(3)
    if orient == "sonda":
        return center, pose.axes.copy()
    if orient == "axial":
        return center, orthonormal_axes(np.stack([ex, np.cross(-ey, ex), -ey], axis=1))
    if orient == "coronal":
        return center, orthonormal_axes(np.stack([ex, np.cross(-ez, ex), -ez], axis=1))
    if orient == "sagital":
        return center, orthonormal_axes(np.stack([ey, np.cross(-ez, ey), -ez], axis=1))
    # Transversal al hueso más cercano: la normal del corte es el eje del hueso
    if bone is None or dist >= 0.1:
        return _slice_axes(body, pose, "axial")
    d = np.asarray(bone.axis_end, float) - np.asarray(bone.axis_start, float)
    yv = d / np.linalg.norm(d)
    z = pose.axes[:, 2] - yv * np.dot(pose.axes[:, 2], yv)
    if np.linalg.norm(z) < 1e-6:
        z = pose.axes[:, 0] - yv * np.dot(pose.axes[:, 0], yv)
    z /= np.linalg.norm(z)
    return center, orthonormal_axes(np.stack([np.cross(yv, z), yv, z], axis=1))


def _plan_rm(body, pose: Pose, p: dict, key: str) -> Plan:
    F = p["campo_mm"] * 1e-3
    vox = p["voxel_mm"] * 1e-3
    dx = max(vox / 2.0, F / 2000.0)
    center, axes = _slice_axes(body, pose, p["orientacion"])
    n = int(round(F / dx)) ** 2
    m = int(round(F / vox)) ** 2
    sec = _sample_cost(n) + (n * COST["mri"] if p["motor"] == "analytic" else m * COST["bloch"])
    ov = [{"type": "plane", "corners": _plane_corners(center, axes, -F / 2, F / 2, -F / 2, F / 2),
           "color": "#22c55e", "opacity": 0.2, "label": "Corte de RM"}]
    return Plan(key, p, center, axes, (F, dx, F), dx, n, n * 60.0, sec, [], [], ov, {})


def _plan_eit(body, pose: Pose, p: dict, key: str) -> Plan:
    dx = p["dx_mm"] * 1e-3
    center, axes = _slice_axes(body, pose, "transversal_hueso")
    # El tamaño final sale del contorno del miembro (en ejecución); aquí, una cota para estimar
    F = 0.2
    n = int(round(F / dx)) ** 2
    ne = int(p["electrodos"])
    sec = _sample_cost(n) + 2 * ne * n * COST["quasistatic"] * 12
    ov = [{"type": "plane", "corners": _plane_corners(center, axes, -F / 2, F / 2, -F / 2, F / 2),
           "color": "#14b8a6", "opacity": 0.12, "label": "Corte de EIT"}]
    return Plan(key, p, center, axes, (F, dx, F), dx, n, n * 16.0 * ne * 3, sec, [], [], ov, {})


_PLANNERS = {"ecografia": _plan_ecografia, "transmision": _plan_transmision, "radiografia": _plan_radiografia,
             "tac": _plan_tac, "microondas": _plan_microondas, "luz": _plan_luz, "rm": _plan_rm, "eit": _plan_eit}


def plan_study(body: BodyModel, pose: Pose, modality: str, params: dict | None = None,
               calibration: dict | None = None) -> Plan:
    """Caja, celda, coste estimado y geometría de previsualización del estudio (no simula nada)."""
    p = resolve_params(modality, params)
    plan = _PLANNERS[modality](body, pose, p, modality)
    if calibration and modality in calibration:
        plan.seconds *= calibration[modality]
    if not plan.fits:
        plan.warnings.append(f"No cabe en memoria: {plan.memory / 1e9:.1f} GB estimados (límite "
                             f"{MEMORY_LIMIT / 1e9:.1f} GB).")
        if not plan.suggestions:
            plan.suggestions.append("Baja la frecuencia o la resolución, o reduce el volumen.")
        if modality == "microondas":
            plan.suggestions.append("A alta frecuencia la penetración es de pocos mm: basta una caja pequeña.")
    return plan


# --------------------------------------------------------------------------
# Ejecución por modalidad
# --------------------------------------------------------------------------
def _run_ecografia(body, plan: Plan, fractures, prog: _Progress) -> Result:
    from ..ultrasound.scan import simulate_scan

    p, ex = plan.params, plan.extra
    if ex.get("3d"):
        return _run_ecografia_3d(body, plan, fractures, prog)
    prog.stage("Muestreando el cuerpo", 0.0, 0.05)
    ph = _replace_exterior(body.sample(plan.center, plan.axes, plan.size, plan.dx, fractures), "water")
    p2 = _slice2d(ph)
    prog.total = ex["nt"] * ex["n_tx"]
    prog.stage("Propagación elástica (FDTD 2D)", 0.05, 0.9)
    mode = "focused" if p["emision"] == "focalizada" else "plane"
    kw = {"angles": ex["angles"]} if mode == "plane" else {"line_step": ex["line_step"]}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        scan = simulate_scan(p2, ex["f0"], mode, max_depth=ex["max_depth_local"], npml=ex["npml"], **kw)
    prog.stage("Formando la imagen", 0.96, 0.03)
    img = scan.image
    dbi = img.db
    xs, zs = img.x, img.z
    corners = _plane_corners(plan.center, plan.axes, xs[0], xs[-1], zs[0], zs[-1])
    images = [_image("bmode", f"Ecografía {p['frecuencia_mhz']:.1f} MHz", dbi, "gray", -img.dynamic_range_db, 0,
                     [xs[0] * 1e3, xs[-1] * 1e3, zs[-1] * 1e3, zs[0] * 1e3], "dB")]
    labels = p2.labels[:, :]
    images.append(_image("anatomia", "Anatomía del corte (etiquetas)", labels, "tab20", 0, 19, None, "tejido"))
    gx = p2.grid
    lab_corners = _plane_corners(plan.center, plan.axes, gx.x0, gx.x0 + (gx.nx - 1) * gx.dx, gx.z0,
                                 gx.z0 + (gx.nz - 1) * gx.dx)
    ov = [{"type": "plane", "corners": corners, "image": 0, "opacity": 0.95, "label": "Imagen"},
          {"type": "plane", "corners": lab_corners, "image": 1, "opacity": 0.6, "label": "Anatomía", "hidden": True}]
    meta = {"f0_mhz": p["frecuencia_mhz"], "dx_mm": plan.dx * 1e3, "malla": list(p2.labels.shape),
            "emisiones": len(scan.rf), "fdtd_s": round(scan.elapsed_s, 1), "fractura_en_plano":
            bool(ph.masks["fracture"].any()), "tejidos": ph.present_tissues(), "anatomy_dx_mm":
            ph.meta.get("anatomy_dx", plan.dx) * 1e3}
    summary = (f"Modo B a {p['frecuencia_mhz']:.1f} MHz, {len(scan.rf)} emisiones, malla {p2.labels.shape[1]}×"
               f"{p2.labels.shape[0]} (dx = {plan.dx * 1e3:.3f} mm), FDTD {scan.elapsed_s:.0f} s.")
    return Result(images, ov, meta, summary)


def _run_transmision(body, plan: Plan, fractures, prog: _Progress) -> Result:
    from ..ultrasound.elastic_fdtd import ElasticSolver
    from ..ultrasound.transducer import LinearArray, line_receiver

    p, ex = plan.params, plan.extra
    prog.stage("Muestreando el cuerpo", 0.0, 0.05)
    ph = _replace_exterior(body.sample(plan.center, plan.axes, plan.size, plan.dx, fractures), "water")
    p2 = _slice2d(ph)
    g = p2.grid
    f0, npml = ex["f0"], ex["npml"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        solver = ElasticSolver(p2, f0, npml=npml)
    pitch = 1540.0 / f0 / 2
    arr = LinearArray(n_elements=max(int(p["apertura_mm"] * 1e-3 / pitch), 2), pitch=pitch,
                      z=g.z0 + (npml + 3) * g.dx, x_center=0.0, f0=f0)
    nt = ex["nt"]
    t = solver.time_axis(nt)
    solver.add_source(arr.transmit_source(g, t, np.zeros(arr.n_elements)))
    z_rx = g.z0 + (g.nz - npml - 4) * g.dx
    solver.add_receiver("rx", line_receiver(g, z_rx, x_min=g.x0 + (npml + 3) * g.dx,
                                            x_max=g.x0 + (g.nx - npml - 4) * g.dx))
    prog.total = nt
    prog.stage("Propagación elástica (FDTD 2D)", 0.05, 0.9)
    res = solver.run(nt, track_peak=True)
    peak = res.peak_pressure
    pk_db = 20 * np.log10(np.maximum(peak / (peak.max() + 1e-30), 1e-6))
    tr = res.traces["rx"]
    env = np.abs(tr)
    amp = env.max(axis=1)
    c = amp.size // 2
    first = np.flatnonzero(env[c] > 0.1 * amp[c])
    tof = float(t[first[0]] - arr.pulse_peak_time) if first.size else float("nan")
    tr_db = 20 * np.log10(np.maximum(env / (env.max() + 1e-30), 1e-4))
    corners = _plane_corners(plan.center, plan.axes, g.x0, g.x0 + (g.nx - 1) * g.dx, g.z0, g.z0 + (g.nz - 1) * g.dx)
    images = [_image("pico", "Presión máxima (dB)", pk_db, "inferno", -60, 0, None, "dB"),
              _image("trazas", "Señal recibida (receptores × tiempo, dB)", tr_db.T[::max(nt // 800, 1)], "gray",
                     -60, 0, None, "dB")]
    meta = {"f0_mhz": f0 / 1e6, "tiempo_vuelo_us": tof * 1e6, "amplitud_centro_rel": float(amp[c] / amp.max()),
            "malla": list(p2.labels.shape), "fdtd_s": round(res.elapsed_s, 1)}
    summary = (f"Transmisión a {f0 / 1e6:.2f} MHz: tiempo de vuelo en el receptor central {tof * 1e6:.1f} µs, "
               f"FDTD {res.elapsed_s:.0f} s.")
    return Result(images, [{"type": "plane", "corners": corners, "image": 0, "opacity": 0.85, "label": "Presión"}],
                  meta, summary)


def _run_radiografia(body, plan: Plan, fractures, prog: _Progress) -> Result:
    from ..em.xray import tube_spectrum
    from ..em.xray3d import acquire3d

    p, ex = plan.params, plan.extra
    prog.stage("Muestreando el cuerpo", 0.0, 0.4)
    ph = body.sample(plan.center, plan.axes, plan.size, plan.dx, fractures)
    geo = ex["geometry"]
    du_mm = geo.du * 1e3
    photons = p["mas"] * fluence_per_mas_1m(p["kvp"], p["filtro_al_mm"]) * (1.0 / ex["sdd"]) ** 2 * du_mm * geo.dv * 1e3
    prog.stage("Proyección de haz cónico", 0.4, 0.55)
    spec = tube_spectrum(p["kvp"], p["filtro_al_mm"])
    proj = acquire3d(ph, [0.0], geo, spec, photons=photons, rng=np.random.default_rng(0))
    li = proj.line_integrals[0]
    hi = float(np.percentile(li, 99.8))
    images = [_image("radiografia", f"Radiografía {p['kvp']:.0f} kVp, {p['mas']:.1f} mAs", li, "gray", 0.0, hi,
                     None, "-ln(I/I0)")]
    ov = [{"type": "plane", "corners": ex["corners"], "image": 0, "opacity": 0.95, "label": "Detector"},
          {"type": "lines", "segments": [[ex["source"], c] for c in ex["corners"]], "color": "#facc15",
           "label": "Cono"}]
    meta = {"kvp": p["kvp"], "mas": p["mas"], "fotones_por_pixel": float(photons), "detector": [geo.n_v, geo.n_u],
            "pixel_mm": du_mm, "sid_m": ex["sid"], "sdd_m": ex["sdd"], "volumen": list(ph.grid.shape),
            "fractura_en_volumen": bool(ph.masks["fracture"].any())}
    summary = (f"Radiografía de {geo.n_v}×{geo.n_u} píxeles de {du_mm:.2f} mm, ~{photons:.0f} fotones/píxel, "
               f"volumen {ph.grid.nz}×{ph.grid.ny}×{ph.grid.nx} celdas de {plan.dx * 1e3:.2f} mm.")
    return Result(images, ov, meta, summary)


def _run_tac(body, plan: Plan, fractures, prog: _Progress) -> Result:
    from ..em.xray import tube_spectrum
    from ..em.xray3d import ct_scan3d

    p = plan.params
    prog.stage("Muestreando el cuerpo", 0.0, 0.2)
    ph = body.sample(plan.center, plan.axes, plan.size, plan.dx, fractures)
    prog.stage("Proyecciones y reconstrucción FDK", 0.2, 0.75)
    ct = ct_scan3d(ph, n_angles=p["proyecciones"], spectrum=tube_spectrum(p["kvp"], 6.0),
                   rng=np.random.default_rng(0))
    hu = ct.hu
    g = ph.grid
    nz, ny, nx = hu.shape
    win = dict(vmin=-1000, vmax=2000)
    axial = hu[:, :, nx // 2]  # (z, y): corte transversal al eje
    coronal = hu[:, ny // 2, :]  # (z, x): plano que contiene el eje y el haz
    images = [_image("axial", "TAC: corte transversal (UH)", axial, "gray", **win, colorbar="UH"),
              _image("longitudinal", "TAC: corte longitudinal (UH)", coronal, "gray", **win, colorbar="UH")]
    y0, y1, z0, z1 = g.y[0], g.y[-1], g.z[0], g.z[-1]
    ax_corners = [to_body(plan.center, plan.axes, (0.0, y, z)) for y, z in ((y0, z0), (y1, z0), (y1, z1), (y0, z1))]
    lo_corners = _plane_corners(plan.center, plan.axes, g.x[0], g.x[-1], z0, z1)
    ov = [{"type": "plane", "corners": ax_corners, "image": 0, "opacity": 0.95, "label": "Corte transversal"},
          {"type": "plane", "corners": lo_corners, "image": 1, "opacity": 0.95, "label": "Corte longitudinal"},
          {"type": "box", "corners": _box_corners(plan.center, plan.axes, plan.size), "color": "#facc15",
           "label": "Volumen"}]
    bone_mask = ph.mask("cortical_bone")
    meta = {"volumen": list(hu.shape), "dx_mm": plan.dx * 1e3, "proyecciones": p["proyecciones"],
            "hueso": plan.extra.get("bone"),
            "UH_cortical_media": float(hu[bone_mask].mean()) if bone_mask.any() else None,
            "fractura_en_volumen": bool(ph.masks["fracture"].any())}
    summary = f"TAC de haz cónico {nz}×{ny}×{nx} vóxeles de {plan.dx * 1e3:.2f} mm, {p['proyecciones']} proyecciones."
    return Result(images, ov, meta, summary)


def _run_microondas(body, plan: Plan, fractures, prog: _Progress) -> Result:
    from ..em.fdtd3d import Maxwell3DSolver

    p, ex = plan.params, plan.extra
    prog.stage("Muestreando el cuerpo", 0.0, 0.05)
    bg = "water" if p["medio"] == "agua" else "air"
    ph = _replace_exterior(body.sample(plan.center, plan.axes, plan.size, plan.dx, fractures), bg)
    npml = ex["npml"]
    # Las caras z de la caja TF/SF deben estar en el fondo homogéneo: se recorta el cuerpo ahí
    band = npml + 5
    ph.labels[:band] = TISSUE_INDEX[bg]
    ph.labels[-band:] = TISSUE_INDEX[bg]
    pol = {"paralela": "parallel", "perpendicular": "perpendicular", "x": "x", "y": "y"}[p["polarizacion"]]
    warn = []
    if pol in ("parallel", "perpendicular") and ph.meta.get("bone_axis") not in ("x", "y"):
        warn.append("El hueso no está en el plano de la sonda: se usa E a lo largo del eje largo de la sonda.")
        pol = "x"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        solver = Maxwell3DSolver(ph, ex["f0"], npml=npml)
        solver.set_plane_wave(pol)
    prog.total = ex["nt"]
    prog.stage("Maxwell FDTD 3D", 0.05, 0.9)
    res = solver.run()
    g = ph.grid
    j = g.ny // 2
    tissue = res.tissue_mask()[:, j, :]
    sar = res.sar[:, j, :]
    e = res.magnitude[:, j, :]
    smax = float(sar[tissue].max()) if tissue.any() else float(sar.max())
    sar_db = 10 * np.log10(np.maximum(sar / (smax + 1e-30), 1e-6))
    sar_db[~tissue] = np.nan
    e_db = 20 * np.log10(np.maximum(e, 1e-6))
    corners = _plane_corners(plan.center, plan.axes, g.x[0], g.x[-1], g.z[0], g.z[-1])
    images = [_image("sar", f"SAR relativo a {p['frecuencia_ghz']:.2f} GHz (dB)", sar_db, "magma", -40, 0,
                     colorbar="dB"),
              _image("campo", "|E| (dB re 1 V/m incidente)", e_db, "viridis", -30, 6, colorbar="dB")]
    ov = [{"type": "plane", "corners": corners, "image": 0, "opacity": 0.9, "label": "SAR"}]
    bone = ph.mask("cortical_bone")
    meta = {"f0_ghz": p["frecuencia_ghz"], "dx_mm": plan.dx * 1e3, "malla": list(g.shape),
            "polarizacion": res.polarization, "sar_max_W_kg_por_Vm": smax, "pasos": res.steps,
            "fdtd_s": round(res.elapsed_s, 1), "potencia_hueso_rel": float(res.absorbed_power(bone)
                                                                        / max(res.absorbed_power(), 1e-30))}
    summary = (f"Onda plana a {p['frecuencia_ghz']:.2f} GHz, malla {g.nz}×{g.ny}×{g.nx} (dx = {plan.dx * 1e3:.2f} "
               f"mm), {res.steps} pasos en {res.elapsed_s:.0f} s. " + " ".join(warn))
    return Result(images, ov, meta, summary)


def _run_luz(body, plan: Plan, fractures, prog: _Progress) -> Result:
    from ..em import montecarlo, optics

    p = plan.params
    prog.stage("Muestreando el cuerpo", 0.0, 0.1)
    ph = body.sample(plan.center, plan.axes, plan.size, plan.dx, fractures)
    p2 = _slice2d(ph)
    wl = p["longitud_onda_nm"]
    prog.stage("Transporte de luz", 0.1, 0.85)
    if p["metodo"] == "montecarlo":
        med = montecarlo.medium_from_phantom(p2, wl)
        r = montecarlo.simulate(med, int(p["fotones"]), source="pencil", source_xz=(0.0,), seed=0)
        flu, extra = r.fluence, {"reflectancia": r.reflectance, "transmitancia": r.transmittance,
                                 "absorbida": r.absorbed_total, "fotones_s": r.photons_per_second}
    else:
        r = optics.solve_diffusion(p2, wl, source="top")
        flu, extra = r.fluence, {"transmision": r.transmission}
    tissue = ~np.isin(p2.labels, [TISSUE_INDEX["air"], TISSUE_INDEX["water"]])
    lf = np.log10(np.maximum(flu / (flu[tissue].max() if tissue.any() else flu.max() + 1e-30), 1e-8))
    lf[~tissue] = np.nan
    g = p2.grid
    corners = _plane_corners(plan.center, plan.axes, g.x0, g.x0 + (g.nx - 1) * g.dx, g.z0, g.z0 + (g.nz - 1) * g.dx)
    images = [_image("fluencia", f"Fluencia a {wl:.0f} nm (log10, relativa)", lf, "inferno", -6, 0,
                     colorbar="log10")]
    meta = {"longitud_onda_nm": wl, "metodo": p["metodo"], "malla": list(p2.labels.shape)} | {
        k: float(v) for k, v in extra.items()}
    summary = f"Luz a {wl:.0f} nm ({p['metodo']}), corte {g.nz}×{g.nx} de {plan.dx * 1e3:.2f} mm."
    return Result(images, [{"type": "plane", "corners": corners, "image": 0, "opacity": 0.9, "label": "Fluencia"}],
                  meta, summary)


def _run_rm(body, plan: Plan, fractures, prog: _Progress) -> Result:
    from ..mri import mri_scan

    p = plan.params
    prog.stage("Muestreando el cuerpo", 0.0, 0.3)
    ph = body.sample(plan.center, plan.axes, plan.size, plan.dx, fractures)
    p2 = _slice2d(ph)
    prog.stage("Señal de RM", 0.3, 0.65)
    im = mri_scan(p2, p["secuencia"], float(p["b0"]), voxel=p["voxel_mm"] * 1e-3, engine=p["motor"])
    mag = im.magnitude
    x0, x1, z1, z0 = (v * 1e-3 for v in im.extent_mm)
    corners = _plane_corners(plan.center, plan.axes, x0, x1, z0, z1)
    images = [_image("rm", f"RM {p['secuencia']} a {p['b0']} T", mag, "gray", 0, float(np.percentile(mag, 99.5)))]
    meta = {"secuencia": p["secuencia"], "b0": float(p["b0"]), "matriz": list(mag.shape), "voxel_mm": im.voxel * 1e3,
            "orientacion": p["orientacion"], "fractura_en_corte": bool(ph.masks["fracture"].any())}
    summary = (f"RM {p['secuencia']} {mag.shape[0]}×{mag.shape[1]} (vóxel {im.voxel * 1e3:.2f} mm), "
               f"corte {p['orientacion']}.")
    return Result(images, [{"type": "plane", "corners": corners, "image": 0, "opacity": 0.95, "label": "Corte"}],
                  meta, summary)


def _component(mask: np.ndarray, seed: tuple[int, int]) -> np.ndarray:
    """Componente conexa (vecindad 4) de ``mask`` que contiene ``seed`` (dilatación iterativa; sin SciPy)."""
    comp = np.zeros_like(mask)
    if not mask[seed]:
        idx = np.argwhere(mask)
        if idx.size == 0:
            return comp
        seed = tuple(idx[np.argmin(((idx - np.array(seed)) ** 2).sum(1))])
    comp[seed] = True
    while True:
        grown = comp.copy()
        grown[1:] |= comp[:-1]
        grown[:-1] |= comp[1:]
        grown[:, 1:] |= comp[:, :-1]
        grown[:, :-1] |= comp[:, 1:]
        grown &= mask
        if (grown == comp).all():
            return comp
        comp = grown


def _run_eit(body, plan: Plan, fractures, prog: _Progress) -> Result:
    from ..em.quasistatic import (QuasiStaticSolver, reconstruct_difference, ring_electrodes, sensitivity_matrix,
                                  simulate_eit)

    p = plan.params
    dx = plan.dx
    prog.stage("Buscando el contorno del miembro", 0.0, 0.05)
    coarse_dx = 2e-3
    F = 0.5
    cs = body.sample(plan.center, plan.axes, (F, coarse_dx, F), coarse_dx)
    inside = ~cs.masks["exterior"][:, 0, :]
    comp = _component(inside, (inside.shape[0] // 2, inside.shape[1] // 2))
    if not comp.any():
        raise ValueError("El corte no corta el cuerpo")
    kk, ii = np.nonzero(comp)
    cg = cs.grid
    margin = 6e-3
    xlo, xhi = cg.x[ii.min()] - margin, cg.x[ii.max()] + margin
    zlo, zhi = cg.z[kk.min()] - margin, cg.z[kk.max()] + margin
    center = plan.center + plan.axes @ np.array([0.5 * (xlo + xhi), 0.0, 0.5 * (zlo + zhi)])
    size = (xhi - xlo, dx, zhi - zlo)
    prog.stage("Muestreando el corte", 0.05, 0.1)

    def section(frs):
        ph = body.sample(center, plan.axes, size, dx, frs)
        g = ph.grid
        # Sólo la componente del miembro elegido: lo demás (la otra pierna, el tronco) pasa a aire
        xi = np.clip(np.rint((g.x + 0.5 * (xlo + xhi) - cg.x0) / coarse_dx).astype(int), 0, cg.nx - 1)
        zi = np.clip(np.rint((g.z + 0.5 * (zlo + zhi) - cg.z0) / coarse_dx).astype(int), 0, cg.nz - 1)
        keep = comp[np.ix_(zi, xi)]
        lab = ph.labels[:, 0, :]
        lab[~keep] = TISSUE_INDEX["air"]
        return _slice2d(ph), ph

    healthy, ph_h = section(())
    f = p["frecuencia_khz"] * 1e3
    ne = int(p["electrodos"])
    el = ring_electrodes(healthy, ne, p["ancho_mm"] * 1e-3)
    prog.stage("Problema directo (sano)", 0.15, 0.35)
    current = 1e-3
    r0 = simulate_eit(QuasiStaticSolver(healthy, f), el, current=current)
    g = healthy.grid
    corners = _plane_corners(center, plan.axes, g.x0, g.x0 + (g.nx - 1) * g.dx, g.z0, g.z0 + (g.nz - 1) * g.dx)
    pts = [to_body(center, plan.axes, (cx, 0.0, cz)) for cx, cz in el.centers]
    tissue = ~np.isin(healthy.labels, [TISSUE_INDEX["air"], TISSUE_INDEX["water"]])
    pot = np.abs(r0.fields[0])
    pot_img = np.where(tissue, pot / (pot[tissue].max() + 1e-30), np.nan)
    images = [_image("potencial", "|φ| de la primera inyección (relativo)", pot_img, "viridis", 0, 1)]
    meta = {"f_khz": p["frecuencia_khz"], "electrodos": ne, "malla": list(healthy.labels.shape),
            "tension_mediana_mV": float(np.median(np.abs(r0.voltages)) * 1e3), "corriente_mA_m": current * 1e3}
    summary = f"EIT a {p['frecuencia_khz']:.0f} kHz con {ne} electrodos, corte {g.nz}×{g.nx} de {dx * 1e3:.2f} mm."
    if fractures:
        broken, ph_b = section(fractures)
        prog.stage("Problema directo (fracturado)", 0.5, 0.3)
        r1 = simulate_eit(QuasiStaticSolver(broken, f), el, current=current)
        prog.stage("Reconstrucción de diferencias", 0.8, 0.15)
        sens = sensitivity_matrix(r0, factor=max(int(round(3e-3 / dx)), 2))
        d = reconstruct_difference(sens, r1.voltages - r0.voltages)
        rec = sens.to_image(d)
        images.insert(0, _image("diferencia", "Cambio de admitividad reconstruido (fracturado − sano)", rec, "RdBu_r",
                                -np.nanmax(np.abs(rec)), np.nanmax(np.abs(rec)), colorbar="relativo"))
        rel = np.abs(r1.voltages - r0.voltages) / np.abs(r0.voltages)
        meta["cambio_max_tension_pct"] = float(rel.max() * 100)
        meta["fractura_en_corte"] = bool(ph_b.masks["fracture"].any())
        summary += f" Cambio máximo de una tensión por la fractura: {rel.max() * 100:.2f} %."
    ov = [{"type": "plane", "corners": corners, "image": 0, "opacity": 0.9, "label": "Corte EIT"},
          {"type": "points", "points": pts, "color": "#facc15", "label": "Electrodos"}]
    return Result(images, ov, meta, summary)


_RUNNERS = {"ecografia": _run_ecografia, "transmision": _run_transmision, "radiografia": _run_radiografia,
            "tac": _run_tac, "microondas": _run_microondas, "luz": _run_luz, "rm": _run_rm, "eit": _run_eit}


def run_study(body: BodyModel, pose: Pose, modality: str, params: dict | None = None, fractures=(),
              progress=None, should_cancel=None) -> Result:
    """Planifica y ejecuta el estudio. ``progress(fracción, etapa)``; ``should_cancel()`` -> True cancela."""
    plan = plan_study(body, pose, modality, params)
    if not plan.fits:
        raise MemoryError(plan.warnings[-1] + " " + " ".join(plan.suggestions))

    def report(f, stage):
        if should_cancel is not None and should_cancel():
            raise Cancelled()
        if progress is not None:
            progress(f, stage)

    prog = _Progress(report)

    def tick():
        prog.tick()
        if should_cancel is not None and prog.count % 50 == 0 and should_cancel():
            raise Cancelled()

    t0 = time.time()
    with step_hooks(tick):
        res = _RUNNERS[modality](body, plan, fractures, prog)
    res.meta["segundos"] = round(time.time() - t0, 2)
    res.meta["estimado_s"] = round(plan.seconds, 1)
    res.meta["modalidad"] = MODALITIES[modality].label
    report(1.0, "Terminado")
    return res


__all__ = ["Pose", "Plan", "Result", "Cancelled", "plan_study", "run_study", "build_fractures", "body_span",
           "nearest_bone", "png_bytes", "MEMORY_LIMIT"]
