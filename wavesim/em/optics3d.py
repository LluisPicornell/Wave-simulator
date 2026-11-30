"""Luz en tejido en 3D: Monte Carlo de fotones en vóxeles (estilo MCX) y difusión en diferencias finitas.

Es la versión 3D de ``optics`` (difusión) y ``montecarlo`` (Monte Carlo 2D extruido); los arrays son
``(nz, ny, nx)`` como en ``Grid3D`` / ``Phantom3D`` (z = profundidad, la luz entra por arriba).

MONTE CARLO (``simulate_mc3d``). Mismo transporte que ``montecarlo.simulate`` (Henyey-Greenstein, absorción continua
con estimador de longitud de traza, ruleta rusa de MCML) sobre una malla de vóxeles con:

  - índice de refracción por vóxel y Fresnel en cada pared entre vóxeles de distinto ``n`` (la normal es siempre un
    eje: la superficie curva queda en escalera, una aproximación que mejora con ``dx``);
  - exterior (agua o aire del fondo, y fuera de la malla) transparente: un fotón que llega sale por Fresnel y se
    registra en la exitancia de la cara por la que sale (seis mapas, ``-z``/``+z``, ``-y``/``+y``, ``-x``/``+x``);
  - fuentes: ``"top"`` (haz ancho colimado sobre toda la superficie, normal), ``"pencil"`` (haz fino), ``"gaussian"``
    (haz fino con perfil gaussiano de radio ``1/e²`` = ``radius``), ``"plane"`` (haz uniforme de radio ``radius``) y
    ``"isotropic"`` (punto isótropo), con posición y dirección arbitrarias: si el origen cae fuera del tejido, el
    fotón viaja por el exterior hasta él y allí se divide en reflexión especular y transmitida;
  - bordes periódicos opcionales en x e y (losas infinitas) para comparar con MCML.

NORMALIZACIÓN (por fotón incidente, como el 2D). Con ``N`` fotones y vóxeles de lado ``dx``, la fluencia es
``Phi = A sum(w l) / (N dx³)`` y las exitancias ``A we / (N dx²)``, con ``A`` = área de la fuente para los haces
anchos (``"top"``: área de las columnas con tejido; ``"plane"``: ``pi radius²``; entonces ``Phi`` es adimensional,
W/m² por W/m² incidente) y ``A = 1`` para las fuentes finas (``Phi`` en m⁻², por W de potencia). Los totales
(reflectancia, transmitancia, lateral, absorbida, especular) son fracciones de la potencia incidente y suman 1
(más ``missed``, la que no llega a entrar en la malla). No hay resolución temporal (el 2D sí la tiene).

DIFUSIÓN (``solve_diffusion3d``). Misma ecuación que ``optics.solve_diffusion`` con el estencil de 7 puntos y
gradiente conjugado con precondicionador de Jacobi; el contorno tejido/exterior es el de flujo extrapolado
(``z_b = 2 A D``). El multigrid de ``em.multigrid`` es de 5 puntos (2D) y no se reutiliza: no hay multigrid 3D.
El borde de la malla es de flujo nulo (como en 2D): para una extremidad hay que dejar fondo alrededor.

Memoria: Monte Carlo ``3 x 8`` bytes por vóxel (fluencia de la tanda, suma y suma de cuadrados) más los mapas
``mu``; difusión ~``12 x 8`` bytes por vóxel. Tiempo: ver ``docs/validacion/optica3d.md``.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from ..materials import optical
from ..phantoms.limb3d import Phantom3D
from ..phantoms.phantom import TISSUE_INDEX
from . import _numba_mc3d as k3
from . import optics
from .montecarlo import _resolve_backend

SOURCES = ("top", "pencil", "gaussian", "plane", "isotropic")
_KIND = {"top": k3.SRC_TOP, "pencil": k3.SRC_PENCIL, "gaussian": k3.SRC_GAUSS, "plane": k3.SRC_PLANE,
         "isotropic": k3.SRC_ISO}


# ----------------------------------------------------------------------------------------------------------
# Medio

def optical_maps3d(phantom: Phantom3D, wavelength_nm: float) -> tuple[np.ndarray, np.ndarray]:
    """``(mu_a, mu_s')`` por vóxel (1/m, float64) a una longitud de onda."""
    mua = phantom.property_map(lambda k: float(optical.mu_a(k, wavelength_nm)), dtype=np.float64)
    mus = phantom.property_map(lambda k: float(optical.mu_s_reduced(k, wavelength_nm)), dtype=np.float64)
    return mua, mus


@dataclass
class MCMedium3D:
    """Medio de transporte 3D: mapas ``(nz, ny, nx)`` en SI (coeficientes en 1/m)."""

    mua: np.ndarray
    mus: np.ndarray  # coeficiente de dispersión mu_s (no reducido)
    g: np.ndarray
    n: np.ndarray
    tissue: np.ndarray  # True donde hay medio dispersivo; False = exterior transparente
    dx: float
    n_outer: float = 1.0
    x0: float = 0.0  # coordenadas del centro del vóxel [0, 0, 0]
    y0: float = 0.0
    z0: float = 0.0

    @property
    def shape(self) -> tuple[int, int, int]:
        return self.mua.shape


def slab_medium3d(mua: float, mus: float, g: float, thickness: float, n: float = 1.0, n_outer: float = 1.0,
                  dx: float | None = None, nxy: int = 4) -> MCMedium3D:
    """Losa homogénea de ``nxy x nxy`` vóxeles de lado: con ``periodic=(True, True)`` es infinita en x e y."""
    dx = dx or thickness / 40.0
    nz = max(int(round(thickness / dx)), 1)
    dx = thickness / nz
    full = lambda v: np.full((nz, nxy, nxy), float(v))  # noqa: E731
    return MCMedium3D(full(mua), full(mus), full(g), full(n), np.ones((nz, nxy, nxy), bool), dx, n_outer)


def medium3d_from_phantom(phantom: Phantom3D, wavelength_nm: float, n_tissue: float = optics.N_TISSUE,
                          n_by_tissue: dict[str, float] | None = None) -> MCMedium3D:
    """Medio óptico de un ``Phantom3D``: ``mu_a``, ``mu_s' `` de ``materials.optical``, ``mu_s = mu_s'/(1-g)``.

    Igual que ``montecarlo.medium_from_phantom``: índice ``n_tissue`` en todo el tejido salvo ``n_by_tissue`` y
    agua/aire como exterior con el índice del fondo.
    """
    g = phantom.grid
    mua, musp = optical_maps3d(phantom, wavelength_nm)
    gmap = phantom.property_map(lambda k: optical.OPTICAL[k].anisotropy, dtype=np.float64)
    mus = musp / (1.0 - gmap)
    over = n_by_tissue or {}
    nmap = phantom.property_map(lambda k: over.get(k, n_tissue), dtype=np.float64)
    tissue = ~np.isin(phantom.labels, [TISSUE_INDEX[k] for k in optics.NON_TISSUE])
    return MCMedium3D(mua, mus, gmap, nmap, tissue, g.dx, optics._outer_index(phantom), g.x0, g.y0, g.z0)


# ----------------------------------------------------------------------------------------------------------
# Monte Carlo

@dataclass
class MC3DResult:
    """Resultado de ``simulate_mc3d`` (todo por fotón incidente; ver la normalización en el módulo)."""

    fluence: np.ndarray  # (nz, ny, nx)
    fluence_sem: np.ndarray  # error estándar entre tandas
    absorbed: np.ndarray  # fracción de la potencia incidente absorbida en cada vóxel
    exitance_z: np.ndarray  # (2, ny, nx): luz que sale por la cara -z (0) y +z (1) de cada vóxel
    exitance_y: np.ndarray  # (2, nz, nx)
    exitance_x: np.ndarray  # (2, nz, ny)
    reflectance: float  # total que sale por caras -z (hacia la fuente en incidencia normal)
    transmittance: float  # total por caras +z
    lateral: float  # total por caras +/-x, +/-y
    specular: float
    missed: float  # potencia lanzada que no llega a entrar en la malla
    absorbed_total: float
    sem: dict[str, float]
    n_photons: int
    source_area: float
    backend: str
    seconds: float
    dx: float = 0.0

    @property
    def reflectance_map(self) -> np.ndarray:
        """Exitancia por la cara superior (-z) de cada columna ``(ny, nx)``."""
        return self.exitance_z[0]

    @property
    def transmittance_map(self) -> np.ndarray:
        return self.exitance_z[1]

    @property
    def balance(self) -> float:
        """Suma de todos los destinos de la potencia; 1 salvo redondeo."""
        return (self.reflectance + self.transmittance + self.lateral + self.specular + self.absorbed_total
                + self.missed)

    @property
    def photons_per_second(self) -> float:
        return self.n_photons / self.seconds if self.seconds > 0 else float("inf")


def _unit(d) -> np.ndarray:
    d = np.asarray(d, float)
    n = float(np.linalg.norm(d))
    if n == 0:
        raise ValueError("la dirección del haz no puede ser nula")
    return d / n


def simulate_mc3d(medium: MCMedium3D, n_photons: int = 100_000, source: str = "top", position=None,
                  direction=(0.0, 0.0, 1.0), radius: float = 1e-3, seed: int = 0, backend: str = "auto",
                  n_batches: int = 10, periodic: tuple[bool, bool] = (False, False)) -> MC3DResult:
    """Lanza ``n_photons`` fotones en el medio 3D.

    ``source``: ver ``SOURCES``. ``position`` = ``(x, y, z)`` físico del haz o del punto (obligatorio salvo
    ``"top"``); ``direction`` = dirección de propagación (no hace falta que sea unitaria); ``radius``: radio
    ``1/e²`` de la gaussiana o radio del disco de ``"plane"``. ``periodic`` cierra la malla en (x, y).
    ``backend``: ``"numba"`` (compilado), ``"numpy"`` (el mismo kernel en Python puro, sólo para casos
    diminutos) o ``"auto"``. Reproducible con ``seed`` y ``backend`` fijos.
    """
    if n_photons < 1:
        raise ValueError("n_photons debe ser >= 1")
    if source not in SOURCES:
        raise ValueError(f"fuente desconocida '{source}' (use {', '.join(SOURCES)})")
    be = _resolve_backend(backend)
    nz, ny, nx = medium.shape
    dx = medium.dx
    origin = np.array([medium.x0, medium.y0, medium.z0]) - dx / 2
    cols = np.zeros((1, 3), np.int64)
    p0 = np.zeros(3)
    if source == "top":
        has = medium.tissue.any(axis=0)
        if not has.any():
            raise ValueError("el medio no tiene tejido")
        jj, ii = np.nonzero(has)
        cols = np.stack([np.argmax(medium.tissue, axis=0)[jj, ii], jj, ii], axis=1).astype(np.int64)
        area = cols.shape[0] * dx * dx
    else:
        if position is None:
            raise ValueError(f"la fuente '{source}' necesita position=(x, y, z)")
        p0 = np.asarray(position, float) - origin
        if source == "isotropic":
            ijk = np.floor(p0 / dx).astype(int)
            ok = (ijk >= 0).all() and ijk[0] < nx and ijk[1] < ny and ijk[2] < nz
            if not (ok and medium.tissue[ijk[2], ijk[1], ijk[0]]):
                raise ValueError(f"la fuente isótropa {tuple(position)} cae fuera del tejido")
        area = float(np.pi * radius**2) if source == "plane" else 1.0
    d0 = _unit(direction)
    size = float(radius / 2.0) if source == "gaussian" else float(radius)  # sigma = w / 2 para el radio 1/e²

    n_batches = max(1, min(n_batches, n_photons))
    per = np.full(n_batches, n_photons // n_batches)
    per[: n_photons % n_batches] += 1
    kernel = k3.run_batch3d if be == "numba" else getattr(k3.run_batch3d, "py_func", k3.run_batch3d)
    mua, mus, gm, nm = (np.ascontiguousarray(a, dtype=np.float64) for a in (medium.mua, medium.mus, medium.g,
                                                                           medium.n))
    tis = np.ascontiguousarray(medium.tissue)
    per_xy = np.array([int(periodic[0]), int(periodic[1])], np.int64)
    children = np.random.SeedSequence(seed).spawn(n_batches)

    s1 = np.zeros((nz, ny, nx))  # suma de las fluencias de cada tanda (ponderadas) y de sus cuadrados
    s2 = np.zeros((nz, ny, nx))
    ex_z, ex_y, ex_x = np.zeros((2, ny, nx)), np.zeros((2, nz, nx)), np.zeros((2, nz, ny))
    acc = np.zeros(2)
    names = ("reflectance", "transmittance", "lateral", "specular", "missed", "absorbed_total")
    bvals = {k: np.zeros(n_batches) for k in names}
    t0 = time.perf_counter()
    for b in range(n_batches):
        flu = np.zeros((nz, ny, nx))
        bz, by, bx, bacc = np.zeros((2, ny, nx)), np.zeros((2, nz, nx)), np.zeros((2, nz, ny)), np.zeros(2)
        bseed = int(children[b].generate_state(1)[0] % (2**31 - 1))
        kernel(bseed, int(per[b]), mua, mus, gm, nm, tis, dx, float(medium.n_outer), per_xy, _KIND[source], cols,
               p0, d0, size, flu, bz, by, bx, bacc)
        nb = float(per[b])
        s1 += flu / nb
        s2 += (flu / nb) ** 2
        ex_z += bz
        ex_y += by
        ex_x += bx
        acc += bacc
        bvals["reflectance"][b] = bz[0].sum() / nb
        bvals["transmittance"][b] = bz[1].sum() / nb
        bvals["lateral"][b] = (by.sum() + bx.sum()) / nb
        bvals["specular"][b] = bacc[0] / nb
        bvals["missed"][b] = bacc[1] / nb
        bvals["absorbed_total"][b] = float((mua * flu).sum()) / nb
    seconds = time.perf_counter() - t0

    # La media de las tandas (de tamaños casi iguales) equivale a la de todos los fotones
    mean = s1 / n_batches
    var = np.maximum(s2 / n_batches - mean**2, 0.0) * n_batches / max(n_batches - 1, 1)
    flu_sem = np.sqrt(var / n_batches) * area / dx**3
    fluence = mean * area / dx**3
    absorbed = mua * mean  # fracción por vóxel: mu_a sum(w l) / N (exacto con la absorción continua)
    stats = {}
    for k, v in bvals.items():
        stats[k] = (float(v.mean()), float(v.std(ddof=1) / np.sqrt(n_batches)) if n_batches > 1 else 0.0)
    absorbed_total = float(absorbed.sum())
    n = float(n_photons)
    norm = area / (n * dx * dx)
    return MC3DResult(
        fluence=fluence, fluence_sem=flu_sem, absorbed=absorbed, exitance_z=ex_z * norm, exitance_y=ex_y * norm,
        exitance_x=ex_x * norm, reflectance=ex_z[0].sum() / n, transmittance=ex_z[1].sum() / n,
        lateral=(ex_y.sum() + ex_x.sum()) / n, specular=acc[0] / n, missed=acc[1] / n,
        absorbed_total=absorbed_total, sem={k: s for k, (_, s) in stats.items()}, n_photons=int(n_photons),
        source_area=float(area), backend=be, seconds=seconds, dx=dx)


def line_profile(exitance_map: np.ndarray, dx: float) -> np.ndarray:
    """Exitancia de un haz fino integrada en y: ``R_2D(x) = sum_y M(x, y) dx`` por columna ``x``.

    Es la magnitud ``R2d`` de ``benchmarks/cross_optica.py`` (reflectancia por unidad de longitud de x y de
    línea), la que permite comparar con MCML y con el MC 2D extruido.
    """
    return exitance_map.sum(axis=0) * dx


# ----------------------------------------------------------------------------------------------------------
# Difusión 3D

@dataclass
class Diffusion3DResult:
    wavelength_nm: float
    fluence: np.ndarray  # (nz, ny, nx): W/m² por W/m² incidente (haz ancho) o 1/m² por W (fuente puntual / fina)
    mua: np.ndarray
    mu_s_reduced: np.ndarray
    exitance_z: np.ndarray  # (2, ny, nx): exitancia por las caras -z / +z de cada vóxel de tejido vecino de exterior
    exitance_y: np.ndarray  # (2, nz, nx)
    exitance_x: np.ndarray  # (2, nz, ny)
    iterations: int
    residual: float
    floor: float

    @property
    def reflected_map(self) -> np.ndarray:
        return self.exitance_z[0]

    @property
    def transmitted_map(self) -> np.ndarray:
        return self.exitance_z[1]


def _face_diffusion3d(D: np.ndarray, tissue: np.ndarray, axis: int, dx: float, A: float) -> np.ndarray:
    """Conductancia de cada cara entre vóxeles vecinos a lo largo de ``axis`` (0 = z, 1 = y, 2 = x)."""
    lo = [slice(None)] * 3
    hi = [slice(None)] * 3
    lo[axis], hi[axis] = slice(None, -1), slice(1, None)
    lo, hi = tuple(lo), tuple(hi)
    a, b, ta, tb = D[lo], D[hi], tissue[lo], tissue[hi]
    with np.errstate(divide="ignore", invalid="ignore"):
        hm = 2 * a * b / (a + b)
    face = np.where(ta & tb, hm, 0.0)
    face = np.where(ta & ~tb, a * dx / (dx / 2 + 2 * A * a), face)
    face = np.where(~ta & tb, b * dx / (dx / 2 + 2 * A * b), face)
    return face


def _cg_diffusion(mua, faces, diag, tissue, b, tol, max_iter):
    """Gradiente conjugado con Jacobi para ``mua phi - div(D grad phi) = b`` (7 puntos)."""
    fz, fy, fx = faces

    def apply(phi):
        out = mua * phi
        for ax, f in ((0, fz), (1, fy), (2, fx)):
            lo = [slice(None)] * 3
            hi = [slice(None)] * 3
            lo[ax], hi[ax] = slice(None, -1), slice(1, None)
            lo, hi = tuple(lo), tuple(hi)
            flx = f * (phi[hi] - phi[lo])
            out[lo] -= flx
            out[hi] += flx
        return np.where(tissue, out, 0.0)

    phi = np.zeros_like(b)
    r = b - apply(phi)
    zv = r / diag
    p = zv.copy()
    rz = np.sum(r * zv)
    bnorm = np.linalg.norm(b) + 1e-300
    res = 1.0
    it = 0
    for it in range(1, max_iter + 1):
        ap = apply(p)
        alpha = rz / np.sum(p * ap)
        phi += alpha * p
        r -= alpha * ap
        res = np.linalg.norm(r) / bnorm
        if not (np.isfinite(alpha) and np.isfinite(res)):
            raise RuntimeError(f"el gradiente conjugado divergió en la iteración {it} (valor no finito)")
        if res < tol:
            break
        zv = r / diag
        rz_new = np.sum(r * zv)
        p = zv + (rz_new / rz) * p
        rz = rz_new
    return phi, it, float(res)


def diffusion3d_from_maps(mua: np.ndarray, musp: np.ndarray, tissue: np.ndarray, dx: float, b: np.ndarray,
                          A: float, tol: float = 1e-10, max_iter: int = 20_000) -> tuple[np.ndarray, int, float,
                                                                                         tuple]:
    """Resuelve la difusión estacionaria con fuente ``b`` (W/m³); devuelve ``(phi, iter, residuo, caras)``."""
    D = np.where(tissue, 1.0 / (3.0 * (mua + musp + 1e-12)), 0.0)
    dx2 = dx * dx
    fz, fy, fx = (_face_diffusion3d(D, tissue, ax, dx, A) / dx2 for ax in (0, 1, 2))
    diag = mua.copy()
    for ax, f in ((0, fz), (1, fy), (2, fx)):
        lo = [slice(None)] * 3
        hi = [slice(None)] * 3
        lo[ax], hi[ax] = slice(None, -1), slice(1, None)
        diag[tuple(lo)] += f
        diag[tuple(hi)] += f
    diag = np.where(tissue, diag, 1.0)
    phi, it, res = _cg_diffusion(mua, (fz, fy, fx), diag, tissue, b, tol, max_iter)
    return phi, it, res, (D, diag)


def _exitance_maps(phi, D, tissue, dx, A):
    """Exitancia ``D phi / (dx/2 + 2 A D)`` por cada cara de tejido que da a exterior dentro de la malla."""
    gain = np.where(tissue, D / (dx / 2 + 2 * A * D + 1e-300), 0.0)
    out = phi * gain
    maps = []
    for ax in (0, 1, 2):
        shp = list(phi.shape)
        del shp[ax]
        m = np.zeros((2, *shp))
        lo = [slice(None)] * 3
        hi = [slice(None)] * 3
        lo[ax], hi[ax] = slice(None, -1), slice(1, None)
        lo, hi = tuple(lo), tuple(hi)
        # vóxel de tejido cuyo vecino superior (+) es exterior: sale por la cara +; vecino inferior: por la cara -
        m[1] = np.moveaxis(np.where(tissue[lo] & ~tissue[hi], out[lo], 0.0), ax, 0).sum(0)
        m[0] = np.moveaxis(np.where(~tissue[lo] & tissue[hi], out[hi], 0.0), ax, 0).sum(0)
        maps.append(m)
    return maps


def solve_diffusion3d(phantom: Phantom3D, wavelength_nm: float, source="top", tol: float = 1e-10,
                      max_iter: int = 20_000, n_tissue: float = optics.N_TISSUE) -> Diffusion3DResult:
    """Fluencia de la difusión en un ``Phantom3D``.

    ``source``: ``"top"`` (haz ancho: fuente isótropa a un recorrido libre medio de transporte bajo la piel de cada
    columna), ``(x, y)`` (haz fino normal en ese punto, fuente isótropa a ``1/mu_tr`` de la primera celda de
    tejido) o ``(x, y, z)`` (fuente puntual isótropa de 1 W). Las exitancias salen por las caras tejido/exterior
    dentro de la malla (el borde de la malla es de flujo nulo). Lanza ``ValueError`` si la fuente cae fuera del
    tejido.
    """
    g = phantom.grid
    mua, musp = optical_maps3d(phantom, wavelength_nm)
    tissue = ~np.isin(phantom.labels, [TISSUE_INDEX[k] for k in optics.NON_TISSUE])
    A = optics.boundary_parameter(optics._outer_index(phantom), n_tissue)
    b = np.zeros(g.shape)
    dx3 = g.dx**3
    if isinstance(source, str):
        if source != "top":
            raise ValueError("source debe ser 'top', (x, y) o (x, y, z)")
        has = tissue.any(axis=0)
        first = np.argmax(tissue, axis=0)
        for j, i in zip(*np.nonzero(has)):
            k0 = first[j, i]
            dcell = int(round(1.0 / max(musp[k0, j, i] + mua[k0, j, i], 1e-9) / g.dx))
            k = min(k0 + dcell, g.nz - 1)
            while k > k0 and not tissue[k, j, i]:
                k -= 1
            b[k, j, i] = 1.0 / g.dx
    elif len(source) == 2:
        _, j, i = g.index_of(source[0], source[1], g.z0)
        col = tissue[:, j, i]
        if not col.any():
            raise ValueError(f"el haz fino {tuple(source)} cae en una columna sin tejido")
        k0 = int(np.argmax(col))
        dcell = int(round(1.0 / max(musp[k0, j, i] + mua[k0, j, i], 1e-9) / g.dx))
        k = min(k0 + dcell, g.nz - 1)
        while k > k0 and not tissue[k, j, i]:
            k -= 1
        b[k, j, i] = 1.0 / dx3
    else:
        k, j, i = g.index_of(*source)
        if not tissue[k, j, i]:
            raise ValueError(f"la fuente puntual {tuple(source)} cae fuera del tejido (en agua o aire)")
        b[k, j, i] = 1.0 / dx3
    phi, it, res, (D, _diag) = diffusion3d_from_maps(mua, musp, tissue, g.dx, b, A, tol, max_iter)
    floor = 10.0 * tol * float(phi.max())
    phi = np.maximum(phi, 0.0)
    mz, my, mx = _exitance_maps(phi, D, tissue, g.dx, A)
    return Diffusion3DResult(wavelength_nm, phi, mua, musp, mz, my, mx, it, res, floor)


def point_source_infinite(r: np.ndarray, mua: float, musp: float, power: float = 1.0) -> np.ndarray:
    """Fluencia de la difusión de una fuente puntual isótropa en medio infinito: ``P exp(-mu_eff r)/(4 pi D r)``."""
    D = 1.0 / (3.0 * (mua + musp))
    mu_eff = np.sqrt(mua / D)
    r = np.asarray(r, float)
    return power * np.exp(-mu_eff * r) / (4.0 * np.pi * D * r)


__all__ = [
    "SOURCES", "MCMedium3D", "slab_medium3d", "medium3d_from_phantom", "simulate_mc3d", "MC3DResult",
    "optical_maps3d", "solve_diffusion3d", "Diffusion3DResult", "diffusion3d_from_maps", "point_source_infinite",
    "line_profile",
]
