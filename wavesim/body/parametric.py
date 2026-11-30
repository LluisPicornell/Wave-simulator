"""Cuerpo entero paramétrico (cilindros y elipsoides) que cumple ``BodyModel``.

Sirve para desarrollar y probar la aplicación mientras no esté el atlas
anatómico real (``wavesim.body.atlas``). No pretende ser anatómico más allá de
lo necesario para que cada modalidad vea algo razonable:

- **Extremidades** (muslo, pierna, brazo, antebrazo): cada segmento es el
  fantoma 3D de ``phantoms.limb_3d`` (tibia y peroné, radio y cúbito, fémur;
  el húmero con una sección propia del mismo estilo), con su rugosidad, sus
  vasos, el tipo de cuerpo y **todas las fracturas** de ``Fracture3D``. El
  segmento se coloca en el cuerpo con un marco local: x a lo largo del
  miembro (de proximal a distal), -z local = cara anterior (la tibia queda
  bajo la piel de la espinilla) e y local = lateral (pierna, muslo, brazo) o
  medial (antebrazo, para que el radio quede lateral en posición anatómica).
  En una pierna el marco es dextrógiro y en la otra levógiro: así una es la
  imagen especular de la otra, como en el cuerpo real.
- **Tronco**: cilindro elíptico con piel, grasa y músculo; columna (cuerpos
  vertebrales de hueso trabecular con cortical fina y discos), doce pares de
  costillas, pulmones, corazón (miocardio y sangre), hígado y riñones.
- **Cabeza** (elipsoide: cuero cabelludo, cráneo con díploe, encéfalo),
  **cuello** (columna cervical y tráquea), **articulaciones** (esferas con una
  epífisis trabecular) y **manos y pies** (elipsoides de partes blandas).

Los órganos usan los tejidos de ``materials`` si existen (``lung``,
``liver``, ``brain``...) y, mientras otro módulo no los añada, un sustituto
(aire en el pulmón, músculo en el hígado, el riñón y el encéfalo, sangre en las
cavidades del corazón). Las fracturas sólo se pueden poner en los huesos de
las extremidades (``bones()``).

Muestreo (``sample``): cada punto de la caja de la sonda se lleva a
coordenadas del cuerpo y se asigna a la primera parte que lo contiene
(extremidades, articulaciones, manos y pies, cabeza, cuello y tronco, por ese
orden). Las extremidades se rasterizan con ``limb_3d`` en una malla alineada
con el miembro que cubre la parte de la caja que cae dentro y se leen por el
vecino más cercano; si esa malla superase ``max_anatomy_cells`` (caja girada y
celda fina) se rasteriza con una celda mayor (``meta["anatomy_dx"]``) y los
detalles por debajo de ese tamaño (p. ej. una fisura de 0.1 mm) se pierden o
engordan. El resto de partes se evalúan analíticamente en cada punto.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from ..core.grid3d import Grid3D
from ..phantoms.limb import BoneSpec, CrossSectionSpec
from ..phantoms.limb3d import Phantom3D
from ..phantoms.limb3d_full import LIMB3D_PRESETS, Fracture3D, Limb3DSpec, limb3d_with_body_type, limb_3d
from ..phantoms.phantom import TISSUE_INDEX
from .model import BodyMesh, Bone, aligned_bone_axis, local_grid_shape, orthonormal_axes


def _tissue(*candidates: str) -> str:
    """Primer tejido de ``candidates`` que existe en ``TISSUE_INDEX`` (los órganos pueden no estar aún)."""
    for c in candidates:
        if c in TISSUE_INDEX:
            return c
    raise KeyError(f"Ninguno de los tejidos {candidates} existe")


#: Sección del brazo (húmero), en el estilo de ``limb.CROSS_PRESETS``: húmero de 11 mm de radio y 3.5 mm
#: de cortical algo anterior al centro, arteria braquial medial. Valores de orden de magnitud de un adulto
#: (no hay preset 2D del brazo con el que compararlos).
ARM_CROSS = CrossSectionSpec(
    name="brazo", radius=42e-3, skin=1.5e-3, fat=6e-3,
    bones=(BoneSpec((0.0, -4e-3), 11e-3, 3.5e-3),),
    vessels=((-16e-3, 2e-3, 2.5e-3),),
)

_SIDES = {"derecho": -1.0, "izquierdo": 1.0}  # signo de x del lado del sujeto
_FEM = {"derecho": "derecha", "izquierdo": "izquierda"}

# Nombres de los huesos de cada segmento (índice en ``cross.bones``)
_SEGMENT_BONES = {
    "muslo": ("femur",),
    "pierna": ("tibia", "perone"),
    "brazo": ("humero",),
    "antebrazo": ("radio", "cubito"),
}


@dataclass
class _Segment:
    """Segmento de extremidad = ``limb_3d`` colocado en el cuerpo."""

    name: str  # "pierna_derecha"
    kind: str  # "pierna", "muslo", "brazo", "antebrazo"
    spec: Limb3DSpec
    start: np.ndarray  # extremo proximal del eje de la piel
    end: np.ndarray  # extremo distal
    e_y: np.ndarray  # dirección en el cuerpo del +y local de limb_3d
    e_z: np.ndarray  # dirección en el cuerpo del +z local (profundidad; -z = cara anterior)
    seed: int
    side: str = "derecho"  # lado del sujeto ("derecho" / "izquierdo")
    bone_names: tuple[str, ...] = ()

    def bone_name(self, index: int) -> str:
        return _bone_name(self.bone_names[index], self.side)

    @property
    def e_x(self) -> np.ndarray:
        d = self.end - self.start
        return d / np.linalg.norm(d)

    @property
    def length(self) -> float:
        return float(np.linalg.norm(self.end - self.start))

    @property
    def mid(self) -> np.ndarray:
        return 0.5 * (self.start + self.end)

    @property
    def radius(self) -> float:
        return float(self.spec.cross.radius)

    @property
    def leg_center(self) -> tuple[float, float]:
        """Centro de la piel en el plano (y, z) de ``limb_3d`` (ver ``limb3d_full._Geometry``)."""
        c = self.spec.cross
        return -c.bones[0].center[0], self.spec.standoff + c.radius

    def to_local(self, p: np.ndarray) -> np.ndarray:
        """Puntos del cuerpo ``(n, 3)`` a coordenadas de ``limb_3d`` (x centrado en el segmento)."""
        d = p - self.mid
        yl, zl = self.leg_center
        return np.stack([d @ self.e_x, yl + d @ self.e_y, zl + d @ self.e_z], axis=-1)

    def bone_axis(self, index: int) -> tuple[np.ndarray, np.ndarray]:
        """Extremos (proximal, distal) del eje del hueso ``index`` en el cuerpo."""
        b = self.spec.cross.bones[index]
        off = b.center[0] * self.e_y + b.center[1] * self.e_z
        return self.start + off, self.end + off


@dataclass
class _Solid:
    """Parte analítica: elipsoide o cilindro elíptico con capas, evaluada punto a punto."""

    name: str
    shape: str  # "ellipsoid" o "cylinder" (eje z del cuerpo)
    center: np.ndarray
    semi: np.ndarray  # semiejes (x, y, z); en el cilindro, z = media altura
    layers: tuple[tuple[str, float], ...] = (("skin", 1.5e-3), ("fat", 4e-3))
    core: str = "muscle"
    region: str = ""
    inner: list = field(default_factory=list)  # estructuras internas: funciones (p, depth, labels) -> None

    def depth(self, p: np.ndarray) -> np.ndarray:
        """Profundidad aproximada bajo la superficie (> 0 dentro): exacta en esferas y cilindros circulares."""
        d = p - self.center
        if self.shape == "ellipsoid":
            rho = np.sqrt(((d / self.semi) ** 2).sum(axis=-1))
            r = np.linalg.norm(d, axis=-1)
            return np.where(rho > 1e-12, r * (1.0 / np.maximum(rho, 1e-12) - 1.0), self.semi.min())
        rho = np.hypot(d[:, 0] / self.semi[0], d[:, 1] / self.semi[1])
        r = np.hypot(d[:, 0], d[:, 1])
        lateral = np.where(rho > 1e-12, r * (1.0 / np.maximum(rho, 1e-12) - 1.0), self.semi[:2].min())
        return np.minimum(lateral, self.semi[2] - np.abs(d[:, 2]))

    def labels(self, p: np.ndarray, depth: np.ndarray) -> np.ndarray:
        out = np.full(p.shape[0], TISSUE_INDEX[self.core], np.int16)
        edge = 0.0
        bounds = []
        for tissue, thick in self.layers:
            bounds.append((edge, edge + thick, tissue))
            edge += thick
        for lo, hi, tissue in reversed(bounds):
            out[(depth >= lo) & (depth < hi)] = TISSUE_INDEX[tissue]
        for fn in self.inner:
            fn(p, depth, out)
        return out


def _ellipsoid_fn(center, semi, tissue: str, shell: tuple[str, float] | None = None):
    """Estructura interna elipsoidal (órgano), con una capa exterior opcional (p. ej. miocardio)."""
    c, s = np.asarray(center, float), np.asarray(semi, float)
    t = TISSUE_INDEX[tissue]

    def fn(p, depth, out):
        d = p - c
        rho = np.sqrt(((d / s) ** 2).sum(axis=-1))
        inside = rho <= 1.0
        if shell is None:
            out[inside] = t
            return
        r = np.linalg.norm(d, axis=-1)
        dep = r * (1.0 / np.maximum(rho, 1e-12) - 1.0)
        out[inside] = TISSUE_INDEX[shell[0]]
        out[inside & (dep > shell[1])] = t

    return fn


def _column_fn(center_xy, radius: float, z0: float, z1: float, period: float = 30e-3, disc: float = 6e-3,
               cortex: float = 1.5e-3):
    """Columna vertebral: cuerpos de hueso trabecular con cortical fina y discos intervertebrales."""
    cx, cy = center_xy
    disc_t = TISSUE_INDEX[_tissue("intervertebral_disc", "cartilage", "fascia")]

    def fn(p, depth, out):
        r = np.hypot(p[:, 0] - cx, p[:, 1] - cy)
        inside = (r <= radius) & (p[:, 2] >= z0) & (p[:, 2] <= z1)
        phase = np.mod(p[:, 2] - z0, period)
        is_disc = inside & (phase < disc)
        body = inside & ~is_disc
        out[body] = TISSUE_INDEX["cortical_bone"]
        dz = np.minimum(phase - disc, period - phase)
        out[body & (r <= radius - cortex) & (dz > cortex)] = TISSUE_INDEX["trabecular_bone"]
        out[is_disc] = disc_t

    return fn


def _ribs_fn(trunk: "_Solid", heights, inset: float, radius: float, gap_half: float):
    """Costillas: anillos elípticos a ``inset`` bajo la piel, abiertos por delante (cartílago esternal)."""

    def fn(p, depth, out):
        d = p - trunk.center
        front = (d[:, 1] > 0) & (np.abs(d[:, 0]) < gap_half)
        for z in heights:
            q = np.hypot(depth - inset, p[:, 2] - z)
            sel = (q <= radius) & ~front
            out[sel] = TISSUE_INDEX["cortical_bone"]
            out[sel & (q <= 0.5 * radius)] = TISSUE_INDEX["trabecular_bone"]

    return fn


def _tube_fn(center_xy, radius: float, z0: float, z1: float, tissue: str):
    cx, cy = center_xy
    t = TISSUE_INDEX[tissue]

    def fn(p, depth, out):
        r = np.hypot(p[:, 0] - cx, p[:, 1] - cy)
        out[(r <= radius) & (p[:, 2] >= z0) & (p[:, 2] <= z1)] = t

    return fn


def _sphere_bone_fn(center, radius: float, cortex: float = 1.5e-3):
    """Epífisis (hueso trabecular con cortical fina) de una articulación."""
    c = np.asarray(center, float)

    def fn(p, depth, out):
        r = np.linalg.norm(p - c, axis=-1)
        out[r <= radius] = TISSUE_INDEX["cortical_bone"]
        out[r <= radius - cortex] = TISSUE_INDEX["trabecular_bone"]

    return fn


# --------------------------------------------------------------------------
# Mallas para dibujar
# --------------------------------------------------------------------------
def _cylinder_mesh(start, end, radius_y: float, radius_z: float, e_y, e_z, n: int = 28,
                   offset=(0.0, 0.0)) -> tuple[np.ndarray, np.ndarray]:
    """Cilindro cerrado (sección elíptica) entre ``start`` y ``end``, en el marco (e_y, e_z)."""
    start, end = np.asarray(start, float), np.asarray(end, float)
    off = offset[0] * np.asarray(e_y) + offset[1] * np.asarray(e_z)
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ring = np.cos(t)[:, None] * radius_y * np.asarray(e_y) + np.sin(t)[:, None] * radius_z * np.asarray(e_z)
    v = np.concatenate([start + off + ring, end + off + ring, [start + off, end + off]])
    faces = []
    for i in range(n):
        j = (i + 1) % n
        faces += [(i, j, n + j), (i, n + j, n + i), (2 * n, j, i), (2 * n + 1, n + i, n + j)]
    return v.astype(np.float32), np.array(faces, np.int32)


def _ellipsoid_mesh(center, semi, n_lat: int = 18, n_lon: int = 28) -> tuple[np.ndarray, np.ndarray]:
    th = np.linspace(0, np.pi, n_lat + 1)[1:-1]
    ph = np.linspace(0, 2 * np.pi, n_lon, endpoint=False)
    T, P = np.meshgrid(th, ph, indexing="ij")
    pts = np.stack([np.sin(T) * np.cos(P), np.sin(T) * np.sin(P), np.cos(T)], axis=-1).reshape(-1, 3)
    v = np.concatenate([[[0, 0, 1]], pts, [[0, 0, -1]]]) * np.asarray(semi) + np.asarray(center)
    faces = []
    nl = n_lat - 1
    for j in range(n_lon):
        k = (j + 1) % n_lon
        faces.append((0, 1 + k, 1 + j))
        for i in range(nl - 1):
            a, b = 1 + i * n_lon + j, 1 + i * n_lon + k
            c, d = a + n_lon, b + n_lon
            faces += [(a, b, d), (a, d, c)]
        last = len(v) - 1
        faces.append((last, 1 + (nl - 1) * n_lon + j, 1 + (nl - 1) * n_lon + k))
    return v.astype(np.float32), np.array(faces, np.int32)


def _ring_mesh(points: np.ndarray, radius: float, n: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """Tubo abierto de radio ``radius`` a lo largo de la polilínea ``points`` (m, 3) (costillas)."""
    m = len(points)
    tang = np.gradient(points, axis=0)
    tang /= np.linalg.norm(tang, axis=1, keepdims=True)
    up = np.array([0.0, 0.0, 1.0])
    nrm = np.cross(tang, up)
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-12
    bin_ = np.cross(tang, nrm)
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    v = (points[:, None, :] + radius * (np.cos(t)[None, :, None] * nrm[:, None, :]
                                        + np.sin(t)[None, :, None] * bin_[:, None, :])).reshape(-1, 3)
    faces = []
    for i in range(m - 1):
        for j in range(n):
            k = (j + 1) % n
            a, b, c, d = i * n + j, i * n + k, (i + 1) * n + j, (i + 1) * n + k
            faces += [(a, b, d), (a, d, c)]
    return v.astype(np.float32), np.array(faces, np.int32)


# --------------------------------------------------------------------------
# Cuerpo
# --------------------------------------------------------------------------
class ParametricBody:
    """Cuerpo entero simple (adulto de ~1.78 m) que cumple ``BodyModel``.

    ``body_type``: tipo de cuerpo de ``phantoms.BODY_TYPES`` (escala piel,
    grasa, músculo y hueso de las extremidades). ``seed``: semilla de la
    rugosidad y la anatomía de cada extremidad. ``roughness``: como en
    ``limb_3d``. ``max_anatomy_cells``: tope de la malla en la que se
    rasteriza cada extremidad al muestrear (memoria; ver el módulo).
    """

    def __init__(self, body_type: str = "normal", seed: int = 0, roughness: bool | float = True,
                 max_anatomy_cells: int = 12_000_000):
        self.body_type = body_type
        self.seed = int(seed)
        self.roughness = roughness
        self.max_anatomy_cells = int(max_anatomy_cells)
        self.lung = _tissue("lung", "air")
        self.liver = _tissue("liver", "muscle")
        self.kidney = _tissue("kidney", "muscle")
        self.brain = _tissue("brain", "muscle")
        self._segments = self._build_segments()
        self._solids = self._build_solids()
        lo = np.array([np.inf] * 3)
        hi = -lo
        for s in self._segments:
            for p in (s.start, s.end):
                lo, hi = np.minimum(lo, p - s.radius), np.maximum(hi, p + s.radius)
        for s in self._solids:
            lo, hi = np.minimum(lo, s.center - s.semi), np.maximum(hi, s.center + s.semi)
        self.bounds = (lo, hi)

    # ---- construcción ----------------------------------------------------
    def _limb_spec(self, kind: str) -> Limb3DSpec:
        spec = Limb3DSpec("brazo", ARM_CROSS) if kind == "brazo" else LIMB3D_PRESETS[
            {"muslo": "muslo", "pierna": "pierna", "antebrazo": "antebrazo"}[kind]]
        spec = replace(spec, standoff=5e-3)
        if self.body_type and self.body_type != "normal":
            spec = limb3d_with_body_type(spec, self.body_type)
        return spec

    def _build_segments(self) -> list[_Segment]:
        segs = []
        idx = 0
        back = np.array([0.0, -1.0, 0.0])  # +z local = posterior: -z local = cara anterior
        for side, sx in _SIDES.items():
            lateral = np.array([sx, 0.0, 0.0])  # hacia fuera del cuerpo en ese lado
            for kind, top, bottom, x in (("muslo", 0.93, 0.50, 0.09), ("pierna", 0.50, 0.08, 0.09),
                                         ("brazo", 1.43, 1.13, 0.205), ("antebrazo", 1.13, 0.88, 0.205)):
                e_y = -lateral if kind == "antebrazo" else lateral  # antebrazo: +y local = medial (cúbito)
                spec = self._limb_spec(kind)
                start = np.array([sx * x, 0.0, top])
                end = np.array([sx * x, 0.0, bottom])
                gender = _FEM[side] if kind == "pierna" else side
                segs.append(_Segment(f"{kind}_{gender}", kind, spec, start, end, e_y, back, self.seed + 101 * idx,
                                     side, _SEGMENT_BONES[kind]))
                idx += 1
        return segs

    def _segment(self, kind: str, side: str) -> _Segment:
        name = f"{kind}_{_FEM[side] if kind == 'pierna' else side}"
        return next(s for s in self._segments if s.name == name)

    def _build_solids(self) -> list[_Solid]:
        sol = []
        soft = (("skin", 1.5e-3), ("fat", 4e-3))
        for side in _SIDES:
            thigh, leg = self._segment("muslo", side), self._segment("pierna", side)
            arm, fore = self._segment("brazo", side), self._segment("antebrazo", side)
            sx = _SIDES[side]
            g = _FEM[side]
            for name, seg_a, r in ((f"rodilla_{g}", thigh, 52e-3), (f"tobillo_{side}", leg, 38e-3),
                                   (f"codo_{side}", arm, 36e-3), (f"muneca_{g}", fore, 26e-3)):
                c = seg_a.end
                b0 = seg_a.spec.cross.bones[0]
                bone_c = c + b0.center[0] * seg_a.e_y + b0.center[1] * seg_a.e_z
                epi = 1.9 * b0.outer_radius
                sol.append(_Solid(name, "ellipsoid", c.copy(), np.array([r, r, r]), soft, "muscle",
                                  inner=[_sphere_bone_fn(bone_c, min(epi, r - 8e-3))]))
            sh = arm.start + np.array([0.0, 0.0, 0.01])
            hb = arm.spec.cross.bones[0]
            hb_c = sh + hb.center[0] * arm.e_y + hb.center[1] * arm.e_z
            sol.append(_Solid(f"hombro_{side}", "ellipsoid", sh, np.array([50e-3, 50e-3, 50e-3]), soft, "muscle",
                              inner=[_sphere_bone_fn(hb_c, 24e-3)]))
            hand_c = fore.end + np.array([0.0, 0.0, -0.09])
            sol.append(_Solid(f"mano_{g}", "ellipsoid", hand_c, np.array([22e-3, 45e-3, 90e-3]), soft, "muscle",
                              region=f"mano_{g}"))
            foot_c = np.array([sx * 0.09, 0.05, 0.04])
            sol.append(_Solid(f"pie_{side}", "ellipsoid", foot_c, np.array([45e-3, 125e-3, 42e-3]), soft, "muscle",
                              region=f"pie_{side}"))
        head = _Solid("cabeza", "ellipsoid", np.array([0.0, 0.01, 1.66]), np.array([0.075, 0.095, 0.115]),
                      (("skin", 3e-3), ("fat", 3e-3), ("cortical_bone", 2.5e-3), ("trabecular_bone", 2.5e-3),
                       ("cortical_bone", 2e-3)), self.brain, region="cabeza")
        sol.append(head)
        neck = _Solid("cuello", "cylinder", np.array([0.0, 0.0, 1.52]), np.array([0.055, 0.055, 0.05]),
                      (("skin", 1.5e-3), ("fat", 5e-3)), "muscle", region="cuello",
                      inner=[_column_fn((0.0, -0.018), 12e-3, 1.47, 1.57, period=18e-3, disc=4e-3),
                             _tube_fn((0.0, 0.028), 9e-3, 1.47, 1.57, "air")])
        sol.append(neck)
        trunk = _Solid("tronco", "cylinder", np.array([0.0, 0.0, 1.185]), np.array([0.15, 0.10, 0.285]),
                       (("skin", 2e-3), ("fat", 12e-3)), "muscle", region="tronco")
        heart_shell = ("muscle", 10e-3)
        trunk.inner = [
            _ellipsoid_fn((-0.065, 0.005, 1.10), (0.095, 0.07, 0.065), self.liver),
            _ellipsoid_fn((0.065, -0.045, 1.03), (0.03, 0.025, 0.055), self.kidney),
            _ellipsoid_fn((-0.065, -0.045, 1.02), (0.03, 0.025, 0.055), self.kidney),
            _ellipsoid_fn((0.07, 0.0, 1.30), (0.06, 0.065, 0.12), self.lung),
            _ellipsoid_fn((-0.07, 0.0, 1.30), (0.06, 0.065, 0.12), self.lung),
            _ellipsoid_fn((0.02, 0.035, 1.25), (0.055, 0.045, 0.065), "blood", shell=heart_shell),
            _column_fn((0.0, -0.06), 20e-3, 0.90, 1.47),
            _ribs_fn(trunk, np.linspace(1.17, 1.43, 12), 22e-3, 5e-3, 30e-3),
        ]
        sol.append(trunk)
        return sol

    # ---- interfaz BodyModel --------------------------------------------
    def bones(self) -> list[Bone]:
        out = []
        for s in self._segments:
            for i in range(len(s.bone_names)):
                a, b = s.bone_axis(i)
                out.append(Bone(s.bone_name(i), a, b, s.bone_name(i)))
        return out

    def regions(self) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        reg = {}
        for s in self._segments:
            reg[s.name] = (np.minimum(s.start, s.end) - s.radius, np.maximum(s.start, s.end) + s.radius)
        for s in self._solids:
            if s.region:
                reg[s.region] = (s.center - s.semi, s.center + s.semi)
        t = next(s for s in self._solids if s.name == "tronco")
        zmid = 1.17
        reg["torax"] = (np.array([t.center[0] - t.semi[0], t.center[1] - t.semi[1], zmid]), t.center + t.semi)
        reg["abdomen"] = (t.center - t.semi, np.array([t.center[0] + t.semi[0], t.center[1] + t.semi[1], zmid]))
        reg["cuerpo_entero"] = (self.bounds[0].copy(), self.bounds[1].copy())
        return reg

    def meshes(self, level: str = "display") -> list[BodyMesh]:
        n = 28 if level == "display" else 64
        out = []
        for s in self._segments:
            c = s.spec.cross
            v, f = _cylinder_mesh(s.start, s.end, c.radius, c.radius, s.e_y, s.e_z, n)
            out.append(BodyMesh(f"piel_{s.name}", "skin", "piel", v, f))
            rm = c.radius - c.skin - c.fat
            v, f = _cylinder_mesh(s.start, s.end, rm, rm, s.e_y, s.e_z, n)
            out.append(BodyMesh(f"musculo_{s.name}", "muscle", "musculo", v, f))
            for i in range(len(s.bone_names)):
                b = c.bones[i]
                v, f = _cylinder_mesh(s.start, s.end, b.outer_radius, b.outer_radius, s.e_y, s.e_z, max(n // 2, 12),
                                      offset=b.center)
                out.append(BodyMesh(s.bone_name(i), "cortical_bone", "hueso", v, f))
        for s in self._solids:
            if s.shape == "ellipsoid":
                v, f = _ellipsoid_mesh(s.center, s.semi, 16 if level == "display" else 32, n)
            else:
                ex, ey = np.array([1.0, 0, 0]), np.array([0, 1.0, 0])
                v, f = _cylinder_mesh(s.center + [0, 0, s.semi[2]], s.center - [0, 0, s.semi[2]], s.semi[0],
                                      s.semi[1], ex, ey, n)
            out.append(BodyMesh(f"piel_{s.name}", "skin", "piel", v, f))
            if s.name == "tronco":
                ex, ey = np.array([1.0, 0, 0]), np.array([0, 1.0, 0])
                m = 14e-3
                v, f = _cylinder_mesh(s.center + [0, 0, s.semi[2] - m], s.center - [0, 0, s.semi[2] - m],
                                      s.semi[0] - m, s.semi[1] - m, ex, ey, n)
                out.append(BodyMesh("musculo_tronco", "muscle", "musculo", v, f))
        out += self._organ_meshes(n)
        return out

    def _organ_meshes(self, n: int) -> list[BodyMesh]:
        out = []
        organs = [("pulmon_izquierdo", self.lung, (0.07, 0.0, 1.30), (0.06, 0.065, 0.12)),
                  ("pulmon_derecho", self.lung, (-0.07, 0.0, 1.30), (0.06, 0.065, 0.12)),
                  ("corazon", "blood", (0.02, 0.035, 1.25), (0.055, 0.045, 0.065)),
                  ("higado", self.liver, (-0.065, 0.005, 1.10), (0.095, 0.07, 0.065)),
                  ("rinon_izquierdo", self.kidney, (0.065, -0.045, 1.03), (0.03, 0.025, 0.055)),
                  ("rinon_derecho", self.kidney, (-0.065, -0.045, 1.02), (0.03, 0.025, 0.055)),
                  ("encefalo", self.brain, (0.0, 0.01, 1.66), (0.075 - 0.013, 0.095 - 0.013, 0.115 - 0.013))]
        for name, tissue, c, s in organs:
            v, f = _ellipsoid_mesh(c, s, 14, n)
            out.append(BodyMesh(name, tissue, "organo", v, f))
        ex, ey = np.array([1.0, 0, 0]), np.array([0, 1.0, 0])
        v, f = _cylinder_mesh((0, -0.06, 1.47), (0, -0.06, 0.90), 0.02, 0.02, ex, ey, 16)
        out.append(BodyMesh("columna", "trabecular_bone", "hueso", v, f))
        v, f = _ellipsoid_mesh((0.0, 0.01, 1.66), (0.075 - 0.006, 0.095 - 0.006, 0.115 - 0.006), 16, n)
        out.append(BodyMesh("craneo", "cortical_bone", "hueso", v, f))
        t = next(s for s in self._solids if s.name == "tronco")
        tt = np.linspace(0, 2 * np.pi, 64)
        for i, z in enumerate(np.linspace(1.17, 1.43, 12)):
            ring = np.stack([t.semi[0] * np.cos(tt), t.semi[1] * np.sin(tt)], axis=1)
            r = np.linalg.norm(ring, axis=1, keepdims=True)
            ring = ring * (1 - 22e-3 / r)
            keep = ~((ring[:, 1] > 0) & (np.abs(ring[:, 0]) < 30e-3))
            # El anillo abierto por delante: se empieza en el hueco para que la polilínea sea continua
            start = int(np.argmax(~keep[:-1] & keep[1:])) + 1 if (~keep).any() else 0
            order = np.roll(np.arange(len(tt) - 1), -start)
            order = order[keep[order]]
            pts = np.column_stack([ring[order], np.full(order.size, z)]) + [t.center[0], t.center[1], 0]
            v, f = _ring_mesh(pts, 5e-3)
            out.append(BodyMesh(f"costilla_{i + 1}", "cortical_bone", "hueso", v, f))
        return out

    # ---- muestreo --------------------------------------------------------
    def sample(self, center, axes, size, dx, fractures=()) -> Phantom3D:
        axes = orthonormal_axes(axes)
        center = np.asarray(center, float)
        nx, ny, nz = local_grid_shape(size, dx)
        grid = Grid3D(nx, ny, nz, dx, -0.5 * (nx - 1) * dx, -0.5 * (ny - 1) * dx, -0.5 * (nz - 1) * dx)
        shape = grid.shape
        labels = np.full(shape, TISSUE_INDEX["air"], np.int16)
        owned = np.zeros(shape, bool)
        masks = {k: np.zeros(shape, bool) for k in ("fracture", "hematoma", "edema")}
        fr_by_seg = self._fractures_by_segment(fractures)
        parts_hit, anatomy_dx = [], dx

        corners = np.array([[sx, sy, sz] for sx in (grid.x[0], grid.x[-1]) for sy in (grid.y[0], grid.y[-1])
                            for sz in (grid.z[0], grid.z[-1])])
        corners_body = center + corners @ axes.T
        box_lo, box_hi = corners_body.min(0) - dx, corners_body.max(0) + dx

        # Extremidades: rasterizadas con limb_3d en una malla alineada con el miembro
        limb_vols = []
        for seg in self._segments:
            lo_s = np.minimum(seg.start, seg.end) - seg.radius - 2e-3
            hi_s = np.maximum(seg.start, seg.end) + seg.radius + 2e-3
            if np.any(box_hi < lo_s) or np.any(box_lo > hi_s):
                continue
            vol = self._limb_volume(seg, corners_body, dx, fr_by_seg.get(seg.name, ()))
            if vol is not None:
                limb_vols.append((seg, vol))
                anatomy_dx = max(anatomy_dx, vol.grid.dx)
        solids = [s for s in self._solids
                  if not (np.any(box_hi < s.center - s.semi) or np.any(box_lo > s.center + s.semi))]
        order = [("limb", sv) for sv in limb_vols] + [("solid", s) for s in solids]

        # Por rodajas de z local para acotar la memoria de los puntos
        per = max(1, 1_500_000 // max(nx * ny, 1))
        X, Y = np.meshgrid(grid.x, grid.y)  # (ny, nx)
        for k0 in range(0, nz, per):
            k1 = min(k0 + per, nz)
            zs = grid.z[k0:k1]
            loc = np.stack(np.broadcast_arrays(X[None], Y[None], zs[:, None, None]), axis=-1).reshape(-1, 3)
            p = center + loc @ axes.T
            lab = labels[k0:k1].reshape(-1)
            own = owned[k0:k1].reshape(-1)
            msk = {k: m[k0:k1].reshape(-1) for k, m in masks.items()}
            for kind, item in order:
                free = np.flatnonzero(~own)
                if free.size == 0:
                    break
                if kind == "limb":
                    seg, vol = item
                    hit, vals, mvals = _lookup(seg, vol, p[free])
                    if hit.any():
                        idx = free[hit]
                        lab[idx] = vals
                        own[idx] = True
                        for key, mv in mvals.items():
                            msk[key][idx] = mv
                        if seg.name not in parts_hit:
                            parts_hit.append(seg.name)
                else:
                    s = item
                    q = p[free]
                    dep = s.depth(q)
                    inside = dep >= 0
                    if inside.any():
                        idx = free[inside]
                        lab[idx] = s.labels(q[inside], dep[inside])
                        own[idx] = True
                        if s.name not in parts_hit:
                            parts_hit.append(s.name)
        masks["exterior"] = ~owned
        bone, axis = self._dominant_bone(center, axes)
        meta = {
            "generator": "parametric_body",
            "frame": (center.tolist(), axes.tolist()),
            "bone_axis": axis,
            "bone": bone,
            "parts": parts_hit,
            "anatomy_dx": float(anatomy_dx),
            "body_type": self.body_type,
            "fractures": [(b, f.kind, f.position) for b, f in fractures],
            "label": int(bool(masks["fracture"].any())),
        }
        return Phantom3D(grid, labels, masks, meta)

    def _fractures_by_segment(self, fractures) -> dict[str, list[tuple[int, Fracture3D]]]:
        out: dict[str, list] = {}
        names = {b.name: b for b in self.bones()}
        for bone_name, fr in fractures:
            if bone_name not in names:
                raise KeyError(f"Hueso desconocido o sin soporte de fracturas: '{bone_name}'. "
                               f"Disponibles: {', '.join(sorted(names))}")
            seg, idx = self._bone_segment(bone_name)
            out.setdefault(seg.name, []).append((idx, fr))
        for key, lst in out.items():
            if len(lst) > 1:
                raise ValueError(f"Sólo se admite una fractura por segmento de extremidad ({key})")
        return out

    def _bone_segment(self, bone_name: str) -> tuple[_Segment, int]:
        for s in self._segments:
            for i in range(len(s.bone_names)):
                if s.bone_name(i) == bone_name:
                    return s, i
        raise KeyError(bone_name)

    def _limb_volume(self, seg: _Segment, corners_body: np.ndarray, dx: float, fracs) -> Phantom3D | None:
        """``limb_3d`` del segmento en la parte de la caja que cae dentro (malla alineada con el miembro)."""
        q = seg.to_local(corners_body)
        L = seg.length
        yl, zl = seg.leg_center
        R = seg.radius + 1e-3
        lo = np.maximum(q.min(0) - dx, [-0.5 * L, yl - R, zl - R])
        hi = np.minimum(q.max(0) + dx, [0.5 * L, yl + R, zl + R])
        if np.any(hi <= lo):
            return None
        ext = hi - lo
        cells = float(np.prod(np.maximum(ext / dx, 1.0)))
        dxg = dx if cells <= self.max_anatomy_cells else dx * (cells / self.max_anatomy_cells) ** (1.0 / 3.0)
        n = [max(int(np.ceil(e / dxg)) + 1, 1) for e in ext]
        g = Grid3D(n[0], n[1], n[2], dxg, lo[0], lo[1], lo[2])
        fracture = None
        if fracs:
            idx, fr = fracs[0]
            fracture = replace(fr, position=fr.position - 0.5 * L, bone_index=idx)
            if fracture.min_gap_cells == 0 and dxg > dx:
                fracture = replace(fracture, min_gap_cells=1.0)
        return limb_3d(seg.spec, fracture=fracture, grid=g, length=L + 4e-3, seed=seg.seed, background="air",
                       roughness=self.roughness)

    def _dominant_bone(self, center, axes) -> tuple[str | None, str]:
        """Hueso más cercano al centro de la caja y el eje local más alineado con él."""
        best, best_d, axis = None, np.inf, "x"
        for b in self.bones():
            a, e = np.asarray(b.axis_start), np.asarray(b.axis_end)
            d = e - a
            t = np.clip(np.dot(center - a, d) / np.dot(d, d), 0, 1)
            dist = np.linalg.norm(center - (a + t * d))
            if dist < best_d:
                best, best_d, axis = b.name, dist, aligned_bone_axis(axes, d)
        if best_d > 0.1:
            return None, "x"
        return best, axis

    def segment_frame(self, name: str) -> dict:
        """Marco de un segmento de extremidad en el cuerpo (para pruebas y para la app)."""
        s = next(sg for sg in self._segments if sg.name == name)
        return {"start": s.start, "end": s.end, "e_x": s.e_x, "e_y": s.e_y, "e_z": s.e_z, "radius": s.radius,
                "leg_center": s.leg_center}


def _bone_name(bone: str, side: str) -> str:
    """Nombre del hueso con el lado concordado: "tibia_derecha", "femur_derecho"."""
    return f"{bone}_{_FEM[side] if bone == 'tibia' else side}"


def _lookup(seg: _Segment, vol: Phantom3D, p: np.ndarray):
    """Etiquetas de ``vol`` (vecino más cercano) en los puntos ``p`` del cuerpo que caen en el segmento."""
    q = seg.to_local(p)
    g = vol.grid
    i = np.rint((q[:, 0] - g.x0) / g.dx).astype(np.int64)
    j = np.rint((q[:, 1] - g.y0) / g.dx).astype(np.int64)
    k = np.rint((q[:, 2] - g.z0) / g.dx).astype(np.int64)
    L = seg.length
    inside = (np.abs(q[:, 0]) <= 0.5 * L) & (i >= 0) & (i < g.nx) & (j >= 0) & (j < g.ny) & (k >= 0) & (k < g.nz)
    hit = np.zeros(p.shape[0], bool)
    sel = np.flatnonzero(inside)
    vals = vol.labels[k[sel], j[sel], i[sel]]
    tissue = vals != TISSUE_INDEX["air"]
    hit[sel[tissue]] = True
    sk, sj, si = k[sel[tissue]], j[sel[tissue]], i[sel[tissue]]
    mvals = {key: m[sk, sj, si] for key, m in vol.masks.items()}
    return hit, vals[tissue], mvals


__all__ = ["ParametricBody", "ARM_CROSS"]
