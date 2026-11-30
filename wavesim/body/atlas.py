"""Atlas anatómico del cuerpo entero (BodyParts3D 4.0) como ``BodyModel``.

``BodyParts3DAtlas.load()`` lee las 2234 mallas elementales del árbol IS-A de
BodyParts3D (``python -m wavesim.body.download``), las clasifica en tejidos de
``wavesim.materials`` (``mapping``) y ofrece:

- ``meshes("display" | "full")``: mallas para dibujar (decimadas por agrupación
  de vértices para el navegador, o completas).
- ``bones()``: cada hueso con su eje (PCA de su superficie; extremo proximal
  primero).
- ``regions()``: cajas de brazo, antebrazo, mano, muslo, pierna y pie (izquierdos
  y derechos), tórax, abdomen, pelvis, cabeza, cuello y columna.
- ``sample(center, axes, size, dx, fractures)``: fantoma ``Phantom3D`` en el
  marco orientado de la sonda, rasterizado directamente a ``dx`` desde las
  mallas (sin voxelizar el cuerpo entero a la resolución fina).

Construcción de ``sample`` (marco local: x, y, z = columnas de ``axes``):

Convenciones de ``wavesim.body.model``: ``center`` es el centro del bloque
(``anchor="center"``) y ``Fracture3D.position`` se mide desde ``Bone.axis_start``.

1. Cada malla cuya caja corta el bloque se voxeliza con rayos paralelos
   (``voxelize.inside_mask``) en el bloque más un margen (para las distancias),
   en orden de prioridad creciente: en un solapamiento gana la de mayor
   prioridad (``mapping.RULES``).
2. Huesos: cortical = las celdas a menos de ``t`` de la superficie del hueso
   (transformada de distancia exacta dentro de su máscara), con ``t`` de
   ``mapping.BONE_CORTEX`` (diáfisis/epífisis por la coordenada axial en los
   huesos largos; diáfisis con médula amarilla, extremos con trabecular).
3. Superficie del cuerpo: la superficie exterior de la cáscara de la piel de
   BodyParts3D (su mayor componente conexa) delimita el interior. Desde esa superficie se
   generan la piel (``SKIN_THICKNESS``) y la grasa subcutánea (grosor por región,
   ``FAT_BY_REGION``, escalado por el tipo de cuerpo) sobre el músculo y el
   relleno; BodyParts3D no trae la grasa como malla.
4. Relleno de lo que no ocupa ninguna malla dentro del cuerpo: pulmón en la
   cavidad torácica y LCR en la craneal (campos derivados a 2.5 mm, calculados
   una vez y guardados en la caché), músculo en el resto.
5. Fuera del cuerpo, ``background`` ("air"; "gel" = agua).
6. Fracturas (``fracture.apply_fractures``), en coordenadas del hueso.

Atribución obligatoria de los datos: ``download.ATTRIBUTION`` (CC BY 4.0).
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np

from ..core.grid3d import Grid3D
from ..phantoms.limb import BODY_TYPES, BodyType
from ..phantoms.limb3d import Phantom3D
from ..phantoms.phantom import TISSUE_INDEX
from . import mapping
from .mapping import DIAPHYSIS, BoneSpec, Shell, resolve
from .model import Bone, BodyMesh, orthonormal_axes
from .voxelize import cluster_decimate, distance_inside, inside_mask, largest_component, resolve_backend

_T = TISSUE_INDEX
_UNSET = -1
#: Distancia de un centro de celda interior a la superficie ≈ (distancia al centro exterior más cercano)
#: - _EDT_OFFSET·dx.
#: En una cara plana el desfase medio es dx/2; en superficies curvas el centro exterior más cercano suele estar en
#: diagonal y algo más cerca: 0.25 da el mejor acuerdo celda a celda con limb_3d (99.7 %, test sintético).
_EDT_OFFSET = 0.25
#: Celdas por bloque cuando hay que formar listas de puntos (memoria).
_CHUNK = 1_000_000


# --------------------------------------------------------------------------
# Partes y estructuras auxiliares
# --------------------------------------------------------------------------
class TriangleGrid:
    """Rejilla de triángulos de una malla (estructura de aceleración, se construye una vez por malla).

    Los triángulos se agrupan por la celda (``cell`` m) de su centroide; para
    una familia de rayos paralelos sólo se toman las celdas cuya proyección
    sobre el plano perpendicular al rayo cae en la sección del bloque.
    """

    def __init__(self, vertices: np.ndarray, faces: np.ndarray, cell: float = 0.02):
        tri = vertices[faces].astype(np.float64)
        cen = tri.mean(1)
        rad = np.sqrt(((tri - cen[:, None]) ** 2).sum(2)).max(1)
        key = np.floor((cen - cen.min(0)) / cell).astype(np.int64)
        flat = (key[:, 0] * 4099 + key[:, 1]) * 4099 + key[:, 2]
        order = np.argsort(flat, kind="stable")
        uniq, start = np.unique(flat[order], return_index=True)
        self.order = order
        self.start = np.append(start, order.size)
        self.centers = np.array([cen[order[a:b]].mean(0) for a, b in zip(self.start[:-1], self.start[1:])])
        self.radius = np.array([np.sqrt(((cen[order[a:b]] - c) ** 2).sum(1)).max() + rad[order[a:b]].max()
                                for (a, b), c in zip(zip(self.start[:-1], self.start[1:]), self.centers)])

    def select(self, to_local: Callable[[np.ndarray], np.ndarray], lo: np.ndarray, hi: np.ndarray,
               ray_axis: int) -> np.ndarray:
        """Índices de los triángulos que pueden cortar rayos a lo largo de ``ray_axis`` (local) dentro de [lo, hi]."""
        c = to_local(self.centers)
        keep = np.ones(len(c), bool)
        for a in range(3):
            if a != ray_axis:
                keep &= (c[:, a] + self.radius >= lo[a]) & (c[:, a] - self.radius <= hi[a])
        idx = np.flatnonzero(keep)
        if idx.size == 0:
            return np.zeros(0, np.int64)
        return np.concatenate([self.order[self.start[i]:self.start[i + 1]] for i in idx])


@dataclass
class Part:
    """Una malla con su tejido. ``bone``: especificación de la cortical si es un hueso."""

    name: str
    tissue: str
    group: str
    priority: int
    vertices: np.ndarray
    faces: np.ndarray
    shell: Shell | None = None
    bone: BoneSpec | None = None
    name_en: str = ""
    fma: str = ""
    file_id: str = ""
    volume_cm3: float = float("nan")
    lo: np.ndarray = field(init=False)
    hi: np.ndarray = field(init=False)
    _grid: TriangleGrid | None = field(default=None, init=False, repr=False)
    _frame: dict | None = field(default=None, init=False, repr=False)

    def __post_init__(self):
        self.vertices = np.ascontiguousarray(self.vertices, np.float32)
        self.faces = np.ascontiguousarray(self.faces, np.int32)
        self.lo = self.vertices.min(0).astype(np.float64)
        self.hi = self.vertices.max(0).astype(np.float64)

    @property
    def triangle_grid(self) -> TriangleGrid:
        if self._grid is None:
            self._grid = TriangleGrid(self.vertices, self.faces)
        return self._grid

    @property
    def frame(self) -> dict:
        """Eje del hueso (PCA de los centroides de los triángulos ponderados por área) y marco ortonormal."""
        if self._frame is None:
            self._frame = bone_frame(self.vertices, self.faces, self.name_en or self.name)
        return self._frame


def bone_frame(vertices: np.ndarray, faces: np.ndarray, name: str = "") -> dict:
    """Marco del hueso: ``start``/``end`` (extremos del eje, proximal primero), ``mid``, ``ex, ey, ez``, ``length``.

    El eje es la dirección principal (PCA) de la superficie, por el centroide, y
    sus extremos la proyección extrema de los vértices. Proximal: el extremo más
    alto, salvo en el pie (el posterior, hacia el talón), las costillas (el
    posterior, vertebral) y la clavícula (el medial). ``ez`` es la dirección
    posterior perpendicular al eje (``-ez`` = cara anterior, el ángulo 0 de
    ``Fracture3D.arc_center_deg``); si el eje es casi anteroposterior, ``-ez`` es
    hacia arriba (dorso del pie).
    """
    v = vertices.astype(np.float64)
    t = v[faces]
    area = 0.5 * np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1) + 1e-30
    cen = t.mean(1)
    c = (cen * area[:, None]).sum(0) / area.sum()
    d = cen - c
    cov = (d * area[:, None]).T @ d / area.sum()
    w, vec = np.linalg.eigh(cov)
    ax = vec[:, -1]
    s = (v - c) @ ax
    p0, p1 = c + s.min() * ax, c + s.max() * ax
    n = name.lower()
    if re.search(r"calcane|talus|navicular|cuboid|cuneiform|metatarsal|toe|sesamoid bone of .* foot", n):
        proximal_first = p0[1] <= p1[1]
    elif re.search(r"\brib\b", n):
        proximal_first = p0[1] <= p1[1]
    elif "clavicle" in n:
        proximal_first = abs(p0[0]) <= abs(p1[0])
    else:
        proximal_first = p0[2] >= p1[2]
    start, end = (p0, p1) if proximal_first else (p1, p0)
    ex = (end - start) / max(np.linalg.norm(end - start), 1e-12)
    post = np.array([0.0, -1.0, 0.0])
    ref = post if abs(ex @ post) < 0.9 else np.array([0.0, 0.0, -1.0])
    ez = ref - (ref @ ex) * ex
    ez /= np.linalg.norm(ez)
    ey = np.cross(ez, ex)
    return {"start": start, "end": end, "mid": 0.5 * (start + end), "ex": ex, "ey": ey, "ez": ez,
            "length": float(np.linalg.norm(end - start)), "R": np.stack([ex, ey, ez], axis=1)}


@dataclass
class Field3D:
    """Campo escalar en una malla regular alineada con los ejes del cuerpo (interpolación trilineal)."""

    origin: np.ndarray
    dx: float
    data: np.ndarray  # (nz, ny, nx)
    scale: float = 1.0

    def __call__(self, pts: np.ndarray, fill: float = 0.0) -> np.ndarray:
        f = (np.asarray(pts, np.float64) - self.origin) / self.dx  # (x, y, z) en celdas
        nz, ny, nx = self.data.shape
        out = np.full(len(f), fill, np.float32)
        ok = np.all((f >= 0) & (f <= np.array([nx, ny, nz]) - 1.000001), axis=1)
        if not ok.any():
            return out
        g = f[ok]
        i0 = g.astype(np.intp)
        w = (g - i0).astype(np.float32)
        acc = np.zeros(len(g), np.float32)
        for dz in (0, 1):
            for dy in (0, 1):
                for dxx in (0, 1):
                    ww = ((w[:, 2] if dz else 1 - w[:, 2]) * (w[:, 1] if dy else 1 - w[:, 1])
                          * (w[:, 0] if dxx else 1 - w[:, 0]))
                    acc += ww * self.data[i0[:, 2] + dz, i0[:, 1] + dy, i0[:, 0] + dxx]
        out[ok] = acc * self.scale
        return out


class ProbeFrame:
    """Marco local de ``sample``: ``body = center + A @ local``, celdas de lado ``dx``.

    Las coordenadas de un bloque de celdas en cualquier marco afín (cuerpo,
    hueso) se calculan por ejes con difusión (*broadcasting*), sin formar
    listas de puntos: es lo que más cuesta en un bloque de 10⁷ celdas.
    """

    def __init__(self, center, A, dx):
        self.center = np.asarray(center, np.float64)
        self.A = np.asarray(A, np.float64)
        self.dx = float(dx)

    def to_local(self, p):
        return (np.asarray(p, np.float64) - self.center) @ self.A

    def to_body(self, loc):
        loc = np.asarray(loc, np.float64)
        return self.center + loc[:, 0:1] * self.A[:, 0] + loc[:, 1:2] * self.A[:, 1] + loc[:, 2:3] * self.A[:, 2]

    def index_points(self, idx, shape, sub_origin) -> np.ndarray:
        """Puntos del cuerpo (N, 3) de las celdas de índice plano ``idx`` de un bloque ``shape``."""
        kk, jj, ii = np.unravel_index(idx, shape)
        loc = np.empty((len(idx), 3))
        loc[:, 0] = sub_origin[0] + ii * self.dx
        loc[:, 1] = sub_origin[1] + jj * self.dx
        loc[:, 2] = sub_origin[2] + kk * self.dx
        return self.to_body(loc)

    def affine(self, M, b, sub_origin, shape, step: int = 1) -> list[np.ndarray]:
        """Coordenadas ``M @ body + b`` de las celdas del bloque (una matriz por fila de ``M``)."""
        Mb = np.atleast_2d(np.asarray(M, np.float64))
        M = Mb @ self.A
        b = np.atleast_1d(np.asarray(b, np.float64)) + Mb @ self.center
        nz, ny, nx = shape
        d = self.dx * step
        i = sub_origin[0] + np.arange(0, nx) * d
        j = sub_origin[1] + np.arange(0, ny) * d
        k = sub_origin[2] + np.arange(0, nz) * d
        return [(bc + m[0] * i)[None, None, :] + (m[1] * j)[None, :, None] + (m[2] * k)[:, None, None]
                for m, bc in zip(M, b)]

    def body_affine(self, R, origin) -> tuple[np.ndarray, np.ndarray]:
        """``(M, b)`` de la transformación cuerpo -> marco ``R`` (columnas) con origen ``origin``, para ``affine``."""
        return R.T, -R.T @ np.asarray(origin, np.float64)


@dataclass
class Segment:
    """Segmento de una región (para asignar el grosor de grasa): eje ``p0 → p1`` y radio típico."""

    region: str
    p0: np.ndarray
    p1: np.ndarray
    radius: float

    def distance(self, pts: np.ndarray) -> np.ndarray:
        d = self.p1 - self.p0
        t = np.clip(((pts - self.p0) @ d) / max(d @ d, 1e-12), 0.0, 1.0)
        return np.linalg.norm(pts - (self.p0 + t[:, None] * d), axis=1)


def _smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def diaphysis_weight(s: np.ndarray) -> np.ndarray:
    """1 en la diáfisis, 0 en las epífisis (``DIAPHYSIS``), transición suave, para la coordenada axial s ∈ [0, 1]."""
    a, b, w = DIAPHYSIS
    return _smoothstep((s - (a - w / 2)) / w) * _smoothstep(((b + w / 2) - s) / w)


def _body(body: str | BodyType | None) -> BodyType:
    if body is None:
        return BODY_TYPES["normal"]
    return BODY_TYPES[body] if isinstance(body, str) else body


#: Celda (m) del decimado de presentación por grupo: más fino en los huesos (donde se colocan fracturas) y más
#: grueso en los músculos, que son la mayoría de los triángulos. Con estos valores el cuerpo entero de
#: BodyParts3D cabe en ~12 MB de JSON (``write_display_json``).
DISPLAY_CELL: dict[str, float] = {"hueso": 4e-3, "musculo": 8e-3, "piel": 6e-3, "otro": 6e-3}

# --------------------------------------------------------------------------
# Modelo genérico de mallas
# --------------------------------------------------------------------------
class MeshAtlas:
    """``BodyModel`` a partir de mallas cerradas etiquetadas (el de BodyParts3D o uno sintético).

    - ``parts``: ``Part`` (tejido, prioridad, cáscara, cortical de los huesos).
    - ``surface``: ``(vertices, faces, modulo, inner)`` de la superficie del
      cuerpo (``inside_mask``); ``None`` = no hay superficie (todo lo que no es
      una malla es fondo).
    - ``fat``: grosor de grasa subcutánea (m) en función de los puntos (N, 3)
      del cuerpo, para el tipo de cuerpo "normal".
    - ``fields``: ``{tejido: Field3D}`` de relleno (fracción > 0.5 = ese tejido
      donde no hay ninguna malla); ``depth_field``: distancia gruesa a la
      superficie (m) para la grasa lejos del bloque.
    """

    def __init__(self, parts: Sequence[Part], surface=None, fat: Callable | float = 0.0, body="normal",
                 fields: dict[str, Field3D] | None = None, depth_field: Field3D | None = None,
                 segments: Sequence[Segment] = (), name: str = "atlas"):
        self.parts = list(parts)
        self.surface = surface
        self._fat = fat if callable(fat) else (lambda p, f=float(fat): np.full(len(p), f))
        self.body = _body(body)
        self.fields = dict(fields or {})
        self.depth_field = depth_field
        self.segments = list(segments)
        self.name = name
        self._by_name = {p.name: i for i, p in enumerate(self.parts)}
        vs = [p.vertices for p in self.parts] + ([surface[0]] if surface is not None else [])
        allv = np.vstack(vs) if vs else np.zeros((1, 3))
        self.bounds = (allv.min(0).astype(np.float64), allv.max(0).astype(np.float64))
        self._surface_grid = TriangleGrid(np.asarray(surface[0], np.float32), surface[1]) if surface else None

    # ---- BodyModel ---------------------------------------------------------
    def part(self, name: str) -> Part:
        return self.parts[self._by_name[name]]

    def bones(self) -> list[Bone]:
        out = []
        for p in self.parts:
            if p.bone is not None:
                f = p.frame
                out.append(Bone(p.name, f["start"].astype(np.float64), f["end"].astype(np.float64), p.name))
        return out

    def meshes(self, level: str = "display", cell: float | None = None) -> list[BodyMesh]:
        """Mallas del atlas. ``"full"``: sin decimar. ``"display"``: decimadas por agrupación de vértices.

        La celda de agrupación es ``cell`` o la del grupo en ``DISPLAY_CELL``, y
        como mucho 1/4 del tamaño de la malla (para que los vasos y nervios
        pequeños no desaparezcan).
        """
        if level not in ("display", "full"):
            raise ValueError("level debe ser 'display' o 'full'")
        out = []
        items = [(p.name, p.tissue, p.group, p.vertices, p.faces) for p in self.parts]
        if self.surface is not None:
            items.insert(0, ("piel", "skin", "piel", np.asarray(self.surface[0], np.float32), self.surface[1]))
        for name, tissue, group, v, f in items:
            if level == "display":
                ext = float(np.max(v.max(0) - v.min(0)))
                c = min(cell or DISPLAY_CELL.get(group, DISPLAY_CELL["otro"]), max(ext / 4.0, 0.5e-3))
                v, f = cluster_decimate(v, f, c)
                if len(f) == 0:
                    continue
            out.append(BodyMesh(name, resolve(tissue), group, np.asarray(v, np.float32), np.asarray(f, np.int32)))
        return out

    def regions(self) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        if not self.segments:
            lo, hi = self.bounds
            return {"cuerpo": (lo.copy(), hi.copy())}
        pts = np.asarray(self.surface[0], np.float64) if self.surface is not None else np.vstack(
            [p.vertices for p in self.parts]).astype(np.float64)
        lab = self.region_of(pts)
        out = {}
        reg = np.array([s.region for s in self.segments])
        for name in dict.fromkeys(reg):
            sel = pts[np.isin(lab, np.flatnonzero(reg == name))]
            if len(sel):
                out[str(name)] = (sel.min(0), sel.max(0))
        return out

    # ---- colocación de la sonda --------------------------------------------
    def surface_hit(self, origin, direction) -> np.ndarray | None:
        """Primer punto de la superficie del cuerpo (exterior de la piel) en la semirrecta ``origin + t·direction``."""
        if self.surface is None:
            return None
        o = np.asarray(origin, np.float64)
        d = np.asarray(direction, np.float64)
        d = d / np.linalg.norm(d)
        t = np.asarray(self.surface[0], np.float64)[np.asarray(self.surface[1])]
        e1, e2 = t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]
        p = np.cross(d, e2)
        det = np.einsum("ij,ij->i", e1, p)
        with np.errstate(divide="ignore", invalid="ignore"):
            inv = 1.0 / det
            s = o - t[:, 0]
            u = np.einsum("ij,ij->i", s, p) * inv
            q = np.cross(s, e1)
            v = (q @ d) * inv
            tt = np.einsum("ij,ij->i", e2, q) * inv
        ok = (np.abs(det) > 1e-15) & (u >= 0) & (v >= 0) & (u + v <= 1) & (tt > 0)
        if not ok.any():
            return None
        return o + tt[ok].min() * d

    def probe_pose(self, bone: str, position: float | None = None, side=(0.0, 1.0, 0.0), standoff: float = 0.0,
                   depth: float = 0.0):
        """``(center, axes)`` de una sonda sobre la piel encima del hueso ``bone``, para ``sample``.

        x local a lo largo del eje del hueso, z local (haz) hacia el eje desde el
        lado ``side`` (dirección del cuerpo, p. ej. (0, 1, 0) = por delante), y
        ``center`` en la piel (más ``standoff`` hacia fuera) en el punto del eje a
        ``position`` m de ``Bone.axis_start`` (``None`` = punto medio). Con
        ``depth`` > 0, ``center`` baja ``depth`` m a lo largo del haz (para
        ``sample``, cuyo ``center`` es el centro del bloque: ``depth = Lz/2``
        deja la piel en la cara superior).
        """
        f = self.part(bone).frame
        P = f["start"] + (0.5 * f["length"] if position is None else position) * f["ex"]
        d = np.asarray(side, np.float64)
        d = d - (d @ f["ex"]) * f["ex"]
        d /= np.linalg.norm(d)
        z = -d
        x = f["ex"]
        y = np.cross(z, x)
        hit = self.surface_hit(P + 0.5 * d, -d)
        center = (P if hit is None else hit) + standoff * d - depth * d
        return center, np.stack([x, y, z], axis=1)

    # ---- regiones y grasa --------------------------------------------------
    def region_of(self, pts: np.ndarray) -> np.ndarray:
        """Índice del segmento de región más cercano (distancia relativa a su radio típico)."""
        best = np.full(len(pts), np.inf)
        lab = np.zeros(len(pts), np.int32)
        for i, s in enumerate(self.segments):  # sin la matriz (N, segmentos): N puede ser 10⁷
            d = s.distance(pts) / s.radius
            closer = d < best
            best[closer] = d[closer]
            lab[closer] = i
        return lab

    def fat_thickness(self, pts: np.ndarray, body: BodyType) -> np.ndarray:
        return self._fat(np.asarray(pts, np.float64)) * body.fat

    # ---- muestreo ----------------------------------------------------------
    def sample(self, center, axes, size, dx, fractures=(), background: str = "air", body=None,
               anchor: str = "center", backend: str = "auto", seed: int = 0) -> Phantom3D:
        """Fantoma local en el marco de la sonda (ver ``BodyModel``).

        - ``anchor``: "center" (por defecto, la convención de
          ``wavesim.body.model``): ``center`` es el centro del bloque y las
          coordenadas locales están centradas en 0 en los tres ejes; "top":
          ``center`` es la posición de la sonda, el centro de la cara superior,
          y z va de 0 a Lz (como los fantomas de ``limb_3d``).
        - ``background``: tejido fuera del cuerpo ("air"; "gel" o "water" = agua).
        - ``body``: tipo de cuerpo (``BODY_TYPES``) para esta muestra.
        - ``fractures``: ``[(nombre_de_hueso, Fracture3D), ...]``, con
          ``position`` medida a lo largo del eje del hueso desde ``axis_start``.

        Máscaras: "fracture", "hematoma", "edema" (como ``limb_3d``), "body" y
        "exterior" (fuera del cuerpo, su complemento).
        ``meta``: ``frame``, ``bone_axis``, ``bone``, ``part_names`` y
        ``part_map`` (índice de la malla de cada celda, -1 = ninguna).
        """
        from .fracture import FractureGeometry, apply_fractures

        bt = _body(body) if body is not None else self.body
        background = "water" if background == "gel" else background
        center = np.asarray(center, np.float64)
        A = np.asarray(axes, np.float64)
        if A.shape != (3, 3) or not np.allclose(A.T @ A, np.eye(3), atol=1e-6):
            A = orthonormal_axes(A)
        L = np.broadcast_to(np.asarray(size, np.float64), (3,))
        n = [max(int(round(s / dx)), 1) for s in L]
        nx, ny, nz = n
        z0 = 0.0 if anchor == "top" else -0.5 * (nz - 1) * dx
        grid = Grid3D(nx, ny, nz, dx, -0.5 * (nx - 1) * dx, -0.5 * (ny - 1) * dx, z0)
        be = resolve_backend(backend)

        cmax = max([p.bone.diaphysis for p in self.parts if p.bone is not None] + [0.0]) * bt.cortex
        skin_t = mapping.SKIN_THICKNESS * bt.skin
        pad = int(np.ceil(max(cmax, skin_t, 2e-3) / dx)) + 1
        shape = (nz + 2 * pad, ny + 2 * pad, nx + 2 * pad)
        origin = np.array([grid.x0, grid.y0, grid.z0]) - pad * dx  # local (x, y, z) del centro de la celda [0,0,0]
        inner = (slice(pad, pad + nz), slice(pad, pad + ny), slice(pad, pad + nx))

        fr_ = ProbeFrame(center, A, dx)
        to_local = fr_.to_local

        geoms = [FractureGeometry.build(self, name, fr, seed) for name, fr in fractures]
        labels = np.full(shape, _UNSET, np.int16)
        part_map = np.full(shape, -1, np.int16)
        canvas_hi = origin + (np.array(shape[::-1]) - 1) * dx
        inner_lo = origin + pad * dx
        inner_hi = inner_lo + (np.array([nx, ny, nz]) - 1) * dx
        order = sorted(range(len(self.parts)), key=lambda i: (self.parts[i].priority, -len(self.parts[i].faces)))
        for i in order:
            p = self.parts[i]
            padded = p.bone is not None or p.shell is not None
            lo_box, hi_box = (origin, canvas_hi) if padded else (inner_lo, inner_hi)
            geo = next((g for g in geoms if g.part_index == i), None)
            box = self._local_box(p, to_local, lo_box, hi_box, origin, dx, shape,
                                  extra=geo.shift_body if geo is not None else None)
            if box is None:
                continue
            sl, sub_origin, sub_shape = box
            mask, sdist, s_axial = self._part_mask(p, fr_, sub_origin, sub_shape, be, geo)
            if mask is None or not mask.any():
                continue
            lab = labels[sl]
            pm = part_map[sl]
            if p.bone is not None or p.shell is not None:
                tissue = self._shell_labels(p, mask, sdist, s_axial, bt)
                lab[mask] = tissue[mask]
            else:
                lab[mask] = _T[resolve(p.tissue)]
            pm[mask] = i

        # Superficie del cuerpo, piel y grasa generadas
        if self.surface is not None:
            body_in = self._surface_mask(fr_, origin, shape, be)
        else:
            body_in = labels != _UNSET
        depth = distance_inside(body_in, dx, be, _EDT_OFFSET) if self.surface is not None else None
        if depth is not None:
            self._skin_and_fat(labels, part_map, body_in, depth, fr_, origin, bt, skin_t)
        # Relleno: pulmón, LCR... donde no hay malla; músculo en el resto
        empty = (labels == _UNSET) & body_in
        if empty.any():
            idx = np.flatnonzero(empty)
            fill = np.full(idx.size, _T["muscle"], np.int16)
            for c0 in range(0, idx.size, _CHUNK) if self.fields else ():
                pts = fr_.index_points(idx[c0:c0 + _CHUNK], shape, origin)
                part = fill[c0:c0 + _CHUNK]
                for tissue, fld in self.fields.items():
                    part[fld(pts) > 0.5] = _T[resolve(tissue)]
            labels.ravel()[idx] = fill
        labels[~body_in] = _T[resolve(background)]
        part_map[~body_in] = -1

        masks = {k: np.zeros(shape, bool) for k in ("fracture", "hematoma", "edema")}
        if geoms:
            apply_fractures(geoms, labels, part_map, masks, fr_, origin, seed)

        labels = np.ascontiguousarray(labels[inner])
        part_map = np.ascontiguousarray(part_map[inner])
        out_masks = {k: np.ascontiguousarray(m[inner]) for k, m in masks.items()}
        out_masks["body"] = np.ascontiguousarray(body_in[inner])
        out_masks["exterior"] = ~out_masks["body"]
        meta = self._meta(grid, labels, part_map, center, A, bt, background, fractures, anchor)
        return Phantom3D(grid, labels, out_masks, meta)

    # ---- piezas de sample --------------------------------------------------
    @staticmethod
    def _local_box(p: Part, to_local, lo_box, hi_box, origin, dx, shape, extra=None):
        corners = np.array([[x, y, z] for x in (p.lo[0], p.hi[0]) for y in (p.lo[1], p.hi[1])
                            for z in (p.lo[2], p.hi[2])])
        if extra is not None:
            corners = np.vstack([corners, corners + extra])
        c = to_local(corners)
        lo = np.maximum(c.min(0), lo_box)
        hi = np.minimum(c.max(0), hi_box)
        if np.any(lo > hi):
            return None
        i0 = np.clip(np.floor((lo - origin) / dx).astype(int), 0, None)
        i1 = np.minimum(np.ceil((hi - origin) / dx).astype(int) + 1, np.array(shape[::-1]))
        if np.any(i1 <= i0):
            return None
        sl = (slice(i0[2], i1[2]), slice(i0[1], i1[1]), slice(i0[0], i1[0]))
        return sl, origin + i0 * dx, (i1[2] - i0[2], i1[1] - i0[1], i1[0] - i0[0])

    def _part_mask(self, p: Part, fr_: ProbeFrame, sub_origin, sub_shape, be, geo):
        """Máscara de la parte en la sub-caja; para huesos, también la distancia interior y la coordenada axial."""
        dx = fr_.dx
        v = fr_.to_local(p.vertices)
        faces = p.faces
        if len(faces) > 20000:
            hi = sub_origin + (np.array(sub_shape[::-1]) - 1) * dx
            sel = p.triangle_grid.select(fr_.to_local, sub_origin - dx, hi + dx, 0)
            faces = faces[sel]
            if faces.size == 0:
                return None, None, None
        mask = inside_mask(v, faces, sub_shape, sub_origin, dx, be)
        if p.bone is None and p.shell is None:
            return mask, None, None
        s_axial = None
        if p.bone is not None and p.bone.long:
            f = p.frame
            L = max(f["length"], 1e-9)
            s_axial = fr_.affine(f["ex"] / L, -(f["ex"] @ f["start"]) / L, sub_origin, sub_shape)[0]
        if geo is not None and geo.displaced:
            shifted = inside_mask(v + geo.shift_body @ fr_.A, faces, sub_shape, sub_origin, dx, be)
            X, Y, Z = fr_.affine(*fr_.body_affine(geo.R, geo.origin), sub_origin, sub_shape)
            distal = np.broadcast_to(geo.crack_distance(X, Y, Z) > 0, sub_shape)
            d0 = distance_inside(mask, dx, be, _EDT_OFFSET)
            d1 = distance_inside(shifted, dx, be, _EDT_OFFSET)
            mask = np.where(distal, shifted, mask)
            sdist = np.where(distal, d1, d0)
            if s_axial is not None:
                s_axial = np.where(distal, s_axial - (geo.shift_body @ p.frame["ex"]) / max(p.frame["length"], 1e-9),
                                   s_axial)
            return mask, sdist, s_axial
        return mask, distance_inside(mask, dx, be, _EDT_OFFSET), s_axial

    @staticmethod
    def _shell_labels(p: Part, mask, sdist, s_axial, bt: BodyType) -> np.ndarray:
        """Tejido de cada celda de ``mask``: exterior (cortical) a menos de ``t`` de la superficie, interior dentro."""
        out = np.full(mask.shape, _UNSET, np.int16)
        d = sdist[mask]
        if p.bone is not None:
            b = p.bone
            if b.long and s_axial is not None:
                w = diaphysis_weight(np.broadcast_to(s_axial, mask.shape)[mask])
                t = (b.epiphysis + (b.diaphysis - b.epiphysis) * w) * bt.cortex
                inner = np.where(w > 0.5, _T[resolve("marrow")], _T[resolve("trabecular_bone")]).astype(np.int16)
            else:
                t = b.diaphysis * bt.cortex
                inner = np.int16(_T[resolve("trabecular_bone")])
            out[mask] = np.where(d < t, np.int16(_T[resolve("cortical_bone")]), inner)
        else:
            s = p.shell
            out[mask] = np.where(d < s.thickness, _T[resolve(s.outer)], _T[resolve(s.inner)]).astype(np.int16)
        return out

    def _surface_mask(self, fr_: ProbeFrame, origin, shape, be) -> np.ndarray:
        sv, sf, mod, inn = self.surface
        dx = fr_.dx
        v = fr_.to_local(sv)
        hi = origin + (np.array(shape[::-1]) - 1) * dx
        sel = self._surface_grid.select(fr_.to_local, origin - dx, hi + dx, 0) if len(sf) > 20000 else slice(None)
        faces = np.asarray(sf)[sel]
        if len(faces) == 0:
            return self._outside_or_deep(fr_, origin, shape)
        return inside_mask(v, faces, shape, origin, dx, be, mod, inn)

    def _outside_or_deep(self, fr_: ProbeFrame, origin, shape) -> np.ndarray:
        """Sin triángulos de la superficie cerca: el bloque entero está dentro o fuera; lo decide la profundidad."""
        if self.depth_field is None:
            return np.zeros(shape, bool)
        c = fr_.to_body((origin + 0.5 * (np.array(shape[::-1]) - 1) * fr_.dx)[None])
        return np.full(shape, bool(self.depth_field(c, fill=-1.0)[0] > 0), bool)

    def _skin_and_fat(self, labels, part_map, body_in, depth, fr_: ProbeFrame, origin, bt, skin_t) -> None:
        shape = labels.shape
        dx = fr_.dx
        # Grosor de grasa en una malla gruesa del lienzo (varía en cm): paso ~2 mm
        st = max(1, int(round(2e-3 / dx)))
        cshape = tuple(-(-n // st) for n in shape)
        pts = np.stack([np.broadcast_to(c, cshape).ravel() for c in fr_.affine(np.eye(3), np.zeros(3), origin,
                                                                                  cshape, st)], 1)
        coarse = self.fat_thickness(pts, bt).reshape(cshape).astype(np.float32)
        fat_t = np.repeat(np.repeat(np.repeat(coarse, st, 0), st, 1), st, 2)[:shape[0], :shape[1], :shape[2]]
        lut = np.zeros(len(_T) + 1, bool)  # el índice -1 (sin malla) cae en la última entrada
        lut[[_T["muscle"], _T[resolve("fat_visceral")], -1]] = True
        soft = lut[labels]
        d = depth
        if self.depth_field is not None:
            # La distancia fina sólo ve la superficie dentro del lienzo: lejos de ella se corrige con la gruesa
            deep = body_in & soft & (d > 8e-3) & (fat_t + skin_t > 8e-3)
            idx = np.flatnonzero(deep)
            if idx.size:
                d = d.copy()
                flat = d.ravel()
                for c0 in range(0, idx.size, _CHUNK):
                    sel = idx[c0:c0 + _CHUNK]
                    coarse_d = self.depth_field(fr_.index_points(sel, shape, origin), fill=1e9)
                    flat[sel] = np.minimum(flat[sel], np.maximum(coarse_d, 8e-3))
        fat = body_in & soft & (d < skin_t + fat_t)
        labels[fat] = _T["fat"]
        part_map[fat] = -1
        skin = body_in & (d < skin_t)
        labels[skin] = _T["skin"]
        part_map[skin] = -1

    def _meta(self, grid, labels, part_map, center, A, bt, background, fractures, anchor) -> dict:
        present = np.unique(part_map[part_map >= 0])
        names = [self.parts[i].name for i in range(len(self.parts))]
        # Hueso dominante del bloque y el eje local más alineado con él
        bone_axis, bone_name, bone_vec = None, None, None
        best = 0
        for i in present:
            p = self.parts[i]
            if p.bone is None:
                continue
            cnt = int(np.count_nonzero(part_map == i))
            if cnt > best:
                best, bone_name = cnt, p.name
                v = p.frame["ex"] @ A
                bone_vec = v
                bone_axis = "xyz"[int(np.argmax(np.abs(v)))]
        col = labels[:, labels.shape[1] // 2, labels.shape[2] // 2]
        bg = _T[resolve(background)]
        nonbg = np.flatnonzero(col != bg)
        cort = np.flatnonzero(col == _T["cortical_bone"])
        return {
            "generator": self.name, "frame": (center.copy(), A.copy()), "anchor": anchor,
            "label": int(len(fractures) > 0),
            "bone_axis": bone_axis, "bone": bone_name,
            "bone_axis_local": None if bone_vec is None else tuple(float(x) for x in bone_vec),
            "body_type": bt.name, "background": background,
            "part_names": names, "part_map": part_map, "parts_present": [names[i] for i in present],
            "skin_depth": float(grid.z[nonbg[0]]) if nonbg.size else None,
            "bone_top_depth": float(grid.z[cort[0]]) if cort.size else None,
            "fractures": [(b, f.__dict__.copy()) for b, f in fractures],
            "tissue_substitutes": {k: v for k, v in mapping.TISSUE_FALLBACK.items() if k not in TISSUE_INDEX},
        }

# --------------------------------------------------------------------------
# BodyParts3D
# --------------------------------------------------------------------------
#: Nombre en español (y género, para el lado) de las estructuras más usadas; el resto conserva el nombre FMA.
SPANISH_NAMES: dict[str, tuple[str, str]] = {
    "femur": ("femur", "o"), "tibia": ("tibia", "a"), "fibula": ("perone", "o"), "humerus": ("humero", "o"),
    "radius": ("radio", "o"), "ulna": ("cubito", "o"), "clavicle": ("clavicula", "a"), "scapula": ("escapula", "a"),
    "patella": ("rotula", "a"), "hip bone": ("coxal", "o"), "calcaneus": ("calcaneo", "o"),
    "talus": ("astragalo", "o"), "kidney": ("rinon", "o"), "lens": ("cristalino", "o"),
    "vitreous body": ("vitreo", "o"), "eyeball": ("ojo", "o"), "Stomach": ("estomago", ""),
    "Spleen": ("bazo", ""), "Urinary bladder": ("vejiga", ""), "Diaphragm": ("diafragma", ""),
    "Sacrum": ("sacro", ""), "Mandible": ("mandibula", ""), "Trachea": ("traquea", ""),
}

#: Regiones: patrón de los huesos que las definen y radio típico (m) para asignar cada punto a la más cercana.
REGION_BONES: dict[str, tuple[str, float]] = {
    "cabeza": (r"frontal bone|parietal bone|occipital bone|temporal bone|sphenoid|ethmoid|mandible|maxilla"
               r"|zygomatic|nasal bone|lacrimal bone|palatine|vomer|nasal concha", 0.05),
    "cuello": (r"cervical vertebra|^atlas$|^axis$|hyoid", 0.05),
    "brazo": (r"humerus", 0.045),
    "antebrazo": (r"radius|\bulna\b", 0.035),
    "mano": (r"scaphoid|lunate|triquetral|pisiform|trapezium|trapezoid|capitate|hamate|metacarpal"
             r"|phalanx of .*(finger|thumb)", 0.02),
    "muslo": (r"femur|patella", 0.08),
    "pierna": (r"tibia|fibula", 0.05),
    "pie": (r"calcaneus|talus|navicular|cuboid|cuneiform|metatarsal|phalanx of .*toe|sesamoid bone of .*foot", 0.03),
}
_LIMB_GENDER = {"brazo": "o", "antebrazo": "o", "mano": "a", "muslo": "o", "pierna": "a", "pie": "o"}
_NEUROCRANIUM = r"frontal bone|parietal bone|occipital bone|temporal bone|sphenoid|ethmoid"

#: Versión de la caché de campos derivados (pulmón, LCR, profundidad) y de las mallas de presentación.
FIELDS_VERSION = 2
DISPLAY_VERSION = 3


def _slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


def spanish_name(name_en: str) -> str:
    """Nombre corto de la malla: en español para las estructuras de ``SPANISH_NAMES`` (con el lado), si no el FMA."""
    m = re.match(r"^(left|right) (.+)$", name_en.strip(), re.I)
    side, base = (m.group(1).lower(), m.group(2)) if m else (None, name_en.strip())
    for key, (es, g) in SPANISH_NAMES.items():
        if base.lower() == key.lower():
            if side is None or not g:
                return es
            return f"{es}_{'izquierd' if side == 'left' else 'derech'}{g}"
    return _slug(name_en) or "parte"


def _pca_segment(v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    c = v.mean(0)
    _, vec = np.linalg.eigh(np.cov((v - c).T))
    ax = vec[:, -1]
    s = (v - c) @ ax
    return c + s.min() * ax, c + s.max() * ax


def _enclosed_2d(wall: np.ndarray) -> np.ndarray:
    """Celdas libres de cada corte axial (índice 0 = z) no conectadas con el borde del corte (relleno de huecos 2D).

    Propagación por tramos: dentro de cada tramo de celdas libres de una fila (o
    columna), si una es alcanzable desde el borde, lo es el tramo entero; se
    alterna entre filas y columnas hasta que no cambia.
    """
    free = ~wall
    reach = np.zeros_like(free)
    reach[:, 0, :] = free[:, 0, :]
    reach[:, -1, :] = free[:, -1, :]
    reach[:, :, 0] |= free[:, :, 0]
    reach[:, :, -1] |= free[:, :, -1]
    while True:
        before = int(reach.sum())
        for ax in (2, 1):
            run = np.cumsum(wall, axis=ax, dtype=np.int32)
            lines = np.moveaxis(run, ax, -1)
            base = np.arange(lines[..., 0].size, dtype=np.int64).reshape(lines.shape[:-1])[..., None]
            rid = (base * (lines.shape[-1] + 1) + lines).ravel()
            r = np.moveaxis(reach, ax, -1).ravel()
            hit = np.bincount(rid, weights=r, minlength=rid.max() + 1) > 0
            reach = np.moveaxis(hit[rid].reshape(lines.shape), -1, ax) & free
        if int(reach.sum()) == before:
            return free & ~reach


def _dilate2d(m: np.ndarray, r: int) -> np.ndarray:
    out = m.copy()
    for _ in range(r):
        o = out.copy()
        o[:, 1:, :] |= out[:, :-1, :]
        o[:, :-1, :] |= out[:, 1:, :]
        o[:, :, 1:] |= out[:, :, :-1]
        o[:, :, :-1] |= out[:, :, 1:]
        out = o
    return out


class BodyParts3DAtlas(MeshAtlas):
    """El cuerpo entero de BodyParts3D 4.0 (varón adulto japonés, 1.73 m) como ``BodyModel``.

    ``BodyParts3DAtlas.load(body="normal")`` lee la caché (la primera vez parsea
    el zip, ~15 s, y calcula los campos derivados, ~1 min). Atribución:
    ``wavesim.body.download.ATTRIBUTION``.
    """

    @classmethod
    def load(cls, body: str | BodyType = "normal", backend: str = "auto") -> "BodyParts3DAtlas":
        from . import bp3d

        raw = bp3d.load_parts()
        concepts = bp3d.element_concepts()
        parts, skin = [], None
        used: dict[str, int] = {}
        for rp in raw:
            if mapping.SKIN.match(rp.name_en.lower().strip()):
                skin = rp
                continue
            rule = mapping.classify(rp.name_en, concepts.get(rp.file_id, set()))
            if rule is None:
                continue
            name = spanish_name(rp.name_en)
            if name in used:
                used[name] += 1
                name = f"{name}_{rp.file_id.lower()}"
            else:
                used[name] = 1
            bone = mapping.bone_spec(rp.name_en) if rule.group == "hueso" else None
            parts.append(Part(name, rule.tissue, rule.group, rule.priority, rp.vertices, rp.faces, rule.shell, bone,
                              rp.name_en, rp.fma, rp.file_id, rp.volume_cm3))
        if skin is None:
            raise RuntimeError("BodyParts3D sin la malla 'Skin'")
        # La piel de BodyParts3D es una cáscara de dos superficies cerradas (exterior e interior, ~3.4 L entre
        # ambas). La superficie del cuerpo es la exterior: la paridad con ella sola es robusta, mientras que el
        # cruce módulo 4 con las dos falla en los rayos rasantes que entran y salen por la exterior.
        sv, sf = largest_component(skin.vertices, skin.faces)
        atlas = cls(parts, surface=(sv, sf, 2, (1,)), body=body, name="bodyparts3d")
        atlas.segments = atlas._build_segments()
        atlas._fat = atlas._fat_by_region
        atlas._load_fields(backend)
        return atlas

    # ---- regiones ----------------------------------------------------------
    def _bones_matching(self, pattern: str) -> list[Part]:
        return [p for p in self.parts if p.bone is not None and re.search(pattern, p.name_en.lower())]

    def _build_segments(self) -> list[Segment]:
        """Un segmento por hueso de las extremidades, la cabeza y el cuello (su eje PCA) y tres verticales en el tronco.

        Un punto pertenece a la región cuyo segmento está más cerca en unidades del
        radio típico de la región (``REGION_BONES``): con un segmento por hueso, el
        pulgar o el talón quedan en la mano o el pie aunque estén lejos del eje
        medio de la región.
        """
        segs = []
        for region, (pat, rad) in REGION_BONES.items():
            for b in self._bones_matching(pat):
                name = region
                if region in _LIMB_GENDER:
                    side = "izquierd" if b.vertices[:, 0].mean() > 0 else "derech"
                    name = f"{region}_{side}{_LIMB_GENDER[region]}"
                p0, p1 = _pca_segment(b.vertices.astype(np.float64))
                segs.append(Segment(name, p0, p1, rad))
        # Tronco: tres segmentos verticales por el centro del tórax (pelvis, abdomen, tórax)
        hip = np.vstack([b.vertices for b in self._bones_matching(r"hip bone")]).astype(np.float64)
        ribs = np.vstack([b.vertices for b in self._bones_matching(r"\brib\b|sternum|manubrium")]).astype(np.float64)
        xi = self._bones_matching(r"xiphoid")
        z_xi = float(xi[0].vertices[:, 2].min()) if xi else float(ribs[:, 2].min())
        cy = float(ribs[:, 1].mean())
        zp0, zp1, zr1 = float(hip[:, 2].min()), float(hip[:, 2].max()), float(ribs[:, 2].max())
        for name, a, b, rad in (("pelvis", zp0, zp1 - 0.04, 0.16), ("abdomen", zp1 - 0.04, z_xi, 0.15),
                                ("torax", z_xi, zr1, 0.15)):
            segs.append(Segment(name, np.array([0.0, cy, a]), np.array([0.0, cy, b]), rad))
        return segs

    def _fat_by_region(self, pts: np.ndarray) -> np.ndarray:
        lab = self.region_of(pts)
        table = np.array([mapping.FAT_BY_REGION[s.region.split("_")[0]] for s in self.segments])
        return table[lab]

    def regions(self) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        out = super().regions()
        vert = self._bones_matching(r"vertebra\b|^atlas$|^axis$|sacrum")
        if vert:
            v = np.vstack([b.vertices for b in vert]).astype(np.float64)
            lo, hi = v.min(0), v.max(0)
            skin = np.asarray(self.surface[0], np.float64)
            back = skin[(np.abs(skin[:, 0]) < 0.05) & (skin[:, 2] > lo[2]) & (skin[:, 2] < hi[2])]
            if len(back):
                lo[1] = min(lo[1], back[:, 1].min())
            out["columna"] = (lo, hi)
        return out

    # ---- campos derivados (caché) -----------------------------------------
    def _load_fields(self, backend: str) -> None:
        from .bp3d import derived_dir

        path = derived_dir() / f"fields_v{FIELDS_VERSION}.npz"
        if not path.is_file():
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(path, **self._compute_fields(backend))
        with np.load(path, allow_pickle=False) as npz:
            z = {k: npz[k] for k in npz.files}
        self.depth_field = Field3D(z["depth_origin"], float(z["depth_dx"]), z["depth"], 1e-4)
        self.fields = {"lung": Field3D(z["lung_origin"], float(z["lung_dx"]), z["lung"].astype(np.float32)),
                       "csf": Field3D(z["csf_origin"], float(z["csf_dx"]), z["csf"].astype(np.float32))}

    def _voxel_union(self, parts: Sequence[Part], lo, hi, dx, backend) -> tuple[np.ndarray, np.ndarray]:
        n = np.ceil((hi - lo) / dx).astype(int) + 1
        shape = (n[2], n[1], n[0])
        out = np.zeros(shape, bool)
        for p in parts:
            if np.any(p.hi < lo) or np.any(p.lo > lo + (n - 1) * dx):
                continue
            out |= inside_mask(p.vertices, p.faces, shape, lo, dx, backend)
        return out, lo

    def _compute_fields(self, backend: str) -> dict:
        be = resolve_backend(backend)
        out = {}
        # Profundidad bajo la superficie de la piel, malla de 3 mm del cuerpo entero
        sv, sf, mod, inn = self.surface
        d3 = 3e-3
        lo = self.bounds[0] - 6e-3
        n = np.ceil((self.bounds[1] + 6e-3 - lo) / d3).astype(int) + 1
        body_in = inside_mask(sv, sf, (n[2], n[1], n[0]), lo, d3, be, mod, inn)
        dep = distance_inside(body_in, d3, be, _EDT_OFFSET)
        out.update(depth=np.clip(np.round(dep * 1e4), 0, 65535).astype(np.uint16) * body_in, depth_origin=lo,
                   depth_dx=d3)
        dc = 2.5e-3
        # Cavidad torácica -> pulmón
        ribs = self._bones_matching(r"\brib\b|costal cartilage|sternum|manubrium")
        rv = np.vstack([b.vertices for b in ribs] + [p.vertices for p in self.parts
                                                     if "costal cartilage" in p.name_en.lower()]).astype(np.float64)
        lo, hi = rv.min(0) - 0.01, rv.max(0) + 0.01
        lo[2] -= 0.03
        near = [p for p in self.parts if np.all(p.hi >= lo) and np.all(p.lo <= hi)]
        occ, _ = self._voxel_union(near, lo, hi, dc, be)
        wall, _ = self._voxel_union([p for p in near if p.group in ("hueso", "cartilago", "musculo")], lo, hi, dc, be)
        cav = _enclosed_2d(_dilate2d(wall, 2))
        cav = _dilate2d(cav, 2) & ~wall
        dia = [p for p in near if p.name_en.lower() == "diaphragm"]
        nz = occ.shape[0]
        zz = lo[2] + np.arange(nz) * dc
        if dia:
            dm, _ = self._voxel_union(dia, lo, hi, dc, be)
            top = np.where(dm.any(0), (nz - 1) - np.argmax(dm[::-1], axis=0), -1)
            zd = np.where(top >= 0, zz[np.clip(top, 0, nz - 1)], zz[top.max()] if top.max() >= 0 else -np.inf)
            cav &= zz[:, None, None] > zd[None]
        out.update(lung=(cav & ~occ).astype(np.uint8), lung_origin=lo, lung_dx=dc)
        # Cavidad craneal -> LCR alrededor del encéfalo
        skull = self._bones_matching(_NEUROCRANIUM)
        sv_ = np.vstack([b.vertices for b in skull]).astype(np.float64)
        lo, hi = sv_.min(0) - 0.01, sv_.max(0) + 0.01
        near = [p for p in self.parts if np.all(p.hi >= lo) and np.all(p.lo <= hi)]
        occ, _ = self._voxel_union(near, lo, hi, dc, be)
        wall, _ = self._voxel_union(skull, lo, hi, dc, be)
        brain, _ = self._voxel_union([p for p in near if p.group == "cerebro"], lo, hi, dc, be)
        cav = _enclosed_2d(_dilate2d(wall, 1))
        cav = _dilate2d(cav, 1) & ~wall
        close = distance_inside(~brain, dc, be) < 10e-3
        out.update(csf=(cav & ~occ & close).astype(np.uint8), csf_origin=lo, csf_dx=dc)
        return out

    # ---- mallas de presentación (caché) -------------------------------------
    def meshes(self, level: str = "display", cell: float | None = None) -> list[BodyMesh]:
        if level != "display" or cell is not None:
            return super().meshes(level, cell)
        from .bp3d import derived_dir

        path = derived_dir() / f"display_v{DISPLAY_VERSION}.npz"
        if not path.is_file():
            ms = super().meshes("display")
            nv = np.cumsum([0] + [len(m.vertices) for m in ms])
            nf = np.cumsum([0] + [len(m.faces) for m in ms])
            np.savez_compressed(path, v=np.vstack([m.vertices for m in ms]), f=np.vstack([m.faces for m in ms]),
                                v_off=nv, f_off=nf, name=np.array([m.name for m in ms]),
                                tissue=np.array([m.tissue for m in ms]), group=np.array([m.group for m in ms]))
        with np.load(path, allow_pickle=False) as z:  # cada z[...] relee el array: se lee una sola vez
            V, F, vo, fo = z["v"], z["f"], z["v_off"], z["f_off"]
            name, tissue, group = z["name"], z["tissue"], z["group"]
        return [BodyMesh(str(name[i]), resolve(str(tissue[i])), str(group[i]), V[vo[i]:vo[i + 1]].copy(),
                         F[fo[i]:fo[i + 1]].copy()) for i in range(len(vo) - 1)]


def load_atlas(**kwargs) -> BodyParts3DAtlas:
    """Cargador que usa ``wavesim.body.load_body`` (``BodyParts3DAtlas.load``)."""
    return BodyParts3DAtlas.load(**kwargs)


def is_available() -> bool:
    """``True`` si los datos de BodyParts3D están en la caché (para saltar los tests que los necesitan)."""
    from . import download

    return download.is_available()


def write_display_json(path, meshes: Sequence[BodyMesh], decimals: int = 4) -> int:
    """Escribe las mallas en JSON (vértices en metros redondeados a ``decimals``); devuelve el tamaño en bytes."""
    import json

    doc = {"attribution": "BodyParts3D, © The Database Center for Life Science licensed under CC Attribution 4.0 "
                          "International", "units": "m",
           "meshes": [{"name": m.name, "tissue": m.tissue, "group": m.group,
                       "vertices": np.round(m.vertices.astype(np.float64), decimals).ravel().tolist(),
                       "faces": m.faces.ravel().tolist()} for m in meshes]}
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(doc, fh, separators=(",", ":"))
    import os

    return os.path.getsize(path)


__all__ = ["MeshAtlas", "BodyParts3DAtlas", "Part", "TriangleGrid", "Field3D", "Segment", "bone_frame",
           "diaphysis_weight", "spanish_name", "is_available", "load_atlas", "write_display_json", "SPANISH_NAMES",
           "REGION_BONES"]
