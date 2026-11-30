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

Construcción de ``sample`` (marco local: x, y, z = columnas de ``axes``; con
``anchor="top"`` la sonda está en ``center`` y z va de 0 a Lz hacia dentro):

1. Cada malla cuya caja corta el bloque se voxeliza con rayos paralelos
   (``voxelize.inside_mask``) en el bloque más un margen (para las distancias),
   en orden de prioridad creciente: en un solapamiento gana la de mayor
   prioridad (``mapping.RULES``).
2. Huesos: cortical = las celdas a menos de ``t`` de la superficie del hueso
   (transformada de distancia exacta dentro de su máscara), con ``t`` de
   ``mapping.BONE_CORTEX`` (diáfisis/epífisis por la coordenada axial en los
   huesos largos; diáfisis con médula amarilla, extremos con trabecular).
3. Superficie del cuerpo: la cáscara de la piel de BodyParts3D (dos
   superficies) delimita el interior (cruces módulo 4). Desde esa superficie se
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
from .model import Bone, BodyMesh
from .voxelize import cluster_decimate, distance_inside, inside_mask, resolve_backend

_T = TISSUE_INDEX
_UNSET = -1
#: Distancia de un centro de celda interior a la superficie ≈ (distancia al centro exterior más cercano) - _EDT_OFFSET·dx.
#: En una cara plana el desfase medio es dx/2; en superficies curvas el centro exterior más cercano suele estar en
#: diagonal y algo más cerca: 0.25 da el mejor acuerdo celda a celda con limb_3d (99.7 %, test sintético).
_EDT_OFFSET = 0.25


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
        """Mallas del atlas. ``"full"``: sin decimar. ``"display"``: decimadas con celdas de ``cell`` m (4 mm)."""
        if level not in ("display", "full"):
            raise ValueError("level debe ser 'display' o 'full'")
        out = []
        items = [(p.name, p.tissue, p.group, p.vertices, p.faces) for p in self.parts]
        if self.surface is not None:
            items.insert(0, ("piel", "skin", "piel", np.asarray(self.surface[0], np.float32), self.surface[1]))
        for name, tissue, group, v, f in items:
            if level == "display":
                ext = float(np.max(v.max(0) - v.min(0)))
                c = min(cell or 4e-3, max(ext / 6.0, 0.5e-3))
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
        for i, s in enumerate(self.segments):
            sel = pts[lab == i]
            if len(sel):
                out[s.region] = (sel.min(0), sel.max(0))
        return out

    # ---- regiones y grasa --------------------------------------------------
    def region_of(self, pts: np.ndarray) -> np.ndarray:
        """Índice del segmento de región más cercano (distancia relativa a su radio típico)."""
        d = np.stack([s.distance(pts) / s.radius for s in self.segments], axis=1)
        return np.argmin(d, axis=1)

    def fat_thickness(self, pts: np.ndarray, body: BodyType) -> np.ndarray:
        return self._fat(np.asarray(pts, np.float64)) * body.fat

    # ---- muestreo ----------------------------------------------------------
    def sample(self, center, axes, size, dx, fractures=(), background: str = "air", body=None,
               anchor: str = "top", backend: str = "auto", seed: int = 0) -> Phantom3D:
        """Fantoma local en el marco de la sonda (ver ``BodyModel``).

        - ``anchor``: "top" (por defecto): ``center`` es la posición de la
          sonda, el centro de la cara superior del bloque, y la malla va de
          z = 0 a Lz (como los fantomas de ``limb_3d``); "center": ``center`` es
          el centro del bloque.
        - ``background``: tejido fuera del cuerpo ("air"; "gel" o "water" = agua).
        - ``body``: tipo de cuerpo (``BODY_TYPES``) para esta muestra.
        - ``fractures``: ``[(nombre_de_hueso, Fracture3D), ...]``, con la x de
          la fractura medida a lo largo del eje del hueso desde su punto medio.

        Máscaras: "fracture", "hematoma", "edema" (como ``limb_3d``) y "body".
        ``meta``: ``frame``, ``bone_axis``, ``bone``, ``part_names`` y
        ``part_map`` (índice de la malla de cada celda, -1 = ninguna).
        """
        from .fracture import FractureGeometry, apply_fractures

        bt = _body(body) if body is not None else self.body
        background = "water" if background == "gel" else background
        center = np.asarray(center, np.float64)
        A = np.asarray(axes, np.float64)
        if A.shape != (3, 3) or not np.allclose(A.T @ A, np.eye(3), atol=1e-6):
            raise ValueError("axes debe ser una matriz 3x3 de columnas ortonormales")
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

        def to_local(p):
            return (np.asarray(p, np.float64) - center) @ A

        def to_body(loc):
            return center + np.asarray(loc, np.float64) @ A.T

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
            mask, sdist, s_axial = self._part_mask(p, to_local, to_body, A, sub_origin, sub_shape, dx, be, geo)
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
            body_in = self._surface_mask(to_local, to_body, origin, shape, dx, be)
        else:
            body_in = labels != _UNSET
        depth = distance_inside(body_in, dx, be) - _EDT_OFFSET * dx if self.surface is not None else None
        if depth is not None:
            self._skin_and_fat(labels, part_map, body_in, depth, to_body, origin, dx, bt, skin_t)
        # Relleno: pulmón, LCR... donde no hay malla; músculo en el resto
        empty = (labels == _UNSET) & body_in
        if empty.any():
            idx = np.flatnonzero(empty)
            fill = np.full(idx.size, _T["muscle"], np.int16)
            if self.fields:
                kk, jj, ii = np.unravel_index(idx, shape)
                pts = to_body(np.stack([ii, jj, kk], 1) * dx + origin)
                for tissue, fld in self.fields.items():
                    fill[fld(pts) > 0.5] = _T[resolve(tissue)]
            labels.ravel()[idx] = fill
        labels[~body_in] = _T[resolve(background)]
        part_map[~body_in] = -1

        masks = {k: np.zeros(shape, bool) for k in ("fracture", "hematoma", "edema")}
        if geoms:
            apply_fractures(geoms, labels, part_map, masks, to_body, to_local, origin, dx, seed)

        labels = np.ascontiguousarray(labels[inner])
        part_map = np.ascontiguousarray(part_map[inner])
        out_masks = {k: np.ascontiguousarray(m[inner]) for k, m in masks.items()}
        out_masks["body"] = np.ascontiguousarray(body_in[inner])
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

    def _part_mask(self, p: Part, to_local, to_body, A, sub_origin, sub_shape, dx, be, geo):
        """Máscara de la parte en la sub-caja; para huesos, también la distancia interior y la coordenada axial."""
        v = to_local(p.vertices)
        faces = p.faces
        if len(faces) > 20000:
            hi = sub_origin + (np.array(sub_shape[::-1]) - 1) * dx
            sel = p.triangle_grid.select(to_local, sub_origin - dx, hi + dx, 0)
            faces = faces[sel]
            if faces.size == 0:
                return None, None, None
        mod, inner = 2, (1,)
        mask = inside_mask(v, faces, sub_shape, sub_origin, dx, be, mod, inner)
        sdist = s_axial = None
        if geo is not None and geo.displaced:
            shifted = inside_mask(v + geo.shift_body @ A, faces, sub_shape, sub_origin, dx, be, mod, inner)
            pts = self._points(sub_origin, sub_shape, dx, to_body)
            distal = geo.distal_side(pts).reshape(sub_shape)
            d0 = distance_inside(mask, dx, be)
            d1 = distance_inside(shifted, dx, be)
            mask = np.where(distal, shifted, mask)
            sdist = np.where(distal, d1, d0) - _EDT_OFFSET * dx
            if p.bone is not None and p.bone.long:
                f = p.frame
                pts_d = pts - geo.shift_body
                s0 = (pts - f["start"]) @ f["ex"] / max(f["length"], 1e-9)
                s1 = (pts_d - f["start"]) @ f["ex"] / max(f["length"], 1e-9)
                s_axial = np.where(distal.ravel(), s1, s0).reshape(sub_shape)
            return mask, sdist, s_axial
        if p.bone is not None or p.shell is not None:
            sdist = distance_inside(mask, dx, be) - _EDT_OFFSET * dx
            if p.bone is not None and p.bone.long:
                f = p.frame
                idx = np.flatnonzero(mask)
                s_axial = np.zeros(sub_shape, np.float32)
                if idx.size:
                    kk, jj, ii = np.unravel_index(idx, sub_shape)
                    pts = to_body(np.stack([ii, jj, kk], 1) * dx + sub_origin)
                    s_axial.ravel()[idx] = (pts - f["start"]) @ f["ex"] / max(f["length"], 1e-9)
        return mask, sdist, s_axial

    @staticmethod
    def _points(sub_origin, sub_shape, dx, to_body):
        kk, jj, ii = np.indices(sub_shape).reshape(3, -1)
        return to_body(np.stack([ii, jj, kk], 1) * dx + sub_origin)

    @staticmethod
    def _shell_labels(p: Part, mask, sdist, s_axial, bt: BodyType) -> np.ndarray:
        out = np.full(mask.shape, _UNSET, np.int16)
        if p.bone is not None:
            b = p.bone
            if b.long and s_axial is not None:
                w = diaphysis_weight(s_axial)
                t = (b.epiphysis + (b.diaphysis - b.epiphysis) * w) * bt.cortex
                inner = np.where(w > 0.5, _T[resolve("marrow")], _T[resolve("trabecular_bone")]).astype(np.int16)
            else:
                t = b.diaphysis * bt.cortex
                inner = np.full(mask.shape, _T[resolve("trabecular_bone")], np.int16)
            out[mask] = inner[mask] if np.ndim(inner) else inner
            out[mask & (sdist < t)] = _T[resolve("cortical_bone")]
        else:
            s = p.shell
            out[mask] = _T[resolve(s.inner)]
            out[mask & (sdist < s.thickness)] = _T[resolve(s.outer)]
        return out

    def _surface_mask(self, to_local, to_body, origin, shape, dx, be) -> np.ndarray:
        sv, sf, mod, inn = self.surface
        v = to_local(sv)
        hi = origin + (np.array(shape[::-1]) - 1) * dx
        sel = self._surface_grid.select(to_local, origin - dx, hi + dx, 0) if len(sf) > 20000 else slice(None)
        faces = np.asarray(sf)[sel]
        if len(faces) == 0:
            return self._outside_or_deep(to_body, origin, shape, dx)
        return inside_mask(v, faces, shape, origin, dx, be, mod, inn)

    def _outside_or_deep(self, to_body, origin, shape, dx) -> np.ndarray:
        """Sin triángulos de la superficie cerca: el bloque entero está dentro o fuera; lo decide la profundidad."""
        if self.depth_field is None:
            return np.zeros(shape, bool)
        c = to_body((origin + 0.5 * (np.array(shape[::-1]) - 1) * dx)[None])
        return np.full(shape, bool(self.depth_field(c, fill=-1.0)[0] > 0), bool)

    def _skin_and_fat(self, labels, part_map, body_in, depth, to_body, origin, dx, bt, skin_t) -> None:
        shape = labels.shape
        # Grosor de grasa en una malla gruesa del lienzo (varía en cm): paso ~2 mm
        st = max(1, int(round(2e-3 / dx)))
        kk, jj, ii = np.meshgrid(np.arange(0, shape[0], st), np.arange(0, shape[1], st),
                                 np.arange(0, shape[2], st), indexing="ij")
        pts = to_body(np.stack([ii.ravel(), jj.ravel(), kk.ravel()], 1) * dx + origin)
        coarse = self.fat_thickness(pts, bt).reshape(kk.shape).astype(np.float32)
        fat_t = np.repeat(np.repeat(np.repeat(coarse, st, 0), st, 1), st, 2)[:shape[0], :shape[1], :shape[2]]
        soft = np.isin(labels, [_UNSET, _T["muscle"], _T[resolve("fat_visceral")]])
        d = depth
        if self.depth_field is not None:
            # La distancia fina sólo ve la superficie dentro del lienzo: lejos de ella se corrige con la gruesa
            deep = body_in & soft & (d > 8e-3) & (fat_t + skin_t > 8e-3)
            idx = np.flatnonzero(deep)
            if idx.size:
                kk, jj, ii = np.unravel_index(idx, shape)
                pts = to_body(np.stack([ii, jj, kk], 1) * dx + origin)
                d = d.copy()
                d.ravel()[idx] = np.minimum(d.ravel()[idx], np.maximum(self.depth_field(pts, fill=1e9), 8e-3))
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
            "bone_axis": bone_axis, "bone": bone_name,
            "bone_axis_local": None if bone_vec is None else tuple(float(x) for x in bone_vec),
            "body_type": bt.name, "background": background,
            "part_names": names, "part_map": part_map, "parts_present": [names[i] for i in present],
            "skin_depth": float(grid.z[nonbg[0]]) if nonbg.size else None,
            "bone_top_depth": float(grid.z[cort[0]]) if cort.size else None,
            "fractures": [(b, f.__dict__.copy()) for b, f in fractures],
            "tissue_substitutes": {k: v for k, v in mapping.TISSUE_FALLBACK.items() if k not in TISSUE_INDEX},
        }


__all__ = ["MeshAtlas", "Part", "TriangleGrid", "Field3D", "Segment", "bone_frame", "diaphysis_weight"]
