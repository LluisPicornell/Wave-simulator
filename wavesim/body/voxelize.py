"""Voxelización de mallas triangulares cerradas, transformada de distancia y decimado.

Voxelización por **rayos paralelos** (*scanline*): para cada columna de celdas
a lo largo del eje del rayo se cuentan las intersecciones de la recta (infinita)
con los triángulos de la malla, ordenadas por la coordenada a lo largo del rayo,
y cada celda recibe el número de cruces que quedan antes de su centro. Con una
malla cerrada, un número impar = dentro (paridad). Se hace en el marco que se
quiera (el de la sonda en ``BodyParts3DAtlas.sample``): no hay que voxelizar el
cuerpo entero a la resolución fina.

Robustez frente a mallas con agujeros (``inside_mask``): una columna cuyo total
de cruces es impar atraviesa un agujero y su resultado no es fiable. Si alguna
columna lo es, se repite la voxelización con rayos a lo largo de los otros dos
ejes y cada celda decide por mayoría entre las direcciones cuya columna es válida
(empate → dentro; ninguna válida → la del primer eje). Los casos degenerados
(rayo que pasa por una arista o un vértice) se evitan desplazando los centros de
las columnas una fracción irracional pequeña de celda (~1e-3).

``distance_inside`` es la transformada de distancia euclídea exacta
(Felzenszwalb y Huttenlocher, Theory Comput. 8:415, 2012: envolvente inferior de
parábolas, separable por ejes), vectorizada en NumPy a lo largo de todas las
líneas a la vez, con un núcleo Numba opcional.

``cluster_decimate``: decimado por agrupación de vértices en una rejilla
(Rossignac y Borrel, 1993): cada celda ocupada se reduce a la media de sus
vértices y se descartan los triángulos que degeneran.
"""

from __future__ import annotations

import numpy as np

#: Desplazamiento de los centros de las columnas (fracción de celda) para que ningún rayo pase exactamente por una
#: arista o un vértice: mayor que el redondeo de vértices float32 en metros (~1e-7 m) incluso a dx = 0.1 mm.
_JITTER = (1.6180339887e-3, 1.4142135624e-3)
_CHUNK = 4_000_000  # pares (triángulo, columna) candidatos por bloque en NumPy


def resolve_backend(backend: str) -> str:
    if backend not in ("auto", "numpy", "numba"):
        raise ValueError(f"backend desconocido '{backend}' (use 'auto', 'numpy' o 'numba')")
    if backend == "numpy":
        return "numpy"
    try:
        import numba  # noqa: F401
    except ImportError:
        if backend == "numba":
            raise ImportError("El backend 'numba' requiere Numba; usa backend='numpy'.") from None
        return "numpy"
    return "numba"


# --------------------------------------------------------------------------
# Cruces de rayos
# --------------------------------------------------------------------------
def _crossings_numpy(tri: np.ndarray, na: int, nb: int, nr: int) -> np.ndarray:
    """Recuento de cruces por (columna, primera celda tras el cruce): array (na, nb, nr + 1).

    ``tri``: (m, 3, 3) vértices en unidades de celda, columnas (a, b, rayo), con
    el centro de la celda 0 en 0.
    """
    counts = np.zeros(na * nb * (nr + 1), dtype=np.uint8)  # módulo 256: basta para paridad y módulo 4
    pa, pb, pr = tri[:, :, 0], tri[:, :, 1], tri[:, :, 2]
    a0 = np.clip(np.ceil(pa.min(1) - _JITTER[0]), 0, na).astype(np.int64)
    a1 = np.clip(np.floor(pa.max(1) - _JITTER[0]) + 1, 0, na).astype(np.int64)
    b0 = np.clip(np.ceil(pb.min(1) - _JITTER[1]), 0, nb).astype(np.int64)
    b1 = np.clip(np.floor(pb.max(1) - _JITTER[1]) + 1, 0, nb).astype(np.int64)
    sa, sb = np.maximum(a1 - a0, 0), np.maximum(b1 - b0, 0)
    ncand = sa * sb
    keep = np.flatnonzero(ncand)
    if keep.size == 0:
        return counts.reshape(na, nb, nr + 1)
    cum = np.cumsum(ncand[keep])
    start = 0
    while start < keep.size:
        stop = int(np.searchsorted(cum, (cum[start - 1] if start else 0) + _CHUNK, side="right"))
        stop = max(stop, start + 1)
        t = keep[start:stop]
        n = ncand[t]
        rep = np.repeat(np.arange(t.size), n)
        off = np.arange(rep.size) - np.repeat(np.cumsum(n) - n, n)
        tt = t[rep]
        ia = a0[tt] + off // sb[tt]
        ib = b0[tt] + off % sb[tt]
        P = ia + _JITTER[0]
        Q = ib + _JITTER[1]
        Ax, Ay, Ar = pa[tt, 0], pb[tt, 0], pr[tt, 0]
        e1x, e1y, e1r = pa[tt, 1] - Ax, pb[tt, 1] - Ay, pr[tt, 1] - Ar
        e2x, e2y, e2r = pa[tt, 2] - Ax, pb[tt, 2] - Ay, pr[tt, 2] - Ar
        det = e1x * e2y - e1y * e2x
        qx, qy = P - Ax, Q - Ay
        with np.errstate(divide="ignore", invalid="ignore"):
            u = (qx * e2y - qy * e2x) / det
            v = (e1x * qy - e1y * qx) / det
        hit = (det != 0) & (u >= 0) & (v >= 0) & (u + v <= 1)
        r = Ar[hit] + u[hit] * e1r[hit] + v[hit] * e2r[hit]
        idx = np.clip(np.ceil(r), 0, nr).astype(np.int64)
        flat = (ia[hit] * nb + ib[hit]) * (nr + 1) + idx
        counts += np.bincount(flat, minlength=counts.size).astype(np.uint8)
        start = stop
    return counts.reshape(na, nb, nr + 1)


def ray_counts(vertices: np.ndarray, faces: np.ndarray, shape: tuple[int, int, int], origin, dx: float,
               axis: int = 2, backend: str = "auto") -> tuple[np.ndarray, np.ndarray]:
    """Número de cruces de la malla antes del centro de cada celda, con rayos a lo largo de ``axis``.

    ``vertices`` (n, 3) en las coordenadas (x, y, z) de una malla ``shape =
    (nz, ny, nx)`` con el centro de la celda ``[0, 0, 0]`` en ``origin`` y paso
    ``dx``; ``axis``: 2 = rayos en x, 1 = en y, 0 = en z. Devuelve
    ``(cuenta acumulada uint8 (módulo 256) con forma shape, total de cruces por columna)``;
    el total tiene la forma de ``shape`` sin el eje del rayo.
    """
    v = (np.asarray(vertices, np.float64) - np.asarray(origin, np.float64)) / dx  # (x, y, z) en celdas
    nz, ny, nx = shape
    # columnas (a, b) = los dos ejes restantes en el orden del array, rayo al final
    order = {2: ((2, 1), (nz, ny, nx)), 1: ((2, 0), (nz, nx, ny)), 0: ((1, 0), (ny, nx, nz))}[axis]
    (ca, cb), (na, nb, nr) = order
    cr = 2 - axis
    tri = v[np.asarray(faces)][:, :, [ca, cb, cr]]
    if resolve_backend(backend) == "numba":
        from ._numba_voxel import crossings
        counts = crossings(np.ascontiguousarray(tri), na, nb, nr, _JITTER[0], _JITTER[1])
    else:
        counts = _crossings_numpy(tri, na, nb, nr)
    total = counts.sum(axis=2, dtype=np.int32)
    acc = np.cumsum(counts[:, :, :nr], axis=2, dtype=np.uint8)
    if axis == 1:
        acc = acc.transpose(0, 2, 1)
    elif axis == 0:
        acc = acc.transpose(2, 0, 1)
    return acc, total


def inside_mask(vertices, faces, shape, origin, dx, backend: str = "auto", modulo: int = 2,
                inner: tuple[int, ...] = (1,)) -> np.ndarray:
    """Celdas dentro de la malla cerrada (paridad de cruces, con voto en 3 ejes si hay agujeros).

    ``modulo`` / ``inner``: una celda está dentro si ``cruces % modulo`` está en
    ``inner``. Paridad: ``modulo=2, inner=(1,)``. Para una cáscara de dos
    superficies anidadas (la piel de BodyParts3D: exterior e interior), el
    interior del cuerpo entero es ``modulo=4, inner=(1, 2, 3)``.
    """
    lut = np.zeros(256, bool)
    lut[[k for k in range(256) if k % modulo in inner]] = True
    acc, total = ray_counts(vertices, faces, shape, origin, dx, 2, backend)
    res = lut[acc]
    bad = (total % modulo) != 0
    if not bad.any():
        return res
    votes = np.zeros(shape, np.int8)
    valid = np.zeros(shape, np.int8)
    ok = ~bad[:, :, None]
    votes += (res & ok)
    valid += ok
    for axis, expand in ((1, lambda b: b[:, None, :]), (0, lambda b: b[None, :, :])):
        acc_a, tot_a = ray_counts(vertices, faces, shape, origin, dx, axis, backend)
        ok_a = expand((tot_a % modulo) == 0)
        votes += lut[acc_a] & ok_a
        valid += ok_a
    out = 2 * votes >= np.maximum(valid, 1)
    out &= valid > 0
    out |= (valid == 0) & res
    return out


# --------------------------------------------------------------------------
# Transformada de distancia
# --------------------------------------------------------------------------
_BIG = 1e20


def _edt_lines_numpy(f: np.ndarray) -> np.ndarray:
    """Transformada de distancia al cuadrado 1D (Felzenszwalb) de cada fila de ``f`` (L, n)."""
    L, n = f.shape
    rows = np.arange(L)
    v = np.zeros((L, n), np.int64)
    z = np.empty((L, n + 1))
    z[:, 0] = -np.inf
    z[:, 1] = np.inf
    k = np.zeros(L, np.int64)
    q2 = np.arange(n, dtype=np.float64) ** 2
    for q in range(1, n):
        fq = f[:, q] + q2[q]
        while True:
            vk = v[rows, k]
            s = (fq - (f[rows, vk] + q2[vk])) / (2.0 * (q - vk))
            pop = s <= z[rows, k]
            if not pop.any():
                break
            k[pop] -= 1
        k += 1
        v[rows, k] = q
        z[rows, k] = s
        z[rows, k + 1] = np.inf
    d = np.empty_like(f)
    k[:] = 0
    for q in range(n):
        while True:
            adv = z[rows, k + 1] < q
            if not adv.any():
                break
            k[adv] += 1
        vk = v[rows, k]
        d[:, q] = (q - vk) ** 2 + f[rows, vk]
    return d


def distance_inside(mask: np.ndarray, dx: float = 1.0, backend: str = "auto", offset: float = 0.0) -> np.ndarray:
    """Distancia euclídea exacta (metros, float32) de cada celda ``True`` al centro de la celda ``False`` más cercana.

    Menos ``offset·dx`` (para estimar la distancia a la superficie, que está
    entre centros). Las celdas ``False`` valen ``-offset·dx``. Si no hay
    ninguna ``False``, el resultado es enorme (~1e10·dx).
    """
    mask = np.ascontiguousarray(mask, dtype=bool)
    if resolve_backend(backend) == "numba" and mask.ndim == 3:
        from ._numba_voxel import mask_to_distance
        return mask_to_distance(mask, float(dx), float(offset))
    f = np.where(mask, _BIG, 0.0)
    for ax in range(f.ndim):
        moved = np.moveaxis(f, ax, -1)
        shp = moved.shape
        out = _edt_lines_numpy(np.ascontiguousarray(moved.reshape(-1, shp[-1])))
        f = np.moveaxis(out.reshape(shp), -1, ax)
    return (np.sqrt(np.minimum(f, _BIG)) * dx - offset * dx).astype(np.float32)


# --------------------------------------------------------------------------
# Decimado
# --------------------------------------------------------------------------
def cluster_decimate(vertices: np.ndarray, faces: np.ndarray, cell: float) -> tuple[np.ndarray, np.ndarray]:
    """Decimado por agrupación de vértices en celdas de lado ``cell`` (mismas unidades que ``vertices``)."""
    v = np.asarray(vertices, np.float64)
    key = np.floor((v - v.min(0)) / cell).astype(np.int64)
    k = (key[:, 0] * 1_000_003 + key[:, 1]) * 1_000_033 + key[:, 2]
    uniq, inv = np.unique(k, return_inverse=True)
    inv = inv.ravel()
    cnt = np.bincount(inv, minlength=uniq.size).astype(np.float64)
    nv = np.stack([np.bincount(inv, v[:, c], uniq.size) / cnt for c in range(3)], axis=1)
    f = inv[np.asarray(faces)]
    good = (f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])
    f = f[good]
    if f.size:
        fs = np.sort(f, axis=1)
        _, first = np.unique(fs, axis=0, return_index=True)
        f = f[np.sort(first)]
    used = np.unique(f)
    remap = np.full(uniq.size, -1, np.int64)
    remap[used] = np.arange(used.size)
    return nv[used].astype(np.float32), remap[f].astype(np.int32)


def connected_components(n_vertices: int, faces: np.ndarray) -> np.ndarray:
    """Componente conexa (etiqueta = menor índice de vértice) de cada vértice, propagando mínimos por las caras."""
    faces = np.asarray(faces)
    lab = np.arange(n_vertices)
    while True:
        m = np.minimum(np.minimum(lab[faces[:, 0]], lab[faces[:, 1]]), lab[faces[:, 2]])
        new = lab.copy()
        for k in range(3):
            np.minimum.at(new, faces[:, k], m)
        new = new[new]
        if np.array_equal(new, lab):
            return lab
        lab = new


def largest_component(vertices: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """La componente conexa de mayor volumen (con signo) de la malla, con sus vértices renumerados."""
    lab = connected_components(len(vertices), faces)
    flab = lab[np.asarray(faces)[:, 0]]
    best, best_vol = None, -np.inf
    for c in np.unique(flab):
        vol = mesh_volume(vertices, faces[flab == c])
        if vol > best_vol:
            best, best_vol = c, vol
    f = np.asarray(faces)[flab == best]
    used, inv = np.unique(f, return_inverse=True)
    return np.asarray(vertices)[used], inv.reshape(f.shape).astype(np.int32)


def mesh_volume(vertices: np.ndarray, faces: np.ndarray) -> float:
    """Volumen con signo de una malla cerrada (teorema de la divergencia)."""
    t = np.asarray(vertices, np.float64)[np.asarray(faces)]
    return float(np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])).sum() / 6.0)


__all__ = ["resolve_backend", "ray_counts", "inside_mask", "distance_inside", "cluster_decimate", "mesh_volume",
           "connected_components", "largest_component"]
