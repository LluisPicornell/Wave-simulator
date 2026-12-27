"""De mallas de triángulos a vóxeles, sólo con NumPy.

Hace falta para construir el cuerpo entero (``datasets.bodyparts3d``) y sirve para meter en un fantoma 3D cualquier
pieza que venga en un ``.obj``: una prótesis, un clavo, una placa.

``voxelize`` lanza un rayo a lo largo de x por el centro de cada fila de celdas y cuenta con signo las veces que
atraviesa la superficie (número de vueltas). Una celda está dentro si la cuenta no es cero, así que las superficies
que se solapan y las cavidades con la orientación invertida salen bien. Como sólo mira el centro de la celda, el
volumen no tiene sesgo: las capas más finas que una celda salen con agujeros, pero con la cantidad justa de material.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..core.grid3d import Grid3D

#: Desplazamiento de los rayos, en celdas, para que no pasen justo por un vértice o por una arista.
_JITTER = (0.00137, 0.00211)
#: Candidatos (triángulo, rayo) que se procesan a la vez: acota la memoria.
_CHUNK = 4_000_000


def read_obj(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """``(vértices, triángulos)`` de un ``.obj``; las caras de más de tres lados se parten en abanico."""
    vertices, faces = [], []
    with open(path, encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if line.startswith("v "):
                vertices.append([float(t) for t in line.split()[1:4]])
            elif line.startswith("f "):
                idx = [int(t.split("/")[0]) for t in line.split()[1:]]
                idx = [i - 1 if i > 0 else len(vertices) + i for i in idx]
                faces += [(idx[0], idx[k], idx[k + 1]) for k in range(1, len(idx) - 1)]
    if not faces:
        raise ValueError(f"{path} no tiene caras")
    return np.array(vertices, dtype=float), np.array(faces, dtype=np.int64)


def mesh_volume(vertices: np.ndarray, faces: np.ndarray) -> float:
    """Volumen encerrado por una malla cerrada (teorema de la divergencia)."""
    a, b, c = (vertices[faces[:, k]] for k in range(3))
    return abs(float(np.einsum("ij,ij->", a, np.cross(b, c)))) / 6.0


def _edge(py, pz, a, b, vertices):
    """Lado de la arista ``a-b`` en que cae cada punto, con el mismo redondeo en los dos triángulos que la comparten."""
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    ly, lz = vertices[lo, 1], vertices[lo, 2]
    side = (vertices[hi, 1] - ly) * (pz - lz) - (vertices[hi, 2] - lz) * (py - ly)
    return np.where(a < b, side, -side)


def ray_crossings(vertices: np.ndarray, faces: np.ndarray, grid: Grid3D) -> tuple[np.ndarray, np.ndarray, tuple]:
    """``(entradas, salidas, caja)``: veces que el rayo de cada fila entra y sale de la malla antes de cada celda.

    La caja ``(sz, sy, sx)`` es la que ocupa la malla dentro de ``grid``. Los arrays tienen una celda más que la caja en
    x, que recoge los cruces que quedan por debajo de ella.
    """
    # en unidades de celda, con el centro de la celda [k, j, i] en (i, j, k)
    v = (np.asarray(vertices, dtype=float) - (grid.x0, grid.y0, grid.z0)) / grid.dx
    size = np.array([grid.nx, grid.ny, grid.nz])
    lo = np.clip(np.ceil(v.min(axis=0)).astype(int) - 1, 0, size)
    hi = np.clip(np.floor(v.max(axis=0)).astype(int) + 2, lo, size)
    box = (slice(lo[2], hi[2]), slice(lo[1], hi[1]), slice(lo[0], hi[0]))
    nx, ny, nz = hi - lo
    enter, leave = np.zeros((2, nz, ny, nx + 1), dtype=np.int16)
    if min(nx, ny, nz) == 0:
        return enter, leave, box
    v = v - lo
    v[:, 1:] -= _JITTER
    tri = v[faces]
    first = np.clip(np.ceil(tri[:, :, 1:].min(axis=1)).astype(int), 0, [ny, nz])
    last = np.clip(np.floor(tri[:, :, 1:].max(axis=1)).astype(int) + 1, first, [ny, nz])
    width = last - first
    count = width[:, 0] * width[:, 1]
    order = np.nonzero(count)[0]
    splits = np.searchsorted(np.cumsum(count[order]), np.arange(_CHUNK, count.sum(), _CHUNK))
    for part in np.split(order, splits):
        t = np.repeat(part, count[part])
        k = np.arange(t.size) - np.repeat(np.cumsum(count[part]) - count[part], count[part])
        py = first[t, 0] + k % width[t, 0]
        pz = first[t, 1] + k // width[t, 0]
        a, b, c = faces[t].T
        wa, wb, wc = _edge(py, pz, b, c, v), _edge(py, pz, c, a, v), _edge(py, pz, a, b, v)
        inside = ((wa > 0) & (wb > 0) & (wc > 0)) | ((wa < 0) & (wb < 0) & (wc < 0))
        wa, wb, wc, py, pz, a, b, c = (q[inside] for q in (wa, wb, wc, py, pz, a, b, c))
        area = wa + wb + wc
        px = (wa * v[a, 0] + wb * v[b, 0] + wc * v[c, 0]) / area
        cell = np.clip(np.floor(px).astype(int) + 1, 0, nx)  # el cruce queda por debajo del centro de esta celda
        for sign, out in ((-1, enter), (1, leave)):
            hit = np.sign(area) == sign
            np.add.at(out, (pz[hit], py[hit], cell[hit]), 1)
    return enter, leave, box


def voxelize(vertices: np.ndarray, faces: np.ndarray, grid: Grid3D) -> tuple[np.ndarray, tuple[slice, slice, slice]]:
    """Celdas de ``grid`` dentro de la malla, como ``(máscara, (sz, sy, sx))`` de la caja que ocupa.

    ``vertices`` va en metros y en el orden ``(x, y, z)`` de la malla. ``labels[caja][máscara] = tejido`` la pinta.
    """
    enter, leave, box = ray_crossings(vertices, faces, grid)
    return np.cumsum(enter - leave, axis=2)[:, :, :-1] != 0, box


def surface_cells(vertices: np.ndarray, faces: np.ndarray, grid: Grid3D) -> np.ndarray:
    """Celdas que toca la superficie, sin agujeros por fina que sea la pieza: sirve para saber qué queda encerrado."""
    v = (np.asarray(vertices, dtype=float) - (grid.x0, grid.y0, grid.z0)) / grid.dx + 0.5
    tri = v[faces]
    longest = np.max([np.linalg.norm(tri[:, k] - tri[:, k - 1], axis=1) for k in range(3)], axis=0)
    out = np.zeros(grid.shape, dtype=bool)
    parts = np.maximum(np.ceil(longest / 0.4).astype(int), 1)  # muestras cada 0.4 celdas como mucho
    for n in np.unique(parts):
        i, j = np.nonzero(np.add.outer(np.arange(n + 1), np.arange(n + 1)) <= n)
        weights = np.stack([i, j, n - i - j], axis=1) / n
        for chunk in np.array_split(np.nonzero(parts == n)[0], 1 + np.count_nonzero(parts == n) * i.size // _CHUNK):
            p = np.floor(np.einsum("qk,tkd->tqd", weights, tri[chunk])).astype(int).reshape(-1, 3)
            p = p[np.all((p >= 0) & (p < (grid.nx, grid.ny, grid.nz)), axis=1)]
            out[p[:, 2], p[:, 1], p[:, 0]] = True
    return out
