"""Elementos finitos en 2D: triángulos que siguen el contorno del cuerpo y modelo completo de electrodo.

Segunda forma de resolver ``div(sigma* grad(phi)) = 0``, además de las diferencias finitas de ``quasistatic``. Allí el
contorno es una escalera de píxeles y cada electrodo son celdas enteras; aquí los nodos del borde se llevan al contorno
y cada electrodo cubre exactamente su anchura. Sólo NumPy: el sistema se resuelve de forma directa, por bloques
tridiagonales (un bloque por cada fila de la red de la que sale la malla).

La malla sale de una red de triángulos equiláteros: los nodos cercanos al contorno se mueven hasta él y los triángulos
que lo cruzan se recortan (una versión en dos dimensiones de *isosurface stuffing*, Labelle y Shewchuk, 2007).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from ..phantoms.phantom import Phantom
from .quasistatic import Sensitivity, admittivity, adjacent_protocol, tissue_mask

# Un nodo a menos de esta fracción de arista del contorno se mueve hasta él: así no quedan triángulos diminutos
SNAP = 0.3
# Puntos de cada triángulo (coordenadas baricéntricas) en los que se mira qué tejido hay
SAMPLES = np.array([[4, 1, 1], [1, 4, 1], [1, 1, 4], [3, 3, 0], [0, 3, 3], [3, 0, 3], [2, 2, 2]]) / 6.0


@dataclass
class TriangleMesh:
    nodes: np.ndarray  # (n, 2): x, z (m)
    triangles: np.ndarray  # (m, 3): índices de nodo, todos con el mismo sentido de giro
    row: np.ndarray  # (n,) fila de la red de cada nodo, creciente; un triángulo sólo une filas vecinas

    def shape(self) -> tuple[np.ndarray, np.ndarray]:
        """Gradiente de las tres funciones de forma de cada triángulo ``(m, 3, 2)`` y su área ``(m,)``."""
        p = self.nodes[self.triangles]
        opposite = np.roll(p, -2, axis=1) - np.roll(p, -1, axis=1)  # la arista frente a cada vértice
        area = 0.5 * _cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
        normal = np.stack([-opposite[:, :, 1], opposite[:, :, 0]], axis=-1)
        return normal / (2.0 * area[:, None, None]), area

    def centroids(self) -> np.ndarray:
        return self.nodes[self.triangles].mean(axis=1)

    def outline(self) -> np.ndarray:
        """Nodos del contorno exterior, en orden (un ciclo, sin repetir el primero)."""
        edges = np.concatenate([self.triangles[:, [a, b]] for a, b in ((0, 1), (1, 2), (2, 0))])
        key = np.sort(edges, axis=1)
        _, first, count = np.unique(key, axis=0, return_index=True, return_counts=True)
        follow: dict[int, list[int]] = {}
        for a, b in edges[first[count == 1]]:
            follow.setdefault(int(a), []).append(int(b))
        loops = []
        while follow:
            start = node = next(iter(follow))
            loop = []
            while node in follow:
                after = follow[node].pop()
                if not follow[node]:
                    del follow[node]
                loop.append(node)
                node = after
                if node == start:
                    break
            loops.append(np.array(loop))
        return max(loops, key=lambda nodes: abs(_loop_area(self.nodes[nodes])))


def _cross(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _loop_area(points: np.ndarray) -> float:
    return 0.5 * float(np.sum(_cross(points, np.roll(points, -1, axis=0))))


def mesh_level(level: Callable[[np.ndarray, np.ndarray], np.ndarray], x_range: tuple[float, float],
               z_range: tuple[float, float], h: float) -> TriangleMesh:
    """Malla de la región ``level(x, z) < 0`` dentro del rectángulo dado, con triángulos de lado ``h``."""
    dz = h * np.sqrt(3.0) / 2.0
    x0, z0 = x_range[0] - 2.0 * h, z_range[0] - 2.0 * dz
    nx = int(np.ceil((x_range[1] - x0) / h)) + 3
    nz = int(np.ceil((z_range[1] - z0) / dz)) + 3
    j, i = np.mgrid[0:nz, 0:nx]
    points = np.stack([x0 + i * h + (j % 2) * h / 2.0, z0 + j * dz], axis=-1).reshape(-1, 2)
    rows = j.ravel()

    index = np.arange(nz * nx).reshape(nz, nx)
    a, a1 = index[:-1, :-1], index[:-1, 1:]  # fila de abajo y la siguiente
    b, b1 = index[1:, :-1], index[1:, 1:]
    even = (np.arange(nz - 1) % 2 == 0)[:, None]  # en las filas pares la de arriba va corrida media arista
    first = np.stack([a, a1, np.where(even, b, b1)], axis=-1)
    second = np.stack([np.where(even, a1, a), b1, b], axis=-1)
    triangles = np.concatenate([first.reshape(-1, 3), second.reshape(-1, 3)])

    def inside_rectangle(x, z):
        return np.maximum.reduce([level(x, z), x_range[0] - x, x - x_range[1], z_range[0] - z, z - z_range[1]])

    phi = np.asarray(inside_rectangle(points[:, 0], points[:, 1]), dtype=float)
    points, phi = _snap(points, phi, triangles)
    points, rows, triangles = _clip(points, rows, phi, triangles)
    p = points[triangles]
    area = 0.5 * _cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    triangles = np.where(area[:, None] < 0, triangles[:, ::-1], triangles)
    triangles = triangles[np.abs(area) > 1e-6 * h * h]
    return _compact(points, rows, _largest_piece(triangles, len(points)))


def _snap(points: np.ndarray, phi: np.ndarray, triangles: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Lleva al contorno los nodos que quedan muy cerca de él, cada uno por su cruce más corto."""
    edges = np.unique(np.sort(np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]]),
                              axis=1), axis=0)
    a, b = edges[phi[edges[:, 0]] * phi[edges[:, 1]] < 0].T
    a, b = np.concatenate([a, b]), np.concatenate([b, a])  # cada arista vista desde sus dos extremos
    t = phi[a] / (phi[a] - phi[b])
    near = t < SNAP
    a, b, t = a[near], b[near], t[near]
    target = points[a] + t[:, None] * (points[b] - points[a])
    order = np.argsort(np.linalg.norm(target - points[a], axis=1), kind="stable")
    _, first = np.unique(a[order], return_index=True)
    chosen = order[first]
    points, phi = points.copy(), phi.copy()
    points[a[chosen]] = target[chosen]
    phi[a[chosen]] = 0.0
    return points, phi


def _clip(points: np.ndarray, rows: np.ndarray, phi: np.ndarray,
          triangles: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Se queda con la parte de cada triángulo donde ``phi < 0``."""
    values = phi[triangles]
    whole = (values <= 0).all(axis=1) & (values < 0).any(axis=1)
    crossing = (values < 0).any(axis=1) & (values > 0).any(axis=1)
    extra: list[np.ndarray] = []
    extra_rows: list[int] = []
    on_edge: dict[tuple[int, int], int] = {}

    def cut(p: int, q: int) -> int:
        key = (p, q) if p < q else (q, p)
        if key not in on_edge:
            t = phi[p] / (phi[p] - phi[q])
            on_edge[key] = len(points) + len(extra)
            extra.append(points[p] + t * (points[q] - points[p]))
            extra_rows.append(int(rows[p if phi[p] < 0 else q]))
        return on_edge[key]

    pieces = []
    for triangle in triangles[crossing]:
        polygon = []
        for k in range(3):
            p, q = int(triangle[k]), int(triangle[(k + 1) % 3])
            if phi[p] <= 0:
                polygon.append(p)
            if phi[p] * phi[q] < 0:
                polygon.append(cut(p, q))
        if len(polygon) == 3:
            pieces.append(polygon)
            continue
        where = [points[n] if n < len(points) else extra[n - len(points)] for n in polygon]
        if np.linalg.norm(where[2] - where[0]) <= np.linalg.norm(where[3] - where[1]):
            pieces += [polygon[:3], [polygon[0], polygon[2], polygon[3]]]
        else:
            pieces += [polygon[1:], [polygon[0], polygon[1], polygon[3]]]
    if extra:
        points = np.concatenate([points, np.array(extra)])
        rows = np.concatenate([rows, np.array(extra_rows)])
    kept = [triangles[whole]] + ([np.array(pieces)] if pieces else [])
    return points, rows, np.concatenate(kept)


def _largest_piece(triangles: np.ndarray, n: int) -> np.ndarray:
    """Los triángulos del trozo mayor: un trozo suelto sin electrodos dejaría el sistema sin solución única."""
    if not len(triangles):
        raise ValueError("no hay nada que mallar: el cuerpo no tiene tejido o es más fino que la malla")
    label = np.arange(n)
    while True:
        low = label[triangles].min(axis=1)
        before = label.copy()
        np.minimum.at(label, triangles.ravel(), np.repeat(low, 3))
        label = label[label]
        if np.array_equal(before, label):
            break
    names, count = np.unique(label[triangles[:, 0]], return_counts=True)
    return triangles[label[triangles[:, 0]] == names[np.argmax(count)]]


def _compact(points: np.ndarray, rows: np.ndarray, triangles: np.ndarray) -> TriangleMesh:
    used = np.unique(triangles)
    order = used[np.lexsort((points[used, 0], rows[used]))]
    number = np.full(len(points), -1)
    number[order] = np.arange(order.size)
    _, row = np.unique(rows[order], return_inverse=True)
    return TriangleMesh(points[order], number[triangles], row)


def _smoothed(mask: np.ndarray, sigma: float = 1.0) -> np.ndarray:
    """La máscara desenfocada (gaussiana de ``sigma`` píxeles), con el borde prolongado."""
    reach = int(np.ceil(3.0 * sigma))
    kernel = np.exp(-0.5 * (np.arange(-reach, reach + 1) / sigma) ** 2)
    kernel /= kernel.sum()
    out = mask.astype(float)
    for axis in (0, 1):
        padded = np.pad(out, [(reach, reach) if k == axis else (0, 0) for k in (0, 1)], mode="edge")
        out = sum(w * np.take(padded, np.arange(out.shape[axis]) + k, axis=axis) for k, w in enumerate(kernel))
    return out


def mesh_phantom(phantom: Phantom, h: float) -> TriangleMesh:
    """Malla del tejido de un corte, con el contorno suavizado (la escalera de píxeles no es la piel)."""
    g = phantom.grid
    smooth = _smoothed(tissue_mask(phantom))

    def level(x, z):
        u = np.clip((x - g.x0) / g.dx, 0, g.nx - 1)
        v = np.clip((z - g.z0) / g.dx, 0, g.nz - 1)
        i, j = np.minimum(u.astype(int), g.nx - 2), np.minimum(v.astype(int), g.nz - 2)
        u, v = u - i, v - j
        value = ((1 - v) * ((1 - u) * smooth[j, i] + u * smooth[j, i + 1])
                 + v * ((1 - u) * smooth[j + 1, i] + u * smooth[j + 1, i + 1]))
        return 0.5 - value

    half = g.dx / 2.0
    return mesh_level(level, (g.x0 - half, g.x0 + (g.nx - 0.5) * g.dx), (g.z0 - half, g.z0 + (g.nz - 0.5) * g.dx), h)


def triangle_admittivity(mesh: TriangleMesh, phantom: Phantom, f: float) -> np.ndarray:
    """La admitividad (S/m) de cada triángulo: la media geométrica de la de los píxeles que hay en siete de sus
    puntos. Con un punto solo, una capa fina como la piel queda al azar."""
    g = phantom.grid
    tissue = tissue_mask(phantom)
    values = np.where(tissue, phantom.property_map(lambda k: admittivity(k, f), dtype=complex, physics="dielectric"), 0)
    # El contorno suavizado puede pasar por fuera de la escalera: esos puntos toman el tejido de al lado
    values, tissue = np.pad(values, 5), np.pad(tissue, 5)  # el margen evita que ``roll`` traiga el otro borde
    for _ in range(4):
        for axis, step in ((0, 1), (0, -1), (1, 1), (1, -1)):
            moved, known = np.roll(values, step, axis), np.roll(tissue, step, axis)
            fill = ~tissue & known
            values[fill], tissue = moved[fill], tissue | fill
    values = values[5:-5, 5:-5]
    points = np.einsum("sk,mkd->msd", SAMPLES, mesh.nodes[mesh.triangles])
    i = np.clip(np.round((points[..., 0] - g.x0) / g.dx).astype(int), 0, g.nx - 1)
    j = np.clip(np.round((points[..., 1] - g.z0) / g.dx).astype(int), 0, g.nz - 1)
    return np.exp(np.log(values[j, i]).mean(axis=1))


# --------------------------------------------------------------------------
# Electrodos
# --------------------------------------------------------------------------
@dataclass
class BoundaryElectrodes:
    """Cada electrodo, como trozos de aristas del contorno: nodos de la arista y tramo ``[t0, t1]`` que cubre."""

    edges: list[np.ndarray]  # (k, 2) por electrodo
    spans: list[np.ndarray]  # (k, 2) por electrodo, en fracciones de la arista
    lengths: list[np.ndarray]  # (k,) longitud entera de cada arista (m)
    centers: np.ndarray  # (n, 2)

    def __len__(self) -> int:
        return len(self.edges)

    def load(self, k: int, n_nodes: int) -> tuple[np.ndarray, float]:
        """``integral de N_i ds`` del electrodo ``k`` sobre cada nodo, y su anchura (m)."""
        t0, t1 = self.spans[k].T
        second = self.lengths[k] * (t1**2 - t0**2) / 2.0
        width = self.lengths[k] * (t1 - t0)
        out = np.zeros(n_nodes)
        np.add.at(out, self.edges[k][:, 0], width - second)
        np.add.at(out, self.edges[k][:, 1], second)
        return out, float(width.sum())

    def mass(self, k: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``integral de N_i N_j ds`` del electrodo ``k``, como tripletas ``(filas, columnas, valores)``."""
        t0, t1 = self.spans[k].T
        length = self.lengths[k]
        aa = length * ((1 - t0) ** 3 - (1 - t1) ** 3) / 3.0
        bb = length * (t1**3 - t0**3) / 3.0
        ab = length * ((t1**2 - t0**2) / 2.0 - (t1**3 - t0**3) / 3.0)
        a, b = self.edges[k].T
        return (np.concatenate([a, b, a, b]), np.concatenate([a, b, b, a]), np.concatenate([aa, bb, ab, ab]))


def _place(mesh: TriangleMesh, loop: np.ndarray, positions: list[float], width: float) -> BoundaryElectrodes:
    """Electrodos de anchura ``width`` centrados en las posiciones (m de contorno) dadas."""
    points = mesh.nodes[loop]
    steps = np.linalg.norm(np.roll(points, -1, axis=0) - points, axis=1)
    start = np.concatenate([[0.0], np.cumsum(steps)])[:-1]
    around = float(steps.sum())
    edges, spans, lengths, centers = [], [], [], []
    ordered = sorted(positions)
    if len(positions) * width >= around or any((b - a) % around < width
                                               for a, b in zip(ordered, ordered[1:] + ordered[:1])):
        raise ValueError("los electrodos se tocan: ponga menos o más estrechos")
    following = np.roll(loop, -1)
    for center in positions:
        low = center - width / 2.0
        offset = (start - low) % around  # dónde empieza cada arista, contando desde el principio del electrodo
        offset = np.where(offset > around - steps, offset - around, offset)
        t0 = np.clip(-offset / steps, 0.0, 1.0)
        t1 = np.clip((width - offset) / steps, 0.0, 1.0)
        used = t1 - t0 > 1e-12
        edges.append(np.stack([loop[used], following[used]], axis=1))
        spans.append(np.stack([t0[used], t1[used]], axis=1))
        lengths.append(steps[used])
        k = int(np.searchsorted(start, center % around, side="right") - 1)
        frac = (center % around - start[k]) / steps[k]
        centers.append(points[k] + frac * (points[(k + 1) % len(points)] - points[k]))
    return BoundaryElectrodes(edges, spans, lengths, np.array(centers))


def _crossings(value: np.ndarray, steps: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Posiciones (m de contorno) donde ``value``, dado en los nodos, cambia de signo, y en qué arista."""
    after = np.roll(value, -1)
    start = np.concatenate([[0.0], np.cumsum(steps)])[:-1]
    hit = (value * after < 0) | (value == 0)
    t = np.divide(value, value - after, out=np.zeros_like(value), where=value != after)
    return (start + t * steps)[hit], np.flatnonzero(hit)


def ring_arcs(mesh: TriangleMesh, n: int, width: float, start_deg: float = 0.0) -> BoundaryElectrodes:
    """``n`` electrodos en anillo, repartidos por ángulo desde el centroide como ``ring_electrodes``."""
    loop = mesh.outline()
    points = mesh.nodes[loop]
    steps = np.linalg.norm(np.roll(points, -1, axis=0) - points, axis=1)
    centre = (mesh.centroids() * mesh.shape()[1][:, None]).sum(axis=0) / mesh.shape()[1].sum()
    theta = np.arctan2(points[:, 0] - centre[0], -(points[:, 1] - centre[1]))
    radius = np.linalg.norm(points - centre, axis=1)
    positions = []
    for k in range(n):
        away = (theta - np.radians(start_deg) - 2.0 * np.pi * k / n + np.pi) % (2.0 * np.pi) - np.pi
        where, edge = _crossings(away, steps)
        real = np.abs(away[edge]) < np.pi / 2.0  # el salto de +pi a -pi no es un cruce
        positions.append(float(where[real][np.argmax(radius[edge[real]])]))
    return _place(mesh, loop, positions, width)


def surface_arcs(mesh: TriangleMesh, n: int, width: float, margin: float | None = None) -> BoundaryElectrodes:
    """``n`` electrodos en la superficie superior de un corte longitudinal, como ``surface_electrodes``."""
    loop = mesh.outline()
    points = mesh.nodes[loop]
    steps = np.linalg.norm(np.roll(points, -1, axis=0) - points, axis=1)
    margin = width / 2.0 if margin is None else margin
    positions = []
    for xc in np.linspace(points[:, 0].min() + margin, points[:, 0].max() - margin, n):
        where, edge = _crossings(points[:, 0] - xc, steps)
        positions.append(float(where[np.argmin(points[edge, 1])]))
    return _place(mesh, loop, positions, width)


# --------------------------------------------------------------------------
# Sistema por bloques tridiagonales
# --------------------------------------------------------------------------
class BlockTridiagonal:
    """Factoriza una matriz simétrica (no hermítica) que sólo une bloques vecinos, dada por sus tripletas."""

    def __init__(self, row: np.ndarray, i: np.ndarray, j: np.ndarray, values: np.ndarray):
        self.sizes = np.bincount(row)
        self.offset = np.concatenate([[0], np.cumsum(self.sizes)])
        local = np.arange(row.size) - self.offset[row]
        bi, bj = row[i], row[j]
        if np.any(np.abs(bi - bj) > 1):
            raise ValueError("la matriz une filas que no son vecinas")
        self._inverse, self._coupling = [], []
        for b, size in enumerate(self.sizes):
            diagonal = np.zeros((size, size), dtype=complex)
            here = (bi == b) & (bj == b)
            np.add.at(diagonal, (local[i[here]], local[j[here]]), values[here])
            if b:
                below = np.zeros((size, self.sizes[b - 1]), dtype=complex)
                there = (bi == b) & (bj == b - 1)
                np.add.at(below, (local[i[there]], local[j[there]]), values[there])
                coupling = self._inverse[-1] @ below.T
                diagonal -= below @ coupling
                self._coupling.append(coupling)
            self._inverse.append(np.linalg.inv(diagonal))

    def solve(self, rhs: np.ndarray) -> np.ndarray:
        """``rhs`` de forma ``(n, k)``."""
        parts = [rhs[a:b].astype(complex) for a, b in zip(self.offset[:-1], self.offset[1:])]
        for b in range(1, len(parts)):
            parts[b] -= self._coupling[b - 1].T @ parts[b - 1]
        parts[-1] = self._inverse[-1] @ parts[-1]
        for b in range(len(parts) - 2, -1, -1):
            parts[b] = self._inverse[b] @ parts[b] - self._coupling[b] @ parts[b + 1]
        return np.concatenate(parts)


# --------------------------------------------------------------------------
# Problema directo y sensibilidad
# --------------------------------------------------------------------------
@dataclass
class FEMResult:
    mesh: TriangleMesh
    sigma: np.ndarray  # (m,) admitividad de cada triángulo (S/m)
    electrodes: BoundaryElectrodes
    current: float
    fields: np.ndarray  # (n_tramas, n_nodos) potencial de cada inyección (V)
    electrode_potentials: np.ndarray  # (n_tramas, n_electrodos)
    frames: np.ndarray
    meas: np.ndarray
    voltages: np.ndarray

    def gradient(self, field: np.ndarray) -> np.ndarray:
        """``grad phi`` en cada triángulo, ``(..., m, 2)``, de uno o varios campos ``(..., n_nodos)``."""
        shape, _ = self.mesh.shape()
        return np.einsum("...mk,mkd->...md", field[..., self.mesh.triangles], shape)

    def on_pixels(self, frame: int, x: np.ndarray, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Potencial (V) y módulo de la densidad de corriente (A/m²) de una inyección en los píxeles ``(z, x)``,
        con NaN fuera de la malla."""
        index, weights = _pixel_map(self.mesh, x, z)
        out = index < 0
        potential = (weights * self.fields[frame][self.mesh.triangles[index]]).sum(axis=2)
        flow = self.sigma[:, None] * self.gradient(self.fields[frame])
        density = np.sqrt((np.abs(flow) ** 2).sum(axis=1))[index]
        return np.where(out, np.nan, potential), np.where(out, np.nan, density)


def simulate_fem(mesh: TriangleMesh, sigma: np.ndarray, electrodes: BoundaryElectrodes, current: float = 1.0,
                 contact_impedance: float | complex | None = None) -> FEMResult:
    """Tensiones del patrón adyacente, como ``quasistatic.simulate_eit`` pero sobre la malla de triángulos.

    ``contact_impedance=None`` reparte la corriente de cada electrodo por igual a lo ancho; con un valor (ohm·m²) se
    usa el modelo completo de electrodo.
    """
    n, nodes = len(electrodes), len(mesh.nodes)
    shape, area = mesh.shape()
    stiffness = np.einsum("m,mad,mbd->mab", sigma * area, shape, shape)
    i = np.repeat(mesh.triangles, 3, axis=1).ravel()
    j = np.tile(mesh.triangles, (1, 3)).ravel()
    values = stiffness.ravel()
    loads = np.zeros((nodes, n))
    widths = np.zeros(n)
    for k in range(n):
        loads[:, k], widths[k] = electrodes.load(k, nodes)
    pattern = current * (np.eye(n) - np.roll(np.eye(n), 1, axis=1))  # entra por p y sale por p + 1
    if contact_impedance is None:
        # Neumann puro: el potencial sólo está definido salvo una constante, así que se ata el primer nodo
        i, j = np.append(i, 0), np.append(j, 0)
        values = np.append(values, np.abs(stiffness).max())
        spread = loads / widths
        psi = BlockTridiagonal(mesh.row, i, j, values).solve(spread)
        fields = pattern @ psi.T
        fields -= fields.mean(axis=1, keepdims=True)
        potentials = fields @ spread
    else:
        z = complex(contact_impedance)
        contact = [electrodes.mass(k) for k in range(n)]
        i = np.concatenate([i] + [c[0] for c in contact])
        j = np.concatenate([j] + [c[1] for c in contact])
        values = np.concatenate([values] + [c[2] / z for c in contact])
        psi = BlockTridiagonal(mesh.row, i, j, values).solve(loads / z)
        # Corriente que entra por k con la tensión 1 en l: la matriz de "tensión a corriente"
        smat = np.diag(widths / z) - (loads / z).T @ psi
        sreg = smat + np.abs(np.diag(smat)).mean() / n * np.ones((n, n))  # referencia: suma de tensiones nula
        potentials = np.linalg.solve(sreg, pattern.T).T
        fields = potentials @ psi.T
    frames, meas = adjacent_protocol(n)
    volts = potentials[frames, meas[:, 0]] - potentials[frames, meas[:, 1]]
    return FEMResult(mesh, sigma, electrodes, current, fields, potentials, frames, meas, volts)


def fem_sensitivity(result: FEMResult, phantom: Phantom, factor: int) -> Sensitivity:
    """El jacobiano de ``sensitivity_matrix`` sobre los mismos bloques de píxeles, a partir de la solución en
    elementos finitos: sirve tal cual para ``reconstruct_greit`` y ``reconstruct_difference``."""
    g = phantom.grid
    coarse = (-(-g.nz // factor), -(-g.nx // factor))
    c = result.mesh.centroids()
    i = np.clip(((c[:, 0] - g.x0) / g.dx + 0.5).astype(int) // factor, 0, coarse[1] - 1)
    j = np.clip(((c[:, 1] - g.z0) / g.dx + 0.5).astype(int) // factor, 0, coarse[0] - 1)
    active = np.zeros(coarse, dtype=bool)
    active[j, i] = True
    number = np.full(coarse, -1)
    number[active] = np.arange(active.sum())
    block = number[j, i]
    grad = result.gradient(result.fields)  # (n_tramas, m, 2)
    weight = result.sigma * result.mesh.shape()[1] / result.current  # el campo de la medida, con corriente unitaria
    matrix = np.zeros((result.frames.size, int(active.sum())), dtype=complex)
    for row, (p, q) in enumerate(zip(result.frames, result.meas[:, 0])):
        per_triangle = -weight * (grad[p] * grad[q]).sum(axis=1)
        matrix[row] = (np.bincount(block, per_triangle.real, minlength=matrix.shape[1])
                       + 1j * np.bincount(block, per_triangle.imag, minlength=matrix.shape[1]))
    return Sensitivity(matrix, coarse, factor, active)


def _pixel_map(mesh: TriangleMesh, x: np.ndarray, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """En qué triángulo cae cada píxel ``(z, x)`` (-1 fuera) y el peso de sus tres nodos allí, para pintar."""
    p = mesh.nodes[mesh.triangles]
    dx, dz = x[1] - x[0], z[1] - z[0]
    low_i = np.ceil((p[:, :, 0].min(axis=1) - x[0]) / dx - 1e-9).astype(int).clip(0, x.size)
    low_j = np.ceil((p[:, :, 1].min(axis=1) - z[0]) / dz - 1e-9).astype(int).clip(0, z.size)
    wide = (np.floor((p[:, :, 0].max(axis=1) - x[0]) / dx + 1e-9).astype(int).clip(-1, x.size - 1) - low_i + 1).clip(0)
    tall = (np.floor((p[:, :, 1].max(axis=1) - z[0]) / dz + 1e-9).astype(int).clip(-1, z.size - 1) - low_j + 1).clip(0)
    count = wide * tall
    tri = np.repeat(np.arange(len(p)), count)
    within = np.arange(count.sum()) - np.repeat(np.cumsum(count) - count, count)
    i = low_i[tri] + within % np.maximum(wide[tri], 1)
    j = low_j[tri] + within // np.maximum(wide[tri], 1)
    q = np.stack([x[i], z[j]], axis=1)
    corner = p[tri]
    total = _cross(corner[:, 1] - corner[:, 0], corner[:, 2] - corner[:, 0])
    weights = np.stack([_cross(corner[:, (k + 1) % 3] - q, corner[:, (k + 2) % 3] - q) / total for k in range(3)],
                       axis=1)
    hit = (weights >= -1e-9).all(axis=1)
    index = np.full((z.size, x.size), -1)
    out = np.zeros((z.size, x.size, 3))
    index[j[hit], i[hit]] = tri[hit]
    out[j[hit], i[hit]] = weights[hit]
    return index, out
