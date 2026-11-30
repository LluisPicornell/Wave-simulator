"""Mallas sintéticas cerradas (esfera, cilindro con tapas) para validar la voxelización sin descargar el atlas."""

from __future__ import annotations

import numpy as np


def sphere_mesh(radius: float, center=(0.0, 0.0, 0.0), n_lat: int = 48, n_lon: int = 96):
    """Esfera UV cerrada (caras orientadas hacia fuera). Devuelve ``(vertices float64, faces int32)``."""
    th = np.linspace(0, np.pi, n_lat + 1)[1:-1]
    ph = np.linspace(0, 2 * np.pi, n_lon, endpoint=False)
    T, P = np.meshgrid(th, ph, indexing="ij")
    ring = np.stack([np.sin(T) * np.cos(P), np.sin(T) * np.sin(P), np.cos(T)], -1).reshape(-1, 3)
    v = np.vstack([[0, 0, 1], ring, [0, 0, -1]]) * radius + np.asarray(center, float)
    faces = []
    nr = n_lat - 1

    def idx(i, j):
        return 1 + i * n_lon + (j % n_lon)

    for j in range(n_lon):
        faces.append((0, idx(0, j), idx(0, j + 1)))
        faces.append((len(v) - 1, idx(nr - 1, j + 1), idx(nr - 1, j)))
    for i in range(nr - 1):
        for j in range(n_lon):
            a, b, c, d = idx(i, j), idx(i, j + 1), idx(i + 1, j), idx(i + 1, j + 1)
            faces += [(a, c, b), (b, c, d)]
    return v, np.asarray(faces, np.int32)


def cylinder_mesh(radius: float, p0, p1, n_seg: int = 96, n_len: int = 1):
    """Cilindro cerrado (con tapas) de eje ``p0 → p1``. Devuelve ``(vertices, faces)`` orientadas hacia fuera."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    ax = p1 - p0
    L = np.linalg.norm(ax)
    ax = ax / L
    tmp = np.array([1.0, 0, 0]) if abs(ax[0]) < 0.9 else np.array([0, 1.0, 0])
    u = np.cross(ax, tmp)
    u /= np.linalg.norm(u)
    w = np.cross(ax, u)
    ph = np.linspace(0, 2 * np.pi, n_seg, endpoint=False)
    circ = np.cos(ph)[:, None] * u + np.sin(ph)[:, None] * w
    rings = [p0 + t * (p1 - p0) + radius * circ for t in np.linspace(0, 1, n_len + 1)]
    v = np.vstack(rings + [p0[None], p1[None]])
    c0, c1 = len(v) - 2, len(v) - 1
    faces = []
    for r in range(n_len):
        for j in range(n_seg):
            a, b = r * n_seg + j, r * n_seg + (j + 1) % n_seg
            c, d = a + n_seg, b + n_seg
            faces += [(a, b, d), (a, d, c)]
    top = n_len * n_seg
    for j in range(n_seg):
        faces.append((c0, (j + 1) % n_seg, j))
        faces.append((c1, top + j, top + (j + 1) % n_seg))
    return v, np.asarray(faces, np.int32)


__all__ = ["sphere_mesh", "cylinder_mesh"]
