"""Haz cónico en la tarjeta gráfica (``backend="gpu"`` de ``conebeam``, ver ``core.gpu``).

Las mismas sumas que ``project_cone`` y ``backproject_cone`` de ``_numba_proj``, con las posiciones también en float32:
a mil celdas del borde el redondeo mueve una muestra una diezmilésima de celda.
"""

from __future__ import annotations

import numpy as np

from ..core.gpu import gpu

SOURCE = """
typedef __global const float *table;

// volume: (nz + 2, nt + 2, na + 2), con el borde ya sumado. ray: (z0, t0, dz, dt) de cada columna del detector
__kernel void project(table volume, int nz, int nt, int na, __global const float4 *ray, __global const float2 *rise,
                      table length, int samples, __global float *out, ulong offset) {
    const int v = get_global_id(0), u = get_global_id(1), nv = get_global_size(0);
    const float4 r = ray[u];
    const float2 climb = rise[u * nv + v];
    const ulong row = na + 2, slab = row * (nt + 2);
    // sólo las muestras que caen dentro del plano de giro
    float first = 0.0f, last = samples - 1;
    const float2 start = r.xy, move = r.zw, top = (float2)(nz + 1, nt + 1);
    for (int axis = 0; axis < 2; axis++) {
        const float a = axis ? start.y : start.x, d = axis ? move.y : move.x, size = axis ? top.y : top.x;
        if (d == 0.0f) {
            if (a < 0.0f || a >= size) last = -1.0f;
        } else {
            const float p = -a / d, q = (size - a) / d;
            first = fmax(first, fmin(p, q));
            last = fmin(last, fmax(p, q));
        }
    }
    float sum = 0.0f;
    for (int k = (int)ceil(first); k <= (int)floor(last); k++) {
        const float jf = clamp(start.x + k * move.x, 0.0f, top.x), tf = clamp(start.y + k * move.y, 0.0f, top.y);
        const float hf = clamp(climb.x + k * climb.y, 0.0f, (float)(na + 1));
        const int j = min((int)jf, nz), i = min((int)tf, nt), h = min((int)hf, na);
        const float fj = jf - j, fi = tf - i, fh = hf - h;
        const ulong c = j * slab + i * row + h;
        const float low = mix(mix(volume[c], volume[c + 1], fh), mix(volume[c + row], volume[c + row + 1], fh), fi);
        const float high = mix(mix(volume[c + slab], volume[c + slab + 1], fh),
                               mix(volume[c + slab + row], volume[c + slab + row + 1], fh), fi);
        sum += mix(low, high, fj);
    }
    out[offset + v * (ulong)get_global_size(1) + u] = sum * length[u * nv + v];
}

// view: (n_v, n_u), ya filtrada
__kernel void backproject(__global float *image, table view, int nu, int nv, float cosine, float sine, float dx,
                          float sid, float spacing) {
    const int h = get_global_id(0), i = get_global_id(1), j = get_global_id(2);
    const int na = get_global_size(0), nt = get_global_size(1), nz = get_global_size(2);
    const float t = (i - 0.5f * (nt - 1)) * dx, z = (j - 0.5f * (nz - 1)) * dx, height = (h - 0.5f * (na - 1)) * dx;
    const float magnify = sid / (sid + t * sine + z * cosine);
    const float col = (t * cosine - z * sine) * magnify / spacing + 0.5f * (nu - 1);
    const float row = magnify * height / spacing + 0.5f * (nv - 1);
    if (!(col >= 0.0f && col <= nu - 1 && row >= 0.0f && row <= nv - 1)) return;
    const int k = min((int)col, nu - 2), r = min((int)row, nv - 2);
    const ulong c = (ulong)r * nu + k;
    image[((ulong)j * nt + i) * na + h] += magnify * magnify * mix(
        mix(view[c], view[c + 1], col - k), mix(view[c + nu], view[c + nu + 1], col - k), row - r);
}
"""


class Projector:
    """Proyecta una y otra vez los mismos volúmenes, que se suben a la tarjeta una vez."""

    def __init__(self, padded: np.ndarray, n_u: int, n_v: int):
        self.gpu = gpu()
        self.kernel = self.gpu.build(SOURCE).project
        self.volumes = [self.gpu.upload(m.astype(np.float32)) for m in padded]
        self.inside = [np.int32(n - 2) for n in padded.shape[1:]]
        self.n_u, self.n_v = n_u, n_v
        self.out = self.gpu.zeros(len(padded) * n_u * n_v)

    def __call__(self, z0, t0, dz, dt, rise0, rise, length, n: int) -> np.ndarray:
        """``(n_mapas, n_v, n_u)`` de una vista; los argumentos, como en ``project_cone``."""
        up = self.gpu.upload
        ray = up(np.stack([z0, t0, dz, dt], axis=1).astype(np.float32))
        climb, scale = up(np.stack([rise0, rise], axis=2).astype(np.float32)), up(length.astype(np.float32))
        pixels = self.n_u * self.n_v
        for m, volume in enumerate(self.volumes):
            self.kernel(self.gpu.queue, (self.n_v, self.n_u), None, volume, *self.inside, ray, climb, scale,
                        np.int32(n), self.out, np.uint64(m * pixels))
        return self.gpu.read(self.out, np.empty((len(self.volumes), self.n_v, self.n_u), np.float32))


class Backprojector:
    """Acumula en la tarjeta las vistas filtradas."""

    def __init__(self, shape: tuple[int, int, int], n_u: int, n_v: int, dx: float, sid: float, spacing: float):
        self.gpu, self.shape = gpu(), shape
        self.kernel = self.gpu.build(SOURCE).backproject
        self.image = self.gpu.zeros(int(np.prod(shape)))
        self.view = self.gpu.zeros(n_u * n_v)
        self.size, self.lengths = (np.int32(n_u), np.int32(n_v)), [np.float32(v) for v in (dx, sid, spacing)]

    def add(self, view: np.ndarray, angle: float) -> None:
        """Suma la vista ``(n_v, n_u)`` tomada en ese ángulo (radianes)."""
        self.gpu.write(self.view, view.astype(np.float32))
        nz, nt, na = self.shape
        self.kernel(self.gpu.queue, (na, nt, nz), None, self.image, self.view, *self.size, np.float32(np.cos(angle)),
                    np.float32(np.sin(angle)), *self.lengths)
        self.gpu.queue.finish()  # una vista cada vez: la cola no crece y la tarjeta sigue atendiendo a la pantalla

    def result(self) -> np.ndarray:
        return self.gpu.read(self.image, np.empty(self.shape, np.float32))
