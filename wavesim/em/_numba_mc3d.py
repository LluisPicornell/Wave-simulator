"""Kernel del Monte Carlo de fotones 3D (``optics3d.simulate_mc3d``).

Un fotón cada vez, con recorrido de vóxeles por paredes (DDA, como MCX). Con Numba se compila; sin él, la misma
función corre como Python puro (válida pero ~100 veces más lenta: sólo para mallas y fotones diminutos). Los
convenios son los de ``_numba_mc.py`` (absorción continua con estimador de longitud de traza, Henyey-Greenstein,
ruleta rusa), pero con tres ejes, fuentes de posición y dirección arbitrarias y un exterior transitable.

Coordenadas locales: el origen es la esquina mínima de la malla, el vóxel ``[k, j, i]`` ocupa
``[i, i+1) dx`` en x, ``[j, j+1) dx`` en y y ``[k, k+1) dx`` en z. Los ejes de los vectores son (x, y, z).

Exterior: los vóxeles sin tejido y todo lo que queda fuera de la malla tienen el índice ``n_out`` y no dispersan
ni absorben. Un fotón de tejido que los alcanza sale (Fresnel: ``1 - R`` sale, ``R`` se refleja); uno lanzado
desde el exterior avanza hasta el tejido y allí se parte en reflexión especular (``acc[0]``) y transmitida; si
abandona la malla sin entrar en tejido se cuenta como perdido (``acc[1]``).
"""

from __future__ import annotations

import numpy as np

try:
    from numba import njit
except ImportError:  # sin Numba el kernel corre como Python puro
    def njit(*args, **kwargs):
        if len(args) == 1 and callable(args[0]):
            return args[0]
        return lambda f: f

WTH = 1e-4  # ruleta rusa por debajo de este peso (como MCML)
CHANCE = 0.1

SRC_TOP, SRC_PENCIL, SRC_GAUSS, SRC_PLANE, SRC_ISO = 0, 1, 2, 3, 4


@njit(cache=True)
def _fresnel(n1, n2, ci):
    """Reflectancia de Fresnel no polarizada y coseno transmitido (``ci`` = coseno de incidencia, >= 0)."""
    if n1 == n2:
        return 0.0, ci
    ci = max(ci, 1e-12)
    st = n1 / n2 * np.sqrt(max(1.0 - ci * ci, 0.0))
    if st >= 1.0:
        return 1.0, 0.0
    ct = np.sqrt(1.0 - st * st)
    rs = (n1 * ci - n2 * ct) / (n1 * ci + n2 * ct)
    rp = (n2 * ci - n1 * ct) / (n2 * ci + n1 * ct)
    return 0.5 * (rs * rs + rp * rp), ct


@njit(cache=True)
def run_batch3d(seed, nphot, mua, mus, gmap, nmap, tissue, dx, n_out, per, kind, cols, p0, d0, size,
                flu, ex_z, ex_y, ex_x, acc):
    """Lanza ``nphot`` fotones y acumula (float64, in situ) fluencia ``flu`` (suma de ``w l``) y exitancias.

    ``per``: periodicidad en (x, y) (int64 0/1). ``kind``: ``SRC_*``; ``cols`` (n, 3) = ``(k, j, i)`` de los
    vóxeles de entrada del haz ancho; ``p0``, ``d0``: punto y dirección unitaria; ``size``: sigma (gaussiana) o
    radio (plana). ``ex_z`` (2, ny, nx), ``ex_y`` (2, nz, nx), ``ex_x`` (2, nz, ny): peso que sale por la cara
    ``-`` (0) o ``+`` (1) del vóxel. ``acc[0]`` = especular, ``acc[1]`` = perdido fuera de la malla.
    """
    np.random.seed(seed)
    nz, ny, nx = mua.shape
    dims = np.array([nx, ny, nz], np.int64)
    box = dims * dx
    pos = np.zeros(3)
    u = np.zeros(3)
    c = np.zeros(3, np.int64)
    cn = np.zeros(3, np.int64)
    for _ in range(nphot):
        w = 1.0
        alive = True
        # ---- lanzamiento
        if kind == 0:
            m = int(np.random.random() * cols.shape[0])
            c[0], c[1], c[2] = cols[m, 2], cols[m, 1], cols[m, 0]
            pos[0] = (c[0] + np.random.random()) * dx
            pos[1] = (c[1] + np.random.random()) * dx
            pos[2] = c[2] * dx
            u[0], u[1], u[2] = 0.0, 0.0, 1.0
            rsp, _ct = _fresnel(n_out, nmap[c[2], c[1], c[0]], 1.0)
            acc[0] += rsp
            w = 1.0 - rsp
        elif kind == 4:
            for a in range(3):
                pos[a] = p0[a]
                c[a] = min(max(int(pos[a] / dx), 0), dims[a] - 1)
            uz = 2.0 * np.random.random() - 1.0
            ph = 2.0 * np.pi * np.random.random()
            s = np.sqrt(max(1.0 - uz * uz, 0.0))
            u[0], u[1], u[2] = s * np.cos(ph), s * np.sin(ph), uz
        else:
            for a in range(3):
                u[a] = d0[a]
                pos[a] = p0[a]
            if kind >= 2:
                # base ortonormal del plano perpendicular a la dirección
                if abs(u[2]) < 0.9:
                    a0, a1, a2 = 0.0, 0.0, 1.0
                else:
                    a0, a1, a2 = 1.0, 0.0, 0.0
                e1x = a1 * u[2] - a2 * u[1]
                e1y = a2 * u[0] - a0 * u[2]
                e1z = a0 * u[1] - a1 * u[0]
                nrm = np.sqrt(e1x * e1x + e1y * e1y + e1z * e1z)
                e1x, e1y, e1z = e1x / nrm, e1y / nrm, e1z / nrm
                e2x = u[1] * e1z - u[2] * e1y
                e2y = u[2] * e1x - u[0] * e1z
                e2z = u[0] * e1y - u[1] * e1x
                if kind == 2:
                    r1 = size * np.random.randn()
                    r2 = size * np.random.randn()
                else:
                    rr = size * np.sqrt(np.random.random())
                    ph = 2.0 * np.pi * np.random.random()
                    r1, r2 = rr * np.cos(ph), rr * np.sin(ph)
                pos[0] += r1 * e1x + r2 * e2x
                pos[1] += r1 * e1y + r2 * e2y
                pos[2] += r1 * e1z + r2 * e2z
            for a in range(2):
                if per[a] == 1:
                    pos[a] = pos[a] % box[a]
            # entrada en la caja desde fuera (método de las losas); los ejes periódicos ya están dentro
            tmin = 0.0
            tmax = 1e300
            entry = -1
            miss = False
            for a in range(3):
                if u[a] == 0.0:
                    if pos[a] < 0.0 or pos[a] >= box[a]:
                        miss = True
                else:
                    t1 = (0.0 - pos[a]) / u[a]
                    t2 = (box[a] - pos[a]) / u[a]
                    tn = min(t1, t2)
                    tf = max(t1, t2)
                    if tn > tmin:
                        tmin = tn
                        entry = a
                    if tf < tmax:
                        tmax = tf
            if miss or tmin > tmax:
                acc[1] += 1.0
                continue
            for a in range(3):
                pos[a] += u[a] * tmin
                c[a] = min(max(int(pos[a] / dx), 0), dims[a] - 1)
            if entry >= 0:
                # vóxel virtual exterior justo antes de la cara de entrada: el bucle principal hace el Fresnel
                if u[entry] > 0.0:
                    pos[entry] = 0.0
                    c[entry] = -1
                else:
                    pos[entry] = box[entry]
                    c[entry] = dims[entry]
        tau = -np.log(1.0 - np.random.random())
        while alive:
            inb = (c[0] >= 0 and c[0] < nx and c[1] >= 0 and c[1] < ny and c[2] >= 0 and c[2] < nz)
            cur_t = inb and tissue[c[2], c[1], c[0]]
            ms = 0.0
            if cur_t:
                ms = mus[c[2], c[1], c[0]]
            s_ev = tau / ms if ms > 0.0 else 1e300
            dmin = 1e300
            ax = 0
            for a in range(3):
                if u[a] > 0.0:
                    da = ((c[a] + 1) * dx - pos[a]) / u[a]
                elif u[a] < 0.0:
                    da = (c[a] * dx - pos[a]) / u[a]
                else:
                    da = 1e300
                if da < dmin:
                    dmin = da
                    ax = a
            db = max(dmin, 0.0)
            hit = db < s_ev
            ell = db if hit else s_ev
            if cur_t:
                am = mua[c[2], c[1], c[0]] * ell
                if am > 1e-8:
                    f = -np.expm1(-am)
                    dw = w * f
                    trk = w * ell * f / am
                else:
                    dw = w * am
                    trk = w * ell * (1.0 - 0.5 * am)
                flu[c[2], c[1], c[0]] += trk
                w -= dw
            for a in range(3):
                pos[a] += u[a] * ell
            if not hit:
                # ---- dispersión Henyey-Greenstein
                g = gmap[c[2], c[1], c[0]]
                uu = np.random.random()
                if g == 0.0:
                    ct = 2.0 * uu - 1.0
                else:
                    q = (1.0 - g * g) / (1.0 - g + 2.0 * g * uu)
                    ct = (1.0 + g * g - q * q) / (2.0 * g)
                ct = min(max(ct, -1.0), 1.0)
                st = np.sqrt(1.0 - ct * ct)
                ph = 2.0 * np.pi * np.random.random()
                cp = np.cos(ph)
                sp = np.sin(ph)
                if abs(u[2]) > 0.99999:
                    sz = 1.0 if u[2] > 0.0 else -1.0
                    u[0], u[1], u[2] = st * cp, st * sp, sz * ct
                else:
                    tmp = np.sqrt(1.0 - u[2] * u[2])
                    nux = st * (u[0] * u[2] * cp - u[1] * sp) / tmp + u[0] * ct
                    nuy = st * (u[1] * u[2] * cp + u[0] * sp) / tmp + u[1] * ct
                    u[2] = -st * cp * tmp + u[2] * ct
                    u[0], u[1] = nux, nuy
                tau = -np.log(1.0 - np.random.random())
            else:
                tau -= ms * ell
                sgn = 1 if u[ax] > 0.0 else -1
                ci = abs(u[ax])
                pos[ax] = (c[ax] + 1) * dx if sgn > 0 else c[ax] * dx
                nc = c[ax] + sgn
                wrapped = False
                if ax < 2 and per[ax] == 1:
                    if nc < 0:
                        nc = dims[ax] - 1
                        wrapped = True
                    elif nc >= dims[ax]:
                        nc = 0
                        wrapped = True
                out_grid = nc < 0 or nc >= dims[ax]
                next_t = False
                if not out_grid:
                    for a in range(3):
                        cn[a] = c[a]
                    cn[ax] = nc
                    next_t = tissue[cn[2], cn[1], cn[0]]
                n1 = nmap[c[2], c[1], c[0]] if cur_t else n_out
                n2 = nmap[cn[2], cn[1], cn[0]] if next_t else n_out
                rf, ctr = _fresnel(n1, n2, ci)
                move = False
                if cur_t:
                    if not next_t:
                        we = w * (1.0 - rf)
                        side = 0 if sgn < 0 else 1
                        if ax == 2:
                            ex_z[side, c[1], c[0]] += we
                        elif ax == 1:
                            ex_y[side, c[2], c[0]] += we
                        else:
                            ex_x[side, c[2], c[1]] += we
                        w *= rf
                        u[ax] = -u[ax]
                    elif np.random.random() < rf:
                        u[ax] = -u[ax]
                    else:
                        move = True
                elif next_t:
                    acc[0] += w * rf
                    w *= 1.0 - rf
                    if rf >= 1.0:
                        alive = False
                    else:
                        move = True
                elif out_grid:
                    acc[1] += w
                    alive = False
                else:
                    move = True
                if move:
                    if n1 != n2:
                        r = n1 / n2
                        for a in range(3):
                            u[a] *= r
                        u[ax] = sgn * ctr
                    c[ax] = nc
                    if wrapped:
                        pos[ax] = 0.0 if nc == 0 else box[ax]
            if alive and w < WTH:
                if w <= 0.0:
                    alive = False
                elif np.random.random() < CHANCE:
                    w /= CHANCE
                else:
                    alive = False
