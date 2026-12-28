"""Núcleo Numba del estimador determinista de dispersión de primer orden (``xray_first_order``).

Sin números aleatorios: cada punto de dispersión de la sección da, por cada elemento del detector, la señal de los
fotones que dispersan una sola vez allí (Compton con ``S(x, Z)`` y Rayleigh) y llegan sin otra interacción. Las dos
trayectorias, de la fuente al punto y del punto al detector, se atenúan con la longitud que recorren en cada material
(``path_lengths``) y la energía con la que se recorre la segunda es la del fotón ya dispersado.

Geometría y convenios de la malla, del detector y de la normalización: los del Monte Carlo
(``_numba_xray.run_photons``) para que los dos sean comparables; ver ``xray_scatter._geometry_vector``.
"""

from __future__ import annotations

import numpy as np
from numba import njit

MEC2 = 510.99895
HC = 12.398419843


@njit(cache=True, nogil=True)
def _interp_uniform(arr, f):
    i = int(f)
    i = min(max(i, 0), arr.shape[0] - 2)
    w = f - i
    return arr[i] * (1.0 - w) + arr[i + 1] * w


@njit(cache=True, nogil=True)
def path_lengths(mat, scale, bx0, bz0, dx, x, z, tx, tz, out):
    """Suma en ``out[m]`` lo que mide, ponderado por ``scale``, el trozo del segmento ``(x, z) -> (tx, tz)`` que está
    dentro de la malla y es del material ``m``. Se muestrea en pasos de media celda; ``(x, z)`` está dentro."""
    nz, nx = mat.shape
    ex, ez = tx - x, tz - z
    length = np.sqrt(ex * ex + ez * ez)
    if length <= 0.0:
        return
    ux, uz = ex / length, ez / length
    t_end = length
    bx1, bz1 = bx0 + nx * dx, bz0 + nz * dx
    if ux > 1e-14:
        t_end = min(t_end, (bx1 - x) / ux)
    elif ux < -1e-14:
        t_end = min(t_end, (bx0 - x) / ux)
    if uz > 1e-14:
        t_end = min(t_end, (bz1 - z) / uz)
    elif uz < -1e-14:
        t_end = min(t_end, (bz0 - z) / uz)
    n = max(int(np.ceil(t_end / (0.5 * dx))), 1)
    step = t_end / n
    for k in range(n):
        t = (k + 0.5) * step
        i = min(max(int((x + ux * t - bx0) / dx), 0), nx - 1)
        j = min(max(int((z + uz * t - bz0) / dx), 0), nz - 1)
        out[mat[j, i]] += step * scale[j, i]


@njit(cache=True, nogil=True)
def _attenuation(mu_tot, f, lengths):
    """``sum_m mu_m(E) l_m`` con ``f`` el índice fraccionario de la energía en la rejilla de las tablas."""
    total = 0.0
    for m in range(lengths.shape[0]):
        if lengths[m] > 0.0:
            total += _interp_uniform(mu_tot[m], f) * lengths[m]
    return total


@njit(cache=True, nogil=True)
def first_order_view(mat, scale, grid_f, gf, kind, n_det, ci, cj, cell_area, e_k, w_k, mu_pe, mu_coh, mu_inc, e0,
                     x_step, s_over_z, norm_c, ray_cdf, ray_e0, ray_de, n_y, comp, ray):
    """Señal de primer orden por elemento del detector, en fotones por fotón del haz abierto de cada elemento.

    ``ci, cj``: celdas de dispersión (columna, fila) y ``cell_area[c]`` el área de malla que representa cada una;
    ``e_k, w_k``: energías de la fuente y su probabilidad; ``norm_c[m, k]``: ``integral de KN·S/Z`` sobre ``cos θ``
    de cada material y energía. Se escribe en ``comp`` (Compton) y ``ray`` (Rayleigh).
    """
    nz, nx = mat.shape
    n_mat = mu_pe.shape[0]
    x0, z0, dx = grid_f[0], grid_f[1], grid_f[2]
    bx0, bz0 = x0 - 0.5 * dx, z0 - 0.5 * dx
    cx, cz = grid_f[3], grid_f[4]
    dxr, dzr, nxr, nzr = gf[0], gf[1], gf[2], gf[3]
    sid, sdd, spacing, half_t, half_h, cos_acc = gf[4], gf[5], gf[6], gf[7], gf[8], gf[9]
    rad, half_y = gf[10], gf[11]
    n_k = e_k.shape[0]
    n_c = ci.shape[0]
    ncos = ray_cdf.shape[2]
    nre = ray_cdf.shape[1]
    if kind == 2:
        sx, sz = cx - rad * dxr, cz - rad * dzr
        sdd_eff = 2.0 * rad
    else:
        sx, sz = cx - sid * dxr, cz - sid * dzr
        sdd_eff = sdd
    half_u = 0.5 * n_det * spacing
    mu_tot = mu_pe + mu_coh + mu_inc
    far = 2.0 * (nx + nz) * dx  # más allá de la malla, para marchar hacia el lado de la fuente

    # ---- el haz que llega a cada punto: dirección, peso y atenuación de la trayectoria de entrada
    px = np.empty(n_c)
    pz = np.empty(n_c)
    py = np.zeros((n_c, n_y))
    din = np.zeros((n_c, n_y, 3))
    win = np.zeros((n_k, n_c, n_y))
    in_beam = np.zeros(n_c, np.bool_)
    lin = np.zeros(n_mat)
    for c in range(n_c):
        x = x0 + ci[c] * dx
        z = z0 + cj[c] * dx
        px[c], pz[c] = x, z
        a, b = x - sx, z - sz
        for m in range(n_mat):
            lin[m] = 0.0
        if kind == 2:
            lat = (x - cx) * nxr + (z - cz) * nzr
            if abs(lat) > half_u:
                continue
            path_lengths(mat, scale, bx0, bz0, dx, x, z, x - far * dxr, z - far * dzr, lin)
            in_beam[c] = True
            yb = min(half_t, half_y)
            for iy in range(n_y):
                py[c, iy] = (2.0 * (iy + 0.5) / n_y - 1.0) * yb
                din[c, iy, 0], din[c, iy, 1], din[c, iy, 2] = dxr, 0.0, dzr
                for k in range(n_k):
                    win[k, c, iy] = w_k[k] * cell_area[c] * (2.0 * yb / n_y) * np.exp(
                        -_attenuation(mu_tot, e_k[k] - e0, lin))
        else:
            h = np.sqrt(a * a + b * b)
            along = a * dxr + b * dzr
            if along <= 0.0 or h <= 0.0:
                continue
            lat = a * nxr + b * nzr
            gam = np.arctan2(lat, along)
            u_p = sdd * gam if kind == 0 else sdd * np.tan(gam)
            if abs(u_p) > half_u:
                continue
            path_lengths(mat, scale, bx0, bz0, dx, x, z, sx, sz, lin)
            in_beam[c] = True
            cg = np.cos(gam)
            yb = min(half_y, half_t * h * cg / sid)  # el haz se abre en y con la distancia a la fuente
            dgam = 1.0 if kind == 0 else 1.0 / (cg * cg)
            for iy in range(n_y):
                y = (2.0 * (iy + 0.5) / n_y - 1.0) * yb
                py[c, iy] = y
                r3 = np.sqrt(h * h + y * y)
                cph = h / r3  # cos de la elevación
                din[c, iy, 0], din[c, iy, 1], din[c, iy, 2] = a / r3, y / r3, b / r3
                jac = sdd * dgam * sid / (cg * cph * cph * cph)  # |d(u, y_iso)/d(ángulo sólido)|
                geom = jac / (r3 * r3) * cell_area[c] * (2.0 * yb / n_y)
                sec = r3 / h
                for k in range(n_k):
                    win[k, c, iy] = w_k[k] * geom * np.exp(-sec * _attenuation(mu_tot, e_k[k] - e0, lin))
    norm_area = 1.0 / (spacing * 2.0 * half_t)  # fotones del haz abierto por elemento = N / n_det

    # ---- hacia cada elemento del detector
    lout = np.empty(n_mat)
    two_pi = 2.0 * np.pi
    for j in range(n_det):
        u_j = (j + 0.5 - 0.5 * n_det) * spacing
        if kind == 0:
            g_j = u_j / sdd
            tx_ = sx + sdd * (np.cos(g_j) * dxr + np.sin(g_j) * nxr)
            tz_ = sz + sdd * (np.cos(g_j) * dzr + np.sin(g_j) * nzr)
            snx, snz = (tx_ - sx) / sdd, (tz_ - sz) / sdd  # normal de la superficie del detector
        else:
            tx_ = sx + sdd_eff * dxr + u_j * nxr
            tz_ = sz + sdd_eff * dzr + u_j * nzr
            snx, snz = dxr, dzr
        # Eje de la rejilla antidifusora: la dirección de los rayos primarios que llegan a este elemento
        if kind == 2:
            cone_x, cone_z = dxr, dzr
        else:
            cone_x, cone_z = (tx_ - sx) / np.sqrt((tx_ - sx) ** 2 + (tz_ - sz) ** 2), \
                (tz_ - sz) / np.sqrt((tx_ - sx) ** 2 + (tz_ - sz) ** 2)
        acc_c = 0.0
        acc_r = 0.0
        for c in range(n_c):
            if not in_beam[c]:
                continue
            m = mat[cj[c], ci[c]]
            sc = scale[cj[c], ci[c]]
            ex, ez = tx_ - px[c], tz_ - pz[c]
            lxz = np.sqrt(ex * ex + ez * ez)
            for mm in range(n_mat):
                lout[mm] = 0.0
            path_lengths(mat, scale, bx0, bz0, dx, px[c], pz[c], tx_, tz_, lout)
            for iy in range(n_y * n_y):
                # Cada punto de dispersión (en y) con cada punto de la altura del elemento: la dispersión de Rayleigh
                # cae en unos pocos grados y el elemento abarca de uno a dos, así que su centro no basta
                ys, yd = iy // n_y, iy % n_y
                yv = (2.0 * (yd + 0.5) / n_y - 1.0) * half_h - py[c, ys]
                r_out = np.sqrt(lxz * lxz + yv * yv)
                vx, vy, vz = ex / r_out, yv / r_out, ez / r_out
                cosa = vx * snx + vz * snz
                if cosa <= 1e-12:
                    continue
                if cos_acc > 0.0 and vx * cone_x + vz * cone_z < cos_acc:
                    continue
                cost = din[c, ys, 0] * vx + din[c, ys, 1] * vy + din[c, ys, 2] * vz
                cost = min(max(cost, -1.0), 1.0)
                d_omega = spacing * 2.0 * half_h / n_y * cosa / (r_out * r_out)
                sec_o = r_out / lxz
                for k in range(n_k):
                    w = win[k, c, ys]
                    if w == 0.0:
                        continue
                    e = e_k[k]
                    f_e = e - e0
                    # Rayleigh: sin cambio de energía; la densidad angular sale del CDF tabulado
                    a_coh = sc * _interp_uniform(mu_coh[m], f_e)
                    ir = min(max(int((e - ray_e0) / ray_de + 0.5), 0), nre - 1)
                    ic = min(max(int(0.5 * (cost + 1.0) * (ncos - 1)), 0), ncos - 2)
                    pdf_r = (ray_cdf[m, ir, ic + 1] - ray_cdf[m, ir, ic]) * 0.5 * (ncos - 1) / two_pi
                    acc_r += w * a_coh * pdf_r * d_omega * np.exp(-sec_o * _attenuation(mu_tot, f_e, lout))
                    # Compton: Klein-Nishina por S(x, Z)/Z; el fotón sale con menos energía
                    kk = e / MEC2
                    eps = 1.0 / (1.0 + kk * (1.0 - cost))
                    e2 = e * eps
                    if e2 < e0 + 1e-9:
                        continue
                    xq = e / HC * np.sqrt(max(0.5 * (1.0 - cost), 0.0))
                    szv = _interp_uniform(s_over_z[m], xq / x_step)
                    kn = eps * eps * (eps + 1.0 / eps - (1.0 - cost * cost))
                    a_inc = sc * _interp_uniform(mu_inc[m], f_e)
                    pdf_c = kn * szv / norm_c[m, k] / two_pi
                    acc_c += w * a_inc * pdf_c * d_omega * np.exp(-sec_o * _attenuation(mu_tot, e2 - e0, lout))
        comp[j] = acc_c * norm_area
        ray[j] = acc_r * norm_area
