"""Kernels Numba del paso FDTD elástico 3D (backend opcional de ``ElasticSolver3D``).

Como en 2D (``_numba_kernels``), cada paso son dos barridos fusionados,
paralelos por planos z (``prange``):

  1. ``velocity_kernel``: 9 derivadas de tensión con CPML y actualización de vx, vy, vz.
  2. ``stress_kernel``: 9 derivadas de velocidad con CPML, tensiones y memorias viscoelásticas.

Cada plano escribe sólo en sí mismo (campos, memorias y ``psi`` de la CPML en
sus celdas) y lee de campos que ese barrido no modifica: no hay condiciones de
carrera. Dentro de un plano se recorre por filas (z, y fijos) con buffers de
una fila, de modo que los bucles internos (a lo largo de x, contiguo) son
sencillos.

Para que el resultado coincida con el backend NumPy salvo redondeo: sin
``fastmath``, las derivadas sólo existen en las celdas que escribe NumPy
(``[1, n-3]`` hacia delante, ``[2, n-2]`` hacia atrás, cero fuera) y el orden
de las operaciones en float32 es el de ``ElasticSolver3D._step_numpy``. Los
bucles internos recorren filas enteras sin ramas para que LLVM los vectorice, y
las velocidades despreciables se guardan como cero (``FLUSH``); el porqué de
las dos cosas está en ``_numba_kernels``.

``slip_velocity`` y ``slip_stress`` aplican la corrección de interfaz
fluido-sólido (``elastic3d._slip_terms``) después de cada barrido: las
actualizaciones son lineales en cada derivada y los campos que se derivan no
cambian dentro del barrido, así que basta sumar su efecto en los nodos de la
interfaz.
"""

from __future__ import annotations

import numpy as np
from numba import njit, prange

from ._numba_kernels import FLUSH, relax_row

F32 = np.float32


@njit(cache=True)
def _cpml_row(out, psi_row, a, b):
    """CPML de una fila entera de una derivada a lo largo de y o z (``psi_row``: su fila de ``psi``)."""
    for i in range(out.shape[0]):
        psi = b * psi_row[i] + a * out[i]
        psi_row[i] = psi
        out[i] += psi


@njit(cache=True)
def _mpml_row(out, k, j, p):
    """M-PML (``elastic3d.MPML3D``) de la fila ``(k, j)`` de una derivada.

    ``p[19]`` dice qué hay que recorrer: sólo los extremos de x (1), toda la fila sin hueso (2) o toda con él (3).
    """
    z, y, row, span = p[9][k], p[10][j], p[13][k, j], p[19][k, j]
    a, b, bone = p[11], p[12], p[18]
    if span == 2:  # la CPML de y o de z, con los mismos coeficientes en toda la fila
        _cpml_row(out, p[14][row], a[0, z, y, 0], b[0, z, y, 0])
        return
    nx = out.shape[0]
    left, right = (nx, nx) if span == 3 else (p[16], p[17])
    psi_row, skip = (p[14][row], 0) if row >= 0 else (p[15][-1 - row], p[17] - p[16])
    for i in range(left):
        m = bone[k, j, i]
        psi = b[m, z, y, i] * psi_row[i] + a[m, z, y, i] * out[i]
        psi_row[i] = psi
        out[i] += psi
    for i in range(right, nx):
        m = bone[k, j, i]
        psi = b[m, z, y, i] * psi_row[i - skip] + a[m, z, y, i] * out[i]
        psi_row[i - skip] = psi
        out[i] += psi


@njit(cache=True)
def _dx(f, out, k, j, forward, c1, c2, p):
    """Derivada en x de la fila ``(k, j)`` de ``f`` en ``out`` con CPML (0 donde NumPy no escribe)."""
    nx = out.shape[0]
    out[:] = F32(0.0)
    if forward:
        lo, hi = 1, nx - 2
        for i in range(lo, hi):
            out[i] = (f[k, j, i + 1] - f[k, j, i]) * c1 + (f[k, j, i + 2] - f[k, j, i - 1]) * c2
    else:
        lo, hi = 2, nx - 1
        for i in range(lo, hi):
            out[i] = (f[k, j, i] - f[k, j, i - 1]) * c1 + (f[k, j, i + 1] - f[k, j, i - 2]) * c2
    for i in range(lo, min(p[0], hi)):
        psi = p[3][i] * p[6][k, j, i] + p[2][i] * out[i]
        p[6][k, j, i] = psi
        out[i] += psi
    for i in range(max(p[1], lo), hi):
        q = i - p[1]
        psi = p[5][q] * p[7][k, j, q] + p[4][q] * out[i]
        p[7][k, j, q] = psi
        out[i] += psi
    if p[8] and p[19][k, j]:
        _mpml_row(out, k, j, p)


@njit(cache=True)
def _dy(f, out, k, j, forward, c1, c2, p):
    """Derivada en y de ``f`` en la fila ``(k, j)`` con CPML; 0 si la fila no se escribe."""
    ny, nx = f.shape[1], f.shape[2]
    out[:] = F32(0.0)
    if forward:
        if j < 1 or j > ny - 3:
            return
        for i in range(nx):
            out[i] = (f[k, j + 1, i] - f[k, j, i]) * c1 + (f[k, j + 2, i] - f[k, j - 1, i]) * c2
    else:
        if j < 2 or j > ny - 2:
            return
        for i in range(nx):
            out[i] = (f[k, j, i] - f[k, j - 1, i]) * c1 + (f[k, j + 1, i] - f[k, j - 2, i]) * c2
    if j < p[0]:
        _cpml_row(out, p[6][k, j], p[2][j], p[3][j])
    elif j >= p[1]:
        q = j - p[1]
        _cpml_row(out, p[7][k, q], p[4][q], p[5][q])
    if p[8] and p[19][k, j]:
        _mpml_row(out, k, j, p)


@njit(cache=True)
def _dz(f, out, k, j, forward, c1, c2, p):
    """Derivada en z de ``f`` en la fila ``(k, j)`` con CPML; 0 si el plano no se escribe."""
    nz, nx = f.shape[0], f.shape[2]
    out[:] = F32(0.0)
    if forward:
        if k < 1 or k > nz - 3:
            return
        for i in range(nx):
            out[i] = (f[k + 1, j, i] - f[k, j, i]) * c1 + (f[k + 2, j, i] - f[k - 1, j, i]) * c2
    else:
        if k < 2 or k > nz - 2:
            return
        for i in range(nx):
            out[i] = (f[k, j, i] - f[k - 1, j, i]) * c1 + (f[k + 1, j, i] - f[k - 2, j, i]) * c2
    if k < p[0]:
        _cpml_row(out, p[6][k, j], p[2][k], p[3][k])
    elif k >= p[1]:
        q = k - p[1]
        _cpml_row(out, p[7][q, j], p[4][q], p[5][q])
    if p[8] and p[19][k, j]:
        _mpml_row(out, k, j, p)


@njit(cache=True, inline="always")
def _add_velocity(v, d, coef):
    """``v += d coef`` en una fila, con los valores despreciables a cero (ver ``FLUSH``)."""
    for i in range(v.shape[0]):
        new = v[i] + d[i] * coef[i]
        v[i] = new if abs(new) > FLUSH else F32(0.0)


@njit(cache=True, inline="always")
def _add2(out, b, c):
    """``out = (out + b) + c`` en una fila."""
    for i in range(out.shape[0]):
        out[i] = (out[i] + b[i]) + c[i]


@njit(parallel=True, cache=True)
def velocity_kernel(vx, vy, vz, sxx, syy, szz, sxy, sxz, syz, dtbx, dtby, dtbz, c1, c2, has_shear,
                    p_sxx_x, p_sxy_y, p_sxz_z, p_sxy_x, p_syy_y, p_syz_z, p_sxz_x, p_syz_y, p_szz_z):
    """v_i += dt/rho d(s_ij)/dx_j. Sin sólido las cizallas son nulas y sus derivadas no se calculan."""
    nz, ny, nx = vx.shape
    for k in prange(nz):
        a = np.empty(nx, np.float32)
        b = np.empty(nx, np.float32)
        c = np.empty(nx, np.float32)
        for j in range(ny):
            _dx(sxx, a, k, j, True, c1, c2, p_sxx_x)
            if has_shear:
                _dy(sxy, b, k, j, False, c1, c2, p_sxy_y)
                _dz(sxz, c, k, j, False, c1, c2, p_sxz_z)
                _add2(a, b, c)
                _add_velocity(vx[k, j], a, dtbx[k, j])
                _dx(sxy, a, k, j, False, c1, c2, p_sxy_x)
                _dy(syy, b, k, j, True, c1, c2, p_syy_y)
                _dz(syz, c, k, j, False, c1, c2, p_syz_z)
                _add2(a, b, c)
                _add_velocity(vy[k, j], a, dtby[k, j])
                _dx(sxz, a, k, j, False, c1, c2, p_sxz_x)
                _dy(syz, b, k, j, False, c1, c2, p_syz_y)
                _dz(szz, c, k, j, True, c1, c2, p_szz_z)
                _add2(a, b, c)
                _add_velocity(vz[k, j], a, dtbz[k, j])
            else:
                _add_velocity(vx[k, j], a, dtbx[k, j])
                _dy(syy, b, k, j, True, c1, c2, p_syy_y)
                _add_velocity(vy[k, j], b, dtby[k, j])
                _dz(szz, c, k, j, True, c1, c2, p_szz_z)
                _add_velocity(vz[k, j], c, dtbz[k, j])


@njit(cache=True, inline="always")
def _accumulate3(s, c1, e1, c2, e2, c3, e3):
    """``s = ((s + c1 e1) + c2 e2) + c3 e3`` en una fila."""
    for i in range(s.shape[0]):
        s[i] = ((s[i] + c1[i] * e1[i]) + c2[i] * e2[i]) + c3[i] * e3[i]


@njit(cache=True, inline="always")
def _combine3(out, c1, e1, c2, e2, c3, e3):
    """``out = (c1 e1 + c2 e2) + c3 e3`` en una fila."""
    for i in range(out.shape[0]):
        out[i] = (c1[i] * e1[i] + c2[i] * e2[i]) + c3[i] * e3[i]


@njit(cache=True)
def _shear_row(s, r, ea, eb, mu, mu_t, mem, forcing, k, j):
    """Una componente de cizalla en la fila ``(k, j)``: ``s += dt mu (ea + eb)`` y sus memorias."""
    for i in range(s.shape[0]):
        ea[i] += eb[i]
        s[i] += mu[i] * ea[i]
    for m in range(mem.shape[0]):
        c = mu_t[m, k, j]
        for i in range(s.shape[0]):
            forcing[i] = c[i] * ea[i]
        relax_row(s, r[m, k, j], forcing, mem[m])


@njit(parallel=True, cache=True)
def stress_kernel(
    vx, vy, vz, sxx, syy, szz, sxy, sxz, syz, rxx, ryy, rzz, rxy, rxz, ryz,
    dt_pi, dt_mu2, dt_pi_t, dt_mu2_t,
    dt_mu_xy, dt_mu_xz, dt_mu_yz, dt_mu_t_xy, dt_mu_t_xz, dt_mu_t_yz,
    aniso, dt_c11, dt_ct, dt_c12, dt_c23, dt_c11_t, dt_ct_t, dt_c12_t, dt_c23_t,
    mem, shear_rows, c1, c2,
    p_exx, p_eyy, p_ezz, p_exy_a, p_exy_b, p_exz_a, p_exz_b, p_eyz_a, p_eyz_b,
):  # fmt: skip
    """Deformaciones, tensiones y memorias viscoelásticas (Crank-Nicolson).

    Las memorias ``r**`` y los coeficientes ``*_t`` son pilas ``(n_mech, nz,
    ny, nx)``; con ``n_mech = 0`` (``mem`` de ``pack_memory`` vacío) no se
    leen. ``shear_rows[k, j]``: la fila tiene algún nodo con cizalla; en las
    demás (sólo fluido) las cizallas y sus memorias no salen de cero y no se
    leen. Con ``aniso`` las tensiones normales usan las rigideces
    transversalmente isótropas (eje x) en lugar de ``dt_pi`` y ``dt_mu2``.
    """
    nz, ny, nx = vx.shape
    n_mech = mem.shape[0]
    for k in prange(nz):
        e1 = np.empty(nx, np.float32)
        e2 = np.empty(nx, np.float32)
        e3 = np.empty(nx, np.float32)
        div = np.empty(nx, np.float32)
        f_xx = np.empty(nx, np.float32)
        f_yy = np.empty(nx, np.float32)
        f_zz = np.empty(nx, np.float32)
        for j in range(ny):
            _dx(vx, e1, k, j, False, c1, c2, p_exx)
            _dy(vy, e2, k, j, False, c1, c2, p_eyy)
            _dz(vz, e3, k, j, False, c1, c2, p_ezz)
            sx, sy, sz = sxx[k, j], syy[k, j], szz[k, j]
            if aniso:
                # siempre en el orden exx, eyy, ezz (ver ``ElasticSolver3D._step_numpy``)
                c11, ct, c12, c23 = dt_c11[k, j], dt_ct[k, j], dt_c12[k, j], dt_c23[k, j]
                _accumulate3(sx, c11, e1, c12, e2, c12, e3)
                _accumulate3(sy, c12, e1, ct, e2, c23, e3)
                _accumulate3(sz, c12, e1, c23, e2, ct, e3)
                for m in range(n_mech):
                    c11t, ctt = dt_c11_t[m, k, j], dt_ct_t[m, k, j]
                    c12t, c23t = dt_c12_t[m, k, j], dt_c23_t[m, k, j]
                    _combine3(f_xx, c11t, e1, c12t, e2, c12t, e3)
                    _combine3(f_yy, c12t, e1, ctt, e2, c23t, e3)
                    _combine3(f_zz, c12t, e1, c23t, e2, ctt, e3)
                    relax_row(sx, rxx[m, k, j], f_xx, mem[m])
                    relax_row(sy, ryy[m, k, j], f_yy, mem[m])
                    relax_row(sz, rzz[m, k, j], f_zz, mem[m])
            elif shear_rows[k, j]:
                pi, mu2 = dt_pi[k, j], dt_mu2[k, j]
                for i in range(nx):
                    div[i] = (e1[i] + e2[i]) + e3[i]
                    a1 = pi[i] * div[i]
                    sx[i] = (sx[i] + a1) - mu2[i] * (e2[i] + e3[i])
                    sy[i] = (sy[i] + a1) - mu2[i] * (e1[i] + e3[i])
                    sz[i] = (sz[i] + a1) - mu2[i] * (e1[i] + e2[i])
                for m in range(n_mech):
                    pi_t, mu2_t = dt_pi_t[m, k, j], dt_mu2_t[m, k, j]
                    for i in range(nx):
                        vol = pi_t[i] * div[i]
                        f_xx[i] = vol - (e2[i] + e3[i]) * mu2_t[i]
                        f_yy[i] = vol - (e1[i] + e3[i]) * mu2_t[i]
                        f_zz[i] = vol - (e1[i] + e2[i]) * mu2_t[i]
                    relax_row(sx, rxx[m, k, j], f_xx, mem[m])
                    relax_row(sy, ryy[m, k, j], f_yy, mem[m])
                    relax_row(sz, rzz[m, k, j], f_zz, mem[m])
            else:
                pi = dt_pi[k, j]
                for i in range(nx):
                    div[i] = (e1[i] + e2[i]) + e3[i]
                    a1 = pi[i] * div[i]
                    sx[i] += a1
                    sy[i] += a1
                    sz[i] += a1
                for m in range(n_mech):
                    pi_t = dt_pi_t[m, k, j]
                    for i in range(nx):
                        f_xx[i] = pi_t[i] * div[i]
                    relax_row(sx, rxx[m, k, j], f_xx, mem[m])
                    relax_row(sy, ryy[m, k, j], f_xx, mem[m])
                    relax_row(sz, rzz[m, k, j], f_xx, mem[m])
            if shear_rows[k, j]:
                # las deformaciones normales ya no se usan: se reutilizan sus buffers
                _dy(vx, e1, k, j, True, c1, c2, p_exy_a)
                _dx(vy, e2, k, j, True, c1, c2, p_exy_b)
                _shear_row(sxy[k, j], rxy, e1, e2, dt_mu_xy[k, j], dt_mu_t_xy, mem, f_xx, k, j)
                _dz(vx, e1, k, j, True, c1, c2, p_exz_a)
                _dx(vz, e2, k, j, True, c1, c2, p_exz_b)
                _shear_row(sxz[k, j], rxz, e1, e2, dt_mu_xz[k, j], dt_mu_t_xz, mem, f_xx, k, j)
                _dz(vy, e1, k, j, True, c1, c2, p_eyz_a)
                _dy(vz, e2, k, j, True, c1, c2, p_eyz_b)
                _shear_row(syz[k, j], ryz, e1, e2, dt_mu_yz[k, j], dt_mu_t_yz, mem, f_xx, k, j)


@njit(parallel=True, cache=True)
def slip_velocity(out, coef, src, t, S, W):
    """``out[t] += coef[t] * sum(W * src[S])`` (arrays planos; cada destino ``t`` una sola vez)."""
    for n in prange(t.size):
        acc = F32(0.0)
        for m in range(S.shape[1]):
            acc += W[n, m] * src[S[n, m]]
        out[t[n]] += coef[t[n]] * acc


@njit(parallel=True, cache=True)
def slip_stress(stress, coef, coef_t, r, mem_b, src, t, S, W):
    """Corrección de una deformación de cizalla en la tensión y en sus memorias (Crank-Nicolson, lineal)."""
    n_mech = mem_b.shape[0]
    for n in prange(t.size):
        acc = F32(0.0)
        for m in range(S.shape[1]):
            acc += W[n, m] * src[S[n, m]]
        tt = t[n]
        s = stress[tt] + coef[tt] * acc
        for m in range(n_mech):
            forcing = coef_t[m, tt] * acc
            s = s - F32(forcing * (0.5 * mem_b[m]))
            r[m, tt] = r[m, tt] - F32(forcing * mem_b[m])
        stress[tt] = s


@njit(parallel=True, cache=True)
def pressure_square(sxx, syy, szz, coef, out):
    """``out = (beta/K) p²``; ``coef`` lleva el 1/9 de ``p = -(sxx + syy + szz)/3``."""
    nz, ny, nx = sxx.shape
    for k in prange(nz):
        for j in range(ny):
            sx, sy, sz, c, o = sxx[k, j], syy[k, j], szz[k, j], coef[k, j], out[k, j]
            for i in range(nx):
                s = sx[i] + sy[i] + sz[i]
                o[i] = (s * s) * c[i]


@njit(parallel=True, cache=True)
def add_nonlinear(sxx, syy, szz, coef, old):
    """Suma a la presión lo que ha variado ``(beta/K) p²`` en el paso (``old``: su valor anterior)."""
    nz, ny, nx = sxx.shape
    for k in prange(nz):
        for j in range(ny):
            sx, sy, sz, c, o = sxx[k, j], syy[k, j], szz[k, j], coef[k, j], old[k, j]
            for i in range(nx):
                s = sx[i] + sy[i] + sz[i]
                q = (s * s) * c[i] - o[i]
                sx[i] -= q
                sy[i] -= q
                sz[i] -= q


@njit(parallel=True, cache=True)
def add_phasor(sxx, syy, szz, a, b, real, imag):
    """Suma la presión por ``a`` y por ``b``; ver ``_meters3d.PhasorMeter``."""
    for k in prange(sxx.shape[0]):
        for j in range(sxx.shape[1]):
            x, y, z, re, im = sxx[k, j], syy[k, j], szz[k, j], real[k, j], imag[k, j]
            for i in range(x.shape[0]):
                p = -(x[i] + y[i] + z[i]) / F32(3.0)
                re[i] += a * p
                im[i] += b * p


@njit(cache=True, inline="always")
def _spent(r, coef):
    return r * r / coef if coef != 0 else F32(0.0)


@njit(parallel=True, cache=True)
def add_dissipation(rxx, ryy, rzz, rxy, rxz, ryz, pi_t, mu2_t, mu_xy, mu_xz, mu_yz, tau, shear_rows, heat):
    """Suma la energía que disipan las memorias de todos los mecanismos; ver ``_meters3d.HeatMeter3D``."""
    n_mech, nz, ny, nx = rxx.shape
    third, quarter = F32(1.0 / 3.0), F32(0.25)
    for k in prange(nz):
        for m in range(n_mech):
            t = tau[m]
            for j in range(ny):
                a, b, c, out = rxx[m, k, j], ryy[m, k, j], rzz[m, k, j], heat[k, j]
                pi, mu2 = pi_t[m, k, j], mu2_t[m, k, j]
                for i in range(nx):
                    trace, bulk = a[i] + b[i] + c[i], F32(3.0) * pi[i] - F32(2.0) * mu2[i]
                    if bulk != 0:
                        out[i] += t * third * trace * trace / bulk
                    if mu2[i] != 0:
                        shape = a[i] * a[i] + b[i] * b[i] + c[i] * c[i] - third * trace * trace
                        out[i] += t * shape / mu2[i]
                if k < 1 or j < 1 or not (shear_rows[k, j] or shear_rows[k, j - 1] or shear_rows[k - 1, j]
                                          or shear_rows[k - 1, j - 1]):
                    continue
                # Las cizallas viven en las aristas: a cada celda le toca la media de sus cuatro de cada dirección
                for i in range(1, nx):
                    total = F32(0.0)
                    for p in range(2):
                        for q in range(2):
                            total += _spent(rxy[m, k, j - p, i - q], mu_xy[m, k, j - p, i - q])
                            total += _spent(rxz[m, k - p, j, i - q], mu_xz[m, k - p, j, i - q])
                            total += _spent(ryz[m, k - p, j - q, i], mu_yz[m, k - p, j - q, i])
                    out[i] += t * quarter * total
