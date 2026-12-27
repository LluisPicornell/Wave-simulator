"""Kernels Numba del paso FDTD elástico (backend opcional de ``ElasticSolver``).

El backend NumPy recorre la malla muchas veces (una por derivada, por
producto y por suma) y es limitado por ancho de banda de memoria. Aquí cada
paso se reduce a dos barridos fusionados, paralelizados por filas:

  1. ``velocity_kernel``: derivadas de tensión con CPML y actualización de vx, vz.
  2. ``stress_kernel``: derivadas de velocidad con CPML, tensiones y memorias
     viscoelásticas.

Cada celda sólo escribe en sí misma (campo, memorias y psi de la CPML en su
posición) y lee de campos que ese barrido no modifica, así que no hay
condiciones de carrera con ``prange`` sobre filas.

Para que el resultado coincida con NumPy salvo redondeo:
  - no se usa ``fastmath`` (sin reordenaciones ni contracciones FMA);
  - las derivadas sólo existen en las mismas celdas que escribe el backend
    NumPy (``[1, n-3]`` hacia delante, ``[2, n-2]`` hacia atrás); fuera valen
    cero, igual que los bordes nunca escritos de sus buffers;
  - el orden de las operaciones en float32 es el mismo que en ``step``.

Para que LLVM vectorice (SIMD), los bucles internos recorren una fila entera
con una sola operación: nada de ramas por celda ni de bucles de mecanismos
dentro del bucle en x, y todo en float32 (mezclar los escalares float64 de las
memorias obligaba a convertir ida y vuelta y dejaba el bucle en escalar).
"""

from __future__ import annotations

import numpy as np
from numba import njit, prange

F32 = np.float32

#: Velocidades (m/s) por debajo de las cuales se guarda un cero. Por delante del frente de onda los
#: campos caen a números denormales de float32 (< 1.2e-38), que la CPU procesa decenas de veces más
#: despacio: con un 1 % de celdas así el paso costaba el doble. Una fuente de 1 Pa mueve el agua a
#: ~1e-6 m/s, así que el recorte queda 20 órdenes de magnitud por debajo de la precisión de float32.
FLUSH = np.float32(1e-32)


def pack_pml(cp) -> tuple:
    """Empaqueta una ``CPMLDerivative`` en una tupla que Numba sabe recibir.

    Los coeficientes de las franjas propias se pasan como arrays 2D de la
    forma de su ``psi`` (con M-PML dependen de las dos coordenadas en las
    esquinas) y los de las franjas de la otra dirección, aplanados a 1D. Los
    ``psi`` se pasan tal cual para que el kernel los actualice in situ.
    """

    def full(c, psi):
        return np.ascontiguousarray(np.broadcast_to(c, psi.shape))

    if cp.ratio > 0:
        cross = (cp.ml, cp.mr_start, cp.a_cl.ravel(), cp.b_cl.ravel(), cp.a_cr.ravel(), cp.b_cr.ravel(),
                 cp.psi_cl, cp.psi_cr)
    else:
        e1, e2 = np.zeros(0, np.float32), np.zeros((0, 0), np.float32)
        other = cp.psi_l.shape[0] if cp.axis == 1 else cp.psi_l.shape[1]
        cross = (0, other, e1, e1, e1, e1, e2, e2)
    return (
        cp.nl,
        cp.nr_start,
        full(cp.a_l, cp.psi_l),
        full(cp.b_l, cp.psi_l),
        full(cp.a_r, cp.psi_r),
        full(cp.b_r, cp.psi_r),
        cp.psi_l,
        cp.psi_r,
        *cross,
    )


@njit(cache=True)
def _row_dx(f, out, i, forward, c1, c2, p):
    """Derivada en x de la fila ``i`` de ``f`` en ``out`` (0 fuera de lo que escribe NumPy) con CPML."""
    nx = out.shape[0]
    lo, hi = (1, nx - 2) if forward else (2, nx - 1)
    out[:] = F32(0.0)
    if forward:
        for j in range(lo, hi):
            out[j] = (f[i, j + 1] - f[i, j]) * c1 + (f[i, j + 2] - f[i, j - 1]) * c2
    else:
        for j in range(lo, hi):
            out[j] = (f[i, j] - f[i, j - 1]) * c1 + (f[i, j + 1] - f[i, j - 2]) * c2
    # La CPML sólo actúa en las franjas de los extremos
    for j in range(lo, min(p[0], hi)):
        psi = p[3][i, j] * p[6][i, j] + p[2][i, j] * out[j]
        p[6][i, j] = psi
        out[j] += psi
    for j in range(max(p[1], lo), hi):
        k = j - p[1]
        psi = p[5][i, k] * p[7][i, k] + p[4][i, k] * out[j]
        p[7][i, k] = psi
        out[j] += psi
    # M-PML: filas de las capas de arriba y abajo, entre las franjas propias (ninguna si ratio = 0)
    if i < p[8]:
        _cross_row(out, i, p[10][i], p[11][i], p[14], max(p[0], lo), min(p[1], hi), p[0])
    elif i >= p[9]:
        r = i - p[9]
        _cross_row(out, r, p[12][r], p[13][r], p[15], max(p[0], lo), min(p[1], hi), p[0])


@njit(cache=True, inline="always")
def _cross_row(out, r, a, b, psi_c, j0, j1, offset):
    """Recursión CPML con coeficientes ``(a, b)`` en ``out[j0:j1]``, memoria en la fila ``r`` de ``psi_c``."""
    for j in range(j0, j1):
        k = j - offset
        psi = b * psi_c[r, k] + a * out[j]
        psi_c[r, k] = psi
        out[j] += psi


@njit(cache=True)
def _row_dz(f, out, i, forward, c1, c2, p):
    """Derivada en z de ``f`` en la fila ``i`` (hacia ``out``) con CPML; 0 si la fila no se escribe."""
    nz, nx = f.shape
    out[:] = F32(0.0)
    if forward:
        if i < 1 or i > nz - 3:
            return
        for j in range(nx):
            out[j] = (f[i + 1, j] - f[i, j]) * c1 + (f[i + 2, j] - f[i - 1, j]) * c2
    else:
        if i < 2 or i > nz - 2:
            return
        for j in range(nx):
            out[j] = (f[i, j] - f[i - 1, j]) * c1 + (f[i + 1, j] - f[i - 2, j]) * c2
    if i < p[0]:
        for j in range(nx):
            psi = p[3][i, j] * p[6][i, j] + p[2][i, j] * out[j]
            p[6][i, j] = psi
            out[j] += psi
    elif i >= p[1]:
        k = i - p[1]
        for j in range(nx):
            psi = p[5][k, j] * p[7][k, j] + p[4][k, j] * out[j]
            p[7][k, j] = psi
            out[j] += psi
    else:
        # M-PML: columnas de las capas laterales (vacío si ratio = 0)
        r = i - p[0]
        for j in range(p[8]):
            psi = p[11][j] * p[14][r, j] + p[10][j] * out[j]
            p[14][r, j] = psi
            out[j] += psi
        for j in range(p[9], nx):
            k = j - p[9]
            psi = p[13][k] * p[15][r, k] + p[12][k] * out[j]
            p[15][r, k] = psi
            out[j] += psi


@njit(cache=True, inline="always")
def _add_velocity(v, da, db, coef):
    """``v += (da + db) coef`` en una fila, con los valores despreciables a cero (ver ``FLUSH``)."""
    for j in range(v.shape[0]):
        new = v[j] + (da[j] + db[j]) * coef[j]
        v[j] = new if abs(new) > FLUSH else F32(0.0)


@njit(parallel=True, cache=True)
def velocity_kernel(vx, vz, sxx, szz, sxz, dtbx, dtbz, c1, c2, p_sxx_x, p_sxz_z, p_sxz_x, p_szz_z):
    """vx += dt/rho (dsxx/dx + dsxz/dz);  vz += dt/rho (dsxz/dx + dszz/dz)."""
    nz, nx = vx.shape
    for i in prange(nz):
        a = np.empty(nx, np.float32)
        b = np.empty(nx, np.float32)
        _row_dx(sxx, a, i, True, c1, c2, p_sxx_x)
        _row_dz(sxz, b, i, False, c1, c2, p_sxz_z)
        _add_velocity(vx[i], a, b, dtbx[i])
        _row_dx(sxz, a, i, False, c1, c2, p_sxz_x)
        _row_dz(szz, b, i, True, c1, c2, p_szz_z)
        _add_velocity(vz[i], a, b, dtbz[i])


def pack_memory(mem_a, mem_b) -> np.ndarray:
    """Coeficientes de Crank-Nicolson de cada mecanismo, ``(L, 4)``: ``a``, ``b``, ``(1 + a)/2`` y ``b/2``."""
    a, b = np.asarray(mem_a, np.float64), np.asarray(mem_b, np.float64)
    return np.stack([a, b, 0.5 * (1.0 + a), 0.5 * b], axis=1).astype(np.float32)


@njit(cache=True)
def relax_row(s, r, forcing, mem):
    """Memoria viscoelástica de una fila: ``s += (r_new + r_old)/2`` con ``r_new = a r - b F``."""
    a, b, half_a, half_b = mem[0], mem[1], mem[2], mem[3]
    for j in range(s.shape[0]):
        old, f = r[j], forcing[j]
        s[j] = (s[j] + old * half_a) - f * half_b
        r[j] = old * a - f * b


@njit(cache=True, inline="always")
def _combine(out, ca, ea, cb, eb):
    """``out = ca ea + cb eb`` en una fila."""
    for j in range(out.shape[0]):
        out[j] = ca[j] * ea[j] + cb[j] * eb[j]


@njit(cache=True, inline="always")
def _accumulate(s, ca, ea, cb, eb):
    """``s = (s + ca ea) + cb eb`` en una fila."""
    for j in range(s.shape[0]):
        s[j] = (s[j] + ca[j] * ea[j]) + cb[j] * eb[j]


@njit(parallel=True, cache=True)
def add_dissipation(rxx, rzz, rxz, xx, zz, cross, shear, shear_rows, normal, tangential):
    """Suma la energía que disipan las memorias de todos los mecanismos; ver ``elastic_fdtd._HeatMeter``."""
    n_mech, nz, nx = rxx.shape
    for i in prange(nz):
        for m in range(n_mech):
            a, b, t, out, out_t = rxx[m, i], rzz[m, i], rxz[m, i], normal[i], tangential[i]
            c_aa, c_bb, c_ab, c_t = xx[m, i], zz[m, i], cross[m, i], shear[m, i]
            if not shear_rows[i]:  # sólo fluido: los demás coeficientes son nulos
                for j in range(nx):
                    out[j] += c_aa[j] * a[j] * a[j]
                continue
            for j in range(nx):
                out[j] += c_aa[j] * a[j] * a[j] + c_bb[j] * b[j] * b[j] + c_ab[j] * a[j] * b[j]
                out_t[j] += c_t[j] * t[j] * t[j]


@njit(parallel=True, cache=True)
def pressure_square(sxx, szz, coef, out):
    """``out = coef (sxx + szz)²``: el término no lineal ``(beta/K) p²`` antes del paso de tensiones."""
    for i in prange(sxx.shape[0]):
        sx, sz, c, o = sxx[i], szz[i], coef[i], out[i]
        for j in range(sx.shape[0]):
            s = sx[j] + sz[j]
            o[j] = (s * s) * c[j]


@njit(parallel=True, cache=True)
def add_nonlinear(sxx, szz, coef, old):
    """Suma a la presión lo que ha variado ``(beta/K) p²`` en el paso (``old``: su valor anterior)."""
    for i in prange(sxx.shape[0]):
        sx, sz, c, o = sxx[i], szz[i], coef[i], old[i]
        for j in range(sx.shape[0]):
            s = sx[j] + sz[j]
            q = (s * s) * c[j] - o[j]
            sx[j] -= q
            sz[j] -= q


@njit(parallel=True, cache=True)
def stress_kernel(
    vx, vz, sxx, szz, sxz, rxx, rzz, rxz,
    dt_pi, dt_mu2, dt_mu_xz, dt_pi_t, dt_mu2_t, dt_mu_t_xz, mem,
    shear_rows, c1, c2, p_exx, p_ezz, p_exz_a, p_exz_b,
    aniso, dt_c11, dt_c33, dt_c13, dt_c11_t, dt_c33_t, dt_c13_t,
):  # fmt: skip
    """Deformaciones, tensiones y memorias viscoelásticas (Crank-Nicolson).

    ``rxx``, ``rzz``, ``rxz`` y los coeficientes ``*_t`` (uno por mecanismo)
    son pilas ``(n_mech, nz, nx)``; con ``n_mech = 0`` (``mem`` de
    ``pack_memory`` vacío) el bucle de memorias no se ejecuta y los
    coeficientes no se leen.

    ``shear_rows[i]``: la fila tiene algún nodo con cizalla. En las demás
    (sólo fluido, muchas en una extremidad) los coeficientes de cizalla son
    nulos y ``sxz`` y ``rxz`` no salen de cero: no se leen.

    Con ``aniso`` las tensiones normales usan ``dt_c11``, ``dt_c33`` y
    ``dt_c13`` (y sus memorias ``*_t``) en lugar de ``dt_pi`` y ``dt_mu2``.
    """
    nz, nx = vx.shape
    n_mech = mem.shape[0]
    for i in prange(nz):
        exx = np.empty(nx, np.float32)
        ezz = np.empty(nx, np.float32)
        f_xx = np.empty(nx, np.float32)
        f_zz = np.empty(nx, np.float32)
        _row_dx(vx, exx, i, False, c1, c2, p_exx)
        _row_dz(vz, ezz, i, False, c1, c2, p_ezz)
        sx, sz = sxx[i], szz[i]
        if aniso:
            _accumulate(sx, dt_c11[i], exx, dt_c13[i], ezz)
            _accumulate(sz, dt_c13[i], exx, dt_c33[i], ezz)
            for m in range(n_mech):
                _combine(f_xx, dt_c11_t[m, i], exx, dt_c13_t[m, i], ezz)
                _combine(f_zz, dt_c13_t[m, i], exx, dt_c33_t[m, i], ezz)
                relax_row(sx, rxx[m, i], f_xx, mem[m])
                relax_row(sz, rzz[m, i], f_zz, mem[m])
        elif shear_rows[i]:
            pi, mu2 = dt_pi[i], dt_mu2[i]
            for j in range(nx):
                a1 = pi[j] * (exx[j] + ezz[j])
                sx[j] = (sx[j] + a1) - mu2[j] * ezz[j]
                sz[j] = (sz[j] + a1) - mu2[j] * exx[j]
            for m in range(n_mech):
                # Cada mecanismo tiene su propio peso: coeficientes (L, nz, nx)
                pi_t, mu2_t = dt_pi_t[m, i], dt_mu2_t[m, i]
                for j in range(nx):
                    vol = pi_t[j] * (exx[j] + ezz[j])
                    f_xx[j] = vol - mu2_t[j] * ezz[j]
                    f_zz[j] = vol - mu2_t[j] * exx[j]
                relax_row(sx, rxx[m, i], f_xx, mem[m])
                relax_row(sz, rzz[m, i], f_zz, mem[m])
        else:
            pi = dt_pi[i]
            for j in range(nx):
                a1 = pi[j] * (exx[j] + ezz[j])
                sx[j] += a1
                sz[j] += a1
            for m in range(n_mech):
                pi_t = dt_pi_t[m, i]
                for j in range(nx):
                    f_xx[j] = pi_t[j] * (exx[j] + ezz[j])
                relax_row(sx, rxx[m, i], f_xx, mem[m])
                relax_row(sz, rzz[m, i], f_xx, mem[m])
        if shear_rows[i]:
            exz = exx  # las deformaciones normales ya no se usan: se reutilizan sus buffers
            _row_dz(vx, exz, i, True, c1, c2, p_exz_a)
            _row_dx(vz, ezz, i, True, c1, c2, p_exz_b)
            s, mu = sxz[i], dt_mu_xz[i]
            for j in range(nx):
                exz[j] += ezz[j]
                s[j] += mu[j] * exz[j]
            for m in range(n_mech):
                mu_t = dt_mu_t_xz[m, i]
                for j in range(nx):
                    f_xx[j] = mu_t[j] * exz[j]
                relax_row(s, rxz[m, i], f_xx, mem[m])
