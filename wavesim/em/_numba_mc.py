"""Kernel Numba del Monte Carlo de fotones (backend opcional de ``montecarlo.simulate``).

Misma física que el backend NumPy (``montecarlo._run_batch_numpy``), pero un
fotón cada vez en un bucle escalar: sin vectorizar, Numba lo compila a código
máquina y no hay que arrastrar arrays de estado ni compactarlos. Las dos
implementaciones usan generadores distintos, así que no dan la misma secuencia
de fotones: coinciden sólo en sentido estadístico (los tests lo comprueban).
"""

from __future__ import annotations

import numpy as np
from numba import njit

C0 = 299_792_458.0
WTH = 1e-4  # ruleta rusa por debajo de este peso (como MCML)
CHANCE = 0.1
MAX_COPIES = 5000  # copias que puede dejar un fotón al dividirse; pasado esto sigue solo y sin cambiar de peso


@njit(cache=True)
def eikonal(cost, source, dx):
    """Camino de coste mínimo desde las celdas ``source`` a todas las demás (``tau``), con ``cost`` por metro.

    Barrido rápido con las ocho vecinas: el coste de un paso es la media de las dos celdas por su longitud. Las celdas
    con ``cost < 0`` no se cruzan. Da la profundidad óptica hasta una frontera, de la que sale la importancia
    ``exp(-tau)`` con que se dividen los fotones (``montecarlo.importance_toward``).
    """
    nz, nx = cost.shape
    tau = np.full((nz, nx), 1e300)
    for iz in range(nz):
        for ix in range(nx):
            if source[iz, ix]:
                tau[iz, ix] = 0.0
    for _ in range(200):
        changed = False
        for pz in (1, -1):
            for px in (1, -1):
                for a in range(nz):
                    iz = a if pz > 0 else nz - 1 - a
                    for b in range(nx):
                        ix = b if px > 0 else nx - 1 - b
                        if cost[iz, ix] < 0.0:
                            continue
                        best = tau[iz, ix]
                        for dz in (-1, 0, 1):
                            for dxx in (-1, 0, 1):
                                jz, jx = iz + dz, ix + dxx
                                if (dz == 0 and dxx == 0) or jz < 0 or jz >= nz or jx < 0 or jx >= nx:
                                    continue
                                if cost[jz, jx] < 0.0 or tau[jz, jx] >= 1e299:
                                    continue
                                step = 1.0 if dz == 0 or dxx == 0 else 1.4142135623730951
                                cand = tau[jz, jx] + 0.5 * (cost[iz, ix] + cost[jz, jx]) * step * dx
                                if cand < best:
                                    best = cand
                        if best < tau[iz, ix] - 1e-12:
                            tau[iz, ix] = best
                            changed = True
        if not changed:
            break
    return tau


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
def _soft_at(soft, iz, ix, periodic):
    """Valor del índice suavizado en una celda; fuera de la malla es 0 (el exterior), o da la vuelta en x."""
    nz, nx = soft.shape
    if iz < 0 or iz >= nz:
        return 0.0
    if ix < 0 or ix >= nx:
        if not periodic:
            return 0.0
        ix = ix % nx
    return soft[iz, ix]


@njit(cache=True)
def _soft_normal(soft, iz, ix, niz, nix, axis_x, sgn, ux, uz, n1, n2, periodic):
    """Normal de la superficie que cruza el fotón, del gradiente del índice suavizado (como ``montecarlo3d._cross``).

    Devuelve ``(vale, coseno, nx, nz)``: la normal apunta hacia donde va el fotón, del índice ``n1`` al ``n2``. No vale
    si no hay gradiente claro o si apunta hacia atrás respecto de la cara: entonces se usa la normal de la cara.
    """
    nz_, nx_ = soft.shape
    sx = _soft_at(soft, iz, ix + 1, periodic) - _soft_at(soft, iz, ix - 1, periodic)
    sz = _soft_at(soft, iz + 1, ix, periodic) - _soft_at(soft, iz - 1, ix, periodic)
    if 0 <= niz < nz_ and 0 <= nix < nx_:
        sx += _soft_at(soft, niz, nix + 1, periodic) - _soft_at(soft, niz, nix - 1, periodic)
        sz += _soft_at(soft, niz + 1, nix, periodic) - _soft_at(soft, niz - 1, nix, periodic)
    size = np.sqrt(sx * sx + sz * sz)
    if size > 1e-3 * abs(n2 - n1):
        turn = (1.0 if n2 > n1 else -1.0) / size
        px, pz = turn * sx, turn * sz
        c = px * ux + pz * uz
        face = (px if axis_x else pz) * sgn
        if c > 1e-3 and face > 0.0:
            return True, c, px, pz
    return False, 0.0, 0.0, 0.0


@njit(cache=True)
def _reflect(ux, uz, ci, nrx, nrz, axis_x, sgn):
    """Dirección en el plano tras reflejarse en la normal ``(nrx, nrz)`` que apunta hacia donde iba el fotón."""
    ux -= 2.0 * ci * nrx
    uz -= 2.0 * ci * nrz
    if (ux if axis_x else uz) * sgn > 0.0:  # tiene que volver hacia atrás
        if axis_x:
            ux = -ux
        else:
            uz = -uz
    return ux, uz


@njit(cache=True, nogil=True)
def run_batch(seed, nphot, mua, mus, gmap, nmap, tissue, dx, n_out, periodic, kind, src_iz, src_ix, src_x, src_z,
              dt_bin, flu, absorbed, flu_t, prof_top, prof_bot, prof_side, tof_top, tof_bot, acc, soft, imp,
              sq_out, sq_col):
    """Lanza ``nphot`` fotones y acumula en los arrays de salida (todos float64, se suman in situ).

    ``kind``: 0 haz ancho (columnas ``src_ix``/``src_iz``), 1 haz fino (``src_x`` fija), 2 fuente isótropa en
    ``(src_x, src_z)``. ``acc[0]`` = reflexión especular, ``acc[1]`` = peso transmitido sin
    haberse dispersado nunca (balístico). Los arrays con tiempo tienen tamaño 0 (``flu_t``) o 1
    (``tof_*``) si no se piden. ``soft``: índice de refracción suavizado (``montecarlo._soft_index``) del que sale la
    normal en las superficies curvas; de tamaño 1 si se usa la normal de la cara de la celda. ``imp``: importancia de
    cada celda (de tamaño 1 si no se divide): al pasar a una de más importancia el fotón se divide en tantos como la
    razón (cada uno con el peso entre la razón), y al pasar a una de menos juega a la ruleta con la razón como
    probabilidad. El peso por la importancia no cambia, así que la media sigue siendo la misma. Con división se suman
    además los cuadrados de lo que saca cada fotón fuente (con todas sus copias) por arriba y por abajo: ``sq_out``
    (2,) el total y ``sq_col`` (2, nx) columna a columna.
    """
    np.random.seed(seed)
    nz, nx = mua.shape
    nt = flu_t.shape[0]
    use_t = nt > 0
    use_soft = soft.size > 1
    use_imp = imp.size > 1
    stack = np.empty((MAX_COPIES if use_imp else 1, 12))
    ntof = tof_top.shape[0]
    wdx = nx * dx
    own = np.zeros((2, nx))  # lo que lleva sacado el fotón fuente en curso, arriba y abajo
    for _ in range(nphot):
        # ---- lanzamiento
        uy = 0.0
        ux = 0.0
        if kind == 2:
            ix = min(max(int(src_x / dx), 0), nx - 1)
            iz = min(max(int(src_z / dx), 0), nz - 1)
            x = src_x
            z = src_z
            uz = 2.0 * np.random.random() - 1.0
            ph = 2.0 * np.pi * np.random.random()
            s = np.sqrt(max(1.0 - uz * uz, 0.0))
            ux = s * np.cos(ph)
            uy = s * np.sin(ph)
            w = 1.0
        else:
            k = int(np.random.random() * src_ix.shape[0]) if kind == 0 else 0
            ix = src_ix[k]
            iz = src_iz[k]
            x = (ix + np.random.random()) * dx if kind == 0 else src_x
            z = iz * dx
            uz = 1.0
            rsp, _ct = _fresnel(n_out, nmap[iz, ix], 1.0)
            acc[0] += rsp
            w = 1.0 - rsp
        tau = -np.log(1.0 - np.random.random())
        t = 0.0
        scattered = False
        alive = True
        nstack = 0
        ncopies = 0
        capped = False
        i0 = imp[iz, ix] if use_imp else 1.0  # los pesos se comparan con la importancia de donde nació el fotón
        while alive:
            # el paso libre usa mu_s: la absorción se aplica de forma continua a lo largo del segmento,
            # de modo que la atenuación del haz balístico sigue siendo exp(-mu_t l)
            ms = mus[iz, ix]
            s_ev = tau / ms if ms > 0.0 else 1e300
            # distancia a la siguiente pared de celda
            if ux > 0.0:
                dxb = ((ix + 1) * dx - x) / ux
            elif ux < 0.0:
                dxb = (ix * dx - x) / ux
            else:
                dxb = 1e300
            if uz > 0.0:
                dzb = ((iz + 1) * dx - z) / uz
            elif uz < 0.0:
                dzb = (iz * dx - z) / uz
            else:
                dzb = 1e300
            axis_x = dxb < dzb
            db = max(dxb if axis_x else dzb, 0.0)
            hit = db < s_ev
            ell = db if hit else s_ev
            # absorción continua: peso perdido y fluencia por estimador de longitud de traza
            a = mua[iz, ix] * ell
            if a > 1e-8:
                f = -np.expm1(-a)
                dw = w * f
                trk = w * ell * f / a
            else:
                dw = w * a
                trk = w * ell * (1.0 - 0.5 * a)
            flu[iz, ix] += trk
            absorbed[iz, ix] += dw
            if use_t:
                it = int((t + 0.5 * nmap[iz, ix] * ell / C0) / dt_bin)
                if it < nt:
                    flu_t[it, iz, ix] += trk
            w -= dw
            t += nmap[iz, ix] * ell / C0
            x += ux * ell
            z += uz * ell
            if not hit:
                # ---- dispersión Henyey-Greenstein
                g = gmap[iz, ix]
                u = np.random.random()
                if g == 0.0:
                    ct = 2.0 * u - 1.0
                else:
                    q = (1.0 - g * g) / (1.0 - g + 2.0 * g * u)
                    ct = (1.0 + g * g - q * q) / (2.0 * g)
                ct = min(max(ct, -1.0), 1.0)
                st = np.sqrt(1.0 - ct * ct)
                ph = 2.0 * np.pi * np.random.random()
                cp = np.cos(ph)
                sp = np.sin(ph)
                if abs(uz) > 0.99999:
                    ux = st * cp
                    uy = st * sp
                    uz = ct if uz > 0.0 else -ct
                else:
                    tmp = np.sqrt(1.0 - uz * uz)
                    nux = st * (ux * uz * cp - uy * sp) / tmp + ux * ct
                    nuy = st * (uy * uz * cp + ux * sp) / tmp + uy * ct
                    uz = -st * cp * tmp + uz * ct
                    ux = nux
                    uy = nuy
                scattered = True
                tau = -np.log(1.0 - np.random.random())
            else:
                tau -= ms * ell
                # ---- cruce de pared: celda vecina
                if axis_x:
                    sgn = 1 if ux > 0.0 else -1
                    nix = ix + sgn
                    niz = iz
                    ci = abs(ux)
                    x = (ix + 1) * dx if sgn > 0 else ix * dx
                else:
                    sgn = 1 if uz > 0.0 else -1
                    nix = ix
                    niz = iz + sgn
                    ci = abs(uz)
                    z = (iz + 1) * dx if sgn > 0 else iz * dx
                wrapped = False
                if axis_x and periodic:
                    if nix < 0:
                        nix = nx - 1
                        wrapped = True
                    elif nix >= nx:
                        nix = 0
                        wrapped = True
                outside = nix < 0 or nix >= nx or niz < 0 or niz >= nz
                if not outside:
                    outside = not tissue[niz, nix]
                n1 = nmap[iz, ix]
                n2 = n_out if outside else nmap[niz, nix]
                # la normal es la de la cara, o la del contorno suavizado si la superficie es curva
                nrx = float(sgn) if axis_x else 0.0
                nrz = 0.0 if axis_x else float(sgn)
                if use_soft and n1 != n2:
                    ok, c, px, pz = _soft_normal(soft, iz, ix, niz, nix, axis_x, sgn, ux, uz, n1, n2, periodic)
                    if ok:
                        ci, nrx, nrz = c, px, pz
                rf, ctr = _fresnel(n1, n2, ci)
                if outside:
                    we = w * (1.0 - rf)
                    if axis_x:
                        prof_side[0 if sgn < 0 else 1, iz] += we
                    else:
                        it = 0
                        if ntof > 1:
                            it = min(int(t / dt_bin), ntof - 1)  # el último hueco es el desbordamiento
                        if sgn < 0:
                            prof_top[ix] += we
                            if use_imp:
                                own[0, ix] += we
                            tof_top[it] += we
                        else:
                            prof_bot[ix] += we
                            if use_imp:
                                own[1, ix] += we
                            tof_bot[it] += we
                            if not scattered:
                                acc[1] += we
                    w *= rf
                    ux, uz = _reflect(ux, uz, ci, nrx, nrz, axis_x, sgn)
                elif np.random.random() < rf:
                    ux, uz = _reflect(ux, uz, ci, nrx, nrz, axis_x, sgn)
                else:
                    if n1 != n2:
                        r = n1 / n2
                        ux, uz = r * (ux - ci * nrx) + ctr * nrx, r * (uz - ci * nrz) + ctr * nrz
                        uy *= r
                        # con la normal suavizada la dirección nueva puede quedar del lado malo de la cara
                        if (ux if axis_x else uz) * sgn < 0.0:
                            if axis_x:
                                ux = -ux
                            else:
                                uz = -uz
                    ratio = imp[niz, nix] / imp[iz, ix] if use_imp else 1.0
                    ix = nix
                    iz = niz
                    if wrapped:
                        x = 0.0 if nix == 0 else wdx
                    if ratio > 1.0:
                        # sin sitio para las copias (o con un salto mayor que todo el cupo) el fotón no se divide:
                        # sigue solo y con su peso, que no sesga la media y acota el trabajo por fotón
                        m = 1
                        split = ratio < MAX_COPIES
                        if split:
                            m = int(ratio)
                            if np.random.random() < ratio - m:
                                m += 1
                            split = ncopies + m - 1 <= MAX_COPIES
                        if split:
                            w /= ratio
                            ncopies += m - 1
                        else:
                            m = 1
                            if not capped:
                                capped = True
                                acc[2] += 1.0  # se cuenta el fotón fuente, una vez
                        # las copias empiezan donde está el fotón, cada una con su propia distancia a la próxima
                        # interacción (el paso libre no tiene memoria)
                        for _c in range(m - 1):
                            stack[nstack, 0] = ix
                            stack[nstack, 1] = iz
                            stack[nstack, 2] = x
                            stack[nstack, 3] = z
                            stack[nstack, 4] = ux
                            stack[nstack, 5] = uy
                            stack[nstack, 6] = uz
                            stack[nstack, 7] = w
                            stack[nstack, 8] = -np.log(1.0 - np.random.random())
                            stack[nstack, 9] = t
                            stack[nstack, 10] = 1.0 if scattered else 0.0
                            stack[nstack, 11] = i0
                            nstack += 1
                    elif ratio < 1.0:
                        if np.random.random() < ratio:
                            w /= ratio
                        else:
                            w = 0.0
            if (w * imp[iz, ix] / i0 if use_imp else w) < WTH:
                if w <= 0.0:
                    alive = False
                elif np.random.random() < CHANCE:
                    w /= CHANCE
                else:
                    alive = False
            if not alive and nstack > 0:  # sigue con una de las copias pendientes
                nstack -= 1
                ix = int(stack[nstack, 0])
                iz = int(stack[nstack, 1])
                x = stack[nstack, 2]
                z = stack[nstack, 3]
                ux = stack[nstack, 4]
                uy = stack[nstack, 5]
                uz = stack[nstack, 6]
                w = stack[nstack, 7]
                tau = stack[nstack, 8]
                t = stack[nstack, 9]
                scattered = stack[nstack, 10] > 0.5
                i0 = stack[nstack, 11]
                alive = True
        if use_imp:
            for side in range(2):
                out = 0.0
                for i in range(nx):
                    we = own[side, i]
                    if we > 0.0:
                        out += we
                        sq_col[side, i] += we * we
                        own[side, i] = 0.0
                sq_out[side] += out * out
