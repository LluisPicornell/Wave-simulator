"""Núcleo del transporte: una historia detrás de otra, con Numba si está instalado.

Fotones por el método de Woodcock (el recorrido libre se sortea con el mayor coeficiente del cuerpo y las colisiones
ficticias se descartan); electrones, positrones y protones con historia condensada de clase II: las pérdidas mayores que
el corte se simulan una a una y el resto, de forma continua. La dispersión múltiple se aplica de una vez en un punto al
azar de cada paso (la bisagra de PENELOPE y DPM), sorteada de la distribución exacta de Goudsmit y Saunderson. Los pasos
no se paran en las fronteras: lo que se gasta en cada celda depende de su material.

Longitudes en cm y energías en MeV. Todo el azar sale de un generador propio por historia, así que el resultado no
depende del número de hilos.
"""

from __future__ import annotations

import math

import numpy as np

from .atoms import ENERGY, HC_ANGSTROM, MEC2, MPC2
from .stopping import PROTON_MIN

try:
    from numba import njit
    HAS_NUMBA = True
except ImportError:
    HAS_NUMBA = False

    def njit(*args, **kwargs):
        """Sin Numba el núcleo es Python corriente: el mismo resultado, cientos de veces más despacio."""
        return args[0] if args and callable(args[0]) else (lambda f: f)

PHOTON, ELECTRON, POSITRON, PROTON = 0, 1, 2, 3
LOG_E0 = math.log(ENERGY[0])
INV_DLOG = 1.0 / (math.log(ENERGY[1]) - LOG_E0)
N_E = ENERGY.size
STACK = 8192  # partículas pendientes de una historia; un electrón de 300 MeV puede juntar más de mil
TWO_PI = 2.0 * math.pi
MASK = 0xFFFFFFFFFFFFFFFF
#: Por debajo de esta energía un electrón que no puede salir de su celda se para en ella sin seguirlo.
LOCAL_STOP = 1.0


# --------------------------------------------------------------------------
# Azar: xoroshiro128+ con una semilla por historia (splitmix64)
# --------------------------------------------------------------------------
@njit(cache=True)
def _mix(x):
    x = (x + np.uint64(0x9E3779B97F4A7C15)) & np.uint64(MASK)
    z = x
    z = ((z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)) & np.uint64(MASK)
    z = ((z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)) & np.uint64(MASK)
    return x, z ^ (z >> np.uint64(31))


@njit(cache=True)
def seed_state(state, seed, history):
    x = np.uint64(seed) * np.uint64(0xD1342543DE82EF95) + np.uint64(history)
    x, state[0] = _mix(x)
    x, state[1] = _mix(x)


@njit(cache=True)
def rand(state):
    """Uniforme en (0, 1)."""
    s0, s1 = state[0], state[1]
    out = s0 + s1
    s1 ^= s0
    state[0] = ((s0 << np.uint64(24)) | (s0 >> np.uint64(40))) ^ s1 ^ (s1 << np.uint64(16))
    state[1] = (s1 << np.uint64(37)) | (s1 >> np.uint64(27))
    return ((out >> np.uint64(11)) + 0.5) * 1.1102230246251565e-16


# --------------------------------------------------------------------------
# Geometría
# --------------------------------------------------------------------------
@njit(cache=True)
def _turn(u, v, w, cosine, phi):
    """Gira la dirección ``(u, v, w)`` un ángulo polar de coseno ``cosine`` y azimut ``phi``."""
    sine = math.sqrt(max(1.0 - cosine * cosine, 0.0))
    a, b = sine * math.cos(phi), sine * math.sin(phi)
    perp = u * u + v * v
    if perp > 1e-12:
        r = math.sqrt(perp)
        nu = u * cosine + (u * w * a - v * b) / r
        nv = v * cosine + (v * w * a + u * b) / r
        nw = w * cosine - r * a
    else:
        nu, nv, nw = a, b * (1.0 if w > 0 else -1.0), cosine * (1.0 if w > 0 else -1.0)
    norm = 1.0 / math.sqrt(nu * nu + nv * nv + nw * nw)
    return nu * norm, nv * norm, nw * norm


@njit(cache=True)
def _enter(x, y, z, u, v, w, size):
    """Distancia hasta la caja ``[0, size]``; -1 si no la toca y 0 si ya está dentro."""
    near, far = 0.0, 1e30
    for p, d, top in ((x, u, size[0]), (y, v, size[1]), (z, w, size[2])):
        if abs(d) < 1e-14:
            if p < 0.0 or p > top:
                return -1.0
        else:
            a, b = -p / d, (top - p) / d
            if a > b:
                a, b = b, a
            near, far = max(near, a), min(far, b)
    return near if near < far else -1.0


@njit(cache=True)
def _wall(p, d, i, h):
    """Distancia a la siguiente pared de la celda ``i`` a lo largo de un eje."""
    if d > 1e-14:
        return ((i + 1) * h - p) / d
    if d < -1e-14:
        return (i * h - p) / d
    return 1e30


@njit(cache=True)
def _row(energy):
    """Fila y fracción de ``energy`` en las tablas."""
    f = (math.log(energy) - LOG_E0) * INV_DLOG
    if f <= 0.0:
        return 0, 0.0
    i = int(f)
    if i >= N_E - 1:
        return N_E - 2, 1.0
    return i, f - i


@njit(cache=True)
def _push(stack, n, kind, energy, x, y, z, u, v, w, weight):
    """Apila una partícula; devuelve cuántas hay."""
    if n >= STACK:
        raise RuntimeError("demasiadas partículas secundarias: sube los cortes de Precision")
    s = stack[n]
    s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7], s[8] = kind, energy, x, y, z, u, v, w, weight
    return n + 1


# --------------------------------------------------------------------------
# Fotones
# --------------------------------------------------------------------------
@njit(cache=True)
def _compton(state, energy, scatter, x_log):
    """``(ε, 1 - cos θ)``: energía que conserva el fotón, con Klein-Nishina por ``S(x)`` del material."""
    k = energy / MEC2
    e0 = 1.0 / (1.0 + 2.0 * k)
    a1, a2 = -math.log(e0), 0.5 * (1.0 - e0 * e0)
    dx = x_log[1] - x_log[0]
    while True:
        if rand(state) * (a1 + a2) < a1:
            e = math.exp(-a1 * rand(state))
        else:
            e = math.sqrt(e0 * e0 + (1.0 - e0 * e0) * rand(state))
        t = (1.0 - e) / (k * e)
        if rand(state) > 1.0 - e * t * (2.0 - t) / (1.0 + e * e):
            continue
        x = energy / HC_ANGSTROM * math.sqrt(max(0.5 * t, 1e-30))
        f = (math.log(x) - x_log[0]) / dx
        if f <= 0.0:
            s = scatter[0] * math.exp(2.0 * f * dx)
        elif f >= scatter.size - 1:
            s = 1.0
        else:
            i = int(f)
            s = scatter[i] + (f - i) * (scatter[i + 1] - scatter[i])
        if rand(state) <= s:
            return e, t


@njit(cache=True)
def _rayleigh(state, energy, x2, form2):
    """``cos θ`` de la dispersión coherente, con ``F(x)²`` invertida y el factor de Thomson por rechazo."""
    top = (energy / HC_ANGSTROM) ** 2
    n = x2.size
    if top <= x2[0]:
        full = form2[0] * top / x2[0]
    elif top >= x2[n - 1]:
        full = form2[n - 1]
    else:
        i = np.searchsorted(x2, top) - 1
        full = form2[i] + (form2[i + 1] - form2[i]) * (top - x2[i]) / (x2[i + 1] - x2[i])
    while True:
        c = rand(state) * full
        if c <= form2[0]:
            q = x2[0] * c / form2[0]
        else:
            i = min(np.searchsorted(form2, c) - 1, n - 2)
            q = x2[i] + (x2[i + 1] - x2[i]) * (c - form2[i]) / max(form2[i + 1] - form2[i], 1e-300)
        cosine = 1.0 - 2.0 * min(q / top, 1.0)
        if 2.0 * rand(state) <= 1.0 + cosine * cosine:
            return cosine


@njit(cache=True)
def _photoelectron(state, energy):
    """``cos θ`` del fotoelectrón (Sauter, capa K)."""
    tau = energy / MEC2
    gamma = tau + 1.0
    beta = math.sqrt(tau * (tau + 2.0)) / gamma
    a = 1.0 / beta - 1.0
    b = 0.5 * beta * gamma * tau * (gamma - 2.0)
    top = 2.0 * (1.0 / a + b)
    while True:
        r = rand(state)
        nu = 2.0 * a * (2.0 * r + (a + 2.0) * math.sqrt(r)) / ((a + 2.0) ** 2 - 4.0 * r)
        if rand(state) * top <= (2.0 - nu) * (1.0 / (a + nu) + b):
            return 1.0 - nu


@njit(cache=True)
def _dipole(state, energy):
    """``cos θ`` con densidad ``(1 - β cos θ)⁻²``, para el frenado y los pares."""
    tau = energy / MEC2
    beta = math.sqrt(tau * (tau + 2.0)) / (tau + 1.0)
    c = 2.0 * rand(state) - 1.0
    return (c + beta) / (1.0 + beta * c)


@njit(cache=True)
def _screened(b):
    b2 = b * b
    at = b * math.atan(1.0 / b)
    bracket = 4.0 - 4.0 * at - 3.0 * math.log1p(1.0 / b2)
    common = -2.0 * math.log1p(b2)
    return 7.0 / 3.0 + common - 6.0 * at - b2 * bracket, 11.0 / 6.0 + common - 3.0 * at + 0.5 * b2 * bracket


@njit(cache=True)
def _pair_share(state, energy):
    """Fracción de la energía del fotón que se lleva el electrón (Bethe-Heitler apantallado, con Z = 7.4)."""
    k = energy / MEC2
    e0 = 1.0 / k
    if k < 4.0:
        return e0 + (1.0 - 2.0 * e0) * rand(state)
    r = 57.0  # 183 exp(-1/2) Z^(-1/3); el reparto apenas depende de Z
    g0 = 4.0 * math.log(r)
    g1, g2 = _screened(2.0 * r / k)
    p1, p2 = max(g1 + g0, 0.0), max(g2 + g0, 1e-9)
    w = 2.0 * (0.5 - e0) ** 2 * p1 / 3.0
    while True:
        if rand(state) * (w + p2) < w:
            c = 2.0 * rand(state) - 1.0
            e = 0.5 + (0.5 - e0) * math.copysign(abs(c) ** (1.0 / 3.0), c)
            f1, f2 = _screened(r / (2.0 * k * e * (1.0 - e)))
            if rand(state) * p1 <= f1 + g0:
                return e
        else:
            e = e0 + (1.0 - 2.0 * e0) * rand(state)
            f1, f2 = _screened(r / (2.0 * k * e * (1.0 - e)))
            if rand(state) * p2 <= f2 + g0:
                return e


@njit(cache=True)
def _photon(state, energy, x, y, z, u, v, w, weight, stack, n, t, cells, size, h, dose, cuts, generation):
    """Sigue un fotón hasta que se absorbe (devuelve energía 0) o sale (devuelve cómo sale)."""
    nx, ny, nz = cells.shape[2], cells.shape[1], cells.shape[0]
    while True:
        i, f = _row(energy)
        major = t.majorant[i] + f * (t.majorant[i + 1] - t.majorant[i])
        while True:
            s = -math.log(rand(state)) / major
            x, y, z = x + s * u, y + s * v, z + s * w
            if not (0.0 < x < size[0] and 0.0 < y < size[1] and 0.0 < z < size[2]):
                return n, energy, x, y, z, u, v, w, generation
            a, b, c = min(int(x / h[0]), nx - 1), min(int(y / h[1]), ny - 1), min(int(z / h[2]), nz - 1)
            m = cells[c, b, a]
            if rand(state) * major < t.density[m] * (t.mu[m, i] + f * (t.mu[m, i + 1] - t.mu[m, i])):
                break
        generation += 1
        r = rand(state)
        if r < t.share[m, 0, i] + f * (t.share[m, 0, i + 1] - t.share[m, 0, i]):
            e, one = _compton(state, energy, t.scatter[m], t.x_log)
            phi = TWO_PI * rand(state)
            out, cosine = e * energy, 1.0 - one
            kick = energy - out
            if kick > cuts[1]:
                p = math.sqrt(energy * energy + out * out - 2.0 * energy * out * cosine)
                d = _turn(u, v, w, min((energy - out * cosine) / p, 1.0), phi + math.pi)
                n = _push(stack, n, ELECTRON, kick, x, y, z, d[0], d[1], d[2], weight)
            else:
                dose[c, b, a] += weight * kick
            u, v, w = _turn(u, v, w, cosine, phi)
            energy = out
        elif r < t.share[m, 1, i] + f * (t.share[m, 1, i + 1] - t.share[m, 1, i]):
            local, shine = energy, 0.0
            r = rand(state)
            for j in range(t.fluor.shape[1]):
                if r < t.fluor[m, j, i]:
                    line = t.fluor_line[m, j]
                    shine = line[1] if rand(state) < line[3] else line[2]
                    if shine > cuts[0] and energy > line[0]:
                        c1 = 2.0 * rand(state) - 1.0
                        d = _turn(0.0, 0.0, 1.0, c1, TWO_PI * rand(state))
                        n = _push(stack, n, PHOTON, shine, x, y, z, d[0], d[1], d[2], weight)
                        local = line[0] - shine
                    else:
                        local, shine = 0.0, 0.0
                    break
            kick = energy - shine - (local if shine > 0.0 else 0.0)
            if kick > cuts[1]:
                d = _turn(u, v, w, _photoelectron(state, kick), TWO_PI * rand(state))
                n = _push(stack, n, ELECTRON, kick, x, y, z, d[0], d[1], d[2], weight)
                dose[c, b, a] += weight * (energy - shine - kick)
            else:
                dose[c, b, a] += weight * (energy - shine)
            return n, 0.0, x, y, z, u, v, w, generation
        elif r < t.share[m, 2, i] + f * (t.share[m, 2, i + 1] - t.share[m, 2, i]):
            u, v, w = _turn(u, v, w, _rayleigh(state, energy, t.x2, t.form2[m]), TWO_PI * rand(state))
        elif energy > 2.0 * MEC2:
            kinetic = energy - 2.0 * MEC2
            first = min(max(_pair_share(state, energy) * energy - MEC2, 0.0), kinetic)
            phi = TWO_PI * rand(state)
            for kind, e, turn in ((ELECTRON, first, 0.0), (POSITRON, kinetic - first, math.pi)):
                d = _turn(u, v, w, _dipole(state, max(e, 1e-6)), phi + turn)
                if e > cuts[1]:
                    n = _push(stack, n, kind, e, x, y, z, d[0], d[1], d[2], weight)
                else:
                    dose[c, b, a] += weight * e
                    if kind == POSITRON:
                        n = _annihilate(state, x, y, z, weight, stack, n)
            return n, 0.0, x, y, z, u, v, w, generation
        if energy < cuts[0]:
            dose[c, b, a] += weight * energy
            return n, 0.0, x, y, z, u, v, w, generation


@njit(cache=True)
def _annihilate(state, x, y, z, weight, stack, n):
    """Positrón parado: dos fotones de 511 keV en direcciones opuestas."""
    u, v, w = _turn(0.0, 0.0, 1.0, 2.0 * rand(state) - 1.0, TWO_PI * rand(state))
    n = _push(stack, n, PHOTON, MEC2, x, y, z, u, v, w, weight)
    return _push(stack, n, PHOTON, MEC2, x, y, z, -u, -v, -w, weight)


# --------------------------------------------------------------------------
# Electrones y positrones
# --------------------------------------------------------------------------
@njit(cache=True)
def _moller(state, energy, cut):
    """Fracción de la energía que cede un electrón a otro, entre ``cut / energy`` y 1/2."""
    e0 = cut / energy
    g = 1.0 + energy / MEC2
    a, b = ((g - 1.0) / g) ** 2, (2.0 * g - 1.0) / (g * g)
    top = max(1.0, 2.0 + 0.25 * a - b)
    while True:
        e = e0 / (1.0 - rand(state) * (1.0 - 2.0 * e0))
        r = e / (1.0 - e)
        if rand(state) * top <= 1.0 + r * r + a * e * e - b * r:
            return e


@njit(cache=True)
def _bhabha(state, energy, cut):
    """Lo mismo para un positrón, entre ``cut / energy`` y 1."""
    e0 = cut / energy
    tau = energy / MEC2
    beta2 = tau * (tau + 2.0) / (tau + 1.0) ** 2
    y = 1.0 / (tau + 2.0)
    z = 1.0 - 2.0 * y
    b1, b2, b3, b4 = 2.0 - y * y, z * (3.0 + y * y), z * z + z ** 3, z ** 3
    while True:
        e = e0 / (1.0 - rand(state) * (1.0 - e0))
        if rand(state) <= 1.0 - beta2 * e * (b1 - e * (b2 - e * (b3 - e * b4))):
            return e


@njit(cache=True)
def _fluctuate(state, mean, variance):
    """Pérdida al azar con esa media y esa varianza.

    La forma da igual: al cabo de unos pasos la suma es gaussiana. Con pasos cortos lo normal es no perder nada.
    """
    if mean <= 0.0:  # un paso que acaba justo en la frontera de la que parte
        return 0.0
    if mean * mean > 3.0 * variance:
        return mean + (2.0 * rand(state) - 1.0) * math.sqrt(3.0 * variance)
    top = 1.5 * (variance / mean + mean)
    r = rand(state) * top / (2.0 * mean)
    return r * top if r < 1.0 else 0.0


@njit(cache=True)
def _electron(state, charge, energy, x, y, z, u, v, w, weight, stack, n, t, cells, size, h, dose, cuts):
    """Sigue un electrón (``charge`` 0) o un positrón (1) hasta que se para o sale."""
    nx, ny, nz = cells.shape[2], cells.shape[1], cells.shape[0]
    a, b, c = min(int(x / h[0]), nx - 1), min(int(y / h[1]), ny - 1), min(int(z / h[2]), nz - 1)
    collisions = -math.log(rand(state))
    i, f = _row(energy)
    before, after = 0.0, 0.0  # fuerza de dispersión que queda hasta la bisagra y después de ella
    turned, row = True, 0
    while True:
        m = cells[c, b, a]
        rho = t.density[m]
        if after <= 0.0 and turned:
            # la fila se elige aquí y se guarda: la tabla del ángulo vale para esta fuerza y no para otra
            row = min(int(0.25 * (i + f) + rand(state)), t.step.size - 1)
            before = t.step[row] * rand(state)
            after, turned = t.step[row] - before, False
        loss = rho * (t.loss[m, charge, i] + f * (t.loss[m, charge, i + 1] - t.loss[m, charge, i]))
        if energy < LOCAL_STOP:
            reach = (t.range[m, charge, i] + f * (t.range[m, charge, i + 1] - t.range[m, charge, i])) / rho
            room = min(x - a * h[0], (a + 1) * h[0] - x, y - b * h[1], (b + 1) * h[1] - y, z - c * h[2],
                       (c + 1) * h[2] - z)
            if reach < room or energy <= cuts[1]:
                dose[c, b, a] += weight * energy
                return _annihilate(state, x, y, z, weight, stack, n) if charge else n
        hard = rho * (t.hard[m, charge, i] + f * (t.hard[m, charge, i + 1] - t.hard[m, charge, i]))
        bend = rho * (t.transport[m, charge, i] + f * (t.transport[m, charge, i + 1] - t.transport[m, charge, i]))
        wx, wy, wz = _wall(x, u, a, h[0]), _wall(y, v, b, h[1]), _wall(z, w, c, h[2])
        wall = max(min(wx, wy, wz), 0.0)
        strike = collisions / hard if hard > 0.0 else 1e30
        hinge = (after if turned else before) / bend
        hinge *= 1.0 - min(loss * hinge / energy, 0.3)  # la desviación crece como 1 / E² mientras se frena
        path = min(wall, strike, hinge, 0.15 * energy / loss)
        # punto medio: la pérdida y la desviación se evalúan con la energía a mitad del tramo
        middle = max(energy - 0.5 * loss * path, 0.5 * energy)
        i, f = _row(middle)
        lost = min(path * rho * (t.loss[m, charge, i] + f * (t.loss[m, charge, i + 1] - t.loss[m, charge, i])), energy)
        bend = rho * (t.transport[m, charge, i] + f * (t.transport[m, charge, i + 1] - t.transport[m, charge, i]))
        spread = path * rho * (t.spread[m, charge, i] + f * (t.spread[m, charge, i + 1] - t.spread[m, charge, i]))
        lost = min(_fluctuate(state, lost, spread), energy)
        dose[c, b, a] += weight * lost
        energy -= lost
        x, y, z = x + path * u, y + path * v, z + path * w
        collisions = max(collisions - path * hard, 0.0)  # el redondeo no puede dejarlo negativo
        if turned:  # al llegar al final se pone a cero: el redondeo podría dejar un resto que no se gasta nunca
            after = 0.0 if path == hinge else after - path * bend
        else:
            before = 0.0 if path == hinge else max(before - path * bend, 0.0)
        if energy <= cuts[1]:
            dose[c, b, a] += weight * energy
            return _annihilate(state, x, y, z, weight, stack, n) if charge else n
        i, f = _row(energy)
        if path == wall:
            if wx <= wy and wx <= wz:
                a += 1 if u > 0 else -1
                x = (a if u > 0 else a + 1) * h[0]
            elif wy <= wz:
                b += 1 if v > 0 else -1
                y = (b if v > 0 else b + 1) * h[1]
            else:
                c += 1 if w > 0 else -1
                z = (c if w > 0 else c + 1) * h[2]
            if a < 0 or b < 0 or c < 0 or a >= nx or b >= ny or c >= nz:
                return n
        elif path == strike:
            collisions = -math.log(rand(state))
            r = rand(state) * (t.hard[m, charge, i] + f * (t.hard[m, charge, i + 1] - t.hard[m, charge, i]))
            photons = t.hard_brem[m, charge, i] + f * (t.hard_brem[m, charge, i + 1] - t.hard_brem[m, charge, i])
            gone = photons + t.hard_ann[m, charge, i] + f * (t.hard_ann[m, charge, i + 1] - t.hard_ann[m, charge, i])
            if r < photons:
                if energy > cuts[0]:
                    table = t.brem[m, min((i + (1 if rand(state) < f else 0) + 2) // 4, t.brem.shape[1] - 1)]
                    g = rand(state) * (table.size - 1)
                    j = int(g)
                    q = table[j] + (g - j) * (table[j + 1] - table[j])
                    k = cuts[0] * math.exp(q * math.log(energy / cuts[0]))
                    d = _turn(u, v, w, _dipole(state, energy), TWO_PI * rand(state))
                    n = _push(stack, n, PHOTON, k, x, y, z, d[0], d[1], d[2], weight)
                    energy -= k
            elif r < gone:
                return _in_flight(state, energy, x, y, z, u, v, w, weight, stack, n)
            elif energy > (cuts[1] if charge else 2.0 * cuts[1]):
                given = energy * (_bhabha(state, energy, cuts[1]) if charge else _moller(state, energy, cuts[1]))
                phi = TWO_PI * rand(state)
                total = energy + 2.0 * MEC2
                left = energy - given
                d = _turn(u, v, w, math.sqrt(given / energy * total / (given + 2.0 * MEC2)), phi)
                n = _push(stack, n, ELECTRON, given, x, y, z, d[0], d[1], d[2], weight)
                if left > 0.0:
                    u, v, w = _turn(u, v, w, math.sqrt(left / energy * total / (left + 2.0 * MEC2)), phi + math.pi)
                energy = left
            if energy <= cuts[1]:
                dose[c, b, a] += weight * energy
                return _annihilate(state, x, y, z, weight, stack, n) if charge else n
            i, f = _row(energy)
        elif not turned and path == hinge:
            turned = True
            table = t.angle[m, charge, row]
            r = (1.0 - math.sqrt(rand(state))) * (table.size - 1)
            j = int(r)
            q = table[j] + (r - j) * (table[j + 1] - table[j])
            s = t.angle_scale[m, charge, row]
            u, v, w = _turn(u, v, w, 1.0 - 2.0 * s * q / (1.0 + s - q), TWO_PI * rand(state))


@njit(cache=True)
def _in_flight(state, energy, x, y, z, u, v, w, weight, stack, n):
    """Aniquilación en vuelo con un electrón parado: dos fotones (Heitler)."""
    tau = energy / MEC2
    g, t2 = tau + 1.0, tau + 2.0
    root = math.sqrt(tau / t2)
    low, high = 0.5 * (1.0 - root), 0.5 * (1.0 + root)
    while True:
        e = low * math.exp(math.log(high / low) * rand(state))
        if rand(state) <= 1.0 - e + (2.0 * g * e - 1.0) / (e * t2 * t2):
            break
    total = energy + 2.0 * MEC2
    p = math.sqrt(tau * t2)
    phi = TWO_PI * rand(state)
    for share, turn in ((e, 0.0), (1.0 - e, math.pi)):
        cosine = min(max((share * t2 - 1.0) / (share * p), -1.0), 1.0)
        d = _turn(u, v, w, cosine, phi + turn)
        n = _push(stack, n, PHOTON, share * total, x, y, z, d[0], d[1], d[2], weight)
    return n


# --------------------------------------------------------------------------
# Protones
# --------------------------------------------------------------------------
@njit(cache=True)
def _delta_ray(state, energy, cut):
    """Energía que un protón da a un electrón, entre ``cut`` y la máxima."""
    g = 1.0 + energy / MPC2
    beta2 = 1.0 - 1.0 / (g * g)
    top = 2.0 * MEC2 * beta2 * g * g / (1.0 + 2.0 * g * MEC2 / MPC2 + (MEC2 / MPC2) ** 2)
    while True:
        given = cut / (1.0 - rand(state) * (1.0 - cut / top))
        if rand(state) <= 1.0 - beta2 * given / top:
            return given, top


@njit(cache=True)
def _nuclear(state, energy, x, y, z, u, v, w, weight, stack, n, t, m, i, f, r):
    """Reacción de un protón. Devuelve ``(n, energía que sigue, dirección, energía que se queda)``."""
    row = min(int(0.25 * (i + f) + rand(state)), t.p_number.size - 1)
    phi = TWO_PI * rand(state)
    if r < t.p_nuclear[m, 0, i] + f * (t.p_nuclear[m, 0, i + 1] - t.p_nuclear[m, 0, i]):
        count = int(t.p_number[row] + rand(state))
        table = t.p_share[row]
        for _ in range(count):
            g = rand(state) * (table.size - 1)
            j = int(g)
            share = table[j] + (g - j) * (table[j + 1] - table[j])
            a = t.p_forward[row, min(int(8.0 * share), 7)]
            q = rand(state)
            cosine = 2.0 * q - 1.0 if abs(a) < 1e-3 else 1.0 + math.log(q + (1.0 - q) * math.exp(-2.0 * a)) / a
            d = _turn(u, v, w, min(max(cosine, -1.0), 1.0), TWO_PI * rand(state))
            n = _push(stack, n, PROTON, share * energy, x, y, z, d[0], d[1], d[2], weight)
        return n, 0.0, u, v, w, t.p_local[row] * energy
    if r < t.p_nuclear[m, 1, i] + f * (t.p_nuclear[m, 1, i + 1] - t.p_nuclear[m, 1, i]):
        table = t.p_elastic[m, row]
        g = rand(state) * (table.size - 1)
        j = int(g)
        mu = min((table[j] + (g - j) * (table[j + 1] - table[j])) ** 2, 1.0)
        recoil = min(2.0 * energy * (energy + 2.0 * MPC2) * mu / t.p_mass[m], 0.5 * energy)
        u, v, w = _turn(u, v, w, 1.0 - 2.0 * mu, phi)
        return n, energy - recoil, u, v, w, recoil
    # con un hidrógeno: isótropa en el centro de masas, y los dos protones siguen
    given = energy * rand(state)
    total = energy + 2.0 * MPC2
    left = energy - given
    d = _turn(u, v, w, math.sqrt(given / energy * total / (given + 2.0 * MPC2)), phi)
    n = _push(stack, n, PROTON, given, x, y, z, d[0], d[1], d[2], weight)
    u, v, w = _turn(u, v, w, math.sqrt(left / energy * total / (left + 2.0 * MPC2)), phi + math.pi)
    return n, left, u, v, w, 0.0


@njit(cache=True)
def _proton(state, energy, x, y, z, u, v, w, weight, stack, n, t, cells, size, h, dose, cuts):
    """Sigue un protón, igual que un electrón: bisagras, rayos delta y reacciones nucleares una a una."""
    nx, ny, nz = cells.shape[2], cells.shape[1], cells.shape[0]
    a, b, c = min(int(x / h[0]), nx - 1), min(int(y / h[1]), ny - 1), min(int(z / h[2]), nz - 1)
    collisions = -math.log(rand(state))
    before, after = 0.0, 0.0
    turned, row = True, 0
    while True:
        m = cells[c, b, a]
        rho = t.density[m]
        i, f = _row(energy)
        reach = (t.p_range[m, i] + f * (t.p_range[m, i + 1] - t.p_range[m, i])) / rho
        room = min(x - a * h[0], (a + 1) * h[0] - x, y - b * h[1], (b + 1) * h[1] - y, z - c * h[2], (c + 1) * h[2] - z)
        if energy <= PROTON_MIN or 1.1 * reach < room:
            dose[c, b, a] += weight * energy
            return n
        if after <= 0.0 and turned:
            row = min(int(0.25 * (i + f) + rand(state)), t.p_step.size - 1)
            before = t.p_step[row] * rand(state)
            after, turned = t.p_step[row] - before, False
        loss = rho * (t.p_loss[m, i] + f * (t.p_loss[m, i + 1] - t.p_loss[m, i]))
        bend = rho * (t.p_transport[m, i] + f * (t.p_transport[m, i + 1] - t.p_transport[m, i]))
        knock = rho * (t.p_hard[m, i] + f * (t.p_hard[m, i + 1] - t.p_hard[m, i]))
        react = rho * (t.p_nuclear[m, 2, i] + f * (t.p_nuclear[m, 2, i + 1] - t.p_nuclear[m, 2, i]))
        wx, wy, wz = _wall(x, u, a, h[0]), _wall(y, v, b, h[1]), _wall(z, w, c, h[2])
        wall = max(min(wx, wy, wz), 0.0)
        strike = collisions / (knock + react) if knock + react > 0.0 else 1e30
        hinge = (after if turned else before) / bend
        hinge *= 1.0 - min(0.9 * loss * hinge / energy, 0.3)
        path = min(wall, strike, hinge, 0.1 * energy / loss)
        i, f = _row(max(energy - 0.5 * loss * path, 0.5 * energy))
        lost = path * rho * (t.p_loss[m, i] + f * (t.p_loss[m, i + 1] - t.p_loss[m, i]))
        spread = path * rho * (t.p_spread[m, i] + f * (t.p_spread[m, i + 1] - t.p_spread[m, i]))
        lost = min(_fluctuate(state, lost, spread), energy)
        bend = rho * (t.p_transport[m, i] + f * (t.p_transport[m, i + 1] - t.p_transport[m, i]))
        dose[c, b, a] += weight * lost
        energy -= lost
        x, y, z = x + path * u, y + path * v, z + path * w
        collisions = max(collisions - path * (knock + react), 0.0)
        if turned:
            after = 0.0 if path == hinge else after - path * bend
        else:
            before = 0.0 if path == hinge else max(before - path * bend, 0.0)
        if energy <= PROTON_MIN:
            dose[c, b, a] += weight * energy
            return n
        if path == wall:
            if wx <= wy and wx <= wz:
                a += 1 if u > 0 else -1
                x = (a if u > 0 else a + 1) * h[0]
            elif wy <= wz:
                b += 1 if v > 0 else -1
                y = (b if v > 0 else b + 1) * h[1]
            else:
                c += 1 if w > 0 else -1
                z = (c if w > 0 else c + 1) * h[2]
            if a < 0 or b < 0 or c < 0 or a >= nx or b >= ny or c >= nz:
                return n
        elif path == strike:
            collisions = -math.log(rand(state))
            r = rand(state) * (knock + react)
            if r < react:
                i, f = _row(energy)
                n, energy, u, v, w, stays = _nuclear(
                    state, energy, x, y, z, u, v, w, weight, stack, n, t, m, i, f, r / rho)
                dose[c, b, a] += weight * stays
                if energy <= PROTON_MIN:
                    dose[c, b, a] += weight * energy
                    return n
            else:
                given, top = _delta_ray(state, energy, cuts[1])
                cosine = math.sqrt(given / top * (top + 2.0 * MEC2) / (given + 2.0 * MEC2))
                d = _turn(u, v, w, min(cosine, 1.0), TWO_PI * rand(state))
                n = _push(stack, n, ELECTRON, given, x, y, z, d[0], d[1], d[2], weight)
                energy -= given
        elif not turned and path == hinge:
            turned = True
            table = t.p_angle[m, row]
            r = (1.0 - math.sqrt(rand(state))) * (table.size - 1)
            j = int(r)
            q = table[j] + (r - j) * (table[j + 1] - table[j])
            s = t.p_scale[m, row]
            u, v, w = _turn(u, v, w, 1.0 - 2.0 * s * q / (1.0 + s - q), TWO_PI * rand(state))


# --------------------------------------------------------------------------
# Lotes
# --------------------------------------------------------------------------
@njit(cache=True)
def _history(state, stack, n, t, cells, size, h, dose, cuts):
    """Vacía la pila: cada partícula se sigue hasta el final y deja en ella las que produce."""
    while n > 0:
        n -= 1
        s = stack[n]
        kind, energy, x, y, z, u, v, w, weight = s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7], s[8]
        if kind == PHOTON:
            n = _photon(state, energy, x, y, z, u, v, w, weight, stack, n, t, cells, size, h, dose, cuts, 0)[0]
        elif kind == PROTON:
            n = _proton(state, energy, x, y, z, u, v, w, weight, stack, n, t, cells, size, h, dose, cuts)
        else:
            n = _electron(state, int(kind) - 1, energy, x, y, z, u, v, w, weight, stack, n, t, cells, size, h, dose,
                          cuts)


@njit(cache=True, nogil=True)
def run_batch(particles, seed, first, t, cells, size, h, dose, cuts):
    """Transporta ``particles`` (tipo, energía, x, y, z, u, v, w, peso) y suma en ``dose`` la energía (MeV)."""
    state = np.zeros(2, np.uint64)
    stack = np.zeros((STACK, 9))
    for p in range(particles.shape[0]):
        seed_state(state, seed, first + p)
        q = particles[p]
        x, y, z = q[2], q[3], q[4]
        d = _enter(x, y, z, q[5], q[6], q[7], size)
        if d < 0.0:
            continue
        if d > 0.0:
            d += 1e-9 * h[2]
        n = _push(stack, 0, q[0], q[1], x + d * q[5], y + d * q[6], z + d * q[7], q[5], q[6], q[7], q[8])
        _history(state, stack, n, t, cells, size, h, dose, cuts)


@njit(cache=True, nogil=True)
def run_projection(count, seed, first, spectrum, t, cells, size, h, deposited, photon_cut, view, detector, image):
    """Lanza ``count`` fotones de un foco puntual hacia un detector plano y suma los que llegan a él.

    ``spectrum``: ``(energías, probabilidad acumulada)``. ``view``: foco, dirección del rayo central, de las columnas y
    de las filas del detector. ``detector``: distancia al foco, media anchura, media altura y relación de la rejilla
    antidifusora. ``image[0]`` son los que llegan sin haber tocado nada e ``image[1]`` los dispersados, por celda. Los
    electrones se quedan donde nacen: a estas energías recorren décimas de milímetro.
    """
    state = np.zeros(2, np.uint64)
    stack = np.zeros((STACK, 9))
    cuts = np.array([photon_cut, 1e30])
    s, d, across, along = view[0], view[1], view[2], view[3]
    far, half_u, half_v, ratio = detector[0], detector[1], detector[2], detector[3]
    rows, columns = image.shape[1], image.shape[2]
    for p in range(count):
        seed_state(state, seed, first + p)
        energy = spectrum[0, min(np.searchsorted(spectrum[1], rand(state)), spectrum.shape[1] - 1)]
        a, b = half_u * (2.0 * rand(state) - 1.0), half_v * (2.0 * rand(state) - 1.0)
        norm = 1.0 / math.sqrt(far * far + a * a + b * b)
        u = (far * d[0] + a * across[0] + b * along[0]) * norm
        v = (far * d[1] + a * across[1] + b * along[1]) * norm
        w = (far * d[2] + a * across[2] + b * along[2]) * norm
        reach = _enter(s[0], s[1], s[2], u, v, w, size)
        if reach < 0.0:
            image[0, min(int((b / half_v + 1.0) * 0.5 * rows), rows - 1),
                  min(int((a / half_u + 1.0) * 0.5 * columns), columns - 1)] += 1.0
            continue
        reach += 1e-9 * h[2]
        n = _push(stack, 0, PHOTON, energy, s[0] + reach * u, s[1] + reach * v, s[2] + reach * w, u, v, w, 1.0)
        primary = 0
        while n > 0:
            n -= 1
            q = stack[n]
            n, energy, x, y, z, u, v, w, generation = _photon(
                state, q[1], q[2], q[3], q[4], q[5], q[6], q[7], q[8], stack, n, t, cells, size, h, deposited, cuts,
                primary)
            primary = 1  # los que queden en la pila son de fluorescencia
            forward = u * d[0] + v * d[1] + w * d[2]
            if energy == 0.0 or forward <= 1e-9:
                continue
            # el último tramo acaba en cualquier punto fuera del cuerpo, a veces más allá del detector: vale su recta
            x, y, z = x - s[0], y - s[1], z - s[2]
            step = (far - x * d[0] - y * d[1] - z * d[2]) / forward
            x, y, z = x + step * u, y + step * v, z + step * w
            a = x * across[0] + y * across[1] + z * across[2]
            b = x * along[0] + y * along[1] + z * along[2]
            if abs(a) >= half_u or abs(b) >= half_v:
                continue
            weight = 1.0
            if generation > 0 and ratio > 0.0:
                # láminas a lo largo de las filas que apuntan al foco: pasa lo que no llega a tocar la siguiente
                lean = (u * across[0] + v * across[1] + w * across[2]) / forward - a / far
                weight = max(1.0 - ratio * abs(lean), 0.0)
            image[min(generation, 1), int((b / half_v + 1.0) * 0.5 * rows),
                  int((a / half_u + 1.0) * 0.5 * columns)] += weight
