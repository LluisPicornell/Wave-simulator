"""Monte Carlo de luz en tres dimensiones, sobre un ``Phantom3D`` (el cuerpo entero o un tramo de extremidad).

La física es la de ``montecarlo`` (paquetes con peso, absorción continua, Henyey-Greenstein, Fresnel, ruleta rusa) y
cambian tres cosas:

  - La malla también discretiza ``y``, así que un haz o una fibra son lo que son, y no una línea infinita.
  - El aire y el agua se atraviesan en línea recta en vez de darse por perdidos: la luz que sale de un dedo puede
    entrar en el de al lado, y la que llega a los senos de la cara los cruza.
  - En una superficie curva, Fresnel usa la normal del contorno suavizado y no la de la cara de la celda. Con la de la
    cara, medio cuerpo reflejaría como un espejo a 45 grados.

UNIDADES. Todo por vatio que emite la fuente: la fluencia sale en 1/m² (W/m² por W) y la absorción, en 1/m³. Los
detectores son discos sobre la piel; de cada uno se saca la fracción de luz que recoge y cuánto camino hizo esa luz en
cada tejido, que es lo que decide a qué es sensible un oxímetro.

Dentro, las longitudes van en celdas. El azar sale de un generador por fotón (el de ``particles``): el resultado no
depende de cuántos hilos haya. Sin Numba el núcleo es Python corriente, cientos de veces más lento.
"""

from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass, field

import numpy as np

from ..core.grid3d import Grid3D
from ..core.parallel import map_threads
from ..core.progress import Progress, report
from ..materials import optical
from ..particles._transport import HAS_NUMBA, TWO_PI, _enter, _turn, njit, rand, seed_state
from ..phantoms.body3d import _smooth
from ..phantoms.limb3d import Phantom3D
from ..phantoms.phantom import TISSUE_INDEX
from . import optics
from .montecarlo import C0, CHANCE, WTH

# Suavizado (celdas) del contorno del que sale la normal, y celdas a las que llega. En esferas de 8 a 40 celdas de radio
# la normal yerra 1.5 grados de media cuadrática; con 1 celda serían 5
_BLUR, _REACH = 2.0, 12
_MAX_WALLS = 200_000  # paredes que cruza un fotón antes de darlo por perdido: sólo pasa en una cavidad sin pérdidas


@dataclass
class VoxelMedium:
    """Tejido de cada celda, ``labels[k, j, i]`` (z, y, x), y las propiedades de cada número (1/m)."""

    labels: np.ndarray
    mua: np.ndarray
    mus: np.ndarray
    g: np.ndarray
    n: np.ndarray
    grid: Grid3D
    n_outer: float = 1.0  # lo que rodea la malla


def medium_3d(phantom: Phantom3D, wavelength_nm: float, n_tissue: float | None = None) -> VoxelMedium:
    """Propiedades ópticas de ``materials.optical`` a una longitud de onda. Fuera de la malla hay lo que más abunde.
    Con ``n_tissue``, todos los tejidos llevan ese índice de refracción en lugar del suyo."""
    mua, mus, g, n = (np.zeros(len(TISSUE_INDEX)) for _ in range(4))
    for key in phantom.present_tissues():
        t = TISSUE_INDEX[key]
        if key in optics.NON_TISSUE:
            n[t] = optics.N_OUTER[key]
            continue
        g[t] = optical.OPTICAL[key].anisotropy
        n[t] = optical.refractive_index(key) if n_tissue is None else n_tissue
        mua[t] = float(optical.mu_a(key, wavelength_nm))
        mus[t] = float(optical.mu_s_reduced(key, wavelength_nm)) / (1.0 - g[t])
    outer = max(optics.NON_TISSUE, key=lambda k: np.count_nonzero(phantom.mask(k)))
    outer = outer if phantom.mask(outer).any() else "air"
    return VoxelMedium(phantom.labels, mua, mus, g, n, phantom.grid, optics.N_OUTER[outer])


@dataclass(frozen=True)
class LightSource:
    """Un haz que sale de un disco, o un punto que emite en todas direcciones (``direction=None``).

    ``divergence`` es el semiángulo (rad) en el que se abre, con la misma intensidad en cada dirección: 0 para un láser
    colimado, unos 60 grados para un LED. ``gaussian``: ``diameter`` es entonces el ancho a 1/e² de un perfil gaussiano.
    """

    position: tuple[float, float, float]
    direction: tuple[float, float, float] | None = None
    diameter: float = 0.0
    divergence: float = 0.0
    gaussian: bool = False


@dataclass(frozen=True)
class LightDetector:
    """Disco sobre la piel que recoge la luz que sale a menos de medio diámetro de ``position``."""

    position: tuple[float, float, float]
    diameter: float = 3e-3


@dataclass
class Detected:
    """Lo que llega a un detector."""

    fraction: float  # de la luz emitida
    sem: float
    path: dict[int, float]  # camino medio (m) en cada tejido, por su número
    time: float  # tiempo de vuelo medio (s)


@dataclass
class LightField:
    """Resultado de ``simulate_light``, por vatio emitido."""

    fluence: np.ndarray  # (nz, ny, nx) en 1/m²
    fluence_sem: np.ndarray
    absorbed: float  # fracción absorbida en los tejidos
    escaped: float  # vuelve a salir después de haber entrado
    reflected: float  # rebota en la superficie sin entrar
    missed: float  # no toca ningún tejido
    detectors: list[Detected]
    n_photons: int
    seconds: float
    sem: dict[str, float] = field(default_factory=dict)

    @property
    def balance(self) -> float:
        return self.absorbed + self.escaped + self.reflected + self.missed


@njit(cache=True)
def _fresnel(n1, n2, ci):
    """Reflectancia de Fresnel sin polarizar y coseno transmitido."""
    st = n1 / n2 * math.sqrt(max(1.0 - ci * ci, 0.0))
    if st >= 1.0:
        return 1.0, 0.0
    ct = math.sqrt(1.0 - st * st)
    rs = (n1 * ci - n2 * ct) / (n1 * ci + n2 * ct)
    rp = (n2 * ci - n1 * ct) / (n2 * ci + n1 * ct)
    return 0.5 * (rs * rs + rp * rp), ct


@njit(cache=True)
def _scatter(u, v, w, c, state):
    """Gira la dirección un ángulo de coseno ``c`` y azimut al azar.

    Como ``_turn``, sin senos ni cosenos: el azimut sale de un punto al azar en el círculo. Es lo que más se repite.
    """
    while True:
        a, b = 2.0 * rand(state) - 1.0, 2.0 * rand(state) - 1.0
        q = a * a + b * b
        if 1e-12 < q <= 1.0:
            break
    perp = 1.0 - w * w
    if perp < 1e-10:
        return _turn(u, v, w, c, math.atan2(b, a))
    side = math.sqrt(max(1.0 - c * c, 0.0) / (q * perp))
    a, b = a * side, b * side
    nu, nv, nw = u * c + u * w * a - v * b, v * c + v * w * a + u * b, w * c - perp * a
    fix = 1.5 - 0.5 * (nu * nu + nv * nv + nw * nw)  # basta un paso de Newton para que siga siendo unitaria
    return nu * fix, nv * fix, nw * fix


@njit(cache=True)
def _slope(soft, k, j, i, axis):
    """Diferencia centrada de ``soft`` en una celda."""
    a, b = [k, j, i], [k, j, i]
    a[axis] = max(a[axis] - 1, 0)
    b[axis] = min(b[axis] + 1, soft.shape[axis] - 1)
    return soft[b[0], b[1], b[2]] - soft[a[0], a[1], a[2]]


@njit(cache=True)
def _cross(soft, k, j, i, axis, sign, u, v, w, n1, n2, state):
    """Fresnel al salir de la celda por la cara ``axis`` (0 = z, 1 = y, 2 = x). Dirección nueva y si cruza."""
    d = (w, v, u)
    normal = [0.0, 0.0, 0.0]
    normal[axis] = 1.0 * sign
    cosine = d[axis] * sign
    if soft.size > 1:
        other = [k, j, i]
        other[axis] += sign
        inside = 0 <= other[axis] < soft.shape[axis]
        slope = [0.0, 0.0, 0.0]
        for a in range(3):
            slope[a] = _slope(soft, k, j, i, a) + (_slope(soft, other[0], other[1], other[2], a) if inside else 0.0)
        size = math.sqrt(slope[0] ** 2 + slope[1] ** 2 + slope[2] ** 2)
        if size > 1e-3 * abs(n2 - n1):
            # la normal apunta hacia donde va el fotón: del índice n1 al n2
            turn = (1.0 if n2 > n1 else -1.0) / size
            c = turn * (slope[0] * d[0] + slope[1] * d[1] + slope[2] * d[2])
            if c > 1e-3 and turn * slope[axis] * sign > 0.0:
                cosine = c
                for a in range(3):
                    normal[a] = turn * slope[a]
    r, ct = _fresnel(n1, n2, cosine)
    out = [0.0, 0.0, 0.0]
    crosses = rand(state) >= r
    for a in range(3):
        out[a] = (n1 / n2 * (d[a] - cosine * normal[a]) + ct * normal[a]) if crosses else d[a] - 2 * cosine * normal[a]
    # con la normal suavizada, la dirección nueva puede no estar en el lado de la cara que le toca
    if (out[axis] * sign > 0.0) != crosses:
        out[axis] = -out[axis]
    return out[2], out[1], out[0], crosses


@njit(cache=True, nogil=True)
def _photons(seed, first, count, labels, mua, mus, g, n, scatters, soft, n_outer, source, detectors, fluence, tally,
             found, paths, times):
    """Sigue ``count`` fotones. ``mua`` y ``mus`` van por celda; ``source``, en ``_pack``.

    ``tally``: absorbida, sale tras entrar, rebota sin entrar, no toca nada. De cada detector, ``found`` es el peso que
    recoge, y ``paths`` y ``times``, el camino en cada tejido y el camino óptico, multiplicados por ese peso.
    """
    nz, ny, nx = labels.shape
    size = (float(nx), float(ny), float(nz))
    state = np.zeros(2, np.uint64)
    path = np.zeros(mua.size)
    ox, oy, oz, du, dv, dw, radius, spread, kind = source
    for history in range(first, first + count):
        seed_state(state, seed, history)
        x, y, z = ox, oy, oz
        if kind == 0.0:
            c = 2.0 * rand(state) - 1.0
            s, phi = math.sqrt(1.0 - c * c), TWO_PI * rand(state)
            u, v, w = s * math.cos(phi), s * math.sin(phi), c
        else:
            u, v, w = _turn(du, dv, dw, 1.0 - (1.0 - spread) * rand(state), TWO_PI * rand(state))
            if radius > 0.0:
                r = radius * (math.sqrt(rand(state)) if kind == 1.0 else math.sqrt(-0.5 * math.log(rand(state))))
                a, b, c = _turn(du, dv, dw, 0.0, TWO_PI * rand(state))
                x, y, z = x + r * a, y + r * b, z + r * c
        weight, optical_path, bounced = 1.0, 0.0, False
        path[:] = 0.0
        near = _enter(x, y, z, u, v, w, size)
        if near < 0.0:
            tally[3] += weight
            continue
        x, y, z = x + near * u, y + near * v, z + near * w
        i = min(max(int(x), 0), nx - 1)
        j = min(max(int(y), 0), ny - 1)
        k = min(max(int(z), 0), nz - 1)
        t = labels[k, j, i]
        if n[t] != n_outer and near > 0.0:  # el tejido llega hasta el borde de la malla, que ahí es plano
            face = min(x if u > 0.0 else nx - x, y if v > 0.0 else ny - y, z if w > 0.0 else nz - z)
            ratio = n_outer / n[t]
            if face == (z if w > 0.0 else nz - z):
                r, c = _fresnel(n_outer, n[t], abs(w))
                bent = (ratio * u, ratio * v, math.copysign(c, w))
            elif face == (y if v > 0.0 else ny - y):
                r, c = _fresnel(n_outer, n[t], abs(v))
                bent = (ratio * u, math.copysign(c, v), ratio * w)
            else:
                r, c = _fresnel(n_outer, n[t], abs(u))
                bent = (math.copysign(c, u), ratio * v, ratio * w)
            if rand(state) < r:
                tally[2] += weight
                continue
            u, v, w = bent
        entered = scatters[t]
        tau = -math.log(rand(state))
        walls = 0
        while True:
            step = tau / mus[t] if scatters[t] else 1e30
            scattered = (i < x + step * u < i + 1) and (j < y + step * v < j + 1) and (k < z + step * w < k + 1)
            if not scattered:  # hasta la próxima cara; lo normal es que no llegue, y así se ahorran las divisiones
                sx = (i + 1 - x) / u if u > 0.0 else ((i - x) / u if u < 0.0 else 1e30)
                sy = (j + 1 - y) / v if v > 0.0 else ((j - y) / v if v < 0.0 else 1e30)
                sz = (k + 1 - z) / w if w > 0.0 else ((k - z) / w if w < 0.0 else 1e30)
                step = max(min(sx, sy, sz), 0.0)
            loss = mua[t] * step
            if loss < 1e-2:
                gone = loss * (1.0 - loss / 2.0 * (1.0 - loss / 3.0 * (1.0 - loss / 4.0)))
            else:
                gone = -math.expm1(-loss)
            fluence[k, j, i] += weight * step * (gone / loss if loss > 1e-8 else 1.0 - 0.5 * loss)
            tally[0] += weight * gone
            weight *= 1.0 - gone
            path[t] += step
            optical_path += n[t] * step
            x, y, z = x + step * u, y + step * v, z + step * w
            if weight < WTH:
                if rand(state) > CHANCE:
                    break
                weight /= CHANCE
            if scattered:
                gt, q = g[t], rand(state)
                if abs(gt) < 1e-6:
                    c = 2.0 * q - 1.0
                else:
                    f = (1.0 - gt * gt) / (1.0 - gt + 2.0 * gt * q)
                    c = (1.0 + gt * gt - f * f) / (2.0 * gt)
                u, v, w = _scatter(u, v, w, min(max(c, -1.0), 1.0), state)
                tau = -math.log(rand(state))
                continue
            tau -= mus[t] * step
            walls += 1
            if walls > _MAX_WALLS:
                tally[1] += weight
                break
            ni, nj, nk = i, j, k
            if sx <= sy and sx <= sz:
                axis, sign = 2, (1 if u > 0.0 else -1)
                ni += sign
                x = float(max(i, ni))
            elif sy <= sz:
                axis, sign = 1, (1 if v > 0.0 else -1)
                nj += sign
                y = float(max(j, nj))
            else:
                axis, sign = 0, (1 if w > 0.0 else -1)
                nk += sign
                z = float(max(k, nk))
            out = ni < 0 or nj < 0 or nk < 0 or ni >= nx or nj >= ny or nk >= nz
            t2 = t if out else labels[nk, nj, ni]
            n1, n2 = n[t], (n_outer if out else n[t2])
            if n1 != n2:
                u, v, w, crosses = _cross(soft, k, j, i, axis, sign, u, v, w, n1, n2, state)
                if not crosses:
                    bounced = bounced or not entered
                    continue
            if scatters[t] and (out or not scatters[t2]):  # sale por la piel
                for m in range(detectors.shape[0]):
                    if ((x - detectors[m, 0]) ** 2 + (y - detectors[m, 1]) ** 2 + (z - detectors[m, 2]) ** 2
                            < detectors[m, 3] ** 2):
                        found[m] += weight
                        times[m] += weight * optical_path
                        for q2 in range(path.size):
                            paths[m, q2] += weight * path[q2]
            if out:
                tally[1 if entered else (2 if bounced else 3)] += weight
                break
            i, j, k, t = ni, nj, nk, t2
            entered = entered or scatters[t]


def _pack(source: LightSource, grid: Grid3D) -> np.ndarray:
    """La fuente en celdas, con el origen en la esquina de la malla."""
    low = np.array([grid.x0, grid.y0, grid.z0]) - 0.5 * grid.dx
    at = (np.asarray(source.position, float) - low) / grid.dx
    if source.direction is None:
        return np.array([*at, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0])
    way = np.asarray(source.direction, float)
    way = way / np.linalg.norm(way)
    return np.array([*at, *way, 0.5 * source.diameter / grid.dx, math.cos(source.divergence),
                     2.0 if source.gaussian else 1.0])


def simulate_light(medium: VoxelMedium, source: LightSource, n_photons: int = 1_000_000,
                   detectors: tuple[LightDetector, ...] = (), seed: int = 0, n_batches: int = 16,
                   smooth_normals: bool = True, progress: Progress = False) -> LightField:
    """Lanza ``n_photons`` desde ``source``. El error estándar sale de comparar ``n_batches`` tandas."""
    if n_photons < 1:
        raise ValueError("n_photons debe ser >= 1")
    grid, dx = medium.grid, medium.grid.dx
    labels = np.ascontiguousarray(medium.labels)
    scatters = medium.mus > 0
    if source.direction is None:
        inside = np.floor(_pack(source, grid)[:3]).astype(int)
        if (inside < 0).any() or (inside >= (grid.nx, grid.ny, grid.nz)).any() or not scatters[labels[tuple(
                inside[::-1])]]:
            raise ValueError("una fuente puntual tiene que estar dentro de un tejido")
    soft = np.zeros((1, 1, 1), np.float32)
    present = np.unique(labels)
    if smooth_normals and np.ptp(np.append(medium.n[present], medium.n_outer)) > 0:
        index = medium.n[labels].astype(np.float32) - medium.n_outer
        soft = _smooth(np.pad(index, _REACH, mode="edge"), _BLUR)[(slice(_REACH, -_REACH),) * 3]
        soft = np.ascontiguousarray(soft)
    low = np.array([grid.x0, grid.y0, grid.z0]) - 0.5 * dx
    discs = np.array([[*(np.asarray(d.position) - low) / dx, 0.5 * d.diameter / dx] for d in detectors])
    discs = discs.reshape(len(detectors), 4)
    n_batches = max(1, min(n_batches, n_photons))
    edges = np.linspace(0, n_photons, n_batches + 1).astype(np.int64)
    count = np.diff(edges)
    total, square = np.zeros(labels.shape), np.zeros(labels.shape)
    lock, done, start = threading.Lock(), [0], time.perf_counter()

    def run(b: int):
        flu, tally = np.zeros(labels.shape), np.zeros(4)
        found, times = np.zeros(len(discs)), np.zeros(len(discs))
        paths = np.zeros((len(discs), medium.mua.size))
        _photons(seed, int(edges[b]), int(count[b]), labels, medium.mua * dx, medium.mus * dx, medium.g, medium.n,
                 scatters, soft, float(medium.n_outer), _pack(source, grid), discs, flu, tally, found, paths, times)
        with lock:
            total[:] += flu
            square[:] += flu**2 / count[b]
            done[0] += 1
            report(progress, done[0], n_batches)
        return tally, found, paths, times

    batches = map_threads(run, range(n_batches)) if HAS_NUMBA else [run(b) for b in range(n_batches)]
    tally, found, paths, times = (np.array([b[q] for b in batches]) for q in range(4))

    def spread(values: np.ndarray) -> np.ndarray:
        """Error estándar de la media por fotón, a partir de la suma de cada tanda."""
        mean = values.sum(axis=0) / n_photons
        var = (values**2 / count[:, None]).sum(axis=0) / n_photons - mean**2
        return np.sqrt(np.maximum(var, 0.0) / max(n_batches - 1, 1))

    scale = 1.0 / dx**2  # celdas de camino por fotón y celda -> 1/m²
    mean = total / n_photons
    sem = np.sqrt(np.maximum(square / n_photons - mean**2, 0.0) / max(n_batches - 1, 1))
    seen, seen_sem = found.sum(axis=0), spread(found)
    detected = []
    for m in range(len(discs)):
        weight = max(seen[m], 1e-300)
        path = paths[:, m].sum(axis=0) * dx / weight
        detected.append(Detected(float(seen[m] / n_photons), float(seen_sem[m]),
                                 {int(t): float(path[t]) for t in np.nonzero(path)[0]},
                                 float(times[:, m].sum() * dx / C0 / weight)))
    names = ("absorbed", "escaped", "reflected", "missed")
    parts, errors = tally.sum(axis=0) / n_photons, spread(tally)
    return LightField(scale * mean, scale * sem, *(float(p) for p in parts), detected, int(n_photons),
                      time.perf_counter() - start, dict(zip(names, map(float, errors))))
