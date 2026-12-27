"""Luz (UV, visible, infrarrojo) en tejido: difusión y fotones balísticos.

En el visible y el infrarrojo cercano los tejidos dispersan la luz cientos de
veces por milímetro (``mu_s' >> mu_a``): los fotones pierden su dirección y
la luz se propaga como calor difundiéndose. Se resuelve la aproximación de
difusión estacionaria:

    -div(D grad(Phi)) + mu_a Phi = S,     D = 1 / (3 (mu_a + mu_s'))

con diferencias finitas y gradiente conjugado precondicionado. En la frontera
con el exterior (agua o aire de fondo) se impone el contorno de flujo nulo
*extrapolado* (Robin): ``Phi = 0`` a una distancia ``z_b = 2 A D`` fuera de la
superficie, donde ``A`` sale del salto de índice de refracción tejido/exterior.
Entre dos tejidos de distinto índice son continuos el flujo y ``Phi / n²``, que es lo que se igualaría en equilibrio
(la radiancia dividida por ``n²`` no cambia al refractarse), y la fluencia salta. Se resuelve para ``Phi / n²``, con
``D`` y ``mu_a`` multiplicados por ``n²``, y la matriz sigue siendo simétrica.
Imponer ``Phi = 0`` en la celda vecina, como se hacía antes, hacía depender la
transmisión del tamaño de celda ``dx``; con ``z_b`` físico el resultado converge.
La transmisión se da como flujo saliente (exitancia) por la cara inferior.

Para imagen nítida sólo valen los fotones balísticos (no dispersados), que
se atenúan con ``mu_a + mu_s``: a través de una extremidad su número es
prácticamente cero. Eso explica por qué la luz no permite "ver" el hueso a
través del brazo aunque una linterna lo ilumine.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from ..materials import optical
from ..phantoms.phantom import TISSUE_INDEX, Phantom
from .multigrid import Multigrid
from .quasistatic import norm2, resolve_preconditioner

NON_TISSUE = ("water", "air")

N_TISSUE = 1.4  # índice de refracción típico de un tejido blando en el visible / NIR
N_OUTER = {"air": 1.0, "water": 1.33}


@dataclass
class DiffusionResult:
    wavelength_nm: float
    fluence: np.ndarray  # W/m² por W/m² de irradiancia incidente
    mu_a: np.ndarray
    mu_s_reduced: np.ndarray
    transmitted_profile: np.ndarray  # exitancia (flujo saliente) por la cara inferior de cada columna
    iterations: int
    residual: float
    floor: float  # por debajo de este valor la fluencia no es numéricamente fiable
    transmission_floor: float  # lo mismo para la exitancia transmitida
    reflected_profile: np.ndarray | None = None  # exitancia por la cara superior de cada columna (NaN sin tejido)

    @property
    def transmission(self) -> float:
        """Exitancia media por el borde inferior (relativa a la irradiancia incidente).

        Es el flujo neto que sale del tejido, ``D dPhi/dz`` en la superficie, y no la
        fluencia de la última celda: ésta depende de ``dx`` y sobrestima lo que sale.
        """
        p = self.transmitted_profile
        return float(np.mean(p[np.isfinite(p)])) if np.isfinite(p).any() else 0.0

    @property
    def transmission_reliable(self) -> bool:
        """False si la luz transmitida es tan débil que queda bajo la precisión del solver."""
        return self.transmission > self.transmission_floor

    def transmission_text(self) -> str:
        return f"{self.transmission:.1e}" if self.transmission_reliable else f"< {self.transmission_floor:.0e}"


def optical_maps(phantom: Phantom, wavelength_nm: float) -> tuple[np.ndarray, np.ndarray]:
    """``(mu_a, mu_s')`` por celda; en las celdas porosas, mezcla lineal por volumen."""
    mua = phantom.property_map(lambda k: float(optical.mu_a(k, wavelength_nm)), physics="optical")
    mus = phantom.property_map(lambda k: float(optical.mu_s_reduced(k, wavelength_nm)), physics="optical")
    return mua, mus


def index_map(phantom: Phantom, n_tissue: float | None = None) -> np.ndarray:
    """Índice de refracción por celda: el de cada tejido o, con ``n_tissue``, el mismo para todos."""
    return phantom.property_map(lambda k: optical.refractive_index(k) if n_tissue is None else n_tissue, physics=None)


@lru_cache(maxsize=256)
def _internal_reflection(ratio: float) -> float:
    """Fracción de la luz difusa que devuelve la superficie, con ``ratio = n_tejido / n_exterior``."""
    # Por encima del ángulo crítico se refleja todo. El resto se integra en t, con cos = c + (1 - c) t², que quita la
    # raíz que Fresnel tiene en ese ángulo
    critical = math.sqrt(max(1.0 - 1.0 / ratio**2, 0.0))
    t = (np.arange(400) + 0.5) / 400
    cos_i = critical + (1.0 - critical) * t**2
    cos_t = np.sqrt(np.maximum(1.0 - ratio**2 * (1.0 - cos_i**2), 0.0))
    rs = (ratio * cos_i - cos_t) / (ratio * cos_i + cos_t)
    rp = (cos_i - ratio * cos_t) / (cos_i + ratio * cos_t)
    fresnel = 0.5 * (rs**2 + rp**2) * 2.0 * (1.0 - critical) * t / t.size
    fluence = critical**2 + 2.0 * np.sum(cos_i * fresnel)
    current = critical**3 + 3.0 * np.sum(cos_i**2 * fresnel)
    return float((fluence + current) / (2.0 - fluence + current))


def boundary_parameter(n_outer: float, n_tissue=N_TISSUE):
    """Parámetro ``A = (1 + R_eff) / (1 - R_eff)`` del contorno extrapolado.

    ``R_eff`` es la reflectividad interna efectiva de la interfaz tejido/exterior,
    la integral de los coeficientes de Fresnel sobre la luz difusa (Haskell et al., J. Opt. Soc. Am. A 11,
    1994, 2727): 0.493 para 1.4 frente a aire.
    ``A = 1`` si no hay salto de índice. ``n_tissue`` puede ser un array.
    """
    ratio, where = np.unique(np.asarray(n_tissue, float) / n_outer, return_inverse=True)
    r_eff = np.array([_internal_reflection(float(r)) for r in ratio])[where].reshape(np.shape(n_tissue))
    return (1.0 + r_eff) / (1.0 - r_eff)


def _outer_index(phantom: Phantom) -> float:
    """Índice de refracción del medio de fondo: el más abundante entre agua y aire (aire si no hay)."""
    counts = {k: int(np.count_nonzero(phantom.labels == TISSUE_INDEX[k])) for k in NON_TISSUE}
    key = max(counts, key=counts.get)
    return N_OUTER[key] if counts[key] > 0 else N_OUTER["air"]


def _face_diffusion(D: np.ndarray, w: np.ndarray, exit_: np.ndarray, tissue: np.ndarray, axis: int) -> np.ndarray:
    """Conductancia de cada cara para ``Phi / w``; ``exit_``, la de una cara que da al exterior."""
    before = (slice(None), slice(None, -1)) if axis == 1 else (slice(None, -1),)
    after = (slice(None), slice(1, None)) if axis == 1 else (slice(1, None),)
    a, b = (D * w)[before], (D * w)[after]
    ta, tb = tissue[before], tissue[after]
    with np.errstate(divide="ignore", invalid="ignore"):
        hm = 2 * a * b / (a + b)
    face = np.where(ta & tb, hm, 0.0)
    face = np.where(ta & ~tb, (exit_ * w)[before], face)
    return np.where(~ta & tb, (exit_ * w)[after], face)


def solve_diffusion(phantom: Phantom, wavelength_nm: float, source: str | tuple[float, float] = "top",
                    tol: float = 1e-13, max_iter: int = 50_000, n_tissue: float | None = None,
                    preconditioner: str = "auto") -> DiffusionResult:
    """Fluencia de luz en el fantoma para iluminación desde arriba (``"top"``) o una fibra en ``(x, z)``.

    El exterior (agua o aire) se toma del fondo del fantoma para calcular el
    contorno extrapolado. Lanza ``ValueError`` si la fibra no está dentro del tejido.
    Cada tejido lleva su índice de refracción; con ``n_tissue`` llevan todos el mismo (y si es igual al del fondo no
    hay reflexión interna y ``A = 1``, el caso de las comparaciones con códigos de transporte de índice ajustado).
    ``preconditioner``: ``"multigrid"`` (``em.multigrid``, necesita Numba), ``"jacobi"`` o ``"auto"``.
    """
    method = resolve_preconditioner(preconditioner)
    g = phantom.grid
    dx2 = g.dx**2
    mua, mus = optical_maps(phantom, wavelength_nm)
    tissue = ~np.isin(phantom.labels, [TISSUE_INDEX[k] for k in NON_TISSUE])
    D = np.where(tissue, 1.0 / (3.0 * (mua + mus + 1e-12)), 0.0)
    n = np.where(tissue, index_map(phantom, n_tissue), 0.0)
    w = np.where(tissue, (n / max(n.max(), 1e-9)) ** 2, 1.0)  # se resuelve para Phi / w
    A = np.where(tissue, boundary_parameter(_outer_index(phantom), np.where(tissue, n, 1.0)), 1.0)
    # Cara que da al exterior: Phi = 0 a z_b = 2 A D de ella. Entre el centro de la celda y ese punto hay dx/2 + z_b
    exit_ = D * g.dx / (g.dx / 2 + 2 * A * D)
    fx = _face_diffusion(D, w, exit_, tissue, 1) / dx2
    fz = _face_diffusion(D, w, exit_, tissue, 0) / dx2
    diag = mua * w
    diag[:, :-1] += fx
    diag[:, 1:] += fx
    diag[:-1, :] += fz
    diag[1:, :] += fz
    diag = np.where(tissue, diag, 1.0)

    def apply(phi):
        out = mua * w * phi
        flx = fx * (phi[:, 1:] - phi[:, :-1])
        out[:, :-1] -= flx
        out[:, 1:] += flx
        flz = fz * (phi[1:, :] - phi[:-1, :])
        out[:-1, :] -= flz
        out[1:, :] += flz
        return np.where(tissue, out, 0.0)

    b = np.zeros(g.shape)
    if source == "top":
        # Haz ancho colimado: lo que no se refleja al entrar es una fuente isótropa a un recorrido libre medio de
        # transporte bajo la piel
        outer = _outer_index(phantom)
        has = tissue.any(axis=0)
        first = np.argmax(tissue, axis=0)
        for i in np.nonzero(has)[0]:
            j0 = first[i]
            # repartida entre los dos centros de celda que tiene a los lados, para que la profundidad sea la exacta
            depth = max(1.0 / max(mus[j0, i] + mua[j0, i], 1e-9) / g.dx - 0.5, 0.0)
            part = depth % 1.0
            for step, share in ((int(depth), 1.0 - part), (int(depth) + 1, part)):
                j = min(j0 + step, g.nz - 1)
                while j > j0 and not tissue[j, i]:
                    j -= 1
                b[j, i] += share * (1.0 - ((n[j0, i] - outer) / (n[j0, i] + outer)) ** 2) / g.dx
    else:
        j, i = g.index_of(*source)
        if not tissue[j, i]:
            raise ValueError(f"la fuente puntual {tuple(source)} cae fuera del tejido (en agua o aire)")
        # repartida entre los centros de celda que la rodean, para que no salte de una celda a la siguiente
        u, v = (source[0] - g.x0) / g.dx, (source[1] - g.z0) / g.dx
        for jj, ii in ((int(np.floor(v)) + a, int(np.floor(u)) + c) for a in (0, 1) for c in (0, 1)):
            share = max(1.0 - abs(v - jj), 0.0) * max(1.0 - abs(u - ii), 0.0)
            inside = 0 <= jj < g.nz and 0 <= ii < g.nx and tissue[jj, ii]
            b[(jj, ii) if inside else (j, i)] += share / dx2

    if method == "multigrid":
        # Sólo las caras entre dos celdas de tejido acoplan incógnitas; las del contorno ya están en la diagonal
        precondition = Multigrid(np.where(tissue[:, 1:] & tissue[:, :-1], fx, 0.0),
                                 np.where(tissue[1:, :] & tissue[:-1, :], fz, 0.0), np.where(tissue, diag, 0.0)).apply
    else:
        def precondition(res):
            return res / diag

    # Gradiente conjugado precondicionado
    phi = np.zeros(g.shape)
    r = b - apply(phi)
    zv = precondition(r)
    p = zv.copy()
    rz = np.sum(r * zv)
    bnorm = norm2(b) + 1e-300
    it = 0
    res = 1.0
    for it in range(1, max_iter + 1):
        ap = apply(p)
        alpha = rz / np.sum(p * ap)
        phi += alpha * p
        r -= alpha * ap
        res = norm2(r) / bnorm
        if not (np.isfinite(alpha) and np.isfinite(res)):
            raise RuntimeError(f"el gradiente conjugado divergió en la iteración {it} (valor no finito)")
        if res < tol:
            break
        zv = precondition(r)
        rz_new = np.sum(r * zv)
        p = zv + (rz_new / rz) * p
        rz = rz_new

    # El error del gradiente conjugado es ~tol relativo al máximo: lo que quede por
    # debajo (incluidos valores negativos) es ruido numérico.
    floor = 10.0 * tol * float(phi.max())
    phi = np.maximum(phi, 0.0) * w
    last = g.nz - 1 - np.argmax(tissue[::-1, :], axis=0)
    has = tissue.any(axis=0)
    cols = np.arange(g.nx)
    # Exitancia = D Phi_c / (dx/2 + z_b): lo mismo que Phi_frontera / (2A) con Phi_frontera
    # extrapolado linealmente desde el centro de la última celda de tejido.
    gain = exit_[last, cols] / g.dx
    prof = np.where(has, phi[last, cols] * gain, np.nan)
    exit_floor = floor * (float(np.max(gain[has])) if has.any() else 1.0)
    # Misma fórmula en la cara de entrada (primera celda de tejido de cada columna): es la reflectancia difusa
    # resuelta en x, lo que se compara con los códigos de transporte.
    first = np.argmax(tissue, axis=0)
    refl = np.where(has, phi[first, cols] * exit_[first, cols] / g.dx, np.nan)
    return DiffusionResult(wavelength_nm, phi, mua, mus, prof, it, float(res), floor, exit_floor, refl)


def ballistic_transmission(phantom: Phantom, wavelength_nm: float, x: float = 0.0) -> float:
    """Fracción de fotones que cruzan la columna ``x`` de arriba abajo sin dispersarse."""
    _, i = phantom.grid.index_of(x, 0.0)
    mut = {k: 0.0 if k in NON_TISSUE else float(optical.mu_total(k, wavelength_nm)) for k in phantom.property_tissues()}
    col = phantom.property_map(lambda k: mut[k], physics="optical")[:, i]
    return float(np.exp(-np.sum(col) * phantom.grid.dx))
