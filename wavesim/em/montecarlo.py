"""Transporte de luz por Monte Carlo de fotones (tipo MCML / MCX) en el fantoma 2D.

La aproximación de difusión de ``optics.solve_diffusion`` falla cerca de las
fuentes y de las fronteras (donde la luz aún no es isótropa) y no da
resolución temporal. Aquí se sigue fotón a fotón la ecuación de transporte,
siguiendo el algoritmo estándar de Wang, Jacques & Zheng, *MCML - Monte Carlo
modeling of light transport in multi-layered tissues*, Comput. Methods
Programs Biomed. 47, 131 (1995):

  - paquetes de fotones con peso ``w``; paso libre exponencial entre
    dispersiones (``s = -ln(u)/mu_s``, ver ABSORCIÓN);
  - dispersión con la función de fase de Henyey-Greenstein de anisotropía ``g``;
  - reflexión / refracción de Fresnel (luz no polarizada) en cada cambio de
    índice de refracción: entre el tejido y el exterior y entre celdas de
    tejidos con distinto ``n``;
  - ruleta rusa para pesos < 1e-4 (supervivencia 1/10, como MCML);
  - semilla reproducible.

GEOMETRÍA. El fantoma es 2D ``(x, z)`` y se trata como invariante en ``y``
(extrusión infinita): los fotones se mueven en 3D (tienen componente ``uy``
y se dispersan en 3D), pero la malla sólo discretiza ``x`` y ``z``. Es la
misma hipótesis del resto del paquete para un corte; a cambio la fluencia y las
exitancias son las de un medio 3D que fuera infinito y homogéneo en ``y``.
Para recorrer las celdas se usa el trazado de rayos por celdas de MCX: en cada
pared se re-evalúa ``mu_t`` y el índice de refracción de la celda nueva.
Las celdas de agua y aire se tratan como EXTERIOR: transparente, sin
dispersión ni camino de vuelta (un fotón que cruza hacia ellas escapa, salvo
la reflexión de Fresnel); el borde de la malla también es exterior (salvo con
``periodic_x=True``, para losas infinitas). El índice del exterior es el del
fondo (``optics._outer_index``). Con paredes alineadas a la malla, la
superficie curva de un fantoma queda en escalera, pero la normal de Fresnel sale del
contorno suavizado y no de la cara de la celda (``smooth_normals``, como en 3D): con la de la cara sería siempre un
eje y un círculo reflejaría como un cuadrado.

ABSORCIÓN. Se usa absorción continua a lo largo del segmento en vez de
depositar ``mu_a/mu_t`` en cada interacción: en un segmento de longitud
``l`` el peso baja ``w -> w exp(-mu_a l)``. Es la misma esperanza (la
deposición discreta de MCML es un estimador de ella) pero con menos varianza,
permite tratar igual los fotones que cruzan celdas sin interactuar, y da la
fluencia por el estimador de longitud de traza, ``w l (1 - e^{-a})/a`` con
``a = mu_a l``, que además es válido con ``mu_a = 0``. El peso absorbido por
celda es la fluencia por ``mu_a`` salvo redondeo (la prueba de balance
``reflectancia + transmitancia + laterales + absorbida + especular = 1``
lo comprueba).

NORMALIZACIÓN (todo por fotón incidente). Con ``N`` fotones y celdas de lado
``dx``, la fluencia es ``Phi = W_s sum(w l) / (N dx²)``, donde ``W_s`` es el
ancho de la fuente. Para el haz ancho ``"top"`` (irradiancia uniforme sobre
todas las columnas con tejido), ``W_s`` = ancho de esas columnas y ``Phi`` es
adimensional: W/m² de fluencia por W/m² de irradiancia incidente, igual que
``optics.solve_diffusion``. Para una fuente fina (``"pencil"`` o
``"isotropic"``, que en el medio extruido son una línea de potencia por
metro de ``y``) ``W_s = 1 m`` y ``Phi`` está en m⁻¹ (W/m² por W/m de línea).
Las exitancias por columna se normalizan igual: ``W_col W_s / (N dx)``,
de modo que su media sobre las columnas del haz ancho es la reflectancia
(o transmitancia) total. La reflexión especular de la entrada (``n_exterior``
-> ``n_tejido``) se contabiliza aparte (``specular``) y el fotón entra con el
peso restante, como en MCML.

EXACTITUD ESTADÍSTICA. Las ``N`` historias se reparten en ``n_batches`` tandas
independientes; el error estándar de cada magnitud es la desviación entre
tandas dividida por ``sqrt(n_batches)``.

BACKENDS. ``backend="numpy"`` vectoriza muchos fotones a la vez; ``"numba"``
usa un kernel escalar compilado (``_numba_mc.py``, una tanda por hilo); ``"auto"``
elige Numba si está instalado (mismo patrón que ``ElasticSolver``). Los dos
usan generadores distintos y son iguales sólo en sentido estadístico.
"""

from __future__ import annotations

import time
import warnings
from dataclasses import dataclass, field

import numpy as np

from ..core.parallel import map_threads
from ..materials import optical
from ..phantoms.body3d import _smooth
from ..phantoms.phantom import TISSUE_INDEX, Phantom
from . import optics

C0 = 299_792_458.0
WTH = 1e-4  # ruleta rusa por debajo de este peso
CHANCE = 0.1
MAX_COPIES = 5000  # copias que deja a lo sumo un fotón al dividirse (el mismo valor que en ``_numba_mc``)
IMPORTANCE_RANGE = 3000.0  # lo que puede subir la importancia automática de punta a punta
# Con división, fotones fuente (equivalentes) por debajo de los cuales se avisa: en el total y en una columna del perfil
MIN_SOURCES, MIN_SOURCES_COLUMN = 30, 5
# Suavizado (celdas) del contorno del que sale la normal de una superficie curva, y celdas a las que llega. En esferas
# de 8 a 40 celdas de radio (3D) la normal yerra 1.5 grados de media cuadrática; con 1 celda serían 5
_BLUR, _REACH = 2.0, 12
_FLUSH = 4_000_000  # elementos acumulados antes de volcar la fluencia con bincount


@dataclass
class MCMedium:
    """Medio de transporte: mapas ``(nz, nx)`` en unidades SI (coeficientes en 1/m)."""

    mua: np.ndarray
    mus: np.ndarray  # coeficiente de dispersión mu_s (no reducido)
    g: np.ndarray
    n: np.ndarray  # índice de refracción
    tissue: np.ndarray  # True donde hay medio dispersivo; False = exterior transparente
    dx: float
    n_outer: float = 1.0
    x0: float = 0.0  # coordenada x del centro de la celda i = 0
    z0: float = 0.0

    @property
    def shape(self) -> tuple[int, int]:
        return self.mua.shape


def slab_medium(mua: float, mus: float, g: float, thickness: float, n: float = 1.0, n_outer: float = 1.0,
                dx: float | None = None, nx: int = 4) -> MCMedium:
    """Losa homogénea infinita en ``x`` e ``y``: úsese con ``periodic_x=True``. Unidades SI (1/m, m)."""
    dx = dx or thickness / 40.0
    nz = max(int(round(thickness / dx)), 1)
    dx = thickness / nz
    full = lambda v: np.full((nz, nx), float(v))  # noqa: E731
    return MCMedium(full(mua), full(mus), full(g), full(n), np.ones((nz, nx), bool), dx, n_outer)


def medium_from_phantom(phantom: Phantom, wavelength_nm: float, n_tissue: float | None = None,
                        n_by_tissue: dict[str, float] | None = None) -> MCMedium:
    """Medio óptico de un fantoma a una longitud de onda.

    ``mu_a`` y ``mu_s' `` salen de ``materials.optical`` (con la mezcla por volumen de las celdas porosas);
    ``mu_s = mu_s' / (1 - g)`` con la ``g`` de cada tejido (``OpticalComposition.anisotropy``). Los mapas de
    ``mu_s`` y ``g`` se mezclan linealmente en celdas porosas. El índice de refracción es el de cada tejido
    (``optical.refractive_index``) o, con ``n_tissue``, el mismo para todos; ``n_by_tissue`` cambia el de algunos.
    """
    g = phantom.grid
    mua, _ = optics.optical_maps(phantom, wavelength_nm)
    gmap = phantom.property_map(lambda k: optical.OPTICAL[k].anisotropy, physics="optical")
    mus = phantom.property_map(
        lambda k: float(optical.mu_s_reduced(k, wavelength_nm)) / (1.0 - optical.OPTICAL[k].anisotropy),
        physics="optical")
    over = n_by_tissue or {}
    default = optical.refractive_index if n_tissue is None else lambda k: n_tissue
    nmap = phantom.property_map(lambda k: over[k] if k in over else default(k), physics=None)
    tissue = ~np.isin(phantom.labels, [TISSUE_INDEX[k] for k in optics.NON_TISSUE])
    return MCMedium(mua, mus, gmap, nmap, tissue, g.dx, optics._outer_index(phantom), g.x0, g.z0)


@dataclass
class MonteCarloResult:
    """Resultado de ``simulate``. Todo por fotón incidente (ver la normalización en el módulo)."""

    fluence: np.ndarray  # (nz, nx): Phi, adimensional con haz ancho; m⁻¹ con fuente fina
    fluence_sem: np.ndarray  # error estándar de ``fluence`` entre tandas
    absorbed: np.ndarray  # fracción del peso incidente absorbida en cada celda
    reflectance: float  # difusa total, fotones que salen hacia -z (cara de entrada)
    transmittance: float  # difusa total, fotones que salen hacia +z (cara opuesta)
    lateral: float  # salen por los lados (+/-x)
    specular: float  # reflexión de Fresnel a la entrada (no entra en ``reflectance``)
    ballistic_transmittance: float  # parte de ``transmittance`` de fotones que nunca se dispersaron
    absorbed_total: float
    sem: dict[str, float]  # error estándar de las magnitudes escalares (mismos nombres que los campos)
    reflectance_profile: np.ndarray  # (nx,) exitancia por la cara de entrada, por columna
    transmittance_profile: np.ndarray  # (nx,) por la cara opuesta
    lateral_profile: np.ndarray  # (2, nz) izquierda / derecha, por fila
    n_photons: int
    source_width: float
    backend: str
    seconds: float
    batch_values: dict[str, np.ndarray] = field(default_factory=dict)
    time_edges: np.ndarray | None = None  # (nt + 1,) s
    fluence_t: np.ndarray | None = None  # (nt, nz, nx): fluencia acumulada en cada intervalo de tiempo
    reflectance_t: np.ndarray | None = None  # (nt,) fracción incidente que sale por -z en cada intervalo
    transmittance_t: np.ndarray | None = None  # (nt,) ídem por +z
    late: float = 0.0  # fracción que sale después de ``t_max`` (con resolución temporal)
    capped: float = 0.0  # con ``importance``: fracción de los fotones fuente que llegó al tope de copias (sesgo)
    # con ``importance``: a cuántos fotones fuente equivale lo que sale, ``(suma x)² / suma x²``; claves
    # ``reflectance``, ``transmittance`` y, por columnas, ``reflectance_profile`` y ``transmittance_profile``
    sources: dict = field(default_factory=dict)

    @property
    def balance(self) -> float:
        """Suma de todos los destinos del peso; debe ser 1 salvo redondeo."""
        return (self.reflectance + self.transmittance + self.lateral + self.specular + self.absorbed_total)

    @property
    def photons_per_second(self) -> float:
        return self.n_photons / self.seconds if self.seconds > 0 else float("inf")


def _effective(total, squares):
    """``(suma x)² / suma x²``: a cuántos fotones fuente iguales equivale lo que ha salido."""
    return np.divide(total**2, squares, out=np.zeros_like(squares, dtype=float), where=squares > 0)


def _warn_few_sources(res, medium, imp) -> None:
    """Avisa si lo que sale por el lado que favorece ``imp`` depende de muy pocos fotones fuente.

    El error entre tandas no lo delata: cuando faltan los aportes raros y grandes, las tandas se parecen entre sí y la
    media sale baja con un error pequeño.
    """
    body = medium.tissue.any(axis=0)
    cols = np.nonzero(body)[0]
    first = medium.tissue.argmax(axis=0)[cols]
    last = medium.shape[0] - 1 - medium.tissue[::-1].argmax(axis=0)[cols]
    name, label = (("transmittance", "transmisión") if imp[last, cols].mean() >= imp[first, cols].mean()
                   else ("reflectance", "reflexión"))
    total, columns = float(res.sources[name]), res.sources[name + "_profile"][cols]
    weak = int((columns < MIN_SOURCES_COLUMN).sum())
    if total >= MIN_SOURCES and not weak:
        return
    warnings.warn(f"pocos fotones fuente en la {label}: el total equivale a {total:.0f} y en {weak} de {cols.size} "
                  f"columnas con tejido a menos de {MIN_SOURCES_COLUMN}. Ahí el resultado puede salir varias veces por "
                  "debajo de lo cierto aunque el error estimado sea pequeño: lanza más fotones (el detalle está en "
                  "«sources»)", RuntimeWarning, stacklevel=3)


# ----------------------------------------------------------------------------------------------------------
# Física común

def fresnel(n1, n2, cos_i):
    """Reflectancia de Fresnel no polarizada y coseno transmitido; ``cos_i`` >= 0. Admite arrays."""
    n1, n2 = np.broadcast_arrays(np.asarray(n1, float), np.asarray(n2, float))
    ci = np.maximum(np.asarray(cos_i, float), 1e-12)
    st = n1 / n2 * np.sqrt(np.maximum(1.0 - ci * ci, 0.0))
    tir = st >= 1.0
    ct = np.sqrt(np.maximum(1.0 - np.where(tir, 0.0, st) ** 2, 0.0))
    rs = (n1 * ci - n2 * ct) / (n1 * ci + n2 * ct)
    rp = (n2 * ci - n1 * ct) / (n2 * ci + n1 * ct)
    r = np.where(tir, 1.0, 0.5 * (rs * rs + rp * rp))
    return np.where(n1 == n2, 0.0, r), np.where(tir, 0.0, np.where(n1 == n2, ci, ct))


def henyey_greenstein_cos(g, u):
    """Coseno del ángulo de dispersión de Henyey-Greenstein por inversión de la CDF (``u`` uniforme en [0, 1))."""
    g = np.asarray(g, float)
    g_safe = np.where(np.abs(g) < 1e-6, 1.0, g)
    q = (1.0 - g * g) / (1.0 - g + 2.0 * g * u)
    ct = np.where(np.abs(g) < 1e-6, 2.0 * u - 1.0, (1.0 + g * g - q * q) / (2.0 * g_safe))
    return np.clip(ct, -1.0, 1.0)


class _Sinks:
    """Acumuladores de una tanda (cada tanda tiene los suyos para poder estimar el error entre tandas)."""

    def __init__(self, shape, nt, nx, nz, ntof):
        self.nz, self.nx, self.nt = nz, nx, nt
        self.flu = np.zeros(shape)
        self.absorbed = np.zeros(shape)
        self.flu_t = np.zeros((nt, *shape))
        self.prof_top = np.zeros(nx)
        self.prof_bot = np.zeros(nx)
        self.prof_side = np.zeros((2, nz))
        self.tof_top = np.zeros(ntof)
        self.tof_bot = np.zeros(ntof)
        self.acc = np.zeros(3)  # [especular, transmitido balístico, fotones fuente que llegaron al tope de copias]
        self.sq_out, self.sq_col = np.zeros(2), np.zeros((2, nx))  # ver ``_numba_mc.run_batch``


# ----------------------------------------------------------------------------------------------------------
# Backend NumPy (muchos fotones a la vez)

def _flush(buf, size):
    if not buf:
        return np.zeros(size)
    idx = np.concatenate([i for i, _ in buf])
    val = np.concatenate([v for _, v in buf])
    buf.clear()
    return np.bincount(idx, weights=val, minlength=size)


def importance_toward(m: MCMedium, side: str = "bottom", strength: float | None = None,
                      columns: np.ndarray | slice | None = None) -> np.ndarray:
    """Importancia de cada celda para la luz que sale por ``side`` (``"bottom"`` o ``"top"``), para ``simulate``.

    Es ``exp(-strength tau)``, con ``tau`` el camino de menor profundidad óptica de difusión hasta la frontera de ese
    lado (``mu_eff = sqrt(3 mu_a (mu_a + mu_s'))`` de cada celda): lo que cae la luz difusa al alejarse de ella. Cuanto
    más cerca de la frontera, más importante es un fotón para medir lo que sale, y ``simulate`` lo divide al acercarse
    y juega a la ruleta al alejarse. Una celda sin camino hasta la frontera vale 1.

    ``columns`` (índices o máscara de columnas x) limita el destino a la luz que sale por esas columnas: sin él se
    favorece toda la frontera, y la importancia se concentra donde el cuerpo es más fino y sale más luz. En la pierna,
    con 5 corridas de 10⁵ fotones, apuntar a las columnas centrales (85-91 mm de tejido) midió T = 3.8·10⁻¹² ± 22 %,
    y 2·10⁶ fotones sin dividir no dejaron pasar ninguno; apuntar a toda la frontera no midió nada en el centro.

    ``strength`` (en (0, 1]) es cuánto de la caída de la luz se aplica. Con 1 es la caída exacta, y un fotón que llega
    al fondo deja tantas copias que se llega al tope de 5000 por fotón fuente (``MonteCarloResult.capped``): pasado el
    tope el fotón sigue sin dividirse, lo que no cambia la media esperada pero deja unos pocos pesos enormes, y el
    resultado sale muy por debajo de lo cierto con un error estimado pequeño (en una losa de 100 mm, 25 veces por
    debajo con 1 y 2 veces con 0.75). Sin ``strength`` se toma 0.5, o menos si la importancia total pasaría de 3000
    veces: con eso no se llega al tope. En una losa de 100 mm (``mu_a`` = 10 /m, ``mu_s'`` = 1010 /m, T = 1.2·10⁻⁸)
    mide con el mismo error que 2·10⁷ fotones normales en unas 25 veces menos tiempo; en una de 70 mm, en 3 veces
    menos (la ganancia crece con la atenuación). No alcanza lo que cae más de unas e⁻²⁰: en el centro de la pierna
    (T ~ 10⁻¹¹) no mide nada fiable.
    """
    if side not in ("bottom", "top"):
        raise ValueError("side tiene que ser 'bottom' o 'top'")
    if strength is not None and not 0.0 < strength <= 1.0:
        raise ValueError("strength tiene que estar en (0, 1]: con más la importancia sube más deprisa de lo que cae "
                         "la luz y los fotones dejan más copias de las que caben")
    from . import _numba_mc
    tissue = m.tissue
    mu_eff = np.sqrt(3.0 * m.mua * (m.mua + m.mus * (1.0 - m.g)))
    cost = np.where(tissue, mu_eff, -1.0)
    beyond = np.ones_like(tissue)
    if side == "bottom":
        beyond[:-1] = ~tissue[1:]
    else:
        beyond[1:] = ~tissue[:-1]
    source = tissue & beyond
    if columns is not None:
        wanted = np.zeros(tissue.shape[1], bool)
        wanted[columns] = True
        source = source & wanted[None, :]
        if not source.any():
            raise ValueError("columns no contiene ninguna columna con tejido en el borde " + side)
    tau = _numba_mc.eikonal(np.ascontiguousarray(cost, dtype=np.float64), np.ascontiguousarray(source), m.dx)
    reached = tissue & (tau < 1e299)
    tau = np.minimum(tau, 600.0)
    if strength is None:
        strength = min(0.5, np.log(IMPORTANCE_RANGE) / max(float(tau[reached].max()), 1e-12))
    return np.where(reached, np.exp(-strength * tau), 1.0)


def _soft_index(m: MCMedium, periodic: bool) -> np.ndarray:
    """Índice de refracción suavizado menos el exterior, del que sale la normal de las superficies curvas.

    Es lo que hace ``montecarlo3d`` en 3D: la normal de Fresnel de una superficie curva es el gradiente del contorno
    borroso y no la de la cara de la celda, que en una escalera sería siempre un eje. El exterior de la malla vale 0
    (o da la vuelta en ``x`` en una losa periódica). Con un solo índice no hay superficies y el resultado es de 1x1.
    """
    index = np.where(m.tissue, m.n, m.n_outer) - m.n_outer
    if not np.ptp(index) > 0:
        return np.zeros((1, 1))
    padded = np.pad(index, ((_REACH, _REACH), (0, 0)))
    padded = np.pad(padded, ((0, 0), (_REACH, _REACH)), mode="wrap" if periodic else "constant")
    soft = _smooth(padded.astype(np.float32), _BLUR)[_REACH:-_REACH, _REACH:-_REACH]
    return np.ascontiguousarray(soft, dtype=np.float64)


def _soft_normal_numpy(soft, iz, ix, niz, nix, ax, sgn, ux, uz, n1, n2, periodic):
    """``_numba_mc._soft_normal`` para un vector de fotones: ``(vale, coseno, nx, nz)``."""
    nz, nx = soft.shape

    def at(jz, jx):
        inside = (jz >= 0) & (jz < nz)
        if periodic:
            jx = jx % nx
        else:
            inside &= (jx >= 0) & (jx < nx)
        return np.where(inside, soft[np.clip(jz, 0, nz - 1), np.clip(jx, 0, nx - 1)], 0.0)

    def slope(jz, jx):
        return at(jz, jx + 1) - at(jz, jx - 1), at(jz + 1, jx) - at(jz - 1, jx)

    sx, sz = slope(iz, ix)
    inb = (niz >= 0) & (niz < nz) & (nix >= 0) & (nix < nx)
    ox, oz = slope(np.where(inb, niz, 0), np.where(inb, nix, 0))
    sx, sz = sx + np.where(inb, ox, 0.0), sz + np.where(inb, oz, 0.0)
    size = np.hypot(sx, sz)
    with np.errstate(divide="ignore", invalid="ignore"):  # sin gradiente la normal no está definida: no vale
        turn = np.where(n2 > n1, 1.0, -1.0) / size
        px, pz = turn * sx, turn * sz
        c = px * ux + pz * uz
        face = np.where(ax, px, pz) * sgn
        ok = (size > 1e-3 * np.abs(n2 - n1)) & (c > 1e-3) & (face > 0.0)
    return ok, np.where(ok, c, 0.0), px, pz


def _run_batch_numpy(m: MCMedium, nphot, rng, kind, src_iz, src_ix, src_x, src_z, dt_bin, periodic, sk: _Sinks,
                     soft: np.ndarray | None = None):
    nz, nx = m.shape
    dx = m.dx
    ncell = nz * nx
    mua, mus, gm, nm = m.mua.ravel(), m.mus.ravel(), m.g.ravel(), m.n.ravel()
    tissue = m.tissue
    nt = sk.nt
    ntof = sk.tof_top.size
    wdx = nx * dx

    # ---- lanzamiento
    uy = np.zeros(nphot)
    ux = np.zeros(nphot)
    if kind == 2:
        ix = np.full(nphot, min(max(int(src_x / dx), 0), nx - 1))
        iz = np.full(nphot, min(max(int(src_z / dx), 0), nz - 1))
        x = np.full(nphot, float(src_x))
        z = np.full(nphot, float(src_z))
        uz = 2.0 * rng.random(nphot) - 1.0
        ph = 2.0 * np.pi * rng.random(nphot)
        s = np.sqrt(np.maximum(1.0 - uz * uz, 0.0))
        ux, uy = s * np.cos(ph), s * np.sin(ph)
        w = np.ones(nphot)
    else:
        if kind == 0:
            k = (rng.random(nphot) * src_ix.size).astype(int)
            ix, iz = src_ix[k], src_iz[k]
            x = (ix + rng.random(nphot)) * dx
        else:
            ix, iz = np.full(nphot, src_ix[0]), np.full(nphot, src_iz[0])
            x = np.full(nphot, float(src_x))
        z = iz * dx
        uz = np.ones(nphot)
        rsp, _ = fresnel(m.n_outer, m.n[iz, ix], np.ones(nphot))
        sk.acc[0] += rsp.sum()
        w = 1.0 - rsp
    tau = -np.log1p(-rng.random(nphot))
    t = np.zeros(nphot)
    scat = np.zeros(nphot, bool)  # ya se dispersó alguna vez

    flu_buf, abs_buf, flut_buf = [], [], []

    def drain(buf, size, dest):
        v = _flush(buf, size)
        dest += v.reshape(dest.shape)

    while ix.size:
        c = iz * nx + ix
        mu_a, mu_s_c, n_c = mua[c], mus[c], nm[c]
        # paso libre con mu_s: la absorción es continua (ver el docstring del módulo)
        with np.errstate(divide="ignore", invalid="ignore"):
            s_ev = np.where(mu_s_c > 0, tau / mu_s_c, 1e300)
            dxb = np.where(ux > 0, ((ix + 1) * dx - x) / ux, np.where(ux < 0, (ix * dx - x) / ux, 1e300))
            dzb = np.where(uz > 0, ((iz + 1) * dx - z) / uz, np.where(uz < 0, (iz * dx - z) / uz, 1e300))
        axis_x = dxb < dzb
        db = np.maximum(np.where(axis_x, dxb, dzb), 0.0)
        hit = db < s_ev
        ell = np.where(hit, db, s_ev)

        # absorción continua + fluencia por longitud de traza
        a = mu_a * ell
        big = a > 1e-8
        f = np.where(big, -np.expm1(-a), a)
        dw = w * f
        trk = w * ell * np.where(big, f / np.where(big, a, 1.0), 1.0 - 0.5 * a)
        flu_buf.append((c, trk))
        abs_buf.append((c, dw))
        if nt:
            it = ((t + 0.5 * n_c * ell / C0) / dt_bin).astype(np.int64)
            ok = it < nt
            flut_buf.append((it[ok] * ncell + c[ok], trk[ok]))
        if sum(len(i) for i, _ in flu_buf) >= _FLUSH:
            drain(flu_buf, ncell, sk.flu)
            drain(abs_buf, ncell, sk.absorbed)
            if nt:
                drain(flut_buf, nt * ncell, sk.flu_t)
        w = w - dw
        t = t + n_c * ell / C0
        x = x + ux * ell
        z = z + uz * ell

        # ---- dispersión (fotones que no tocan pared)
        sc = ~hit
        if sc.any():
            idx = np.nonzero(sc)[0]
            ct = henyey_greenstein_cos(gm[c[idx]], rng.random(idx.size))
            st = np.sqrt(1.0 - ct * ct)
            ph = 2.0 * np.pi * rng.random(idx.size)
            cp, sp = np.cos(ph), np.sin(ph)
            uxi, uyi, uzi = ux[idx], uy[idx], uz[idx]
            polar = np.abs(uzi) > 0.99999
            tmp = np.sqrt(np.maximum(1.0 - uzi * uzi, 1e-300))
            nux = np.where(polar, st * cp, st * (uxi * uzi * cp - uyi * sp) / tmp + uxi * ct)
            nuy = np.where(polar, st * sp, st * (uyi * uzi * cp + uxi * sp) / tmp + uyi * ct)
            nuz = np.where(polar, np.where(uzi > 0, ct, -ct), -st * cp * tmp + uzi * ct)
            ux[idx], uy[idx], uz[idx] = nux, nuy, nuz
            tau[idx] = -np.log1p(-rng.random(idx.size))
            scat[idx] = True

        # ---- pared: Fresnel y cruce
        if hit.any():
            idx = np.nonzero(hit)[0]
            tau[idx] -= mu_s_c[idx] * ell[idx]
            ax = axis_x[idx]
            uax = np.where(ax, ux[idx], uz[idx])
            sgn = np.where(uax > 0, 1, -1)
            ci = np.abs(uax)
            ixi, izi = ix[idx], iz[idx]
            nix = np.where(ax, ixi + sgn, ixi)
            niz = np.where(ax, izi, izi + sgn)
            # situar la coordenada normal exactamente en la pared
            x[idx] = np.where(ax, np.where(sgn > 0, (ixi + 1) * dx, ixi * dx), x[idx])
            z[idx] = np.where(ax, z[idx], np.where(sgn > 0, (izi + 1) * dx, izi * dx))
            wrapped = np.zeros(idx.size, bool)
            if periodic:
                wl = ax & (nix < 0)
                wr = ax & (nix >= nx)
                nix = np.where(wl, nx - 1, np.where(wr, 0, nix))
                wrapped = wl | wr
            outside = (nix < 0) | (nix >= nx) | (niz < 0) | (niz >= nz)
            inb = ~outside
            tn = np.zeros(idx.size, bool)
            tn[inb] = tissue[niz[inb], nix[inb]]
            outside = ~tn
            n1 = n_c[idx]
            n2 = np.where(outside, m.n_outer, nm[np.where(inb, niz * nx + nix, 0)])
            uxi, uzi = ux[idx], uz[idx]
            nrx, nrz = np.where(ax, sgn, 0.0), np.where(ax, 0.0, sgn)
            if soft is not None and soft.size > 1:
                ok, c, px, pz = _soft_normal_numpy(soft, izi, ixi, niz, nix, ax, sgn, uxi, uzi, n1, n2, periodic)
                ok &= n1 != n2
                ci, nrx, nrz = np.where(ok, c, ci), np.where(ok, px, nrx), np.where(ok, pz, nrz)
            rf, ctr = fresnel(n1, n2, ci)
            wi = w[idx]
            # a) salida al exterior: sale w (1 - R) y el resto se refleja
            ex = outside
            we = np.where(ex, wi * (1.0 - rf), 0.0)
            side = ex & ax
            if side.any():
                for j in (0, 1):
                    mj = side & ((sgn < 0) if j == 0 else (sgn > 0))
                    if mj.any():
                        sk.prof_side[j] += np.bincount(izi[mj], weights=we[mj], minlength=nz)
            top, bot = ex & ~ax & (sgn < 0), ex & ~ax & (sgn > 0)
            ti = np.minimum((t[idx] / dt_bin).astype(np.int64), ntof - 1) if ntof > 1 else np.zeros(idx.size, int)
            for mk, prof, tof in ((top, sk.prof_top, sk.tof_top), (bot, sk.prof_bot, sk.tof_bot)):
                if mk.any():
                    prof += np.bincount(ixi[mk], weights=we[mk], minlength=nx)
                    tof += np.bincount(ti[mk], weights=we[mk], minlength=ntof)
            sk.acc[1] += we[bot & ~scat[idx]].sum()
            # b) interior: reflexión estocástica con probabilidad R
            refl = ex | (rng.random(idx.size) < rf)
            w[idx] = np.where(ex, wi * rf, wi)
            # dirección tras reflejar o refractar, con la normal de la cara o la suavizada
            tr = ~refl
            r = np.where(n2 != 0, n1 / n2, 1.0)
            ref_t = tr & (n1 != n2)
            uyi = uy[idx]
            nux = np.where(refl, uxi - 2.0 * ci * nrx, np.where(ref_t, r * (uxi - ci * nrx) + ctr * nrx, uxi))
            nuz = np.where(refl, uzi - 2.0 * ci * nrz, np.where(ref_t, r * (uzi - ci * nrz) + ctr * nrz, uzi))
            nuy = np.where(ref_t, uyi * r, uyi)
            # con la normal suavizada la dirección nueva puede quedar del lado malo de la cara: reflejada tiene que
            # volver (componente por el eje de la cara contra ``sgn``) y refractada, seguir
            along = np.where(ax, nux, nuz) * sgn
            wrong = (refl & (along > 0.0)) | (ref_t & (along < 0.0))
            nux = np.where(wrong & ax, -nux, nux)
            nuz = np.where(wrong & ~ax, -nuz, nuz)
            ux[idx], uy[idx], uz[idx] = nux, nuy, nuz
            mv = tr
            ix[idx] = np.where(mv, nix, ixi)
            iz[idx] = np.where(mv, niz, izi)
            if wrapped.any():
                wm = wrapped & mv
                x[idx[wm]] = np.where(nix[wm] == 0, 0.0, wdx)

        # ---- ruleta rusa y compactación
        low = w < WTH
        if low.any():
            li = np.nonzero(low)[0]
            surv = (rng.random(li.size) < CHANCE) & (w[li] > 0)
            w[li[surv]] /= CHANCE
            dead = np.zeros(w.size, bool)
            dead[li[~surv]] = True
            keep = ~dead
            if not keep.all():
                state = (ix, iz, x, z, ux, uy, uz, w, tau, t, scat)
                ix, iz, x, z, ux, uy, uz, w, tau, t, scat = (v[keep] for v in state)

    drain(flu_buf, ncell, sk.flu)
    drain(abs_buf, ncell, sk.absorbed)
    if nt:
        drain(flut_buf, nt * ncell, sk.flu_t)


# ----------------------------------------------------------------------------------------------------------
# Resolución de backend y fuente

def _resolve_backend(backend: str) -> str:
    if backend not in ("auto", "numpy", "numba"):
        raise ValueError(f"backend desconocido '{backend}' (use 'auto', 'numpy' o 'numba')")
    if backend == "numpy":
        return "numpy"
    try:
        import numba  # noqa: F401
    except ImportError:
        if backend == "numba":
            raise ImportError(
                "El backend 'numba' requiere Numba: instálalo con `pip install wavesim[fast]` o usa backend='numpy'."
            ) from None
        return "numpy"
    return "numba"


def _source(m: MCMedium, source: str, source_xz):
    """``(kind, iz, ix, x, z, ancho)``; coordenadas locales: el origen es la pared izquierda de la celda 0."""
    nz, nx = m.shape
    xo, zo = m.x0 - m.dx / 2, m.z0 - m.dx / 2
    if source not in ("top", "pencil", "isotropic"):
        raise ValueError(f"fuente desconocida '{source}' (use 'top', 'pencil' o 'isotropic')")
    if source == "top":
        cols = np.nonzero(m.tissue.any(axis=0))[0]
        if cols.size == 0:
            raise ValueError("el medio no tiene tejido")
        return 0, np.argmax(m.tissue[:, cols], axis=0), cols, 0.0, 0.0, cols.size * m.dx
    if source_xz is None:
        raise ValueError(f"la fuente '{source}' necesita source_xz")
    xs, zs = source_xz[0] - xo, (source_xz[1] - zo) if len(source_xz) > 1 else 0.0
    ix = int(np.clip(xs // m.dx, 0, nx - 1))
    if source == "pencil":
        col = m.tissue[:, ix]
        if not col.any():
            raise ValueError("el haz fino cae en una columna sin tejido")
        return 1, np.array([int(np.argmax(col))]), np.array([ix]), float(xs), 0.0, 1.0
    iz = int(np.clip(zs // m.dx, 0, nz - 1))
    if not m.tissue[iz, ix]:
        raise ValueError(f"la fuente isótropa {tuple(source_xz)} cae fuera del tejido (en agua o aire)")
    return 2, np.array([iz]), np.array([ix]), float(xs), float(zs), 1.0


def simulate(medium: MCMedium, n_photons: int = 100_000, source: str = "top", source_xz=None, seed: int = 0,
             backend: str = "auto", n_batches: int = 20, periodic_x: bool = False, time_bins: int = 0,
             t_max: float | None = None, smooth_normals: bool = True,
             importance: np.ndarray | str | None = None) -> MonteCarloResult:
    """Lanza ``n_photons`` fotones en el medio y devuelve fluencia, reflectancia y transmitancia.

    ``source``: ``"top"`` haz ancho colimado y uniforme, en incidencia normal sobre la primera celda de tejido
    de cada columna; ``"pencil"`` haz fino normal en ``x = source_xz[0]``; ``"isotropic"`` fuente puntual
    isótropa en ``(x, z) = source_xz`` (en el medio extruido, una línea). ``periodic_x`` cierra la malla en x
    (losa infinita). ``time_bins`` > 0 añade resolución temporal: ``fluence_t`` y los histogramas de tiempo de
    vuelo de la luz que sale (``reflectance_t`` / ``transmittance_t``), con ``time_bins`` intervalos iguales en
    ``[0, t_max]`` (s); lo que sale o se registra después va a ``late`` (en la fluencia, se pierde). El tiempo
    es camino óptico, ``sum(n l) / c``. Los resultados son reproducibles con ``seed`` y ``backend`` fijos
    (y el número de tandas). ``smooth_normals``: en las superficies curvas la normal de Fresnel sale del contorno
    suavizado (como en 3D); con ``False`` es la de la cara de la celda, siempre un eje.

    ``importance``: reducción de varianza para medir poca luz, como la que atraviesa un cuerpo grueso (una parte en
    10⁸). Un mapa ``(nz, nx)`` positivo (o ``"bottom"``/``"top"``, que lo calcula con ``importance_toward``): al pasar a
    una celda más importante el fotón se divide, y al pasar a una menos importante juega a la ruleta, de modo que los
    resultados siguen teniendo la misma media pero la luz que sale por el lado favorecido la miden más fotones.
    Lo de lejos de él sale más ruidoso, y el coste por fotón es mayor. Sólo con el backend Numba.
    """
    if n_photons < 1:
        raise ValueError("n_photons debe ser >= 1")
    if time_bins and not t_max:
        raise ValueError("con time_bins hay que dar t_max")
    be = _resolve_backend(backend)
    n_batches = max(1, min(n_batches, n_photons))
    kind, src_iz, src_ix, src_x, src_z, width = _source(medium, source, source_xz)
    nz, nx = medium.shape
    nt = int(time_bins)
    dt_bin = float(t_max) / nt if nt else 1.0
    ntof = nt + 1 if nt else 1
    per = np.full(n_batches, n_photons // n_batches)
    per[: n_photons % n_batches] += 1

    t0 = time.perf_counter()
    if be == "numba":
        from . import _numba_mc
        mua, mus, gm, nm = (np.ascontiguousarray(a, dtype=np.float64) for a in (medium.mua, medium.mus, medium.g,
                                                                               medium.n))
    children = np.random.SeedSequence(seed).spawn(n_batches)
    soft = _soft_index(medium, periodic_x) if smooth_normals else np.zeros((1, 1))
    imp = np.zeros((1, 1))
    if importance is not None:
        if be != "numba":
            raise ValueError("la reducción de varianza (importance) necesita el backend Numba")
        imp = importance_toward(medium, importance) if isinstance(importance, str) else np.asarray(importance, float)
        if imp.shape != medium.shape or not (imp > 0).all() or not np.isfinite(imp).all():
            raise ValueError(f"importance tiene que ser finita, positiva y de forma {medium.shape}")
        imp = np.ascontiguousarray(np.maximum(imp, 1e-300))

    def run(b):
        sk = _Sinks(medium.shape, nt, nx, nz, ntof)
        if be == "numba":
            bseed = int(children[b].generate_state(1)[0] % (2**31 - 1))
            _numba_mc.run_batch(bseed, int(per[b]), mua, mus, gm, nm, np.ascontiguousarray(medium.tissue),
                                medium.dx, float(medium.n_outer), bool(periodic_x), kind, src_iz.astype(np.int64),
                                src_ix.astype(np.int64), float(src_x), float(src_z), dt_bin, sk.flu, sk.absorbed,
                                sk.flu_t, sk.prof_top, sk.prof_bot, sk.prof_side, sk.tof_top, sk.tof_bot, sk.acc,
                                soft, imp, sk.sq_out, sk.sq_col)
        else:
            rng = np.random.default_rng(children[b])
            _run_batch_numpy(medium, int(per[b]), rng, kind, src_iz, src_ix, src_x, src_z, dt_bin, periodic_x, sk,
                             soft)
        return sk

    # Las tandas son independientes y cada una siembra su generador: en paralelo salen los mismos fotones
    batches = map_threads(run, range(n_batches)) if be == "numba" else [run(b) for b in range(n_batches)]
    seconds = time.perf_counter() - t0

    # ---- normalización y estadística entre tandas
    cell = width / medium.dx**2
    colw = width / medium.dx

    def per_batch(getter, scale):
        return np.array([getter(sk) * scale / per[b] for b, sk in enumerate(batches)])

    flu_b = per_batch(lambda s: s.flu, cell)
    n_b = per.astype(float)
    wts = n_b / n_b.sum()
    flu = (flu_b * wts[:, None, None]).sum(0)
    var = (wts[:, None, None] * (flu_b - flu) ** 2).sum(0) * n_batches / max(n_batches - 1, 1)
    flu_sem = np.sqrt(var / n_batches)

    def stat(vals):
        v = np.asarray(vals)
        mean = float(np.sum(v * wts))
        sem = float(np.sqrt(np.sum(wts * (v - mean) ** 2) * n_batches / max(n_batches - 1, 1) / n_batches))
        return mean, sem

    refl_v = per_batch(lambda s: s.prof_top.sum(), 1.0)
    trans_v = per_batch(lambda s: s.prof_bot.sum(), 1.0)
    lat_v = per_batch(lambda s: s.prof_side.sum(), 1.0)
    spec_v = per_batch(lambda s: s.acc[0], 1.0)
    ball_v = per_batch(lambda s: s.acc[1], 1.0)
    abs_v = per_batch(lambda s: s.absorbed.sum(), 1.0)
    vals = {"reflectance": refl_v, "transmittance": trans_v, "lateral": lat_v, "specular": spec_v,
            "absorbed_total": abs_v, "ballistic_transmittance": ball_v}
    stats = {k: stat(v) for k, v in vals.items()}

    def total(getter, scale):
        return sum(getter(sk) for sk in batches) * scale / n_photons

    res = MonteCarloResult(
        fluence=flu, fluence_sem=flu_sem, absorbed=total(lambda s: s.absorbed, 1.0),
        reflectance=stats["reflectance"][0], transmittance=stats["transmittance"][0], lateral=stats["lateral"][0],
        specular=stats["specular"][0], ballistic_transmittance=stats["ballistic_transmittance"][0],
        absorbed_total=stats["absorbed_total"][0],
        sem={k: s for k, (_, s) in stats.items()},
        reflectance_profile=total(lambda s: s.prof_top, colw), transmittance_profile=total(lambda s: s.prof_bot, colw),
        lateral_profile=total(lambda s: s.prof_side, colw), n_photons=int(n_photons), source_width=float(width),
        backend=be, seconds=seconds, batch_values=vals,
    )
    if importance is not None:
        for side, name in enumerate(("reflectance", "transmittance")):
            out = sum(getattr(sk, "prof_top" if side == 0 else "prof_bot") for sk in batches)
            res.sources[name] = _effective(out.sum(), sum(sk.sq_out[side] for sk in batches))
            res.sources[name + "_profile"] = _effective(out, sum(sk.sq_col[side] for sk in batches))
    res.capped = float(sum(sk.acc[2] for sk in batches)) / n_photons
    if res.capped > 0.0:
        warnings.warn(f"el {100 * res.capped:.2g} % de los fotones llegó al tope de {MAX_COPIES} copias: "
                      "sin dividirse más, los pocos que llegan lejos llevan pesos enormes y lo medido en el lado "
                      "favorecido queda por debajo de lo cierto con un error estimado pequeño. Baja «strength» o "
                      "pide una importancia menos empinada", RuntimeWarning, stacklevel=2)
    if importance is not None:
        _warn_few_sources(res, medium, imp)
    if nt:
        res.time_edges = np.linspace(0.0, float(t_max), nt + 1)
        res.fluence_t = total(lambda s: s.flu_t, cell)
        res.reflectance_t = total(lambda s: s.tof_top[:nt], 1.0)
        res.transmittance_t = total(lambda s: s.tof_bot[:nt], 1.0)
        res.late = total(lambda s: s.tof_top[nt] + s.tof_bot[nt], 1.0)
    return res

