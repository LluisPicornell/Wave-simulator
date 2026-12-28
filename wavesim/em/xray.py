"""Rayos X y gamma: radiografía (proyección) y TAC (retroproyección filtrada).

- Haz monoenergético o polienergético (tubo de wolframio, espectro de Kramers
  filtrado por aluminio y, opcionalmente, con líneas características K del W,
  filtración de cobre y autoabsorción en el ánodo según su ángulo).
- Endurecimiento del haz: el espectro pierde fotones de baja energía al
  atravesar el cuerpo; produce el artefacto de "cupping" en el TAC.
- Ruido cuántico de Poisson según el número de fotones por detector.
- La radiación dispersa (scatter), que en la realidad reduce el contraste, se simula
  como opción con un Monte Carlo de fotones (``xray_scatter``).

Para que sea rápido, cada tejido se descompone en base agua + hueso
(``mu_t(E) ≈ a_t mu_agua(E) + b_t mu_hueso(E)``): bastan dos proyecciones
por ángulo para cualquier espectro.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from ..materials import xray as xd
from ..phantoms.phantom import Phantom
from .fanbeam import FanGeometry, fan_fbp, fan_project, os_sart
from .projection import detector_axis, fbp, project
from .xray_detector import DetectorModel, blur_signal, detect_counts
from .xray_scatter import ESTIMATORS, ScatterOptions, scatter_sinogram, segment_ct


@dataclass
class XraySpectrum:
    energies_kev: np.ndarray
    weights: np.ndarray  # fracción de fotones en cada energía (suma 1)

    @property
    def mean_energy(self) -> float:
        return float(np.sum(self.energies_kev * self.weights))


def monoenergetic(energy_kev: float) -> XraySpectrum:
    return XraySpectrum(np.array([float(energy_kev)]), np.array([1.0]))


# Líneas K del wolframio (Kα1, Kα2, Kβ1, Kβ3 y Kβ2): energía (keV) e intensidad relativa a Kα1, de xraylib.
W_K_EDGE_KEV = 69.525
W_K_LINES = ((59.318, 1.000), (57.981, 0.576), (67.244, 0.215), (66.950, 0.111), (69.077, 0.077))
# Los parámetros que siguen se ajustaron a la vez, por mínimos cuadrados, a 15 espectros de SpekPy 2.5.4
# (50-150 kVp, ánodo a 10-20°, Al y Cu); en otros 14 no usados la HVL sale a 0.3 % de media y 0.7 % como
# máximo. Se repite con ``benchmarks/cross_xray.py --only ajuste``. No son valores medidos.
# Fotones de las líneas K por electrón: proporcionales a (U-1)^p con U = kVp / borde K (la forma de Green &
# Cosslett para la ionización de la capa K), como fracción de los del continuo a 100 kVp.
_K_YIELD_FRAC_100, _K_YIELD_P = 0.01668, 1.718
# Forma del continuo respecto a la ley de Kramers: 1 + c1 u + c2 u², con u = E / kVp.
_SHAPE_C1, _SHAPE_C2 = -1.239, 1.026
_W_CM3 = 19.3
#: Tubo de las adquisiciones sin espectro explícito: el modelo calibrado, con el ángulo de ánodo habitual
#: en diagnóstico. La ley de Kramers sola da un haz demasiado blando (la HVL, un 10-30 % menor).
CLINICAL_TUBE = {"characteristic": True, "anode_angle_deg": 12.0}
# Profundidad media de creación de los fotones: fracción del alcance de Kanaya-Okayama a 100 kVp y
# exponente con que cambia con la tensión.
_DEPTH_FRACTION, _DEPTH_P = 0.2879, -0.3908


def _kanaya_okayama_um(e_kev):
    """Alcance de electrones en W (µm), fórmula de Kanaya-Okayama (A=183.84, Z=74)."""
    return 0.0276 * 183.84 * np.asarray(e_kev, float) ** 1.67 / (74.0**0.889 * _W_CM3)


def anode_self_attenuation(e_kev: np.ndarray, kvp: float, anode_angle_deg: float,
                           takeoff_offset_deg: float = 0.0) -> np.ndarray:
    """Transmisión de los fotones a través del propio ánodo de W (autofiltración).

    Los fotones de energía E se crean a una profundidad con distribución exponencial, como en la corrección de Philibert
    del microanálisis. Su media es una fracción (ajustada a SpekPy) del alcance que pierde el electrón al bajar de
    ``kvp`` a E. Salen con el ángulo de despegue ``anode_angle_deg - takeoff_offset_deg``: ``takeoff_offset_deg > 0``
    es el lado del ánodo (rayos más rasantes: efecto talón) y ``< 0`` el del cátodo.
    """
    take = np.radians(anode_angle_deg - takeoff_offset_deg)
    if take <= 0:
        raise ValueError("El ángulo de despegue debe ser positivo")
    fraction = _DEPTH_FRACTION * (kvp / 100.0) ** _DEPTH_P
    depth_m = fraction * 1e-6 * (_kanaya_okayama_um(kvp) - _kanaya_okayama_um(e_kev))
    x = xd.linear_attenuation("tungsten", e_kev) * np.maximum(depth_m, 1e-12) / np.sin(take)
    return 1.0 / (1.0 + x)


def tube_spectrum(kvp: float = 80.0, al_filter_mm: float = 2.5, bin_kev: float = 1.0, *, cu_filter_mm: float = 0.0,
                  characteristic: bool = False, anode_angle_deg: float | None = None,
                  takeoff_offset_deg: float = 0.0) -> XraySpectrum:
    """Espectro aproximado de un tubo de W (ley de Kramers) filtrado por aluminio (y cobre).

    Con los valores por defecto es el espectro de siempre. Opciones:

    - ``cu_filter_mm``: filtración adicional de cobre.
    - ``characteristic``: añade las líneas Kα1, Kα2, Kβ1, Kβ3 y Kβ2 del W si ``kvp`` supera el borde K
      (69.525 keV); sus energías son líneas aparte, no se reparten en el histograma.
    - ``anode_angle_deg``: autoabsorción en el ánodo (ver ``anode_self_attenuation``) y la corrección
      de forma del continuo que va ajustada con ella; con ``takeoff_offset_deg`` se modela el efecto
      talón fuera del eje. Junto con ``characteristic`` es el modelo calibrado con SpekPy (50-150 kVp).
    """

    def continuum(e, v):
        u = e / v
        shape = 1.0 + _SHAPE_C1 * u + _SHAPE_C2 * u**2 if anode_angle_deg is not None else 1.0
        return (v - e) / e * shape

    e = np.arange(10.0 + bin_kev / 2, kvp, bin_kev)
    phi = continuum(e, kvp)
    energies = e
    if characteristic and kvp > W_K_EDGE_KEV:
        line_e = np.array([le for le, _ in W_K_LINES])
        rel = np.array([r for _, r in W_K_LINES])
        e100 = np.arange(10.0 + bin_kev / 2, 100.0, bin_kev)
        n_brems_100 = continuum(e100, 100.0).sum()
        u_ratio = (kvp / W_K_EDGE_KEV - 1.0) / (100.0 / W_K_EDGE_KEV - 1.0)
        total_lines = _K_YIELD_FRAC_100 * n_brems_100 * u_ratio**_K_YIELD_P
        energies = np.concatenate([e, line_e])
        phi = np.concatenate([phi, total_lines * rel / rel.sum()])
    if anode_angle_deg is not None:
        phi = phi * anode_self_attenuation(energies, kvp, anode_angle_deg, takeoff_offset_deg)
    phi = phi * np.exp(-xd.linear_attenuation("aluminum", energies) * al_filter_mm * 1e-3)
    if cu_filter_mm:
        phi = phi * np.exp(-xd.linear_attenuation("copper", energies) * cu_filter_mm * 1e-3)
    order = np.argsort(energies)
    energies, phi = energies[order], phi[order]
    return XraySpectrum(energies, phi / phi.sum())


def air_kerma_weights(spectrum: XraySpectrum) -> np.ndarray:
    """Pesos de kerma en aire de cada energía del espectro: ``w_i E_i (mu_en/rho)_aire``."""
    return spectrum.weights * spectrum.energies_kev * xd.air_mass_energy_absorption(spectrum.energies_kev)


def half_value_layer(spectrum: XraySpectrum, material: str = "aluminum", fraction: float = 0.5) -> float:
    """Capa hemirreductora (mm) del kerma en aire: espesor que lo reduce a ``fraction`` (0.5 = HVL).

    Se resuelve por bisección sobre el espectro discreto (sin aproximar por un haz monoenergético).
    """
    kw = air_kerma_weights(spectrum)
    kw = kw / kw.sum()
    mu = xd.linear_attenuation(material, spectrum.energies_kev)

    def kerma(t_mm):
        return float(np.sum(kw * np.exp(-mu * t_mm * 1e-3)))

    lo, hi = 0.0, 1.0
    while kerma(hi) > fraction:
        hi *= 2.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if kerma(mid) > fraction else (lo, mid)
    return 0.5 * (lo + hi)


def fit_al_filtration(kvp: float, hvl_mm: float, **kw) -> float:
    """Espesor de Al (mm) de filtración total con el que ``tube_spectrum`` da la HVL ``hvl_mm``."""
    lo, hi = 0.0, 40.0
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        if half_value_layer(tube_spectrum(kvp, mid, **kw)) < hvl_mm:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def basis_coefficients(tissue: str, spectrum: XraySpectrum) -> tuple[float, float]:
    """Coeficientes (a, b) tales que mu_t ≈ a·mu_agua + b·mu_hueso en las energías del espectro."""
    e = spectrum.energies_kev
    w = np.sqrt(spectrum.weights + 1e-6)
    A = np.column_stack([xd.linear_attenuation("water", e), xd.linear_attenuation("cortical_bone", e)]) * w[:, None]
    y = xd.linear_attenuation(tissue, e) * w
    if e.size == 1:
        mu_w = xd.linear_attenuation("water", e)[0]
        return float(xd.linear_attenuation(tissue, e)[0] / mu_w), 0.0
    sol, *_ = np.linalg.lstsq(A, y, rcond=None)
    return float(sol[0]), float(sol[1])


def transmission(water: np.ndarray, bone: np.ndarray, spectrum: XraySpectrum) -> np.ndarray:
    """``I/I0`` tras longitudes equivalentes de agua y de hueso (m), sumada en energías."""
    e = spectrum.energies_kev
    expo = np.exp(-(water[..., None] * xd.linear_attenuation("water", e)
                    + bone[..., None] * xd.linear_attenuation("cortical_bone", e)))
    return np.sum(spectrum.weights * expo, axis=-1)


@dataclass
class Projections:
    angles_deg: np.ndarray
    det: np.ndarray
    line_integrals: np.ndarray  # -ln(I/I0) medido (con ruido)
    intensity: np.ndarray  # I/I0
    spectrum: XraySpectrum
    geometry: FanGeometry | None = None  # None = haz paralelo
    primary: np.ndarray | None = None  # I/I0 del haz primario (sin ruido); None si no se pidió scatter
    scatter: np.ndarray | None = None  # I/I0 de la radiación dispersa (sin ruido)


def acquire(phantom: Phantom, angles_deg, spectrum: XraySpectrum | None = None, photons: float | None = 1e5,
            det_spacing: float | None = None, rng: np.random.Generator | None = None,
            geometry: FanGeometry | None = None, scatter: ScatterOptions | None = None,
            detector: DetectorModel | None = None) -> Projections:
    """Adquiere proyecciones de rayos X del fantoma.

    ``photons``: fotones por elemento de detector y proyección sin objeto
    (None = sin ruido). Valores típicos: 1e4-1e6. Con ``geometry`` (``FanGeometry``) el haz es en
    abanico con fuente puntual; ``det`` son entonces las posiciones de los elementos del detector.
    Con ``scatter`` (``ScatterOptions``) se suma la radiación dispersa calculada por Monte Carlo
    (``xray_scatter``) a la intensidad primaria antes del ruido de Poisson. Con ``detector``
    (``DetectorModel``) se aplica el desenfoque del detector a la señal esperada y se añade su ruido
    electrónico.
    """
    spectrum = spectrum or tube_spectrum(**CLINICAL_TUBE)
    g = phantom.grid
    det = detector_axis(g, det_spacing) if geometry is None else geometry.u
    # Los coeficientes son lineales en mu: la mezcla lineal de la porosidad es exacta
    coef = {k: basis_coefficients(k, spectrum) for k in phantom.property_tissues()}
    maps = np.stack([phantom.property_map(lambda k: coef[k][0], physics="xray"),
                     phantom.property_map(lambda k: coef[k][1], physics="xray")])
    if geometry is None:
        lw, lb = project(maps, g, angles_deg, det)  # longitudes equivalentes de agua y hueso (m)
    else:
        lw, lb = fan_project(maps, g, geometry, angles_deg)
    intensity = transmission(lw, lb, spectrum)
    primary = scattered = None
    if scatter is not None:
        primary = intensity
        scattered, _ = scatter_sinogram(phantom, angles_deg, spectrum, geometry, None if geometry else det, scatter)
        intensity = primary + scattered
    spacing = float(det[1] - det[0])
    if photons is not None:
        rng = rng or np.random.default_rng(0)
        if detector is None:
            counts = np.maximum(rng.poisson(intensity * photons), 1)
        else:
            counts = detect_counts(intensity * photons, spacing, detector, rng)
        intensity = counts / photons
    elif detector is not None:
        intensity = blur_signal(intensity, spacing, detector)
    return Projections(np.asarray(angles_deg, float), det, -np.log(intensity), intensity, spectrum, geometry,
                       primary, scattered)


def radiograph(phantom: Phantom, angle_deg: float = 0.0, spectrum: XraySpectrum | None = None, **kw) -> Projections:
    """Radiografía de un corte 2D: un perfil 1D de transmisión (por defecto 60 kVp, típico de extremidades)."""
    return acquire(phantom, [angle_deg], spectrum or tube_spectrum(60.0, 2.5, **CLINICAL_TUBE), **kw)


@dataclass
class CTImage:
    mu: np.ndarray  # 1/m
    hu: np.ndarray
    projections: Projections


def ct_scan(phantom: Phantom, n_angles: int = 360, spectrum: XraySpectrum | None = None, photons: float | None = 1e5,
            beam_hardening_correction: bool = True, rng: np.random.Generator | None = None,
            geometry: FanGeometry | None = None, method: str = "fbp", scatter: ScatterOptions | None = None,
            detector: DetectorModel | None = None, short_scan: bool = False, scatter_correction: int = 0,
            correction_estimator: str = "montecarlo", **recon_kw) -> CTImage:
    """TAC y reconstrucción en la malla del fantoma. Por defecto haz paralelo sobre 180° y FBP.

    Con ``geometry`` (``FanGeometry``) el haz es en abanico y ``n_angles`` vistas cubren 360° o, con
    ``short_scan``, media vuelta más el abanico (pesos de Parker en la FBP): menos tiempo y dosis.
    ``method="sart"`` reconstruye con ``fanbeam.os_sart`` (``recon_kw``: ``n_iter``, ``subset_size``,
    ``tv_weight``...) y exige ``geometry``; sirve para pocos ángulos o ruido alto. ``scatter``
    (``ScatterOptions``) añade la radiación dispersa sin corregirla: baja el contraste y produce
    *cupping*. ``scatter_correction`` es el número de pasadas de corrección: en cada una se segmenta la
    reconstrucción en tejidos básicos (``xray_scatter.segment_ct``), se calcula por Monte Carlo el scatter de ese
    objeto y se resta de la medida antes de volver a reconstruir. La primera pasada sobrecorrige (parte de una
    imagen con las atenuaciones bajas); con dos el error queda en ~5 HU. Esa estimación usa el mismo Monte Carlo
    que genera la dispersa de la medida, que es lo más favorable (el ruido va aparte, pero el modelo es exacto):
    ``correction_estimator="first_order"`` la calcula con ``xray_first_order``, un modelo distinto y sin la
    dispersión múltiple, como lo haría un escáner (``docs/validacion/rayos_x.md`` da lo que corrige).
    ``detector`` (``DetectorModel``) añade desenfoque y ruido electrónico.

    Con ``beam_hardening_correction`` las proyecciones se linealizan para agua
    (como hace un escáner real): el agua y los tejidos blandos salen sin
    "cupping"; el hueso conserva el endurecimiento residual (bandas oscuras
    entre huesos), igual que en la clínica.
    """
    spectrum = spectrum or tube_spectrum(120.0, 6.0, **CLINICAL_TUBE)  # TAC clínico típico
    if method not in ("fbp", "sart"):
        raise ValueError(f"método desconocido '{method}' (use 'fbp' o 'sart')")
    if method == "sart" and geometry is None:
        raise ValueError("method='sart' requiere una geometría en abanico")
    if short_scan and geometry is None:
        raise ValueError("short_scan requiere una geometría en abanico")
    if scatter_correction and scatter is None:
        raise ValueError("scatter_correction requiere scatter: la medida no tiene nada que corregir")
    if correction_estimator not in ESTIMATORS:
        raise ValueError(f"estimador desconocido '{correction_estimator}' (use 'montecarlo' o 'first_order')")
    arc = 180.0 if geometry is None else geometry.short_scan_deg if short_scan else 360.0
    angles = np.arange(n_angles) * arc / n_angles
    proj = acquire(phantom, angles, spectrum, photons, rng=rng, geometry=geometry, scatter=scatter,
                   detector=detector)
    e_ref = float(np.clip(spectrum.mean_energy, *xd.ENERGY_RANGE_KEV))
    mu_ref = float(xd.linear_attenuation("water", e_ref))
    linearize = beam_hardening_correction and spectrum.energies_kev.size > 1
    if linearize or spectrum.energies_kev.size == 1:
        mu_w = mu_ref
    else:
        mu_w = effective_water_mu(spectrum, typical_path(proj))

    def reconstruct(sino):
        if linearize:
            sino = water_linearize(sino, spectrum, mu_ref)
        if geometry is None:
            return fbp(sino, angles, proj.det, phantom.grid)
        if method == "fbp":
            return fan_fbp(sino, angles, geometry, phantom.grid, short_scan=short_scan)
        return os_sart(sino, angles, geometry, phantom.grid, **recon_kw)

    mu = reconstruct(proj.line_integrals)
    for n in range(scatter_correction):
        # Otra semilla que la medida: el ruido Monte Carlo de la estimación es independiente
        options = replace(scatter, seed=scatter.seed + 1000 * (n + 1))
        estimate, _ = scatter_sinogram(segment_ct(mu, phantom.grid, e_ref), angles, spectrum, geometry,
                                       None if geometry else proj.det, options, correction_estimator)
        # Donde el ruido deje la estimación por encima de la medida, se conserva un resto positivo
        primary = np.maximum(proj.intensity - estimate, 0.05 * proj.intensity)
        mu = reconstruct(-np.log(primary))
    return CTImage(mu, xd.hounsfield(mu, mu_w, 0.0), proj)


def water_linearize(line_integrals: np.ndarray, spectrum: XraySpectrum, mu_ref: float) -> np.ndarray:
    """Convierte ``-ln(I/I0)`` polienergético en ``mu_ref × longitud de agua equivalente``."""
    mu_w = xd.linear_attenuation("water", spectrum.energies_kev)
    l_max = 2.0 * max(float(line_integrals.max()), 1.0) / float(mu_w.min())
    L = np.linspace(0.0, l_max, 4000)
    poly = -np.log(np.sum(spectrum.weights[None, :] * np.exp(-np.outer(L, mu_w)), axis=1))
    return np.interp(line_integrals, poly, mu_ref * L)


def effective_water_mu(spectrum: XraySpectrum, path: float) -> float:
    """Atenuación efectiva del agua tras ``path`` metros (incluye el endurecimiento del haz)."""
    mu = xd.linear_attenuation("water", spectrum.energies_kev)
    return float(-np.log(np.sum(spectrum.weights * np.exp(-mu * path))) / path)


def typical_path(proj: Projections) -> float:
    """Longitud de agua equivalente típica de los rayos que atraviesan el objeto."""
    mu_w = effective_water_mu(proj.spectrum, 1e-3)
    li = proj.line_integrals[proj.line_integrals > 0.05]
    return float(np.median(li) / mu_w) if li.size else 0.05
