"""Dataset de transmisión axial (AT): trazas multicanal de un dispositivo portátil de cribado, sin imagen.

Un emisor (o dos, uno en cada extremo) y 1-8 receptores sobre la piel, alineados con el eje del hueso,
a 0.5-1 MHz (hasta 1.5 MHz si se pide). Es la técnica que el estudio de emisores y receptores
(``docs/estudio_emisores_receptores.md``) encontró útil para un aparato barato: AUC 0.84-0.94 con 1 emisor
+ 1 receptor en fracturas que abren la cortical, sensible al ruido y sin señal en el cuerpo obeso. La
física de un disparo está en ``wavesim.ultrasound.axial``; aquí, el sorteo del aparato, la colocación de la
sonda respecto a la fractura, el ruido, las etiquetas y la escritura del dataset (con la maquinaria de
``generate.py``: pacientes, particiones, reanudación, procesos, semillas por muestra).

Formato de cada muestra ``axial_<k:05d>.npz`` (detalle en ``docs/dataset.md``):

  - ``traces``: (n_tx, n_rx, nt) float32, presión en cada receptor para cada emisor, en unidades de la
    referencia (el FAS de una tibia sana de referencia a 50 mm vale ~1; ver ``REFERENCE_FAS``), con la
    ganancia de acoplamiento de cada elemento y el ruido de canal ya aplicados. ``fs`` (Hz); ``t0 = 0`` es
    el instante de disparo. Con ``save_clean``: ``traces_clean`` (sin ruido ni ganancias) y, con gemelo,
    ``traces_twin_clean``.
  - ``tx_u_mm`` (n_tx), ``rx_u_mm`` (n_rx): posición nominal de los elementos en el eje de la sonda, con origen
    en el emisor 0 y sentido hacia los receptores. ``offsets_mm`` (n_tx, n_rx): distancia emisor-receptor.
  - rasgos derivados (NaN = no detectado): ``fas_tof_us`` y ``fas_amp_db`` (n_tx, n_rx); ``stack_tof_us``,
    ``stack_n`` (receptores apilados), ``velocity_ms`` y ``atten_db_cm`` (n_tx).
  - etiquetas: ``label`` (según ``label_mode``), ``present``, ``visible`` (detectable por esta técnica:
    ``axial_visible``), ``fracture_kind``, severidad (``gap_mm``, ``displacement_mm``, ``angle_deg``,
    ``depth_fraction``), ``placement`` (``entre``/``bajo``/``fuera``), ``fracture_u_mm`` (posición de la
    fractura en el eje de la sonda; también en las muestras sin fractura, donde es la de una fractura
    virtual que sólo sirvió para colocar la sonda: ver ``fracture_u_mm_virtual``), ``in_path``, ``body_type``,
    ``age``, ``snr_db``, ``f0_hz``, ``n_tx``, ``n_rx``, ``mimic_kind``, ``mimic_in_path``, ``physis_in_path``,
    ``hard_negative``.
  - con ``twin_check``: ``twin_dprime``, ``twin_rho``, ``twin_dtof_ns``, ``twin_damp_db`` (n_tx),
    ``visible_measured`` (cambio frente al gemelo sano por encima del ruido: ``measure_against_twin``) y, en las
    muestras sin fractura con imitador, ``mimic_measured`` (el mismo criterio frente a la pierna sin imitador).

Las simulaciones son 2D (corte longitudinal, como el estudio). En 3D el coste se multiplicaría por ~500
(el ancho lateral de la malla), así que no se ofrece.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
import warnings
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np

from ..phantoms import FRACTURE_KINDS, MIMIC_KINDS, Fracture, LimbSpec, longitudinal_limb
from ..phantoms.limb import PRESETS, with_body_type
from ..phantoms.pediatric import PEDIATRIC_FRACTURE_KINDS, fracture_kinds_for
from ..phantoms.phantom import Phantom
from ..ultrasound.axial import axial_duration, axial_features, simulate_axial
from ..ultrasound.fmc import band_noise
from .generate import (_FAR_KINDS, _MAX_FRACTURE_TRIES, CHILD_FRACTURE_KINDS, DEFAULT_AGE_RANGE, LABEL_MODES,
                       BodyChoice, _draw_fracture, _is_valid, _json_default, _patient_spec, _spawn, draw_mimic,
                       is_pediatric, patient_split, random_spec, rebuild_index, run_tasks)

PLACEMENTS = ("entre", "bajo", "fuera")
#: Probabilidad por defecto de cada colocación de la sonda respecto a la fractura (``PLACEMENTS``).
DEFAULT_PLACEMENT_PROBS = (0.5, 0.25, 0.25)
_NPML = 20
_DX = 0.1e-3  # malla del estudio (0.5-1 MHz); a más frecuencia se afina como 1/f0
#: Margen (m) de la malla a cada lado de la sonda y de la fractura (más la PML).
_MARGIN = 8e-3
#: Separación (m) de una fractura «entre» al elemento más próximo y de una «fuera» a la sonda (mínimo, máximo).
_ENTRE_CLEAR = 3e-3
_FUERA_RANGE = (3e-3, 15e-3)
_BAJO_REACH = 2e-3  # «bajo»: hasta 2 mm fuera del tramo de receptores
#: Altura del centro de la sonda en el gel (m bajo el borde superior de la malla, sin la PML) y holgura.
_Z_TOP_CELLS = 3
#: Ángulo crítico de la onda de cabeza (tejido blando 1540 m/s → cortical ~3500 m/s): tan θc ≈ 0.49.
TAN_CRITICAL = float(np.tan(np.arcsin(1540.0 / 3500.0)))

#: Amplitud (Pa, fuente de 1e5 Pa) del FAS a 50 mm del emisor en la tibia sana de referencia (cuerpo normal sin
#: variación individual, hueso sin inclinar, realismo «realista», semilla 0), por frecuencia. Medida con
#: ``reference_fas_amplitude`` (``benchmarks/transmision_axial.py --fase calibrar``); se interpola en log-log.
REFERENCE_FAS = {0.5e6: 14.0, 0.75e6: 6.97, 1.0e6: 3.03, 1.25e6: 1.28, 1.5e6: 0.963}
REFERENCE_OFFSET = 50e-3


def reference_amplitude(f0: float) -> float:
    """``REFERENCE_FAS`` interpolada en log-log (extrapolación constante fuera de la tabla)."""
    f = np.array(sorted(REFERENCE_FAS))
    a = np.array([REFERENCE_FAS[k] for k in f])
    return float(np.exp(np.interp(np.log(f0), np.log(f), np.log(a))))


# --------------------------------------------------------------------------
# Aparato
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class AxialDevice:
    """Parámetros del aparato de transmisión axial de una muestra.

    Disposición en el eje de la sonda (``u``, m): emisor 0 en ``u = 0``, receptores en ``offset + k·pitch``
    (k = 0..n_rx−1) y, con ``n_tx = 2``, el emisor 1 a ``offset`` del último receptor (disposición
    simétrica: los dos emisores registran en todos los receptores). ``snr_db``: SNR por canal respecto al FAS de
    la tibia de referencia a 50 mm (``REFERENCE_FAS``): con el mismo aparato, una pierna obesa da menos SNR.
    ``gain_tx_db``/``gain_rx_db``: ganancia de acoplamiento (contacto, gel) de cada elemento. ``tilt_deg``:
    inclinación de la sonda en el plano del corte (la altura de cada elemento en el gel cambia).
    ``jitter_u``: error de posición de cada elemento (emisores y luego receptores), m. ``fs``: muestreo.
    """

    f0: float = 1e6
    n_tx: int = 1
    n_rx: int = 1
    pitch: float = 2e-3
    offset: float = 50e-3
    snr_db: float = 40.0
    gain_tx_db: tuple = ()
    gain_rx_db: tuple = ()
    tilt_deg: float = 0.0
    jitter_u: tuple = ()
    fs: float = 20e6
    bandwidth: float = 1.0  # ancho fraccional del filtro de ruido (como el estudio)

    def layout(self) -> tuple[np.ndarray, np.ndarray]:
        """Posiciones nominales ``(tx_u, rx_u)`` en el eje de la sonda (m)."""
        rx = self.offset + self.pitch * np.arange(self.n_rx)
        tx = np.array([0.0, rx[-1] + self.offset][:self.n_tx])
        return tx, rx

    def gains(self) -> np.ndarray:
        """Ganancia lineal (n_tx, n_rx) de cada par emisor-receptor."""
        gt = np.zeros(self.n_tx) if len(self.gain_tx_db) == 0 else np.asarray(self.gain_tx_db)
        gr = np.zeros(self.n_rx) if len(self.gain_rx_db) == 0 else np.asarray(self.gain_rx_db)
        return 10 ** ((gt[:, None] + gr[None, :]) / 20)


def sample_device(rng: np.random.Generator, f_range: tuple[float, float] = (0.5e6, 1e6),
                  n_tx_choices: Sequence[int] = (1, 2), n_rx_choices: Sequence[int] = (1, 2, 4, 8),
                  offset_range: tuple[float, float] = (35e-3, 55e-3), pitch_range: tuple[float, float] = (1e-3, 4e-3),
                  snr_range_db: tuple[float, float] = (20.0, 40.0), gain_sigma_db: float = 2.0,
                  tilt_sigma_deg: float = 0.3, jitter_sigma: float = 0.05e-3, fs: float = 20e6) -> AxialDevice:
    """Aparato al azar (rangos por defecto justificados en ``docs/dataset.md``).

    - ``f0`` uniforme en ``f_range``; ``n_tx`` y ``n_rx`` entre las opciones; ``pitch`` y ``offset`` (distancia
      emisor-primer receptor) uniformes: el estudio mide que el FAS sólo se separa de la onda directa en todas
      las piernas a ≥ 49 mm (0.5 MHz) y en el 0-70 % a 25-41 mm, así que 35-55 mm incluye aparatos con
      receptores demasiado cerca.
    - ``snr_db`` uniforme en ``snr_range_db``: 40 dB es la «buena electrónica» del estudio (1 emisor + 1
      receptor basta) y 20 dB la mala (hacen falta varios receptores apilados).
    - Ganancia de acoplamiento de cada elemento ~N(0, ``gain_sigma_db``) dB, inclinación ~N(0, ``tilt_sigma_deg``)
      y error de posición de cada elemento ~N(0, ``jitter_sigma``): valores supuestos, no medidos.
    """
    n_tx = int(rng.choice(n_tx_choices))
    n_rx = int(rng.choice(n_rx_choices))
    return AxialDevice(
        f0=float(rng.uniform(*f_range)), n_tx=n_tx, n_rx=n_rx, pitch=float(rng.uniform(*pitch_range)),
        offset=float(rng.uniform(*offset_range)), snr_db=float(rng.uniform(*snr_range_db)),
        gain_tx_db=tuple(float(v) for v in rng.normal(0.0, gain_sigma_db, n_tx)),
        gain_rx_db=tuple(float(v) for v in rng.normal(0.0, gain_sigma_db, n_rx)),
        tilt_deg=float(rng.normal(0.0, tilt_sigma_deg)),
        jitter_u=tuple(float(v) for v in rng.normal(0.0, jitter_sigma, n_tx + n_rx)), fs=float(fs))


def place_probe(rng: np.random.Generator, device: AxialDevice,
                probs: Sequence[float] = DEFAULT_PLACEMENT_PROBS) -> tuple[str, float]:
    """Colocación de la sonda respecto a la fractura: ``(placement, u_f)`` con ``u_f`` la posición de la
    fractura en el eje de la sonda (m).

    - ``entre``: entre un emisor y su receptor más próximo, a ≥ 3 mm de los dos (con dos emisores, de un
      lado o del otro).
    - ``bajo``: bajo el tramo de receptores (±2 mm).
    - ``fuera``: de 3 a 15 mm más allá de un extremo de la sonda.
    """
    p = np.asarray(probs, dtype=float)
    placement = PLACEMENTS[int(rng.choice(3, p=p / p.sum()))]
    tx, rx = device.layout()
    if placement == "entre":
        u = float(rng.uniform(_ENTRE_CLEAR, max(device.offset - _ENTRE_CLEAR, _ENTRE_CLEAR)))
        if device.n_tx == 2 and rng.random() < 0.5:
            u = float(tx[1] - u)
    elif placement == "bajo":
        u = float(rng.uniform(rx[0] - _BAJO_REACH, rx[-1] + _BAJO_REACH))
    else:
        d = float(rng.uniform(*_FUERA_RANGE))
        ends = (min(tx.min(), rx.min()), max(tx.max(), rx.max()))
        u = ends[0] - d if rng.random() < 0.5 else ends[1] + d
    return placement, u


# --------------------------------------------------------------------------
# Protocolo con referencia del propio paciente
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class ReferenceProtocol:
    """Medidas de referencia del mismo paciente con el mismo aparato (opcional; ver ``generate_axial_sample``).

    Sin gemela, el valor absoluto del FAS no separa una fractura de la variación entre personas (AUC ~0.5,
    ``docs/validacion/transmision_axial.md``): el retraso de una fractura (~300 ns) es menor que lo que cambian el
    tiempo del FAS el grosor de los tejidos y la calidad del hueso de una persona a otra. Un aparato de cribado se
    usaría como se usa la exploración clínica, comparando con el propio paciente:

    - ``scan_refs``: posiciones de referencia a lo largo del mismo hueso, lejos del punto doloroso (barrido). La
      sonda se desplaza su propia longitud más ``scan_gap``, de modo que la fractura (a ≤ 15 mm de la sonda en la
      colocación «fuera») nunca queda bajo una referencia. En el adulto alternan hacia un lado y el otro; en el
      niño se alejan de la fisis (hacia la diáfisis). A lo largo del hueso los grosores de cada capa siguen una
      tendencia lineal propia del paciente (pendiente relativa ~N(0, ``along_gradient``) por cada 100 mm) más
      una variación de cada sección (``along_sigma``, relativa, por capa); la calidad ósea cambia
      ``along_quality_sigma`` entre secciones.
    - ``contralateral``: la misma posición en el miembro sano del otro lado: los grosores cambian
      ``asym_sigma`` y la calidad ``asym_quality_sigma`` (asimetría bilateral), la inclinación del hueso
      ``asym_tilt_deg`` y la sonda se recoloca con un error ``reposition_sigma`` respecto a las marcas
      anatómicas (la fisis del niño, simétrica, se mueve ese error). Los imitadores bilaterales
      (``BILATERAL_MIMICS``) aparecen también en el otro lado; el callo de una fractura antigua, no.

    En cada colocación se sortean de nuevo la ganancia de acoplamiento de cada elemento (``gain_sigma_db``) y la
    inclinación de la sonda (``tilt_sigma_deg``); el error de posición de los elementos es del aparato y se
    conserva. Cada sección tiene su propia microestructura (otra semilla de rugosidad y porosidad). Ninguna
    referencia lleva la fractura. Las sigmas son supuestas salvo ``asym_quality_sigma``, contrastada con el SOS
    bilateral publicado del radio (~2.1 % propio del hueso frente a ~1.5 % de c_p con 1 %; en la tibia no hay dato):
    ver ``docs/validacion/verificacion_valores.md``.
    """

    scan_refs: int = 2
    scan_gap: float = 20e-3
    contralateral: bool = True
    along_gradient: float = 0.05
    along_sigma: float = 0.015
    along_quality_sigma: float = 0.01
    asym_sigma: float = 0.03
    asym_quality_sigma: float = 0.01
    asym_tilt_deg: float = 0.5
    reposition_sigma: float = 2e-3
    gain_sigma_db: float = 2.0
    tilt_sigma_deg: float = 0.3


#: Imitadores que existen en los dos lados (anatomía normal): el foramen nutricio y la inserción tendinosa.
BILATERAL_MIMICS = ("foramen_nutricio", "insercion")


_LAYERS = ("skin", "fat", "muscle", "cortex")


def _perturb_spec(spec: LimbSpec, rng: np.random.Generator, thick_sigma: float, quality_sigma: float,
                  tilt_sigma_deg: float = 0.0, trend: dict | None = None) -> tuple[LimbSpec, dict]:
    """Otra sección del mismo hueso u otro lado: grosores y calidad ósea con un cambio relativo pequeño.

    ``trend``: cambio relativo determinista de cada capa (la tendencia a lo largo del hueso), que se suma al
    aleatorio.
    """
    def fac(s, base=0.0):
        return float(np.clip(1.0 + base + (rng.normal(0.0, s) if s > 0 else 0.0), 0.7, 1.3))

    f = {k: fac(thick_sigma, (trend or {}).get(k, 0.0)) for k in _LAYERS}
    f["mineralization"] = fac(quality_sigma)
    f["porosity_scale"] = fac(2.5 * quality_sigma)  # la porosidad varía más que la mineralización (supuesto)
    tilt = float(rng.normal(0.0, tilt_sigma_deg)) if tilt_sigma_deg > 0 else 0.0
    new = replace(spec, skin=spec.skin * f["skin"], fat=spec.fat * f["fat"], muscle=spec.muscle * f["muscle"],
                  cortex=spec.cortex * f["cortex"], mineralization=spec.mineralization * f["mineralization"],
                  porosity_scale=spec.porosity_scale * f["porosity_scale"], bone_tilt_deg=spec.bone_tilt_deg + tilt)
    return new, f | {"bone_tilt_deg": tilt}


def _move_anatomy(spec: LimbSpec, mimics: tuple, dx_shift: float) -> tuple[LimbSpec, tuple]:
    """Traslada la fisis y los imitadores ``dx_shift`` en x (la sonda se mueve ``-dx_shift`` sobre el hueso)."""
    if spec.physis is not None:
        spec = replace(spec, physis=replace(spec.physis, position=spec.physis.position + dx_shift))
    return spec, tuple(replace(m, position=m.position + dx_shift) for m in mimics)


# --------------------------------------------------------------------------
# Criterio de visibilidad (detectabilidad) de la técnica
# --------------------------------------------------------------------------
#: Tipos que la transmisión axial no detecta aunque estén en el camino del FAS: la contusión ósea está en la médula y
#: no cambia la cortical por la que viaja la onda de cabeza; la cortical lejana, tampoco (0/14 medidas con gemela,
#: ρ < 0.002). Medido frente al gemelo sano (contusión 0/4 dentro del tramo) en
#: ``docs/validacion/transmision_axial.md``, como los umbrales siguientes.
AXIAL_UNDETECTABLE_KINDS = ("contusion_osea", "cortical_lejana")
#: Rodete: abombamiento mínimo (m) que cambia el FAS (1.2 mm sí; 0.6-0.7 mm no; n = 3, umbral aproximado).
_AT_MIN_BUCKLE = 1.0e-3
#: Hematoma subperióstico mínimo (m) que cambia el FAS (4.0 mm sí; 2.5-2.7 mm no; n = 3, umbral aproximado).
_AT_MIN_SUBPERIOSTEAL = 3.0e-3
#: Holgura (m) del tramo emisor-receptor: una fractura a pocos mm por fuera aún cambia el FAS. Medido: 0-6 mm dan el
#: mismo acuerdo (90-91 %); con 3 mm los dos tipos de desacuerdo se igualan (6 y 6 de 120).
PATH_MARGIN = 3e-3


#: Velocidad aparente del FAS con la que se predice si se separa de la onda directa (el estudio mide 2500-3600 m/s
#: en las piernas sanas; con 3000 m/s la predicción da ~45 mm a 0.5 MHz y 5 mm de tejido blando, como la medida).
C_FAS_TYPICAL = 3000.0


def min_separable_offset(soft: float, f0: float, c_fas: float = C_FAS_TYPICAL) -> float:
    """Distancia emisor-receptor (m) a partir de la que el FAS llega 1.5 periodos antes del límite de la onda
    directa (``ultrasound.axial.direct_wave_limit``), con tejido blando de grosor ``soft``.

    Tiempo del FAS: bajada y subida por el tejido blando con el ángulo crítico (``2·soft/(c·cos θc)``) más el
    tramo por el hueso a ``c_fas``; la onda directa va a ``C_SKIN``. Se despeja la distancia que separa los dos.
    """
    from ..ultrasound.axial import C_SKIN

    cos_c = np.sqrt(1.0 - (1540.0 / 3500.0) ** 2)
    num = 2 * soft * (1 / (1540.0 * cos_c) - TAN_CRITICAL / c_fas) + 3.7 / f0
    return float(num / (1 / C_SKIN - 1 / c_fas))


def in_path(u_f: float, tx_u: np.ndarray, rx_u: np.ndarray, margin: float = PATH_MARGIN) -> bool:
    """¿Cae la fractura en ``u_f`` en el tramo de algún par emisor-receptor, con ``margin`` de holgura?

    Se esperaba que contase sólo el tramo óseo de la onda de cabeza (sin los ``soft·tan θc`` de bajada y
    subida por el tejido blando), pero la medida frente al gemelo dice otra cosa: una fractura bajo un
    receptor o a 3-5 mm por fuera del emisor también cambia la ventana del FAS (a 0.5-1 MHz la longitud de onda
    en el hueso es de 3-7 mm y la fractura dispersa el campo cercano del elemento).
    """
    for t in np.atleast_1d(tx_u):
        for r in np.atleast_1d(rx_u):
            lo, hi = sorted((t, r))
            if lo - margin < u_f < hi + margin:
                return True
    return False


def kind_detectable(fr: dict | Fracture | None) -> bool:
    """¿Puede la transmisión axial ver esta fractura si está en el camino? (medido frente al gemelo sano)

    Sí: todas las que cortan o deforman la cortical cercana o la fisis (corticales, estrés perióstica y endóstica,
    tallo verde, deformación plástica, Salter-Harris, fractura del niño que empieza a andar) y la intracortical que
    se abre a la médula. No: la contusión ósea, la intracortical cerrada (no llega al endostio: 1/5 medidas), el
    rodete de menos de ``_AT_MIN_BUCKLE`` y el hematoma subperióstico de menos de ``_AT_MIN_SUBPERIOSTEAL``.
    """
    if fr is None:
        return False
    d = fr if isinstance(fr, dict) else asdict(fr)
    kind = d.get("kind")
    sub = (d.get("subperiosteal") or 0.0) >= _AT_MIN_SUBPERIOSTEAL
    if kind in AXIAL_UNDETECTABLE_KINDS:
        return False
    if kind == "intracortical":
        span = d.get("span")
        return span is None or float(span[1]) >= 1.0
    if kind == "rodete":
        return (d.get("buckle") or 0.0) >= _AT_MIN_BUCKLE or sub
    if kind == "hematoma_subperiostico":
        return sub
    return True


def axial_visible(fr: dict | Fracture | None, u_f: float, tx_u: np.ndarray, rx_u: np.ndarray) -> bool:
    """Criterio de visibilidad de la transmisión axial (sin simular): tipo detectable (``kind_detectable``) y
    fractura en el tramo de algún par emisor-receptor, con ``PATH_MARGIN`` de holgura (``in_path``). No exige
    que el FAS se separe de la onda directa (``fas_separable``): la medida frente al gemelo muestra que el
    principio de la ventana cambia igual."""
    return kind_detectable(fr) and in_path(u_f, tx_u, rx_u)


#: Umbrales de ``measure_against_twin``: detectabilidad del cambio con un filtro adaptado (d') y cambio relativo de
#: la ventana del FAS (ρ). Elegidos con la distribución medida en docs/validacion/transmision_axial.md.
TWIN_DPRIME_MIN = 5.0
TWIN_RHO_MIN = 0.2


def measure_against_twin(traces_f: np.ndarray, traces_h: np.ndarray, t: np.ndarray, offsets: np.ndarray, f0: float,
                         sigma: float, bandwidth: float = 1.0, dprime_min: float = TWIN_DPRIME_MIN,
                         rho_min: float = TWIN_RHO_MIN) -> dict:
    """Cambio de la señal del FAS frente al gemelo sano, comparado con el ruido de canal.

    ``traces_f``/``traces_h``: trazas sin ruido (n_tx, n_rx, nt), con las ganancias del aparato, de la pierna
    con fractura y de su gemela. Para cada par emisor-receptor se toma la ventana del FAS (hasta el límite de la
    onda directa, ``direct_wave_limit``: lo que usa la técnica) y la diferencia Δ entre las dos trazas. Por
    emisor:

    - ``dprime``: detectabilidad de Δ con un filtro adaptado en el ruido de canal (σ = ``sigma``, filtrado a la
      banda con ancho equivalente B ≈ 0.75·``bandwidth``·f0): d'² = 2·B·ΣΔ²/(fs·σ²). Es lo más que un detector
      podría sacar de esa diferencia; no depende de un umbral de primer arribo, que con ruido salta de periodo.
    - ``rho``: tamaño relativo del cambio, ‖Δ‖/‖gemelo‖ en la ventana (0 = nada; 1 = tan grande como el FAS).

    Detectable si algún emisor tiene ``dprime ≥ dprime_min`` y ``rho ≥ rho_min``: el cambio sale del ruido y no
    es un retoque de unos pocos por ciento que la variación entre personas taparía. Devuelve además ``dtof``
    (s, diferencia del tiempo apilado sin ruido) y ``damp`` (dB, media por receptor), informativos.
    """
    from ..ultrasound.axial import direct_wave_limit

    n_tx = traces_f.shape[0]
    fs = 1.0 / (t[1] - t[0])
    b_eq = np.sqrt(np.pi / (8 * np.log(2))) * bandwidth * f0  # ∫|H|² df del filtro gaussiano de band_noise
    dprime = np.zeros(n_tx)
    rho = np.zeros(n_tx)
    for a in range(n_tx):
        win = t[None, :] < direct_wave_limit(f0, np.asarray(offsets[a], dtype=float))[:, None]
        diff = np.sum(((traces_f[a] - traces_h[a]) * win) ** 2)
        ref = np.sum((traces_h[a] * win) ** 2)
        dprime[a] = np.sqrt(2 * b_eq * diff / fs) / sigma if sigma > 0 else np.inf
        rho[a] = np.sqrt(diff / ref) if ref > 0 else np.inf
    clean_f = axial_features(traces_f, t, offsets, f0, 0.0)
    clean_h = axial_features(traces_h, t, offsets, f0, 0.0)
    with warnings.catch_warnings():  # filas sin ningún FAS: NaN, que es lo que se quiere
        warnings.simplefilter("ignore", RuntimeWarning)
        damp = np.nanmean(clean_f["amp_db"] - clean_h["amp_db"], axis=1)
    return {"dtof": clean_f["stack_tof"] - clean_h["stack_tof"], "damp": damp, "dprime": dprime, "rho": rho,
            "detectable": bool(np.any((dprime >= dprime_min) & (rho >= rho_min)))}


# --------------------------------------------------------------------------
# Muestra
# --------------------------------------------------------------------------
def _near_endosteum(spec: LimbSpec) -> float:
    return spec.standoff + sum(t for _, t in spec.layers()[:4])


def _grid_dx(f0: float) -> float:
    return min(_DX, _DX * 1e6 / f0)


def _shift(spec: LimbSpec, fr: Fracture, dx_shift: float) -> tuple[LimbSpec, Fracture]:
    """Traslada la fractura (y la fisis del niño) ``dx_shift`` metros en x."""
    if spec.physis is not None:
        spec = replace(spec, physis=replace(spec.physis, position=spec.physis.position + dx_shift))
    return spec, replace(fr, position=fr.position + dx_shift)


def _resample(traces: np.ndarray, t: np.ndarray, t_out: np.ndarray) -> np.ndarray:
    flat = traces.reshape(-1, traces.shape[-1])
    out = np.stack([np.interp(t_out, t, s, left=0.0, right=0.0) for s in flat])
    return out.reshape(traces.shape[:-1] + (t_out.size,))


def _shots(ph: Phantom, dev: AxialDevice, tx_x, rx_x, z_tx, z_rx, duration: float, t_out: np.ndarray) -> np.ndarray:
    """Trazas sin ruido (n_tx, n_rx, nt) muestreadas en ``t_out`` y escaladas por ``reference_amplitude``."""
    out = []
    for a in range(dev.n_tx):
        r = simulate_axial(ph, dev.f0, tx_x[a], rx_x, z_tx[a], z_rx, duration=duration, npml=_NPML)
        out.append(_resample(r["traces"], r["t"], t_out))
    return np.stack(out) / reference_amplitude(dev.f0)


def generate_axial_sample(rng: np.random.Generator, preset: str = "tibia", fracture: bool | None = None,
                          fracture_prob: float = 0.5, body: BodyChoice = None,
                          fracture_kinds: Sequence[str] | None = None, realism="realista",
                          label_mode: str = "visible", patient: dict | None = None,
                          device: AxialDevice | None = None, device_rng: np.random.Generator | None = None,
                          device_kw: dict | None = None, placement_probs: Sequence[float] = DEFAULT_PLACEMENT_PROBS,
                          age_range: tuple[float, float] = DEFAULT_AGE_RANGE, mimic_fraction: float = 0.0,
                          mimic_kinds: Sequence[str] | None = None, mimic_rng: np.random.Generator | None = None,
                          twin_check: bool = False, save_clean: bool = False, far_cortex: bool = False,
                          reference: ReferenceProtocol | dict | None = None,
                          reference_rng: np.random.Generator | None = None) -> dict:
    """Una muestra de transmisión axial (trazas, rasgos y etiquetas; ver el docstring del módulo).

    ``device``: aparato fijo; si no, se sortea con ``sample_device(device_rng or rng, **device_kw)``.
    ``placement_probs``: probabilidades de ``PLACEMENTS``. La sonda se coloca respecto a una fractura sorteada
    también en las muestras sin fractura (que no se añade al fantoma): la geometría no delata la etiqueta.
    ``twin_check``: simula también la gemela sana (mismo fantoma sin la fractura; el doble de coste) y mide
    ``visible_measured`` con ``measure_against_twin``. El resto, como ``generate.generate_sample``. Las fracturas de
    la cortical lejana no se sortean por defecto: la malla de la AT sólo llega 8-12 mm bajo el endostio cercano.
    ``far_cortex=True`` las admite y profundiza la malla hasta el periostio lejano (más celdas, más coste);
    ``axial_visible`` las da por no visibles (``kind_detectable``: la onda de cabeza no pasa por esa cortical).
    ``reference``: medidas de referencia del mismo paciente (``ReferenceProtocol`` o sus campos en un dict),
    sorteadas con ``reference_rng`` (por defecto, uno derivado de ``rng`` *después* de la muestra), de modo que la
    medida principal es la misma que sin ``reference``. Añade ``ref_traces`` (n_ref, n_tx, n_rx, nt), sus rasgos
    ``ref_*`` y ``ref_kind`` (``barrido``/``contralateral``); ver ``_reference_measurements``.
    """
    if label_mode not in LABEL_MODES:
        raise ValueError(f"label_mode '{label_mode}' no válido; usa uno de {LABEL_MODES}")
    if fracture is None:
        fracture = bool(rng.random() < fracture_prob)
    if patient is not None:
        spec, seed = patient["spec"], patient["seed"]
    else:
        spec = random_spec(rng, preset, body, age_range=age_range)
        seed = int(rng.integers(0, 2**31 - 1))
    dev = device or sample_device(device_rng or rng, **(device_kw or {}))
    dx = _grid_dx(dev.f0)
    child = spec.age is not None
    kinds = fracture_kinds or (CHILD_FRACTURE_KINDS if child else FRACTURE_KINDS)
    if child or any(k in PEDIATRIC_FRACTURE_KINDS for k in kinds):
        kinds = fracture_kinds_for(spec, kinds)
    if not far_cortex:
        kinds = tuple(k for k in kinds if k not in _FAR_KINDS)
    if not kinds:
        raise ValueError(f"Ningún tipo de {fracture_kinds} es posible en la transmisión axial (cortical cercana)")
    tx_u, rx_u = dev.layout()
    jit = np.asarray(dev.jitter_u) if len(dev.jitter_u) else np.zeros(dev.n_tx + dev.n_rx)
    tx_true, rx_true = tx_u + jit[:dev.n_tx], rx_u + jit[dev.n_tx:]
    direction = 1.0 if rng.random() < 0.5 else -1.0
    mrng = rng if mimic_rng is None else mimic_rng
    use_mimic = mimic_fraction > 0 and mrng.random() < mimic_fraction
    for _ in range(_MAX_FRACTURE_TRIES):
        fr0 = replace(_draw_fracture(rng, spec, kinds, 8e-3), min_gap_cells=1.0)
        placement, u_f = place_probe(rng, dev, placement_probs)
        # Eje de la sonda → x: la fractura queda en su posición sorteada y la sonda alrededor; luego todo se
        # traslada para centrar en la malla (centrada en x = 0) el tramo que ocupan sonda y fractura.
        origin = fr0.position - direction * u_f
        xs = origin + direction * np.concatenate([tx_true, rx_true])
        lo, hi = min(xs.min(), fr0.position), max(xs.max(), fr0.position)
        c = 0.5 * (lo + hi)
        spec_s, fr = _shift(spec, fr0, -c)
        origin -= c
        width = (hi - lo) + 2 * _MARGIN + 2 * (_NPML + 1) * dx
        tilt = abs(np.tan(np.radians(spec.bone_tilt_deg)))
        depth = (_near_endosteum(spec) + (12e-3 if spec.trabecular else 8e-3) + tilt * width / 2
                 + (_NPML + 3) * dx)
        if far_cortex:  # hasta pasada la cortical lejana, que es donde caen esas fracturas
            depth = max(depth, spec.standoff + sum(t for _, t in spec.layers()[:6]) + 3e-3 + tilt * width / 2
                        + (_NPML + 3) * dx)
        mimics = ()
        if use_mimic:
            half_view = 0.5 * (hi - lo)
            mimics = (draw_mimic(mrng, spec_s, fr, mimic_kinds or MIMIC_KINDS, half_view, 8e-3),)
        ph = longitudinal_limb(spec_s, fr if fracture else None, width=width, depth=depth, dx=dx, seed=seed,
                               realism=realism, mimics=mimics)
        if not fracture or ph.has_fracture:
            break
    else:
        raise ValueError(f"No se consiguió una fractura en {_MAX_FRACTURE_TRIES} intentos (preset {preset})")
    g = ph.grid
    tx_x = origin + direction * tx_true
    rx_x = origin + direction * rx_true
    # Altura de los elementos en el gel: el centro a mitad del hueco entre la PML y la piel, más la inclinación
    z_lo = g.z0 + (_NPML + _Z_TOP_CELLS) * dx
    z_hi = g.z0 + spec.standoff - dx
    zc = 0.5 * (z_lo + z_hi)
    xc = 0.5 * (min(tx_x.min(), rx_x.min()) + max(tx_x.max(), rx_x.max()))
    slope = np.tan(np.radians(dev.tilt_deg))
    z_tx = np.clip(zc + slope * (tx_x - xc), z_lo, z_hi)
    z_rx = np.clip(zc + slope * (rx_x - xc), z_lo, z_hi)
    soft = ph.meta["bone_top_depth"] - zc
    offsets = np.abs(rx_u[None, :] - tx_u[:, None])  # nominales: lo que el aparato cree
    duration = axial_duration(dev.f0, soft, float(np.abs(rx_x[None, :] - tx_x[:, None]).max()))
    t_out = np.arange(1, int(duration * dev.fs) + 1) / dev.fs
    clean = _shots(ph, dev, tx_x, rx_x, z_tx, z_rx, duration, t_out)
    gains = dev.gains()[:, :, None]
    sigma = 10 ** (-dev.snr_db / 20)
    noise = band_noise(clean.shape, 1 / dev.fs, dev.f0, dev.bandwidth, rng)
    traces = (gains * clean + sigma * noise).astype(np.float32)
    feats = axial_features(traces.astype(float), t_out, offsets, dev.f0, sigma)

    present = int(ph.has_fracture)
    frd = ph.meta["fracture"] if present else None
    visible = int(present and axial_visible(frd, u_f, tx_u, rx_u))
    label = visible if label_mode == "visible" else present
    span = (min(tx_x.min(), rx_x.min()), max(tx_x.max(), rx_x.max()))
    mimic_list = ph.meta.get("mimics") or []
    mimic_in = any(span[0] - PATH_MARGIN < m["position"] < span[1] + PATH_MARGIN for m in mimic_list)
    px = ph.meta.get("physis_x")
    physis_in = px is not None and span[0] - PATH_MARGIN < px < span[1] + PATH_MARGIN
    out = {
        "traces": traces, "fs": dev.fs, "tx_u_mm": tx_u * 1e3, "rx_u_mm": rx_u * 1e3, "offsets_mm": offsets * 1e3,
        "fas_tof_us": feats["tof"] * 1e6, "fas_amp_db": feats["amp_db"], "stack_tof_us": feats["stack_tof"] * 1e6,
        "stack_n": feats["stack_n"],        "velocity_ms": feats["velocity"], "atten_db_cm": feats["atten_db_m"] / 100,
        "label": int(label), "present": present, "visible": visible,
        "fracture_kind": frd["kind"] if frd else "", "body_type": ph.meta["body_type"],
        "gap_mm": (frd["gap"] or frd.get("microcrack_gap", 0.0)) * 1e3 if frd else np.nan,
        "displacement_mm": frd.get("displacement", np.nan) * 1e3 if frd else np.nan,
        "angle_deg": frd["angle_deg"] if frd else np.nan,
        "depth_fraction": frd.get("depth_fraction", np.nan) if frd else np.nan,
        "placement": placement if present else "", "fracture_u_mm": u_f * 1e3 if present else np.nan,
        "fracture_u_mm_virtual": u_f * 1e3, "in_path": int(in_path(u_f, tx_u, rx_u)) if present else 0,
        "fas_separable": int(offsets.max() >= min_separable_offset(soft, dev.f0)),
        "soft_mm": soft * 1e3, "snr_db": dev.snr_db, "f0_hz": dev.f0, "n_tx": dev.n_tx, "n_rx": dev.n_rx,
        "age": float(ph.meta["age"]) if ph.meta.get("age") is not None else np.nan,
        "mimic_kind": ",".join(m["kind"] for m in mimic_list), "mimic_in_path": int(mimic_in),
        "physis_in_path": int(physis_in), "hard_negative": int(label == 0 and (mimic_in or physis_in)),
        "device": asdict(dev), "meta": ph.meta,
        "geometry": {"direction": direction, "tx_x_mm": (tx_x * 1e3).tolist(), "rx_x_mm": (rx_x * 1e3).tolist(),
                     "tx_z_mm": (z_tx * 1e3).tolist(), "rx_z_mm": (z_rx * 1e3).tolist(),
                     "fracture_x_mm": fr.position * 1e3, "grid": [g.nz, g.nx, g.dx]},
    }
    if save_clean:
        out["traces_clean"] = clean.astype(np.float32)
    if twin_check:
        # Gemelo: el mismo fantoma sin la fractura (si la hay; el imitador se queda) o, en una muestra sin fractura
        # con imitador, sin el imitador: mide cuánto se parece el imitador a una fractura para esta técnica.
        target = "fractura" if present else ("imitador" if mimics else "")
        nan = np.full(dev.n_tx, np.nan)
        m = {"dtof": nan, "damp": nan, "dprime": nan, "rho": nan, "detectable": False}
        if target:
            twin = longitudinal_limb(spec_s, None, width=width, depth=depth, dx=dx, seed=seed, realism=realism,
                                     mimics=mimics if present else ())
            clean_h = _shots(twin, dev, tx_x, rx_x, z_tx, z_rx, duration, t_out)
            m = measure_against_twin(gains * clean, gains * clean_h, t_out, offsets, dev.f0, sigma, dev.bandwidth)
            if save_clean:
                out["traces_twin_clean"] = clean_h.astype(np.float32)
        out.update(twin_target=target, twin_dtof_ns=m["dtof"] * 1e9, twin_damp_db=m["damp"],
                   twin_dprime=m["dprime"], twin_rho=m["rho"],
                   visible_measured=int(present and m["detectable"]),
                   mimic_measured=int(target == "imitador" and m["detectable"]))
    if reference is not None:
        proto = reference if isinstance(reference, ReferenceProtocol) else ReferenceProtocol(**reference)
        rrng = reference_rng or np.random.default_rng(int(rng.integers(0, 2**63 - 1)))
        geo = dict(width=width, depth=depth, dx=dx, realism=realism, tx_x=tx_x, rx_x=rx_x, z_lo=z_lo, z_hi=z_hi,
                   zc=zc, xc=xc, duration=duration, t_out=t_out, offsets=offsets)
        out.update(_reference_measurements(rrng, proto, dev, spec_s, mimics, geo, save_clean))
    return out


def _reference_measurements(rng: np.random.Generator, proto: ReferenceProtocol, dev: AxialDevice, spec: LimbSpec,
                            mimics: tuple, geo: dict, save_clean: bool = False) -> dict:
    """Disparos de referencia del protocolo ``proto`` (barrido y contralateral) con el aparato ``dev``.

    ``spec`` y ``mimics`` son los de la muestra ya centrada en la malla; la sonda queda en la misma posición de la
    malla y lo que se mueve es la anatomía bajo ella (``_move_anatomy``). Ninguna referencia lleva la fractura.
    """
    tx_x, rx_x = geo["tx_x"], geo["rx_x"]
    probe_len = float(max(tx_x.max(), rx_x.max()) - min(tx_x.min(), rx_x.min()))
    step = probe_len + proto.scan_gap
    plans = []  # (tipo, desplazamiento de la sonda sobre el hueso en x, spec, imitadores, factores)
    grad = {k: float(rng.normal(0.0, proto.along_gradient)) for k in _LAYERS} if proto.scan_refs else {}
    for j in range(proto.scan_refs):
        m = j // 2 + 1
        if spec.physis is not None:  # niño: hacia la diáfisis, lejos de la fisis (epífisis hacia side)
            move = -spec.physis.side * step * (j + 1)
        else:
            move = step * m * (1 if j % 2 == 0 else -1)
        sp, mm = _move_anatomy(spec, (), -move)  # imitadores: locales, no se repiten en otra sección
        sp, fac = _perturb_spec(sp, rng, proto.along_sigma, proto.along_quality_sigma,
                                trend={k: g * move / 0.1 for k, g in grad.items()})
        plans.append(("barrido", move, sp, mm, fac))
    if proto.contralateral:
        move = float(rng.normal(0.0, proto.reposition_sigma))
        bil = tuple(mi for mi in mimics if mi.kind in BILATERAL_MIMICS)
        sp, mm = _move_anatomy(spec, bil, -move)
        sp, fac = _perturb_spec(sp, rng, proto.asym_sigma, proto.asym_quality_sigma, proto.asym_tilt_deg)
        plans.append(("contralateral", move, sp, mm, fac))
    traces, clean_all, feats, softs = [], [], [], []
    sigma = 10 ** (-dev.snr_db / 20)
    slope_c = np.tan(np.radians(dev.tilt_deg))
    for _, _, sp, mm, _ in plans:
        ph = longitudinal_limb(sp, None, width=geo["width"], depth=geo["depth"], dx=geo["dx"],
                               seed=int(rng.integers(0, 2**31 - 1)), realism=geo["realism"], mimics=mm)
        # Nueva colocación: otra inclinación de la sonda y otro acoplamiento de cada elemento
        slope = np.tan(np.radians(float(rng.normal(0.0, proto.tilt_sigma_deg)))) if proto.tilt_sigma_deg else slope_c
        z_tx = np.clip(geo["zc"] + slope * (tx_x - geo["xc"]), geo["z_lo"], geo["z_hi"])
        z_rx = np.clip(geo["zc"] + slope * (rx_x - geo["xc"]), geo["z_lo"], geo["z_hi"])
        d = replace(dev, gain_tx_db=tuple(float(v) for v in rng.normal(0.0, proto.gain_sigma_db, dev.n_tx)),
                    gain_rx_db=tuple(float(v) for v in rng.normal(0.0, proto.gain_sigma_db, dev.n_rx)))
        clean = _shots(ph, d, tx_x, rx_x, z_tx, z_rx, geo["duration"], geo["t_out"])
        noise = band_noise(clean.shape, 1 / dev.fs, dev.f0, dev.bandwidth, rng)
        tr = (d.gains()[:, :, None] * clean + sigma * noise).astype(np.float32)
        traces.append(tr)
        clean_all.append(clean.astype(np.float32))
        feats.append(axial_features(tr.astype(float), geo["t_out"], geo["offsets"], dev.f0, sigma))
        softs.append((ph.meta["bone_top_depth"] - geo["zc"]) * 1e3)
    out = {"ref_traces": np.stack(traces), "ref_kind": ",".join(p[0] for p in plans),
           "ref_move_mm": np.array([p[1] * 1e3 for p in plans]), "ref_soft_mm": np.array(softs),
           "ref_fas_tof_us": np.stack([f["tof"] for f in feats]) * 1e6,
           "ref_fas_amp_db": np.stack([f["amp_db"] for f in feats]),
           "ref_stack_tof_us": np.stack([f["stack_tof"] for f in feats]) * 1e6,
           "ref_stack_n": np.stack([f["stack_n"] for f in feats]),
           "ref_velocity_ms": np.stack([f["velocity"] for f in feats]),
           "ref_atten_db_cm": np.stack([f["atten_db_m"] for f in feats]) / 100,
           "reference": {"protocol": asdict(proto), "factors": [p[4] for p in plans]}}
    if save_clean:
        out["ref_traces_clean"] = np.stack(clean_all)
    return out


# --------------------------------------------------------------------------
# Dataset
# --------------------------------------------------------------------------
_ARRAY_KEYS = ("traces", "fs", "tx_u_mm", "rx_u_mm", "offsets_mm", "fas_tof_us", "fas_amp_db", "stack_tof_us",
               "stack_n", "velocity_ms", "atten_db_cm", "label", "present", "visible", "gap_mm", "displacement_mm",
               "angle_deg", "depth_fraction", "fracture_u_mm", "fracture_u_mm_virtual", "in_path", "fas_separable",
               "soft_mm", "snr_db", "f0_hz", "n_tx", "n_rx", "age", "mimic_in_path", "physis_in_path", "hard_negative")
_OPTIONAL_KEYS = ("traces_clean", "traces_twin_clean", "twin_dtof_ns", "twin_damp_db", "twin_dprime", "twin_rho",
                  "visible_measured", "mimic_measured", "ref_traces", "ref_traces_clean", "ref_move_mm", "ref_soft_mm",
                  "ref_fas_tof_us", "ref_fas_amp_db", "ref_stack_tof_us", "ref_stack_n", "ref_velocity_ms",
                  "ref_atten_db_cm")
_RECORD_KEYS = ("label", "present", "visible", "fracture_kind", "body_type", "gap_mm", "displacement_mm", "angle_deg",
                "depth_fraction", "placement", "fracture_u_mm", "in_path", "fas_separable", "soft_mm", "snr_db",
                "f0_hz", "n_tx", "n_rx", "age", "mimic_kind", "mimic_in_path", "physis_in_path", "hard_negative",
                "device", "geometry", "visible_measured", "mimic_measured", "twin_target", "twin_dtof_ns",
                "twin_dprime", "twin_rho", "twin_damp_db", "ref_kind", "reference")


def _make_axial(task: tuple) -> dict:
    """Genera y escribe la muestra ``k`` (función de módulo para el pool)."""
    out, cfg, k, chash = task
    out = Path(out)
    name = f"axial_{k:05d}.npz"
    if cfg["resume"] and _is_valid(out, name, chash, "traces", 3):
        return json.loads((out / name).with_suffix(".json").read_text(encoding="utf-8"))
    pid = k // cfg["images_per_patient"]
    prng = np.random.default_rng(_spawn(cfg["seed"], 0, pid))
    patient = {"spec": _patient_spec(prng, cfg, pid), "seed": int(prng.integers(0, 2**31 - 1))}
    # Flujos propios: anatomía/fractura (1), imitador (4) y aparato (6). El aparato no cambia la fractura.
    rng = np.random.default_rng(_spawn(cfg["seed"], 1, k))
    extra = {}
    if cfg.get("mimic_fraction", 0.0) > 0.0:
        extra = dict(mimic_fraction=cfg["mimic_fraction"], mimic_kinds=cfg.get("mimic_kinds"),
                     mimic_rng=np.random.default_rng(_spawn(cfg["seed"], 4, k)))
    if cfg.get("reference"):  # flujo propio (7): la medida principal es la misma que sin referencias
        extra.update(reference=cfg["reference"], reference_rng=np.random.default_rng(_spawn(cfg["seed"], 7, k)))
    s = generate_axial_sample(rng, cfg["preset"], fracture_prob=cfg["fracture_prob"], body=cfg["body"],
                              fracture_kinds=cfg["fracture_kinds"], realism=cfg["realism"],
                              label_mode=cfg["label_mode"], patient=patient,
                              device_rng=np.random.default_rng(_spawn(cfg["seed"], 6, k)),
                              device_kw=cfg["device_kw"], placement_probs=cfg["placement_probs"],
                              age_range=cfg.get("age_range", DEFAULT_AGE_RANGE), twin_check=cfg["twin_check"],
                              save_clean=cfg["save_clean"], far_cortex=cfg.get("far_cortex", False), **extra)
    split = patient_split(cfg["seed"], pid, cfg["splits"]) if cfg["splits"] else ""
    rec = {"file": name, "sample_index": k, "patient_id": pid, "split": split, "seed": cfg["seed"],
           "config_hash": chash, **{q: s[q] for q in _RECORD_KEYS if q in s}, "meta": s["meta"]}
    rec["fracture_kind"] = s["fracture_kind"] or None
    rec = json.loads(json.dumps(rec, default=_json_default))
    arrays = {q: s[q] for q in _ARRAY_KEYS + _OPTIONAL_KEYS if q in s}
    arrays.update(fracture_kind=np.str_(s["fracture_kind"]), body_type=np.str_(s["body_type"]),
                  placement=np.str_(s["placement"]), mimic_kind=np.str_(s["mimic_kind"]), modality=np.str_("axial"),
                  ref_kind=np.str_(s.get("ref_kind", "")),
                  split=np.str_(split), seed=cfg["seed"], sample_index=k, patient_id=pid,
                  meta_json=np.str_(json.dumps({"meta": s["meta"], "device": s["device"], "geometry": s["geometry"]},
                                               default=_json_default)))
    tmp = out / f".{name}.tmp"
    with open(tmp, "wb") as fh:
        np.savez_compressed(fh, **arrays)
    os.replace(tmp, out / name)
    jtmp = out / f".{name}.json.tmp"
    jtmp.write_text(json.dumps(rec, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(jtmp, (out / name).with_suffix(".json"))  # el registro va el último: marca la muestra completa
    return rec


def generate_axial_dataset(out_dir: str | Path, n: int, preset: str = "tibia", seed: int = 0,
                           fracture_prob: float = 0.5, verbose: bool = True, body: BodyChoice = None,
                           fracture_kinds: Sequence[str] | None = None, realism="realista", workers: int = 1,
                           label_mode: str = "visible", samples_per_patient: int = 1,
                           splits: Sequence[float] | None = (0.8, 0.1, 0.1), resume: bool = True,
                           f_range: tuple[float, float] = (0.5e6, 1e6), child_fraction: float = 0.0,
                           age_range: tuple[float, float] = DEFAULT_AGE_RANGE, mimic_fraction: float = 0.0,
                           mimic_kinds: Sequence[str] | None = None,
                           placement_probs: Sequence[float] = DEFAULT_PLACEMENT_PROBS, twin_check: bool = False,
                           save_clean: bool = False, device_kw: dict | None = None,
                           far_cortex: bool = False, reference: ReferenceProtocol | dict | None = None) -> Path:
    """Escribe ``n`` muestras de transmisión axial en ``out_dir`` más ``index.json``/``index.jsonl``.

    Como ``generate.generate_dataset`` (semillas por muestra, pacientes, particiones por paciente, reanudación,
    procesos, niños, imitadores). ``samples_per_patient``: medidas que comparten anatomía. ``f_range`` y
    ``device_kw`` (resto de argumentos de ``sample_device``): el aparato de cada muestra; ``placement_probs``,
    ``twin_check``, ``save_clean`` y ``reference`` (protocolo con referencias del propio paciente): ver
    ``generate_axial_sample``.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    dkw = dict(device_kw or {}, f_range=tuple(f_range))
    cfg = {"modality": "axial", "preset": preset, "seed": seed, "fracture_prob": fracture_prob, "body": body,
           "fracture_kinds": list(fracture_kinds) if fracture_kinds else None, "realism": realism,
           "label_mode": label_mode, "images_per_patient": max(int(samples_per_patient), 1),
           "splits": tuple(splits) if splits else None, "resume": resume, "device_kw": dkw,
           "placement_probs": tuple(placement_probs), "twin_check": twin_check, "save_clean": save_clean}
    if far_cortex:  # sólo si se pide: no cambia el hash (ni la reanudación) de los datasets de siempre
        cfg["far_cortex"] = True
    if reference is not None:  # ídem
        proto = reference if isinstance(reference, ReferenceProtocol) else ReferenceProtocol(**reference)
        cfg["reference"] = asdict(proto)
    if child_fraction > 0 or is_pediatric(preset, body):
        cfg.update(child_fraction=float(child_fraction), age_range=tuple(age_range))
    if mimic_fraction > 0:
        cfg.update(mimic_fraction=float(mimic_fraction), mimic_kinds=list(mimic_kinds) if mimic_kinds else None)
    desc = json.dumps({k: v for k, v in cfg.items() if k != "resume"}, sort_keys=True, default=_json_default)
    chash = hashlib.sha1(desc.encode()).hexdigest()[:12]
    tasks = [(str(out), cfg, k, chash) for k in range(n)]
    t0, done = time.time(), 0

    def report(rec):
        nonlocal done
        done += 1
        if verbose:
            print(f"[{done}/{n}] {rec['file']} fractura={rec['label']} cuerpo={rec['body_type']} "
                  f"({time.time() - t0:.0f} s)", flush=True)

    run_tasks(_make_axial, tasks, workers, report)
    header = json.loads(json.dumps({k: v for k, v in cfg.items() if k != "resume"} | {"config_hash": chash, "n": n},
                                   default=_json_default))
    rebuild_index(out, header)
    return out


def reference_fas_amplitude(f0: float, offset: float = REFERENCE_OFFSET, seed: int = 0) -> float:
    """Amplitud (Pa) del FAS a ``offset`` del emisor en la tibia sana de referencia (ver ``REFERENCE_FAS``)."""
    from ..phantoms import BODY_TYPES
    from ..ultrasound.axial import direct_wave_limit, first_arrival

    spec = replace(with_body_type(PRESETS["tibia"], BODY_TYPES["normal"]), bone_tilt_deg=0.0)
    dx = _grid_dx(f0)
    width = offset + 2 * _MARGIN + 2 * (_NPML + 1) * dx
    depth = _near_endosteum(spec) + 8e-3 + (_NPML + 3) * dx
    ph = longitudinal_limb(spec, None, width=width, depth=depth, dx=dx, seed=seed, realism="realista")
    g = ph.grid
    z = g.z0 + (_NPML + _Z_TOP_CELLS) * dx
    zc = 0.5 * (z + g.z0 + spec.standoff - dx)
    tx = -offset / 2
    r = simulate_axial(ph, f0, tx, [offset / 2], zc, zc, duration=axial_duration(f0, ph.meta["bone_top_depth"] - zc,
                                                                                   offset), npml=_NPML)
    return float(10 ** (first_arrival(r["traces"][0], r["t"], direct_wave_limit(f0, offset), 0.0, f0)[1] / 20))


__all__ = ["AXIAL_UNDETECTABLE_KINDS", "BILATERAL_MIMICS", "PATH_MARGIN", "PLACEMENTS", "REFERENCE_FAS", "AxialDevice",
           "ReferenceProtocol", "axial_visible",
           "generate_axial_dataset", "generate_axial_sample", "in_path", "kind_detectable", "measure_against_twin",
           "place_probe", "reference_fas_amplitude", "sample_device"]
