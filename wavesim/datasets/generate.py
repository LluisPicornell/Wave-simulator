"""Generación de datasets etiquetados (fractura sí/no + máscara) para entrenar redes neuronales.

Formato (detalle y ejemplo de carga en ``docs/dataset.md``). Cada muestra es un ``.npz``
``<modalidad>_<k:05d>.npz`` más un ``<...>.json`` de una línea (su registro del índice):

  - ``image``: imagen 2D float32 (ecografía: dB en ``[-rango dinámico, 0]``; TAC: HU; RM: magnitud).
  - ``mask``: máscara de la fractura en la malla de la imagen (uint8); vacía si ``label == 0``.
  - ``mask_present``: máscara geométrica de la fractura, aunque la modalidad no la vea.
  - ``label``: la etiqueta de entrenamiento según ``label_mode`` (``"visible"`` o ``"present"``).
  - ``present``: 1 si el fantoma tiene fractura. ``visible``: 1 si además la modalidad puede verla
    (criterio físico en ``fracture_visibility``; en TAC y RM es igual a ``present``).
  - ``x_mm``, ``z_mm``: coordenadas de los píxeles; ``pixel_mm = (dz, dx)``.
  - ``fracture_kind``, ``body_type``, ``modality``, ``seed``, ``sample_index``, ``patient_id``, ``split``.
  - severidad: ``gap_mm``, ``displacement_mm``, ``angle_deg``, ``length_mm`` (NaN sin fractura).
  - ``bbox_px = (col0, row0, col1, row1)`` (incluyente) y ``bbox_mm = (x0, z0, x1, z1)`` de ``mask_present``
    (-1/NaN sin fractura).
  - ``meta_json``: metadatos completos (anatomía, fractura, parámetros del ecógrafo sorteados).
  - ``view``: ``"longitudinal"`` o ``"transverse"`` (eje corto, ``transverse.py``).
  - negativos difíciles: ``mask_mimic`` (máscara del imitador de fractura en la imagen), ``mimic_kind`` (``""``
    sin imitador), ``mimic_in_view``, ``healing`` (callo en consolidación en la imagen: fractura en reparación, no
    aguda; ``label`` sigue siendo la de fractura aguda) y ``hard_negative`` (``label = 0`` con un imitador o la
    fisis normal en la imagen); ``physis_in_view`` y ``age`` para los niños.
  - con ``save_raw`` (ecografía): ``iq`` (complex64, imagen beamformada sin TGC), ``rf`` (n_ondas, n_elementos,
    nt; float32, ya con el ruido de canal), ``rf_dt``, ``element_x_mm``, ``angles_deg`` e ``iq_noise`` (con ruido
    electrónico: la parte de ruido de ``iq``, para volver a sortear su nivel sin repetir la FDTD); con composición
    incoherente, también ``iq_angles`` e ``iq_noise_angles`` (lo mismo para cada onda plana, ``(n_ondas, nz, nx)``).

``index.json`` resume todas las muestras y se reconstruye con ``rebuild_index`` a partir de los ``.json``.
Las anatomías se aleatorizan por paciente simulado (``images_per_patient`` imágenes comparten fantoma de
partida; las particiones train/val/test se deciden por paciente). Un tipo de cuerpo (``wavesim.phantoms.BODY_TYPES``)
con variación continua, ±10 % en cada grosor y la inclinación del hueso. Por defecto los fantomas usan el modo
realista (hueso poroso, trabéculas, fascias y periostio). La mitad de las muestras (por defecto) tiene una
fractura aleatoria, que puede ser también interna (intracortical, cortical lejana, contusión ósea o por estrés).
Opcionalmente, imitadores de fractura (``mimic_fraction``) y vistas transversales (``transverse_fraction``).
"""

from __future__ import annotations

import hashlib
import json
import multiprocessing
import os
import time
from collections.abc import Sequence
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from ..analysis import resample_mask, resample_mask_apparent_depth
from ..em import xray
from ..mri import mri_scan
from ..phantoms import (CORTICAL_FRACTURE_KINDS, FRACTURE_KINDS, HEALING_KINDS, MIMIC_KINDS, BodyType, Fracture,
                        LimbSpec, Mimic, RealismSpec, longitudinal_limb, random_fracture, random_limb_spec,
                        random_mimic)
from ..phantoms.pediatric import (PEDIATRIC_EQUIVALENT, PEDIATRIC_FRACTURE_KINDS, PEDIATRIC_PRESETS,
                                  fracture_kinds_for, random_pediatric_fracture, random_pediatric_spec,
                                  size_factor)
from ..phantoms.phantom import Phantom
from ..ultrasound import simulate_bmode
from ..ultrasound.scan import default_array
from .scanner import ScannerParams, incoherent_envelope, noisy_envelope, postprocess_bmode, sample_scanner
from .transverse import VIEWS, draw_ring_fracture, draw_ring_mimic, transverse_kinds, transverse_phantom

#: Tipo de cuerpo pedido: ninguno (todos), un nombre, varios nombres o un ``BodyType``.
BodyChoice = str | Sequence[str] | BodyType | None

#: Tipos de fractura por defecto en un niño: los propios del hueso en crecimiento más los corticales del adulto.
CHILD_FRACTURE_KINDS = PEDIATRIC_FRACTURE_KINDS + CORTICAL_FRACTURE_KINDS
#: Edades (años) por defecto de la población pediátrica.
DEFAULT_AGE_RANGE = (0.5, 16.0)
#: Cuerpo que pide una población pediátrica.
CHILD_BODY = "nino"

#: Fracturas que sólo existen bajo la médula: no caben en una imagen que no llegue a la cortical lejana.
_FAR_KINDS = ("cortical_lejana",)
#: Intentos de sortear una fractura que quede dentro de la imagen.
_MAX_FRACTURE_TRIES = 10

MODALITIES = ("ultrasound", "ct", "mri")


def _apparent_mask(ph: Phantom, img, z_probe: float, c0: float, source: np.ndarray | None = None) -> np.ndarray:
    """Máscara de la fractura (o de ``source``) en la malla de la imagen de ecografía (profundidad aparente).

    Muestrea un punto por píxel; una grieta más fina que el píxel (0.1-0.25 mm) puede quedar sin ningún
    muestreo, y entonces se marca todo píxel que contenga alguna celda de grieta (como la RM). Una grieta
    fuera de la imagen deja la máscara vacía.
    """
    source = ph.fracture_mask if source is None else source
    mask = resample_mask_apparent_depth(ph, source, img.x, img.z, z_probe, c0)
    if mask.any() or not source.any():
        return mask
    from ..materials.acoustic import ACOUSTIC

    g = ph.grid
    c = ph.property_map(lambda k: ACOUSTIC[k].c_p)
    j0 = int(np.clip(round((z_probe - g.z0) / g.dx), 0, g.nz - 1))
    travel = np.cumsum(g.dx / c, axis=0)
    z_app = z_probe + c0 * (travel - travel[j0][None, :])  # profundidad aparente de cada celda (como en analysis)
    jj, ii = np.nonzero(source)
    col = np.round((g.x[ii] - img.x[0]) / (img.x[1] - img.x[0])).astype(int)
    row = np.round((z_app[jj, ii] - img.z[0]) / (img.z[1] - img.z[0])).astype(int)
    ok = (col >= 0) & (col < img.x.size) & (row >= 0) & (row < img.z.size)
    mask[row[ok], col[ok]] = 1
    return mask


# Cada modalidad devuelve (imagen, máscara de la fractura en la malla de la imagen, x, z, extras).
def _ultrasound(ph: Phantom, rng, scanner: ScannerParams | None = None, save_raw: bool = False, f0=None,
                angles=None, c0=None):
    """Ecografía de ondas planas. ``scanner=None`` = ecógrafo histórico (3 MHz, 3 ángulos), reproducible.

    ``f0``, ``angles`` y ``c0`` (compatibilidad) sustituyen campos del ecógrafo. La máscara va en la
    profundidad aparente que ve el formador de haz (``bf_c0``).
    """
    sp = scanner or ScannerParams()
    sp = replace(sp, **{k: v for k, v in (("f0", f0), ("angles", angles and tuple(angles)), ("c0", c0)) if v})
    array = default_array(ph, sp.f0, c0=sp.c0, fill=sp.fill)
    sc = simulate_bmode(ph, sp.f0, array=array, angles=sp.angles, c0=sp.c0, bf_c0=sp.bf_c0, pixel=sp.pixel,
                        tgc_db_per_cm=sp.tgc_db_per_cm)
    img = sc.image
    env, iq, rf = img.envelope, img.iq, sc.rf
    mask = _apparent_mask(ph, img, sc.array.z, sp.bf_c0)
    extras = {"scanner": sp.to_dict(), "pixel_mm": (float(img.z[1] - img.z[0]) * 1e3, float(img.x[1] - img.x[0]) * 1e3)}
    if "mimic" in ph.masks:
        extras["mask_mimic"] = _apparent_mask(ph, img, sc.array.z, sp.bf_c0, ph.masks["mimic"])
    if sp.noise_margin_db is not None:
        noisy = noisy_envelope(sc, sp, rng)
        env, iq, rf = noisy["envelope"], noisy["iq"], noisy["rf"]
        extras["scanner"]["channel_snr_db"] = noisy["channel_snr_db"]  # resultado de la calibración, para los metadatos
        if save_raw:  # la parte de ruido de ``iq``: permite volver a sortear su nivel sin repetir la FDTD
            extras["iq_noise"] = noisy["iq_noise"].astype(np.complex64)
            if "iq_angles" in noisy:  # composición incoherente: lo mismo por ángulo (``reprocess_bmode``)
                extras["iq_angles"] = noisy["iq_angles"].astype(np.complex64)
                extras["iq_noise_angles"] = noisy["iq_noise_angles"].astype(np.complex64)
    elif sp.compound == "incoherent":
        env = incoherent_envelope(sc, sp)
    if save_raw:
        extras["iq"] = iq.astype(np.complex64)
        extras["rf"] = np.stack(rf).astype(np.float32)
        extras["rf_dt"] = float(sc.t[1] - sc.t[0])
        extras["element_x_mm"] = (sc.array.element_x * 1e3).astype(np.float32)
        extras["angles_deg"] = np.asarray(sc.angles, np.float32)
    return postprocess_bmode(env, sp).astype(np.float32), mask, img.x, img.z, extras


def _ct(ph: Phantom, rng, n_angles=180, photons=1e5):
    ph = ph.replace_tissue("water", "air")
    ct = xray.ct_scan(ph, n_angles=n_angles, photons=photons, rng=rng)
    g = ph.grid
    extras = {"mask_mimic": resample_mask(ph, ph.masks["mimic"], g.x, g.z)} if "mimic" in ph.masks else {}
    return ct.hu.astype(np.float32), resample_mask(ph, ph.fracture_mask, g.x, g.z), g.x, g.z, extras


def _mri(ph: Phantom, rng, sequence="STIR", voxel=0.4e-3, snr=30.0):
    ph = ph.replace_tissue("water", "air")
    im = mri_scan(ph, sequence, voxel=voxel, snr=snr, rng=rng)
    # El fantoma es mucho más fino que el vóxel: se marca cada vóxel que contiene
    # grieta (en vez de muestrear un punto), para que una fisura no desaparezca.
    extras = {"mask_mimic": _block_any(ph.masks["mimic"], *im.magnitude.shape)} if "mimic" in ph.masks else {}
    return im.magnitude.astype(np.float32), _block_any(ph.fracture_mask, *im.magnitude.shape), im.x, im.z, extras


def _block_any(mask: np.ndarray, m_rows: int, m_cols: int) -> np.ndarray:
    """Reduce una máscara fina a (m_rows, m_cols): True si algún píxel fino del bloque lo es.

    El píxel k de la imagen de RM está centrado en el índice fino k·n/m (ver
    ``MRIImage.x``) y abarca ±n/(2m) celdas.
    """
    def bounds(n: int, m: int):
        k = np.arange(m)
        lo = np.clip(np.round((k - 0.5) * n / m).astype(int), 0, n)
        hi = np.clip(np.round((k + 0.5) * n / m).astype(int), 0, n)
        return lo, np.maximum(hi, lo + 1)

    rows = np.stack([mask[a:b].any(axis=0) for a, b in zip(*bounds(mask.shape[0], m_rows), strict=True)])
    return np.stack([rows[:, a:b].any(axis=1) for a, b in zip(*bounds(mask.shape[1], m_cols), strict=True)], axis=1)


_RUNNERS = {"ultrasound": _ultrasound, "ct": _ct, "mri": _mri}
# Resolución del fantoma para cada modalidad (m). La RM se genera mucho más fina
# que su vóxel (0.4 mm) porque el recorte del k-space produce el volumen parcial
# real; el TAC se reconstruye a 0.125 mm (TAC de alta resolución de extremidades).
_DX = {"ultrasound": 1450.0 / 3e6 / 8, "ct": 0.125e-3, "mri": 0.05e-3}


def _kinds_in_view(spec: LimbSpec, depth: float | None, kinds: Sequence[str]) -> tuple[str, ...]:
    """Quita los tipos de fractura que quedarían por debajo de la imagen."""
    far_periosteum = spec.standoff + sum(t for _, t in spec.layers()[:6])
    if depth is None or far_periosteum + 0.5e-3 <= depth:
        return tuple(kinds)
    return tuple(k for k in kinds if k not in _FAR_KINDS)


def auto_depth(spec: LimbSpec, minimum: float = 22e-3, below_cortex: float = 3e-3) -> float:
    """Profundidad de imagen que llega a la mitad de la médula (pasada la cortical cercana).

    Con una profundidad fija, en un muslo (hueso a 40-50 mm) la imagen no
    contendría hueso y todas las muestras saldrían sin fractura.
    """
    layers = spec.layers()
    near_cortex_bottom = spec.standoff + sum(t for _, t in layers[:4])
    return max(minimum, near_cortex_bottom + 0.5 * layers[4][1] + below_cortex)


def is_pediatric(preset: str, body: BodyChoice = None) -> bool:
    """¿Pide ``preset``/``body`` un niño? (``body="nino"`` o un preset pediátrico)."""
    return preset in PEDIATRIC_PRESETS or (isinstance(body, str) and body == CHILD_BODY)


def random_spec(rng: np.random.Generator, preset: str, body: BodyChoice = None, child: bool | None = None,
                age_range: tuple[float, float] = DEFAULT_AGE_RANGE) -> LimbSpec:
    """Anatomía aleatoria de un adulto (``random_limb_spec``) o de un niño (``random_pediatric_spec``).

    ``child=None`` decide por ``preset`` y ``body`` (``is_pediatric``). Un preset adulto pasa a su
    equivalente pediátrico (``PEDIATRIC_EQUIVALENT``) y al revés.
    """
    child = is_pediatric(preset, body) if child is None else child
    if child:
        preset = preset if preset in PEDIATRIC_PRESETS else PEDIATRIC_EQUIVALENT.get(preset, "radio_distal_pediatrico")
        return random_pediatric_spec(rng, preset, age_range=tuple(age_range))
    if preset in PEDIATRIC_PRESETS:
        preset = {v: k for k, v in PEDIATRIC_EQUIVALENT.items()}[preset]
    return random_limb_spec(rng, preset, body=None if body == CHILD_BODY else body)


def _draw_fracture(rng: np.random.Generator, spec: LimbSpec, kinds: Sequence[str], x_range: float) -> Fracture:
    """Fractura al azar entre ``kinds``; las pediátricas se colocan respecto a la fisis de ``spec``."""
    if spec.age is None and not any(k in PEDIATRIC_FRACTURE_KINDS for k in kinds):
        return random_fracture(rng, x_range=x_range, kinds=kinds)  # adulto: exactamente como siempre
    kind = str(rng.choice(kinds))
    if kind in PEDIATRIC_FRACTURE_KINDS:
        return random_pediatric_fracture(rng, kind, physis=spec.physis, x_range=x_range)
    return random_fracture(rng, kind, x_range=x_range)


def physis_in_view(ph: Phantom, x: np.ndarray, z: np.ndarray) -> bool:
    """¿Cae la fisis del fantoma dentro de la imagen (abscisas ``x`` y profundidad máxima ``z``)?"""
    from ..phantoms.phantom import TISSUE_INDEX

    xp = ph.meta.get("physis_x")
    if xp is None or not np.any(ph.labels == TISSUE_INDEX["physis"]):
        return False
    return bool(x.min() <= xp <= x.max() and ph.meta["bone_top_depth"] < z.max())


def make_phantom(rng: np.random.Generator, preset: str, fracture: bool, dx: float, width: float,
                 depth: float | str | None, body: BodyChoice = None,
                 fracture_kinds: Sequence[str] | None = None,
                 realism: str | RealismSpec | None = "realista", spec: LimbSpec | None = None,
                 seed: int | None = None, depth_extra: float = 0.0, accept=None,
                 x_range: float = 8e-3, in_view=None,
                 age_range: tuple[float, float] = DEFAULT_AGE_RANGE, mimic=None) -> Phantom:
    """Fantoma longitudinal aleatorio, con un tipo de cuerpo y (si se pide) una fractura.

    ``depth``: profundidad de la imagen (m), ``"auto"`` (ver ``auto_depth``) o
    ``None`` (la extremidad completa).
    ``realism``: microestructura del fantoma (``"realista"`` por defecto: hueso
    poroso, trabéculas, fascias...; ``None`` o ``"basico"`` para el fantoma de
    capas lisas). La calidad ósea sale del tipo de cuerpo sorteado.

    Si se pide fractura, se garantiza que la grieta cae dentro de la imagen:
    las fracturas de la cortical lejana se descartan cuando ``depth`` no
    llega a ella y se vuelve a sortear la fractura si su máscara queda vacía
    (por ejemplo, una contusión profunda en una pierna obesa). Si aun así no
    hay fractura visible, se lanza un error en vez de etiquetar mal la muestra.
    ``spec`` y ``seed``: anatomía y semilla de la microestructura de un paciente ya sorteado (si no, se
    sortean aquí). ``depth_extra``: metros que se añaden a la profundidad ``"auto"``.
    ``x_range``: la posición de la fractura se sortea en ±``x_range`` (m).
    ``in_view(fantoma) -> bool``: si se da, se vuelve a sortear la fractura hasta que caiga en la zona que
    abarca la imagen (la inclinación de la grieta puede sacarla de la sonda aunque su posición esté dentro).
    ``accept(fractura) -> bool``: si se da, se vuelve a sortear la fractura hasta que lo cumpla (p. ej.
    ``fracture_visible`` para un dataset sólo con fracturas visibles).
    Las grietas se dibujan con al menos una celda de ancho para que las fisuras
    finas no queden punteadas.
    Niños (``body="nino"``, un preset pediátrico o un ``spec`` con edad): edad en ``age_range`` y, por
    defecto, ``CHILD_FRACTURE_KINDS``, quitando los que el niño no puede tener (``fracture_kinds_for``:
    Salter-Harris sin fisis abierta, fractura del niño que empieza a andar fuera de la tibia distal de 0.75-4
    años).
    ``mimic(spec, fractura | None) -> tupla de Mimic``: imitadores de fractura que se añaden al fantoma (ver
    ``draw_mimic``); ``None`` = ninguno (el fantoma de siempre).
    """
    if spec is None:
        spec = (random_spec(rng, preset, body, age_range=age_range) if is_pediatric(preset, body)
                else random_limb_spec(rng, preset, body=body))
    if depth == "auto":
        depth = auto_depth(spec) + depth_extra
    if not fracture:
        return longitudinal_limb(spec, None, width=width, depth=depth, dx=dx,
                                 seed=int(rng.integers(0, 2**31 - 1)) if seed is None else seed, realism=realism,
                                 mimics=mimic(spec, None) if mimic else ())
    child = spec.age is not None
    kinds = fracture_kinds or (CHILD_FRACTURE_KINDS if child else FRACTURE_KINDS)
    if child or any(k in PEDIATRIC_FRACTURE_KINDS for k in kinds):
        kinds = fracture_kinds_for(spec, kinds)
    kinds = _kinds_in_view(spec, depth, kinds)
    if not kinds:
        raise ValueError(f"Ningún tipo de {fracture_kinds} cabe en una imagen de {depth * 1e3:.0f} mm de profundidad")
    for _ in range(_MAX_FRACTURE_TRIES):
        fr = replace(_draw_fracture(rng, spec, kinds, x_range), min_gap_cells=1.0)
        if accept is not None and not accept(fr):
            continue
        ph = longitudinal_limb(spec, fr, width=width, depth=depth, dx=dx,
                               seed=int(rng.integers(0, 2**31 - 1)) if seed is None else seed, realism=realism,
                               mimics=mimic(spec, fr) if mimic else ())
        if ph.has_fracture and (in_view is None or in_view(ph)):
            return ph
    raise ValueError(f"No se consiguió una fractura visible en {_MAX_FRACTURE_TRIES} intentos "
                     f"(preset {preset}, profundidad {depth}): revisa la profundidad de la imagen")


def make_transverse_phantom(rng: np.random.Generator, preset: str, fracture: bool, dx: float, width: float,
                            depth: float | str | None, body: BodyChoice = None,
                            fracture_kinds: Sequence[str] | None = None,
                            realism: str | RealismSpec | None = "realista", spec: LimbSpec | None = None,
                            seed: int | None = None, depth_extra: float = 0.0, accept=None, in_view=None,
                            age_range: tuple[float, float] = DEFAULT_AGE_RANGE, mimic=None) -> Phantom:
    """Fantoma de la vista transversal (eje corto; ver ``transverse.py``), como ``make_phantom``.

    La anatomía es la del mismo ``LimbSpec`` (sorteado aquí si no se da). Fracturas: ``RingFracture`` entre
    ``transverse_kinds(fracture_kinds)`` (grieta radial e internas; la cortical lejana sólo si ``depth`` llega;
    en un niño, también las pediátricas con sección).
    ``depth=None``: hasta 3 mm bajo la cortical lejana del hueso explorado.
    ``mimic(spec, fractura | None) -> tupla de RingMimic``: imitadores (ver ``transverse.draw_ring_mimic``).
    """
    if spec is None:
        spec = (random_spec(rng, preset, body, age_range=age_range) if is_pediatric(preset, body)
                else random_limb_spec(rng, preset, body=body))
    if depth == "auto":
        depth = auto_depth(spec) + depth_extra
    elif depth is None:
        depth = spec.standoff + sum(t for _, t in spec.layers()[:6]) + 3e-3
    if not fracture:
        return transverse_phantom(spec, None, width, depth, dx,
                                  int(rng.integers(0, 2**31 - 1)) if seed is None else seed, realism,
                                  mimics=mimic(spec, None) if mimic else ())
    kinds = _kinds_in_view(spec, depth, transverse_kinds(fracture_kinds, child=spec.age is not None))
    if not kinds:
        raise ValueError(f"Ningún tipo de {fracture_kinds} tiene versión transversal que quepa en la imagen")
    for _ in range(_MAX_FRACTURE_TRIES):
        fr = draw_ring_fracture(rng, kinds)
        if accept is not None and not accept(fr):
            continue
        ph = transverse_phantom(spec, fr, width, depth, dx, int(rng.integers(0, 2**31 - 1)) if seed is None else seed,
                                realism, mimics=mimic(spec, fr) if mimic else ())
        if ph.has_fracture and (in_view is None or in_view(ph)):
            return ph
    raise ValueError(f"No se consiguió una fractura transversal visible en {_MAX_FRACTURE_TRIES} intentos "
                     f"(preset {preset}, profundidad {depth})")


#: Separación mínima (m) entre un imitador y la fractura (o la fisis) de la misma imagen.
_MIMIC_CLEARANCE = 2e-3
#: Imitadores cuyo tamaño se escala con la talla del niño (``draw_mimic(fit_view=True)``).
_SCALED_MIMICS = ("callo_remodelado", "callo_en_consolidacion", "insercion")


def draw_mimic(rng: np.random.Generator, spec: LimbSpec, fracture: Fracture | None, kinds: Sequence[str],
               half_view: float, x_range: float, fit_view: bool = False) -> Mimic:
    """Imitador al azar entre ``kinds`` colocado en la imagen sin tocar la fractura ni la fisis.

    El centro se sortea de modo que al menos 2 mm del imitador (de su máscara) caigan en la imagen
    (``±half_view``) y quede a ``_MIMIC_CLEARANCE`` de la fractura. En las muestras sin fractura se sortea una
    posición de fractura «virtual» (uniforme en ``±x_range``, como la real) y se aplica la misma regla: así la
    colocación del imitador sigue la misma distribución con y sin fractura y no delata la etiqueta. En un niño,
    el imitador queda siempre del lado de la diáfisis, a ``_MIMIC_CLEARANCE`` de la fisis (aunque no entre en la
    imagen).
    Si en 50 intentos no hay sitio lejos de la fractura, se usa la posición más alejada de ella.
    ``fit_view`` (lo usa ``generate_sample``): en un niño, la longitud y la altura de los callos y de la
    inserción se escalan con su talla relativa (``size_factor``, como el diámetro del hueso: los rangos de
    ``random_mimic`` son de adulto), y en la imagen tiene que caer al menos la mitad del tramo de la máscara
    (no sólo 2 mm): sin esto, el callo de un niño (10-25 mm, siempre del lado de la diáfisis) quedaba casi
    fuera de la imagen (``docs/validacion/negativos_dificiles.md``). Consume los mismos números aleatorios.
    """
    m = random_mimic(rng, kinds=kinds)
    if fit_view and spec.age is not None and m.kind in _SCALED_MIMICS:
        k = size_factor(spec.age, spec.sex or "F")
        m = replace(m, length=m.length * k, height=m.height * k, endosteal=m.endosteal * k, tendon=m.tendon * k)
    ref = float(rng.uniform(-x_range, x_range))
    if fracture is not None:
        ref = fracture.position
    half = m.half_extent(spec.cortex)
    core = m.half_extent(spec.cortex, core=True)
    inside = min(max(_MIMIC_CLEARANCE, core), 2 * core) if fit_view else _MIMIC_CLEARANCE  # tramo mínimo visible
    span = max(half_view + core - inside, 0.0)
    lo, hi = -span, span
    if spec.physis is not None:  # obligatorio: del lado de la diáfisis, sin tocar la fisis
        limit = spec.physis.position - spec.physis.side * (half + _MIMIC_CLEARANCE)
        lo, hi = (lo, min(hi, limit)) if spec.physis.side > 0 else (max(lo, limit), hi)
        if lo > hi:
            lo = hi = limit
    best, best_margin = lo, -np.inf
    for _ in range(50):
        p = float(rng.uniform(lo, hi))
        margin = abs(p - ref) - half - _MIMIC_CLEARANCE
        if margin >= 0:
            return replace(m, position=p)
        if margin > best_margin:
            best, best_margin = p, margin
    return replace(m, position=best)


LABEL_MODES = ("visible", "present")
SPLIT_NAMES = ("train", "val", "test")

#: Umbrales del criterio de visibilidad en ecografía (m); ver ``docs/dataset.md``.
_MIN_PERIOSTEAL_REACTION = 0.5e-3


def fracture_visible(fr: Fracture | dict | None, modality: str = "ultrasound") -> bool:
    """¿Puede ver la modalidad esta fractura? (criterio físico, sin simular).

    Ecografía de reflexión: sólo ve lo que rompe o cambia la superficie del hueso del lado de la sonda
    (periostio cercano): una grieta que parte de la cortical cercana (fracturas corticales: ``span=None``
    con ``gap > 0``) o la reacción perióstica de una fractura por estrés (``span[0] == 0`` y reacción
    >= 0.5 mm). Las internas (intracortical, cortical lejana, contusión ósea, estrés endóstico) quedan por
    debajo de la longitud de onda y no tocan esa superficie: son invisibles. Medido contra un gemelo
    sano en ``docs/dataset.md``. TAC y RM: igual que ``present`` (no se ha medido otro criterio).
    """
    if fr is None:
        return False
    d = fr if isinstance(fr, dict) else asdict(fr)
    if modality != "ultrasound":
        return True
    if "bone_index" in d:  # RingFracture: vista transversal (también las pediátricas con sección)
        return _ring_visible(d)
    if d.get("kind") in PEDIATRIC_FRACTURE_KINDS:
        return _pediatric_visible(d)
    span = d.get("span")
    if span is None:  # grieta desde la cortical cercana; la contusión ósea (gap=0) no tiene grieta cortical
        return (d.get("gap") or 0.0) > 0.0
    return float(span[0]) <= 0.0 and (d.get("periosteal_reaction") or 0.0) >= _MIN_PERIOSTEAL_REACTION


#: Umbrales de visibilidad de las fracturas pediátricas en ecografía (m), medidos frente a un gemelo
#: sano en ``benchmarks/pediatric_visibility.py`` (tablas en ``docs/dataset.md`` y docs/validacion/pediatrico.md):
#: rodete de 0.6-0.7 mm → Δ 4.2-4.3 dB; fractura del niño que empieza a andar de 0.10 mm → 3.3 dB (como las fisuras
#: finas del adulto). Hematoma subperióstico: con n = 6 y la medida registrada, los de 1.1-1.4 mm dan 5.6-8.6 dB (ROI
#: 3.4-7.7 dB) en 4/4 niños; el umbral baja de 1.5 a 1.0 mm (antes, con n = 2 y la ROI, 1.2 mm → 3.4 dB).
_MIN_BUCKLE = 0.5e-3
_MIN_PHYSIS_CHANGE = 0.5e-3
_MIN_SUBPERIOSTEAL = 1.0e-3
_MIN_TODDLER_GAP = 0.15e-3


def _pediatric_visible(d: dict) -> bool:
    """Visibilidad en ecografía de una fractura pediátrica (ver ``fracture_visible``).

    Visible: abombamiento del rodete (≥ 0.5 mm), grieta del tallo verde que abre la cortical cercana (convexidad
    hacia la sonda), ensanchamiento o desplazamiento de la fisis ≥ 0.5 mm (Salter-Harris I), trazo de
    Salter-Harris II-IV, grieta del niño que empieza a andar ≥ 0.15 mm o hematoma subperióstico ≥ 1 mm (en
    cualquier tipo). Invisibles (medido): la deformación plástica (todo el hueso se arquea 1-3 mm en 3-6 cm; sin
    el lado contralateral no hay nada local que ver), el tallo verde con la grieta en la cortical lejana y
    Salter-Harris V (compresión sin desplazamiento).
    """
    sub = (d.get("subperiosteal") or 0.0) >= _MIN_SUBPERIOSTEAL
    kind = d["kind"]
    if kind == "rodete":
        return d["buckle"] >= _MIN_BUCKLE or sub
    if kind == "deformacion_plastica":
        return sub
    if kind == "tallo_verde":
        span = d.get("span")
        return span is None or span[0] <= 0.0 or sub
    n = int(d.get("salter_harris") or 0)
    if n == 5:
        return sub
    if n:
        change = max(abs(d["physis_widening"]), abs(d["epiphysis_shift"]))
        return n > 1 or change >= _MIN_PHYSIS_CHANGE or sub
    if kind == "nino_que_empieza_a_andar":
        return (d.get("gap") or 0.0) >= _MIN_TODDLER_GAP or sub
    return sub  # hematoma subperióstico sobre una fisura oculta


#: Vista transversal: ángulo máximo (grados, desde la vertical) de una grieta radial visible. Más allá, la
#: superficie del hueso en la salida de la grieta está tan inclinada que el eco especular no vuelve a la sonda.
#: Medido frente al gemelo sano (``benchmarks/hard_negatives.py``, tibia, 3 MHz): 0-30° → Δ 4.3-8.8 dB;
#: 45° → 3.8 / 4.8 dB; 60° → 2.4 / 3.2 dB; 75° → 0.9 / 1.1 dB.
_MAX_RING_ANGLE = 50.0


def _ring_visible(d: dict) -> bool:
    """Visibilidad en ecografía de una fractura del corte transversal (``RingFracture``).

    Como en el longitudinal: visible si la grieta atraviesa toda la cortical (``span=None`` con ``gap > 0``) o
    es la de estrés perióstica (``span`` desde 0, reacción ≥ 0.5 mm), y además sale por la cara del hueso que
    mira a la sonda (``|angle_deg|`` ≤ ``_MAX_RING_ANGLE``). Las internas y la cortical lejana, invisibles.
    Pediátricas (con el mismo límite de ángulo): rodete ≥ 0.5 mm, hematoma subperióstico ≥ 1 mm, grieta del
    niño que empieza a andar ≥ 0.15 mm y la del tallo verde, como las del longitudinal.
    """
    angle = abs((float(d.get("angle_deg") or 0.0) + 180.0) % 360.0 - 180.0)
    if angle > _MAX_RING_ANGLE:
        return False
    if (d.get("buckle") or 0.0) > 0:
        return d["buckle"] >= _MIN_BUCKLE
    if (d.get("subperiosteal") or 0.0) > 0:
        return d["subperiosteal"] >= _MIN_SUBPERIOSTEAL
    if d.get("kind") == "nino_que_empieza_a_andar":
        return (d.get("gap") or 0.0) >= _MIN_TODDLER_GAP
    span = d.get("span")
    if span is None:
        return (d.get("gap") or 0.0) > 0.0
    return float(span[0]) <= 0.0 and (d.get("periosteal_reaction") or 0.0) >= _MIN_PERIOSTEAL_REACTION


def _mask_geometry(mask: np.ndarray, x_mm: np.ndarray, z_mm: np.ndarray):
    """bbox (px y mm) y longitud (mm) de una máscara; -1/NaN si está vacía."""
    rows, cols = np.nonzero(mask)
    if rows.size == 0:
        return (-1, -1, -1, -1), (np.nan,) * 4, np.nan
    bbox_px = (int(cols.min()), int(rows.min()), int(cols.max()), int(rows.max()))
    hx = 0.5 * (x_mm[1] - x_mm[0]) if x_mm.size > 1 else 0.0
    hz = 0.5 * (z_mm[1] - z_mm[0]) if z_mm.size > 1 else 0.0
    bbox_mm = (float(x_mm[cols.min()] - hx), float(z_mm[rows.min()] - hz), float(x_mm[cols.max()] + hx),
               float(z_mm[rows.max()] + hz))
    # Longitud: extensión máxima de los píxeles marcados sobre su eje principal (mm)
    pts = np.stack([x_mm[cols], z_mm[rows]], axis=1)
    pts = pts - pts.mean(axis=0)
    axis = np.linalg.svd(pts, full_matrices=False)[2][0] if len(pts) > 1 else np.array([1.0, 0.0])
    proj = pts @ axis
    return bbox_px, bbox_mm, float(proj.max() - proj.min())


def generate_sample(rng: np.random.Generator, modality: str, preset: str = "tibia", fracture: bool | None = None,
                    fracture_prob: float = 0.5, width: float = 24e-3, depth: float | str | None = "auto",
                    body: BodyChoice = None, fracture_kinds: Sequence[str] | None = None,
                    realism: str | RealismSpec | None = "realista", randomize: bool = False,
                    label_mode: str = "visible", only_visible: bool = False, save_raw: bool = False,
                    patient: dict | None = None, f_range: tuple[float, float] = (2.5e6, 5e6),
                    age_range: tuple[float, float] = DEFAULT_AGE_RANGE, view: str = "longitudinal",
                    mimic_fraction: float = 0.0, mimic_kinds: Sequence[str] | None = None,
                    mimic_rng: np.random.Generator | None = None,
                    scanner_ranges: dict[str, tuple[float, float]] | None = None, **kw) -> dict:
    """Genera una muestra (imagen + etiqueta + máscara) de la modalidad indicada.

    ``depth``: profundidad de la imagen (m), ``"auto"`` (hasta la mitad de la
    médula, según la anatomía sorteada) o ``None`` (extremidad completa).
    ``body``: tipo de cuerpo (``None`` = se sortea entre todos los de
    ``BODY_TYPES``; un nombre; una lista de nombres; o un ``BodyType``).
    ``fracture_kinds``: tipos de fractura entre los que sortear (todos por
    defecto; p. ej. ``INTERNAL_FRACTURE_KINDS`` para un dataset de fracturas
    ocultas).
    ``label_mode``: ``"visible"`` (por defecto) etiqueta 1 sólo las fracturas que la modalidad puede ver
    (``fracture_visible``); las invisibles quedan con ``label=0`` y ``present=1``. ``"present"``: ``label =
    present``. ``only_visible``: sólo sortea fracturas visibles (no hay muestras invisibles).
    ``randomize`` (ecografía): sortea un ecógrafo (``scanner.sample_scanner``, frecuencia en ``f_range``);
    por defecto el ecógrafo histórico. ``scanner_ranges``: rangos del sorteo que sustituyen a los de
    ``scanner.SCANNER_RANGES`` (ver ``docs/validacion/sim_vs_real.md``). ``save_raw``: guarda IQ y RF de
    canal. ``patient``: ``{"spec", "seed"}`` con la anatomía y semilla del paciente (ver ``generate_dataset``).
    Niños: ``body="nino"`` o un preset pediátrico (``wavesim.phantoms.PEDIATRIC_PRESETS``), con edad en
    ``age_range`` (años); se añaden ``age`` (NaN en el adulto) y ``physis_in_view`` (la fisis normal cae en la
    imagen: un imitador de fractura que también aparece en las muestras sin fractura).
    ``view``: ``"longitudinal"`` (por defecto, el de siempre) o ``"transverse"`` (eje corto, ver
    ``transverse.py``; fracturas ``RingFracture``).
    Negativos difíciles: con probabilidad ``mimic_fraction`` la muestra lleva un imitador de fractura
    (``phantoms.mimics``; tipos ``mimic_kinds``, todos por defecto) colocado con ``draw_mimic`` (o
    ``transverse.draw_ring_mimic`` en la vista transversal), haya o no fractura. Se sortea con ``mimic_rng``
    (por defecto ``rng``; ``generate_dataset``
    usa un flujo propio para que anatomía y fractura no cambien). Se añaden ``mask_mimic``, ``mimic_kind``,
    ``mimic_in_view``, ``healing`` (callo en consolidación en la imagen) y ``hard_negative`` (``label = 0``
    con un imitador o la fisis normal en la imagen).
    Devuelve el diccionario descrito en el docstring del módulo (``scanner`` = ecógrafo usado).
    """
    if modality not in _RUNNERS:
        raise ValueError(f"Modalidad '{modality}' no soportada; usa una de {MODALITIES}")
    if label_mode not in LABEL_MODES:
        raise ValueError(f"label_mode '{label_mode}' no válido; usa uno de {LABEL_MODES}")
    if view not in VIEWS:
        raise ValueError(f"view '{view}' no válida; usa una de {VIEWS}")
    if fracture is None:
        fracture = bool(rng.random() < fracture_prob)
    runner_kw = dict(kw)
    dx, depth_extra, x_range, in_view = _DX[modality], 0.0, 8e-3, None
    half_view = 0.5 * width - 1e-3
    if modality == "ultrasound":
        legacy = {k: runner_kw.pop(k) for k in ("f0", "angles", "c0") if k in runner_kw}
        if randomize and legacy:
            raise ValueError("f0/angles/c0 no se combinan con randomize=True")
        if scanner_ranges and not randomize:
            raise ValueError("scanner_ranges sólo se usa con randomize=True")
        sp = sample_scanner(rng, f_range, scanner_ranges) if randomize else ScannerParams(**{
            k: (tuple(v) if k == "angles" else v) for k, v in legacy.items()})
        dx, depth_extra = sp.dx, sp.depth_extra
        # La grieta debe caer bajo la sonda (la imagen sólo cubre la apertura, que ocupa ``fill`` del ancho útil)
        half_image = half_view = 0.5 * sp.fill * (width - 2 * 23 * dx)
        x_range = min(x_range, max(half_image - 1e-3, 0.5e-3))

        def in_view(ph):  # el centro de la grieta debe quedar bajo la apertura de la sonda
            arr = default_array(ph, sp.f0, c0=sp.c0, fill=sp.fill)
            xc = ph.grid.x[np.nonzero(ph.fracture_mask)[1]].mean()
            return abs(xc - arr.x_center) < 0.5 * arr.aperture - 0.5e-3
        runner_kw.update(scanner=sp, save_raw=save_raw)
    accept = (lambda fr: fracture_visible(fr, modality)) if only_visible else None
    common = dict(spec=patient["spec"] if patient else None, seed=patient["seed"] if patient else None,
                  depth_extra=depth_extra, accept=accept, in_view=in_view, age_range=age_range)
    mimic = None
    mrng = rng if mimic_rng is None else mimic_rng
    if mimic_fraction > 0 and mrng.random() < mimic_fraction:
        if view == "transverse":

            def mimic(spec, fr):
                k = size_factor(spec.age, spec.sex or "F") if spec.age is not None else 1.0
                return (draw_ring_mimic(mrng, spec, fr, mimic_kinds or MIMIC_KINDS, k),)
        else:

            def mimic(spec, fr):
                return (draw_mimic(mrng, spec, fr, mimic_kinds or MIMIC_KINDS, half_view, x_range, fit_view=True),)
    if view == "transverse":
        ph = make_transverse_phantom(rng, preset, fracture, dx, width, depth, body, fracture_kinds, realism,
                                     mimic=mimic, **common)
    else:
        ph = make_phantom(rng, preset, fracture, dx, width, depth, body, fracture_kinds, realism, x_range=x_range,
                          mimic=mimic, **common)
    image, mask, x, z, extras = _RUNNERS[modality](ph, rng, **runner_kw)
    mask = mask.astype(np.uint8)
    mask_mimic = extras.pop("mask_mimic", np.zeros_like(mask)).astype(np.uint8)
    present = int(ph.has_fracture)
    fr = ph.meta["fracture"] if present else None
    # Una fractura fuera del campo de visión (máscara vacía) no es visible aunque la modalidad pudiera verla
    visible = int(present and fracture_visible(fr, modality) and bool(mask.any()))
    label = visible if label_mode == "visible" else present
    x_mm, z_mm = x * 1e3, z * 1e3
    bbox_px, bbox_mm, length = _mask_geometry(mask, x_mm, z_mm)
    gap = (fr["gap"] or fr.get("microcrack_gap", 0.0)) if fr else np.nan
    mimics = ph.meta.get("mimics") or []
    mimic_in_view = bool(mask_mimic.any())
    in_view_physis = physis_in_view(ph, x, z)
    out = {"image": image, "mask": mask if label else np.zeros_like(mask), "mask_present": mask, "label": int(label),
           "present": present, "visible": visible, "x_mm": x_mm, "z_mm": z_mm,
           "pixel_mm": extras.pop("pixel_mm", (float(z_mm[1] - z_mm[0]), float(x_mm[1] - x_mm[0]))),
           "fracture_kind": fr["kind"] if fr else "", "body_type": ph.meta["body_type"], "modality": modality,
           "gap_mm": gap * 1e3, "displacement_mm": fr.get("displacement", np.nan) * 1e3 if fr else np.nan,
           "angle_deg": fr["angle_deg"] if fr else np.nan, "length_mm": length, "bbox_px": np.array(bbox_px),
           "bbox_mm": np.array(bbox_mm), "meta": ph.meta, "scanner": extras.pop("scanner", None),
           "age": float(ph.meta["age"]) if ph.meta.get("age") is not None else np.nan,
           "physis_in_view": int(in_view_physis), "view": view, "mask_mimic": mask_mimic,
           "mimic_kind": ",".join(m["kind"] for m in mimics), "mimic_in_view": int(mimic_in_view),
           "healing": int(mimic_in_view and any(m["kind"] in HEALING_KINDS for m in mimics)),
           "hard_negative": int(label == 0 and (mimic_in_view or in_view_physis))}
    out.update(extras)
    return out


def _spawn(seed: int, *key: int) -> np.random.SeedSequence:
    """Semilla hija ``key`` de ``seed``; no depende de cuántas se pidan ni de en qué orden (ni de ``workers``)."""
    return np.random.SeedSequence(seed, spawn_key=key)


def patient_split(seed: int, patient_id: int, splits: Sequence[float] = (0.8, 0.1, 0.1)) -> str:
    """Partición (train/val/test) determinista de un paciente simulado: sólo depende de ``(seed, patient_id)``."""
    if len(splits) != 3 or min(splits) < 0 or sum(splits) <= 0:
        raise ValueError("splits: tres fracciones (train, val, test) no negativas")
    u = float(np.random.default_rng(_spawn(seed, 2, patient_id)).random()) * sum(splits)
    return SPLIT_NAMES[min(int(np.searchsorted(np.cumsum(splits), u, side="right")), 2)]


_RAW_FIELDS = ("iq", "iq_noise", "rf", "rf_dt", "element_x_mm", "angles_deg", "iq_angles", "iq_noise_angles")


def _json_default(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def _record(s: dict, name: str, cfg: dict, k: int, pid: int, split: str, chash: str) -> dict:
    """Registro de una muestra para el índice (todo menos las imágenes)."""
    keys = ("label", "present", "visible", "gap_mm", "displacement_mm", "angle_deg", "length_mm", "pixel_mm",
            "body_type", "bbox_px", "bbox_mm", "scanner", "meta", "age", "physis_in_view", "view", "mimic_kind",
            "mimic_in_view", "healing", "hard_negative")
    rec = {"file": name, "sample_index": k, "patient_id": pid, "split": split, "seed": cfg["seed"],
           "config_hash": chash, "fracture_kind": s["fracture_kind"] or None, **{q: s[q] for q in keys}}
    return json.loads(json.dumps(rec, default=_json_default))


def _is_valid(out: Path, name: str, chash: str, key: str = "image", ndim: int = 2) -> bool:
    """Una muestra existente vale si su registro tiene la misma configuración y el ``.npz`` abre y trae imagen
    (``key`` con ``ndim`` dimensiones; las trazas de la transmisión axial son ``"traces"``, 3D)."""
    try:
        if json.loads((out / name).with_suffix(".json").read_text(encoding="utf-8"))["config_hash"] != chash:
            return False
        with np.load(out / name) as d:
            return d[key].ndim == ndim
    except Exception:
        return False


#: Campos añadidos al formato después de la primera versión del generador. Una muestra escrita antes no los
#: tiene, pero su hash de configuración no cambia (con sus opciones por defecto, las nuevas funciones no entran
#: en el hash): al reanudar se completan con su valor por defecto o, si no se puede deducir, se rehace.
_LATE_RECORD_FIELDS = ("age", "physis_in_view", "view", "mimic_kind", "mimic_in_view", "healing", "hard_negative")
_LATE_ARRAY_FIELDS = ("age", "physis_in_view", "view", "mask_mimic", "mimic_kind", "mimic_in_view", "healing",
                      "hard_negative")


def _late_defaults(rec: dict, cfg: dict) -> dict | None:
    """Valores de los campos nuevos que le faltan a un registro antiguo (``None`` = no se pueden deducir).

    Sólo se deducen cuando la configuración no pudo producir otro valor: sin ``mimic_fraction`` no hay
    imitador; sin ``transverse_fraction`` la vista es longitudinal; sin niños (ni ``child_fraction`` ni preset o
    cuerpo pediátrico) no hay edad ni fisis. ``hard_negative`` se recalcula con su definición a partir de
    ``label``, ``mimic_in_view`` y ``physis_in_view``. Cualquier otro caso se rehace (la muestra es
    determinista: sale igual que con una generación nueva).
    """
    missing = [k for k in _LATE_RECORD_FIELDS if k not in rec]
    if not missing:
        return {}
    child = is_pediatric(cfg["preset"], cfg["body"]) or cfg.get("child_fraction", 0.0) > 0
    out: dict = {}
    for k in missing:
        if k in ("mimic_kind", "mimic_in_view", "healing"):
            if cfg.get("mimic_fraction", 0.0) > 0:
                return None
            out[k] = "" if k == "mimic_kind" else 0
        elif k == "view":
            if cfg.get("transverse_fraction", 0.0) > 0:
                return None
            out[k] = "longitudinal"
        elif k in ("age", "physis_in_view"):
            if child:
                return None
            out[k] = float("nan") if k == "age" else 0  # como ``_record`` (NaN en el adulto)
    if "hard_negative" in missing:
        full = {**rec, **out}
        out["hard_negative"] = int(full["label"] == 0 and (full["mimic_in_view"] or full["physis_in_view"]))
    return out


def _upgrade_sample(out: Path, name: str, cfg: dict) -> dict | None:
    """Completa una muestra válida escrita con una versión anterior del formato; ``None`` si hay que rehacerla.

    Reescribe el ``.npz`` (con ``mask_mimic`` vacía de la forma de la imagen, ``age`` NaN, etc.) y su
    registro de forma atómica, como ``_make_one``. Si no le falta nada, devuelve el registro tal cual.
    """
    jpath = (out / name).with_suffix(".json")
    rec = json.loads(jpath.read_text(encoding="utf-8"))
    fill = _late_defaults(rec, cfg)
    if fill is None:
        return None
    with np.load(out / name) as d:
        arrays = {k: d[k] for k in d.files}
    missing_arrays = [k for k in _LATE_ARRAY_FIELDS if k not in arrays]
    if not fill and not missing_arrays:
        return rec
    rec.update(fill)
    values = {**{k: rec[k] for k in _LATE_RECORD_FIELDS}, "mask_mimic": np.zeros_like(arrays["image"], np.uint8)}
    for k in missing_arrays:
        v = values[k]
        arrays[k] = np.str_(v) if isinstance(v, str) else v
    tmp = out / f".{name}.tmp"
    with open(tmp, "wb") as fh:
        np.savez_compressed(fh, **arrays)
    os.replace(tmp, out / name)
    jtmp = out / f".{name}.json.tmp"
    jtmp.write_text(json.dumps(rec, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(jtmp, jpath)
    return rec


def _patient_spec(prng: np.random.Generator, cfg: dict, pid: int) -> LimbSpec:
    """Anatomía del paciente: adulto o niño según ``child_fraction``.

    El sorteo niño/adulto usa su propia semilla ``(3, paciente)``: los adultos de una mezcla tienen la misma
    anatomía que en un dataset sólo de adultos con la misma semilla.
    """
    frac = cfg.get("child_fraction", 0.0)
    if is_pediatric(cfg["preset"], cfg["body"]):
        child = True
    elif 0.0 < frac < 1.0:
        child = bool(np.random.default_rng(_spawn(cfg["seed"], 3, pid)).random() < frac)
    else:
        child = frac >= 1.0
    if not child and cfg["preset"] not in PEDIATRIC_PRESETS:
        return random_limb_spec(prng, cfg["preset"], body=cfg["body"])  # adulto: exactamente como siempre
    return random_spec(prng, cfg["preset"], cfg["body"], child=child, age_range=cfg.get("age_range", DEFAULT_AGE_RANGE))


def _make_one(task: tuple) -> dict:
    """Genera y escribe la muestra ``k`` (función de módulo: la usan los procesos del pool)."""
    out, cfg, k, chash = task
    out = Path(out)
    name = f"{cfg['modality']}_{k:05d}.npz"
    if cfg["resume"] and _is_valid(out, name, chash):
        rec = _upgrade_sample(out, name, cfg)  # muestra de una versión anterior: completar o rehacer
        if rec is not None:
            return rec
    pid = k // cfg["images_per_patient"]
    prng = np.random.default_rng(_spawn(cfg["seed"], 0, pid))
    patient = {"spec": _patient_spec(prng, cfg, pid), "seed": int(prng.integers(0, 2**31 - 1))}
    rng = np.random.default_rng(_spawn(cfg["seed"], 1, k))
    # Vista e imitador con flujos propios (5 y 4): con sus valores por defecto no se consume nada y la muestra
    # es la de siempre; con ellos, la anatomía y la fractura de cada muestra no cambian.
    frac_t = cfg.get("transverse_fraction", 0.0)
    view = ("transverse" if frac_t >= 1.0 or (frac_t > 0.0 and np.random.default_rng(_spawn(cfg["seed"], 5, k)).random()
                                               < frac_t) else "longitudinal")
    extra = {}
    if cfg.get("mimic_fraction", 0.0) > 0.0:
        extra = dict(mimic_fraction=cfg["mimic_fraction"], mimic_kinds=cfg.get("mimic_kinds"),
                     mimic_rng=np.random.default_rng(_spawn(cfg["seed"], 4, k)))
    s = generate_sample(rng, cfg["modality"], cfg["preset"], fracture_prob=cfg["fracture_prob"], body=cfg["body"],
                        fracture_kinds=cfg["fracture_kinds"], realism=cfg["realism"], randomize=cfg["randomize"],
                        label_mode=cfg["label_mode"], only_visible=cfg["only_visible"], save_raw=cfg["save_raw"],
                        patient=patient, f_range=cfg["f_range"], age_range=cfg.get("age_range", DEFAULT_AGE_RANGE),
                        view=view, scanner_ranges=cfg.get("scanner_ranges"), **extra, **cfg["kw"])
    split = patient_split(cfg["seed"], pid, cfg["splits"]) if cfg["splits"] else ""
    rec = _record(s, name, cfg, k, pid, split, chash)
    arrays = {q: s[q] for q in ("image", "mask", "mask_present", "label", "present", "visible", "x_mm", "z_mm",
                                "pixel_mm", "gap_mm", "displacement_mm", "angle_deg", "length_mm", "bbox_px",
                                "bbox_mm", "age", "physis_in_view", "mask_mimic", "mimic_in_view", "healing",
                                "hard_negative", *(f for f in _RAW_FIELDS if f in s))}
    arrays.update(fracture_kind=np.str_(s["fracture_kind"]), body_type=np.str_(s["body_type"]),
                  view=np.str_(s["view"]), mimic_kind=np.str_(s["mimic_kind"]),
                  modality=np.str_(s["modality"]), split=np.str_(split), seed=cfg["seed"], sample_index=k,
                  patient_id=pid, meta_json=np.str_(json.dumps({"meta": s["meta"], "scanner": s["scanner"]},
                                                               default=_json_default)))
    # Escritura atómica: un fallo a medias no deja una muestra que parezca válida
    tmp = out / f".{name}.tmp"
    with open(tmp, "wb") as fh:
        np.savez_compressed(fh, **arrays)
    os.replace(tmp, out / name)
    jtmp = out / f".{name}.json.tmp"
    jtmp.write_text(json.dumps(rec, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(jtmp, (out / name).with_suffix(".json"))  # el registro va el último: marca la muestra completa
    return rec


def rebuild_index(out_dir: str | Path, header: dict | None = None) -> dict:
    """Reconstruye ``index.json`` e ``index.jsonl`` a partir de los registros por muestra (``*.json``)."""
    out = Path(out_dir)
    recs = [json.loads(p.read_text(encoding="utf-8")) for p in out.glob("*_[0-9]*.json")]
    recs.sort(key=lambda r: r["sample_index"])
    if header is None:
        try:
            header = {k: v for k, v in json.loads((out / "index.json").read_text(encoding="utf-8")).items()
                      if k != "samples"}
        except (OSError, ValueError):
            header = {}
    (out / "index.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs), encoding="utf-8")
    index = {**header, "samples": recs}
    (out / "index.json").write_text(json.dumps(index, indent=1, ensure_ascii=False), encoding="utf-8")
    return index


def run_tasks(fn, tasks: Sequence, workers: int, report) -> None:
    """Ejecuta ``fn(tarea)`` para cada tarea (en ``workers`` procesos ``spawn`` si > 1) y pasa cada resultado a
    ``report``. En los procesos, ``NUMBA_NUM_THREADS``, ``OPENBLAS_NUM_THREADS``, ``OMP_NUM_THREADS`` y
    ``MKL_NUM_THREADS`` = 1: el paralelismo es entre muestras."""
    if workers <= 1:
        for t in tasks:
            report(fn(t))
    else:
        threads = {v: "1" for v in ("NUMBA_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")}
        saved = {v: os.environ.get(v) for v in threads}
        os.environ.update(threads)  # el pool «spawn» hereda el entorno antes de importar NumPy/Numba
        try:
            with multiprocessing.get_context("spawn").Pool(workers) as pool:
                for rec in pool.imap_unordered(fn, tasks):
                    report(rec)
        finally:
            for v, old in saved.items():
                if old is None:
                    os.environ.pop(v, None)
                else:
                    os.environ[v] = old


def generate_dataset(out_dir: str | Path, n: int, modality: str = "ct", preset: str = "tibia", seed: int = 0,
                     fracture_prob: float = 0.5, verbose: bool = True, body: BodyChoice = None,
                     fracture_kinds: Sequence[str] | None = None, realism: str | RealismSpec | None = "realista",
                     workers: int = 1, randomize: bool = False, label_mode: str = "visible",
                     only_visible: bool = False, save_raw: bool = False, images_per_patient: int = 1,
                     splits: Sequence[float] | None = (0.8, 0.1, 0.1), resume: bool = True,
                     f_range: tuple[float, float] = (2.5e6, 5e6), child_fraction: float = 0.0,
                     age_range: tuple[float, float] = DEFAULT_AGE_RANGE, mimic_fraction: float = 0.0,
                     mimic_kinds: Sequence[str] | None = None, transverse_fraction: float = 0.0,
                     scanner_ranges: dict[str, tuple[float, float]] | None = None, **kw) -> Path:
    """Escribe ``n`` muestras en ``out_dir`` y un índice ``index.json`` (ver el docstring del módulo).

    - ``workers``: procesos en paralelo (``spawn``; con ``NUMBA_NUM_THREADS``, ``OPENBLAS_NUM_THREADS`` y
      ``OMP_NUM_THREADS`` = 1 en cada uno). La muestra ``k`` usa ``SeedSequence(seed, spawn_key=(1, k))``
      y el paciente ``k // images_per_patient`` ``(0, p)``: el resultado no depende de ``workers`` ni de ``n``.
      Llamar desde un ``if __name__ == "__main__":`` si ``workers > 1``.
    - ``resume``: salta las muestras ya escritas con la misma configuración (índice por muestra ``.json``).
    - ``images_per_patient``: imágenes que comparten anatomía (paciente); las particiones ``splits``
      (train, val, test; ``None`` = sin particiones) se asignan por paciente.
    - ``randomize``, ``label_mode``, ``only_visible``, ``save_raw``, ``f_range``: ver ``generate_sample``.
    - Población pediátrica: ``body="nino"`` o un preset pediátrico (todos niños) o ``child_fraction`` (fracción
      de pacientes niños, mezclados con adultos del ``body`` pedido; el preset adulto pasa a su equivalente
      pediátrico). ``age_range``: edades (años) de los niños.
    - Negativos difíciles: ``mimic_fraction`` (fracción de muestras longitudinales con un imitador de fractura,
      con o sin fractura) y ``mimic_kinds`` (``phantoms.MIMIC_KINDS`` por defecto); ver ``generate_sample``.
    - ``transverse_fraction``: fracción de muestras en vista transversal (eje corto; 1 = todas).
    - ``scanner_ranges`` (con ``randomize``): rangos del ecógrafo aleatorio que sustituyen a los de
      ``scanner.SCANNER_RANGES``; con la misma semilla las anatomías y el resto del ecógrafo no cambian.
    Con estos cuatro en su valor por defecto el dataset (y su hash de configuración) es el de siempre.
    El resto de argumentos (p. ej. ``sequence`` de RM, ``f0`` de ecografía) van a la modalidad.
    """
    if modality not in _RUNNERS:
        raise ValueError(f"Modalidad '{modality}' no soportada; usa una de {MODALITIES}")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cfg = {"modality": modality, "preset": preset, "seed": seed, "fracture_prob": fracture_prob, "body": body,
           "fracture_kinds": list(fracture_kinds) if fracture_kinds else None, "realism": realism,
           "randomize": randomize, "label_mode": label_mode, "only_visible": only_visible, "save_raw": save_raw,
           "images_per_patient": max(int(images_per_patient), 1), "splits": tuple(splits) if splits else None,
           "resume": resume, "f_range": tuple(f_range), "kw": kw}
    if child_fraction > 0 or is_pediatric(preset, body):
        # sólo en datasets con niños: el hash de configuración de los de adultos no cambia
        cfg.update(child_fraction=float(child_fraction), age_range=tuple(age_range))
    if mimic_fraction > 0:  # como con los niños: el hash de los datasets sin imitadores no cambia
        cfg.update(mimic_fraction=float(mimic_fraction), mimic_kinds=list(mimic_kinds) if mimic_kinds else None)
    if transverse_fraction > 0:
        cfg.update(transverse_fraction=float(transverse_fraction))
    if scanner_ranges:
        cfg.update(scanner_ranges={k: tuple(map(float, v)) for k, v in sorted(scanner_ranges.items())})
    desc = json.dumps({k: v for k, v in cfg.items() if k != "resume"}, sort_keys=True,
                      default=lambda o: asdict(o) if hasattr(o, "__dataclass_fields__") else str(o))
    chash = hashlib.sha1(desc.encode()).hexdigest()[:12]
    tasks = [(str(out), cfg, k, chash) for k in range(n)]
    t0, done = time.time(), 0

    def report(rec):
        nonlocal done
        done += 1
        if verbose:
            print(f"[{done}/{n}] {rec['file']} fractura={rec['label']} cuerpo={rec['body_type']} "
                  f"({time.time() - t0:.0f} s)", flush=True)

    run_tasks(_make_one, tasks, workers, report)
    body_desc = asdict(body) if isinstance(body, BodyType) else (body if body is None or isinstance(body, str)
                                                                   else list(body))
    realism_desc = realism if realism is None or isinstance(realism, str) else asdict(realism)
    header = {"modality": modality, "preset": preset, "seed": seed, "body": body_desc, "realism": realism_desc,
              "fracture_kinds": cfg["fracture_kinds"], "randomize": randomize, "label_mode": label_mode,
              "only_visible": only_visible, "save_raw": save_raw, "images_per_patient": cfg["images_per_patient"],
              "splits": list(splits) if splits else None, "config_hash": chash, "n": n, "kwargs": kw}
    if "child_fraction" in cfg:
        header.update(child_fraction=cfg["child_fraction"], age_range=list(cfg["age_range"]))
    header.update({k: cfg[k] for k in ("mimic_fraction", "mimic_kinds", "transverse_fraction") if k in cfg})
    rebuild_index(out, json.loads(json.dumps(header, default=_json_default)))
    return out
