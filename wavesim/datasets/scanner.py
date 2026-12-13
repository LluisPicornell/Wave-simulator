"""Aleatorización del ecógrafo y posprocesado tipo escáner para los datasets de ecografía.

Un dataset entrenado con un único equipo ideal generaliza mal a otros. ``sample_scanner`` sortea los
parámetros que más cambian el aspecto de la imagen (frecuencia, ondas planas, apertura, profundidad, TGC,
ganancia, rango dinámico, ruido electrónico, suavizado de speckle, realce de bordes, curva de
compresión y velocidad del sonido del formador de haz) y ``postprocess_bmode`` aplica los que actúan
sobre la envolvente. Todo lo sorteado se guarda en los metadatos de la muestra.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

#: Velocidad de referencia para la malla del fantoma (la más lenta del cuerpo es ~1450 m/s: grasa).
C_MIN = 1450.0
#: Celdas por longitud de onda de la malla FDTD (como el valor fijo histórico de 3 MHz).
CELLS_PER_WAVELENGTH = 8.0


@dataclass(frozen=True)
class ScannerParams:
    """Parámetros de un ecógrafo (valores por defecto = el generador histórico, reproducible)."""

    f0: float = 3e6
    angles: tuple[float, ...] = (-8.0, 0.0, 8.0)
    c0: float = 1540.0  # velocidad real de emisión (retardos de la onda plana)
    bf_c0: float = 1540.0  # velocidad del formador de haz (distinta de c0 = escáner descalibrado)
    fill: float = 0.85  # fracción del ancho útil que ocupa la sonda
    depth_extra: float = 0.0  # profundidad añadida a la mínima que llega a la médula (m)
    tgc_db_per_cm: float | None = None  # None = 0.5 dB/(cm·MHz)·f0
    gain_db: float = 0.0
    dynamic_range_db: float = 50.0
    gamma: float = 1.0  # curva de compresión: >1 oscurece los ecos débiles, <1 los realza
    # Ruido electrónico de canal (None = sin ruido): dB por encima del suelo del rango dinámico a los que queda
    # su nivel eficaz en el fondo de la imagen, ya con TGC y ganancia (ver ``noisy_envelope``)
    noise_margin_db: float | None = None
    noise_bandwidth: float = 0.7
    speckle_sigma_px: float = 0.0  # suavizado gaussiano de la envolvente
    edge_gain: float = 0.0  # realce de bordes (máscara de desenfoque)
    edge_sigma_px: float = 2.0
    # Composición de las ondas planas: "coherent" (suma de la señal compleja: enfoca en emisión, el speckle sigue
    # siendo de Rayleigh) o "incoherent" (media de las envolventes de cada ángulo: composición espacial, como la
    # «SuperCompound» del equipo de UltraBones100k; promedia speckle parcialmente decorrelado sin ensanchar el grano
    # axial, ver ``compound_envelope``)
    compound: str = "coherent"

    @property
    def dx(self) -> float:
        """Paso de la malla FDTD (m): λ/8 con la velocidad más lenta, como en el generador original."""
        return C_MIN / self.f0 / CELLS_PER_WAVELENGTH

    @property
    def pixel(self) -> float:
        """Paso del píxel de la imagen (m): λ/4 con la velocidad real."""
        return self.c0 / self.f0 / 4.0

    def to_dict(self) -> dict:
        d = asdict(self)
        d["angles"] = list(self.angles)
        d["dx"] = self.dx
        d["pixel"] = self.pixel
        return d


#: Rangos uniformes de ``sample_scanner`` (los del dataset por defecto). ``tgc`` multiplica 3 dB/cm;
#: ``gamma`` se sortea log-uniforme. ``sample_scanner(ranges=...)`` sustituye los que se pasen.
#: ``speckle_prob`` y ``edge_prob`` son las probabilidades de que haya suavizado de speckle y realce de bordes: con
#: un rango ``(a, b)`` se usa ``(a + b)/2``, que da la misma distribución que sortear la probabilidad uniforme en
#: ``[a, b]`` y no gasta otro número aleatorio (con la misma semilla sólo cambia lo que cambia el rango).
SCANNER_RANGES: dict[str, tuple[float, float]] = {
    "bf_c0_factor": (0.97, 1.03), "fill": (0.6, 0.95), "depth_extra": (0.0, 8e-3), "tgc": (0.2, 0.9),
    "gain_db": (-6.0, 12.0), "dynamic_range_db": (40.0, 70.0), "gamma": (0.7, 1.4), "noise_margin_db": (4.0, 20.0),
    "noise_bandwidth": (0.5, 1.0), "speckle_prob": (0.5, 0.5), "speckle_sigma_px": (0.6, 1.8), "edge_prob": (0.4, 0.4),
    "edge_gain": (0.3, 1.2), "edge_sigma_px": (1.5, 3.0), "incoherent_prob": (0.0, 0.0)}

#: Modos de composición de las ondas planas (``ScannerParams.compound``)
COMPOUND_MODES = ("coherent", "incoherent")

#: Rangos ajustados a ecografías reales de hueso de UltraBones100k (Aixplorer Ultimate con SL18-5, cadáver;
#: ``docs/validacion/sim_vs_real.md``). Del equipo (tabla 1 del artículo, verificado): rango dinámico 62 dB
#: (60-64) y composición espacial «SuperCompound» activada (``incoherent_prob = 1``: media de las envolventes de
#: cada ángulo, que da a la vez el speckle promediado de las reales, asimetría del gris positiva, sin ensanchar el
#: grano axial ni el eco cortical como lo hace sólo el suavizado). Ajustado con la imagen (no verificado): un
#: suavizado de speckle moderado (σ = 1-2 píxeles; la composición de ±6-16° no basta para la m de Nakagami de las
#: reales), realce de bordes raro y suave, ganancia baja, TGC baja (0-0.9 dB/cm: las reales se oscurecen con la
#: profundidad, como corresponde a la atenuación en la banda de la sonda, ≥ 5 MHz, mayor que la simulada) y curva que
#: oscurece los ecos débiles (la curva de gris del equipo no se conoce). Opción (``scanner_ranges``), no el valor
#: por defecto: viene de un solo equipo con cadáveres adultos.
REAL_LIKE_RANGES: dict[str, tuple[float, float]] = {
    "gain_db": (-20.0, -6.0), "dynamic_range_db": (60.0, 64.0), "noise_margin_db": (-6.0, 6.0), "gamma": (1.2, 1.9),
    "tgc": (0.0, 0.3), "speckle_prob": (1.0, 1.0), "speckle_sigma_px": (1.0, 2.0), "edge_prob": (0.2, 0.2),
    "edge_gain": (0.1, 0.4), "incoherent_prob": (1.0, 1.0)}

#: Rangos para un ecógrafo sin reducción de speckle visible, como el de los volúmenes de hombro in vivo de la segunda
#: referencia (Zenodo 20283247; equipo y ajustes no documentados): sin suavizado forzado, composición coherente,
#: TGC baja, ganancia alta y curva casi lineal en dB. La ganancia y la curva se ajustaron con el mismo encuadre que
#: las reales (``--real-encuadre``): con el encuadre original el gris medio, bajo por la sombra que ocupa el 70-80 %
#: de las reales, obligaba a bajar la ganancia y oscurecía hueso y tejido (versión anterior: ganancia −14..0 dB,
#: γ 1.0-1.6). Validado en antebrazo no usado y en tibia; ver ``docs/validacion/sim_vs_real.md``.
UNSMOOTHED_REAL_RANGES: dict[str, tuple[float, float]] = {
    "gain_db": (-6.0, 6.0), "dynamic_range_db": (60.0, 64.0), "noise_margin_db": (-6.0, 6.0), "gamma": (1.0, 1.3),
    "tgc": (0.0, 0.3), "edge_gain": (0.1, 0.4)}


def sample_scanner(rng: np.random.Generator, f_range: tuple[float, float] = (2.5e6, 5e6),
                   ranges: dict[str, tuple[float, float]] | None = None) -> ScannerParams:
    """Ecógrafo aleatorio. El coste FDTD 2D crece como f0³ (malla ∝ f², pasos ∝ f).

    ``f_range`` (2.5-5 MHz por defecto): a 5 MHz una imagen cuesta ~4.6 veces la de 3 MHz;
    7 MHz saldría a ~13 veces (ver ``docs/dataset.md``). ``ranges``: rangos que sustituyen a los de
    ``SCANNER_RANGES`` (p. ej. los calibrados con imágenes reales, ``docs/validacion/sim_vs_real.md``). Se
    consume el mismo número de valores aleatorios con cualquier rango, así que con la misma semilla sólo
    cambian los parámetros cuyo rango cambia.
    """
    if ranges:
        unknown = set(ranges) - set(SCANNER_RANGES)
        if unknown:
            raise ValueError(f"Rangos desconocidos: {sorted(unknown)}; usa {sorted(SCANNER_RANGES)}")
    r = {**SCANNER_RANGES, **(ranges or {})}
    n_ang = int(rng.choice([1, 3, 5, 7]))
    span = float(rng.uniform(6.0, 16.0))
    angles = tuple(float(a) for a in np.round(np.linspace(-span, span, n_ang), 1)) if n_ang > 1 else (0.0,)
    u_smooth, u_edges = float(rng.random()), float(rng.random())
    g0, g1 = r["gamma"]
    f0 = float(rng.uniform(*f_range))
    bf_c0 = float(1540.0 * rng.uniform(*r["bf_c0_factor"]))
    fill = float(rng.uniform(*r["fill"]))
    depth_extra = float(rng.uniform(*r["depth_extra"]))
    tgc = float(rng.uniform(*r["tgc"]) * 3.0)
    gain_db = float(rng.uniform(*r["gain_db"]))
    dynamic_range_db = float(rng.uniform(*r["dynamic_range_db"]))
    gamma = float(np.exp(rng.uniform(np.log(g0), np.log(g1))))
    noise_margin_db = float(rng.uniform(*r["noise_margin_db"]))
    noise_bandwidth = float(rng.uniform(*r["noise_bandwidth"]))
    # El suavizado y el realce se sortean sólo si están activos; el número de valores que se gastan lo fijan siempre
    # las probabilidades por defecto (0.5 y 0.4), para que con otras ``speckle_prob``/``edge_prob`` el resto del
    # flujo aleatorio (anatomía, ruido) no cambie. Con otra probabilidad p el valor sale del mismo uniforme que
    # decide si está activo: condicionado a u < p, u/p es uniforme en [0, 1).
    sigma = float(rng.uniform(*r["speckle_sigma_px"])) if u_smooth < 0.5 else 0.0
    edge_gain = float(rng.uniform(*r["edge_gain"])) if u_edges < 0.4 else 0.0
    edge_sigma_px = float(rng.uniform(*r["edge_sigma_px"]))
    p_smooth, p_edges = 0.5 * sum(r["speckle_prob"]), 0.5 * sum(r["edge_prob"])
    if p_smooth != 0.5:
        lo, hi = r["speckle_sigma_px"]
        sigma = lo + (hi - lo) * u_smooth / p_smooth if u_smooth < p_smooth else 0.0
    if p_edges != 0.4:
        lo, hi = r["edge_gain"]
        edge_gain = lo + (hi - lo) * u_edges / p_edges if u_edges < p_edges else 0.0
    # Composición incoherente: sólo se gasta un número aleatorio más con probabilidades intermedias (con 0, el valor
    # por defecto, o 1 el flujo aleatorio no cambia). Una sola onda no se puede componer: se usan tres
    p_inc = 0.5 * sum(r["incoherent_prob"])
    incoherent = p_inc >= 1.0 or (p_inc > 0.0 and float(rng.random()) < p_inc)
    if incoherent and n_ang == 1:
        angles = tuple(float(a) for a in np.round(np.linspace(-span, span, 3), 1))
    return ScannerParams(
        f0=f0, angles=angles, c0=1540.0, bf_c0=bf_c0, fill=fill, depth_extra=depth_extra, tgc_db_per_cm=tgc,
        gain_db=gain_db, dynamic_range_db=dynamic_range_db, gamma=gamma, noise_margin_db=noise_margin_db,
        noise_bandwidth=noise_bandwidth, speckle_sigma_px=sigma, edge_gain=edge_gain, edge_sigma_px=edge_sigma_px,
        compound="incoherent" if incoherent else "coherent")


def _gauss_blur(a: np.ndarray, sigma: float) -> np.ndarray:
    """Desenfoque gaussiano separable (sin SciPy), con borde reflejado."""
    if sigma <= 0:
        return a
    r = max(int(np.ceil(3 * sigma)), 1)
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    out = a
    for ax in (0, 1):
        pad = [(0, 0), (0, 0)]
        pad[ax] = (r, r)
        p = np.pad(out, pad, mode="reflect")
        out = np.apply_along_axis(lambda v: np.convolve(v, k, mode="valid"), ax, p)
    return out


def postprocess_bmode(envelope: np.ndarray, sp: ScannerParams) -> np.ndarray:
    """Envolvente lineal → imagen en dB en ``[-rango dinámico, 0]`` con el posprocesado del escáner.

    Orden: suavizado de speckle (envolvente), log respecto al máximo + ganancia, realce de
    bordes (en dB), recorte al rango dinámico y curva ``gamma``. Con los parámetros por
    defecto es exactamente ``BModeImage.db``.
    """
    env = _gauss_blur(envelope, sp.speckle_sigma_px) if sp.speckle_sigma_px > 0 else envelope
    env = env / (env.max() + 1e-30)
    db = 20.0 * np.log10(np.maximum(env, 1e-12)) + sp.gain_db
    if sp.edge_gain > 0:
        db = db + sp.edge_gain * (db - _gauss_blur(db, sp.edge_sigma_px))
    dr = sp.dynamic_range_db
    db = np.clip(db, -dr, 0.0)
    if sp.gamma != 1.0:
        db = dr * ((db + dr) / dr) ** sp.gamma - dr
    return db


def _tgc_gain(scan, sp: ScannerParams) -> np.ndarray:
    """Ganancia de la TGC por fila (la misma que aplica ``bmode``)."""
    tgc = sp.tgc_db_per_cm if sp.tgc_db_per_cm is not None else 0.5 * sp.f0 / 1e6
    depth_cm = np.maximum(scan.image.z - scan.array.z, 0.0) * 100.0
    return 10.0 ** (tgc * depth_cm / 20.0)


def angle_images(scan, sp: ScannerParams, rf_list) -> np.ndarray:
    """Imagen compleja (sin TGC) de cada onda plana por separado, con el mismo DAS que la imagen coherente.

    La suma de las imágenes es ``scan.image.iq`` (con ``rf_list = scan.rf``); ``(n_ondas, nz, nx)``.
    """
    from ..ultrasound.beamforming import das_plane_wave

    img = scan.image
    return np.stack([das_plane_wave(np.asarray(rf, float), scan.t, scan.array.element_x, scan.array.z, a, img.x,
                                    img.z, sp.bf_c0, scan.array.pulse_peak_time)
                     for rf, a in zip(rf_list, scan.angles, strict=True)])


def compound_envelope(iq_angles: np.ndarray) -> np.ndarray:
    """Composición espacial incoherente: media de las envolventes de las imágenes de cada ángulo (sin TGC).

    Frente a la suma coherente (que enfoca en emisión y deja speckle de Rayleigh), promediar envolventes de speckle
    parcialmente decorrelado entre ángulos lo suaviza (asimetría del gris positiva, como en las reales) sin
    ensanchar el grano axial, que es lo que hace un suavizado gaussiano (``docs/validacion/sim_vs_real.md``). A
    cambio, cada ángulo por separado no tiene enfoque de emisión: el grano lateral crece.
    """
    return np.mean(np.abs(np.asarray(iq_angles)), axis=0)


def incoherent_envelope(scan, sp: ScannerParams) -> np.ndarray:
    """Envolvente con TGC de la composición incoherente de ``scan`` (sin ruido electrónico)."""
    return compound_envelope(angle_images(scan, sp, scan.rf)) * _tgc_gain(scan, sp)[:, None]


def noisy_envelope(scan, sp: ScannerParams, rng: np.random.Generator) -> dict:
    """Envolvente con ruido electrónico de canal calibrado para que se vea en el fondo de la imagen.

    El ruido gaussiano de banda del transductor se añade a cada canal y pasa por el mismo formador
    de haz y la misma TGC que el eco. Como el DAS es lineal, se forma la imagen del ruido sola y se
    suma a la IQ del eco: ``|iq_eco + a·iq_ruido|·G(z)``. La amplitud ``a`` no se fija respecto al RF
    (antes: SNR frente al valor eficaz de todo el RF, dominado por la superficie del hueso, que
    dejaba el ruido decenas de dB bajo el rango dinámico y el 40-64 % de la imagen en el suelo,
    un atajo para una red), sino para que en el 10 % más profundo de la imagen el ruido quede
    ``noise_margin_db`` por encima del suelo del rango dinámico, como en un escáner con la ganancia
    ajustada. Devuelve ``envelope``, ``iq`` (sin TGC) y ``rf`` (por emisión) con el ruido,
    ``iq_noise`` (la parte de ruido de ``iq``: ``iq − iq_noise`` es el eco limpio, y como ``a`` es lineal
    en ``10^((−DR + margen − ganancia)/20)`` se puede volver a escalar sin repetir la simulación) y
    ``channel_snr_db``: la SNR de canal equivalente (dB, frente al valor eficaz de las muestras no
    nulas del RF) para los metadatos.

    Con ``sp.compound == "incoherent"`` la envolvente es la composición incoherente (``compound_envelope``) de las
    imágenes de cada ángulo, cada una con su ruido, y la calibración de ``a`` se hace sobre ella; se devuelven
    además ``iq_angles`` e ``iq_noise_angles`` (por ángulo, sin TGC). El ruido sorteado es el mismo en los dos modos.
    """
    from ..ultrasound.beamforming import bmode
    from ..ultrasound.fmc import band_noise

    img = scan.image
    dt = float(scan.t[1] - scan.t[0])
    noise = [band_noise(rf.shape, dt, sp.f0, sp.noise_bandwidth, rng) for rf in scan.rf]
    target = 10.0 ** ((-sp.dynamic_range_db + sp.noise_margin_db - sp.gain_db) / 20.0)
    live = np.concatenate([rf[rf != 0] for rf in scan.rf])
    rms = float(np.sqrt(np.mean(live ** 2))) if live.size else 0.0
    out = {}
    if sp.compound == "incoherent":
        gain = _tgc_gain(scan, sp)[:, None]
        echo, nk = angle_images(scan, sp, scan.rf), angle_images(scan, sp, noise)
        deep = (compound_envelope(nk) * gain)[-max(1, img.z.size // 10):]
        a = target * (compound_envelope(echo) * gain).max() / (np.sqrt(np.mean(deep ** 2)) + 1e-30)
        iq_k = echo + a * nk
        out.update(envelope=compound_envelope(iq_k) * gain, iq_angles=iq_k, iq_noise_angles=a * nk)
        iq, iq_noise = iq_k.sum(axis=0), a * nk.sum(axis=0)
    else:
        tgc = sp.tgc_db_per_cm if sp.tgc_db_per_cm is not None else 0.5 * sp.f0 / 1e6
        nimg = bmode(noise, list(scan.angles), scan.t, scan.array.element_x, scan.array.z, img.x, img.z,
                     c0=sp.bf_c0, t_peak=scan.array.pulse_peak_time, tgc_db_per_cm=tgc)
        gain = nimg.envelope / np.maximum(np.abs(nimg.iq), 1e-30)  # G(z), el mismo para el eco
        deep = nimg.envelope[-max(1, img.z.size // 10):]
        a = target * img.envelope.max() / (np.sqrt(np.mean(deep ** 2)) + 1e-30)
        iq, iq_noise = img.iq + a * nimg.iq, a * nimg.iq
        out.update(envelope=np.abs(iq) * gain)
    snr = float(20.0 * np.log10(rms / a)) if rms > 0 else float("inf")
    out.update(iq=iq, rf=[rf + a * n for rf, n in zip(scan.rf, noise)], iq_noise=iq_noise, channel_snr_db=snr)
    return out


#: Campos de ``ScannerParams`` que fijan la adquisición (la FDTD, el formador de haz, la composición y la forma del
#: ruido): ``reprocess_bmode`` sólo puede cambiar los demás. La TGC no está: es una ganancia por profundidad que se
#: aplica después del formador de haz, y el nivel del ruido se vuelve a calibrar con la nueva.
ACQUISITION_FIELDS = ("f0", "angles", "c0", "bf_c0", "fill", "depth_extra", "noise_bandwidth", "compound")


def reprocess_bmode(iq: np.ndarray, iq_noise: np.ndarray, depth: np.ndarray, old: ScannerParams | dict,
                    new: ScannerParams) -> np.ndarray:
    """Imagen en dB de una muestra guardada con ``save_raw`` para otro posprocesado y otro nivel de ruido.

    ``iq`` e ``iq_noise`` son los de la muestra (sin TGC; ``iq_noise`` es la parte de ruido), ``depth`` la
    profundidad de cada fila bajo la sonda (m) y ``old`` el ecógrafo con el que se generó. ``new`` debe tener la
    misma adquisición (``ACQUISITION_FIELDS``) y puede cambiar TGC, ganancia, rango dinámico, margen del ruido, curva
    y posprocesado. El ruido no se vuelve a sortear: se reescala con la misma calibración que ``noisy_envelope``
    (su nivel eficaz en el 10 % más profundo, ya con la TGC nueva, ``noise_margin_db`` por encima del suelo del
    rango dinámico respecto al máximo del eco limpio), que es lineal en la amplitud del ruido. Con la misma semilla,
    la imagen es la que daría el generador con ``new``. Así se comparan varios ecógrafos sobre las mismas anatomías
    sin repetir la simulación (``benchmarks/sim_vs_real.py``).

    Con composición incoherente (``compound="incoherent"``), ``iq`` e ``iq_noise`` son los de cada ángulo
    (``iq_angles`` e ``iq_noise_angles`` de la muestra, ``(n_ondas, nz, nx)``).
    """
    o = old if isinstance(old, dict) else old.to_dict()
    n = new.to_dict()
    for k in ACQUISITION_FIELDS:
        a, b = o.get(k, "coherent" if k == "compound" else None), n.get(k)
        numeric = not isinstance(a, str) and not isinstance(b, str)
        same = (np.allclose(a, b, rtol=1e-6) if numeric and a is not None and b is not None
                and np.size(a) == np.size(b) else a == b)
        if not same:
            raise ValueError(f"Adquisición distinta en '{k}': {a} frente a {b}")
    if o.get("noise_margin_db") is None or n.get("noise_margin_db") is None:
        raise ValueError("reprocess_bmode necesita ruido electrónico (noise_margin_db) en los dos ecógrafos")
    noise = np.asarray(iq_noise, complex)
    echo = np.asarray(iq, complex) - noise
    incoherent = new.compound == "incoherent"
    if incoherent and echo.ndim != 3:
        raise ValueError("Con composición incoherente hacen falta la IQ y el ruido de cada ángulo (n, nz, nx)")
    envelope = compound_envelope if incoherent else np.abs
    tgc = new.tgc_db_per_cm if new.tgc_db_per_cm is not None else 0.5 * new.f0 / 1e6
    gain = (10.0 ** (tgc * np.maximum(np.asarray(depth, float), 0.0) * 100.0 / 20.0))[:, None]
    deep = (envelope(noise) * gain)[-max(1, gain.shape[0] // 10):]
    target = 10.0 ** ((-new.dynamic_range_db + new.noise_margin_db - new.gain_db) / 20.0)
    a = target * (envelope(echo) * gain).max() / (np.sqrt(np.mean(deep ** 2)) + 1e-30)
    return postprocess_bmode(envelope(echo + a * noise) * gain, new)
