"""Equipo y simulaciones."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from ..analysis import resample_mask, resample_mask_apparent_depth
from ..core.gpu import gpu
from ..core.grid import Grid2D
from ..core.grid3d import Grid3D
from ..core.signals import gaussian_pulse, pulse_duration, ramped_sine
from ..em import (QuasiStaticSolver, reconstruct_difference, ring_electrodes, sensitivity_matrix, simulate_eit,
                  simulate_em_plane_wave, simulate_em_plane_wave_te)
from ..em import conebeam, montecarlo, optics, xray
from ..em.cone_scatter import ConeScatter
from ..em.fanbeam import FanGeometry
from ..em.fdtd_dispersive import BroadbandMaxwellTMSolver, wideband_pulse_params
from ..em.fdtd_te_dispersive import BroadbandMaxwellTESolver
from ..em.fdtd_tm import recommended_dx
from ..em.eit import reconstruct_greit
from ..em.fem import (fem_sensitivity, mesh_phantom, ring_arcs, simulate_fem, surface_arcs,
                      triangle_admittivity)
from ..em.quasistatic import surface_electrodes
from ..em.spectrum import column_layers, through_transmission_db
from ..em.xray_scatter import ScatterOptions
from ..materials.acoustic import ACOUSTIC
from ..materials.tissues import TISSUES, tissue_keys
from ..mri import SEQUENCES, Flow, Motion, adc_map, mri_scan, noncartesian
from ..mri import resolve as resolve_sequence
from ..particles._transport import HAS_NUMBA
from ..phantoms import Phantom
from ..phantoms.limb3d import Phantom3D
from ..thermal import ARRHENIUS_A, ARRHENIUS_E, BODY_TEMPERATURE, BOILING, CARBONIZATION, simulate_heating
from ..ultrasound import LinearArray, simulate_scan
from ..ultrasound.beamforming import BEAMFORMERS
from ..ultrasound.doppler import (BloodFlow, Pulse, flow_fraction, flow_medium, gate_spectrum, vector_velocity,
                                  velocity_map)
from ..ultrasound.elastic_fdtd import ElasticSolver, Receiver, Source
from ..ultrasound.safety import MECHANICAL_LIMIT, mechanical_index
from .bodies import MM, Body, Segment, outlines
from .context import Context, Estimate
from .errors import SceneError
from .registry import Child, Param, component
from .units import DECIBEL, FREQUENCY, LENGTH, NONE, POWER, PRESSURE, TEMPERATURE, TIME, VOLTAGE
from .values import Args, Curve, Family, Image, Movie, SceneObject, Volume
from .views import MAX_MOVIE_PIXELS, BodyView, Marker, Outline, View
from .volumes import Body3D, shown_masks

_HEAT = tuple(a - 3 * b for a, b in zip(POWER, LENGTH))  # potencia por unidad de volumen
C_SOFT = 1450.0  # velocidad de la grasa: la longitud de onda más corta de los tejidos blandos
NPML = 20  # celdas de la capa absorbente
BORDER = NPML + 3  # lo que se añade alrededor del cuerpo: la capa y un par de celdas para emitir
MOVIE_FRAMES = 80
#: Operaciones por segundo de cada método con un núcleo (se corrigen con lo que tarde la primera ejecución).
RATES = {"elastico": 9e7, "elastico_3d": 1.9e7, "maxwell": 1.5e8, "cuasiestatico": 2.2e7, "difusion": 2.5e7,
         "montecarlo": 6e4, "proyeccion": 6e7, "resonancia": 4e6, "termico": 6e7}
# Maxwell con el campo en el plano no tiene núcleo compilado: NumPy, un solo hilo (celdas por segundo)
NUMPY_RATES = {"maxwell_te": 7e7, "maxwell_te_banda": 3.2e7}
PYTHON_SLOWDOWN = 300.0  # lo que tarda de más sin Numba el transporte de partículas


def _threads() -> int:
    """Hilos que usarán los núcleos compilados (1 sin Numba)."""
    try:
        import numba
    except ImportError:
        return 1
    return numba.get_num_threads()


def _rate(name: str) -> float:
    # Los barridos de malla no escalan del todo con los hilos: la memoria los limita
    return RATES[name] * _threads() ** 0.7


def _param_error(message: str, param: str, hint: str | None = None) -> SceneError:
    return SceneError(message, param=param, hint=hint)


def _outlines_on(ph: Phantom, x: np.ndarray, z: np.ndarray, probe_z: float | None = None) -> tuple[Outline, ...]:
    """Contornos llevados a los píxeles de una imagen; con ``probe_z``, a la profundidad aparente de la ecografía."""
    hx, hz = 0.5e3 * (x[1] - x[0]), 0.5e3 * (z[1] - z[0])
    extent = (x[0] * 1e3 - hx, x[-1] * 1e3 + hx, z[0] * 1e3 - hz, z[-1] * 1e3 + hz)
    out = []
    for o in outlines(ph):
        mask = resample_mask(ph, o.mask, x, z) if probe_z is None else resample_mask_apparent_depth(
            ph, o.mask, x, z, probe_z)
        out.append(Outline(o.label, mask, extent, o.color))
    return tuple(out)


def _pad(ph: Phantom, n: int) -> Phantom:
    """Añade ``n`` celdas por cada lado prolongando el borde.

    Ahí va la capa que absorbe las ondas: así el cuerpo entero queda libre y las coordenadas de la escena valen en
    todo él.
    """
    g = ph.grid
    grid = Grid2D(g.nx + 2 * n, g.nz + 2 * n, g.dx, g.x0 - n * g.dx, g.z0 - n * g.dx)

    def extend(a):
        return None if a is None else np.pad(a, n, mode="edge")

    masks = {k: np.pad(m, n) for k, m in ph.masks.items()}
    return Phantom(grid, extend(ph.labels), masks, extend(ph.heterogeneity), ph.meta, extend(ph.porosity), ph.pore_fill)


def _inner(a: np.ndarray, n: int) -> np.ndarray:
    """Quita el borde de ``n`` celdas que añade ``_pad``."""
    return a[n:-n, n:-n]


def _movie_step(ph: Phantom) -> int:
    return max(int(np.ceil(max(ph.grid.shape) / MAX_MOVIE_PIXELS)), 1)


def _movie_data(ph: Phantom, frames: list[np.ndarray], times, n: int) -> dict:
    """Película sin el borde absorbente de ``n`` celdas, con los tejidos en gris (0..1) de fondo."""
    g, step = ph.grid, _movie_step(ph)
    rows, cols = np.arange(0, g.nz, step), np.arange(0, g.nx, step)
    rows, cols = (idx[(idx >= n) & (idx < size - n)] for idx, size in ((rows, g.nz), (cols, g.nx)))
    first = np.s_[rows[0] // step:rows[-1] // step + 1, cols[0] // step:cols[-1] // step + 1]
    lut = [np.dot([int(TISSUES[k].color[i:i + 2], 16) for i in (1, 3, 5)], (0.299, 0.587, 0.114)) / 255.0
           for k in tissue_keys()]
    half = step * g.dx / 2
    extent = tuple(1e3 * v for v in (g.x[cols[0]] - half, g.x[cols[-1]] + half, g.z[rows[0]] - half,
                                     g.z[rows[-1]] + half))
    return {"frames": np.stack([f[first] for f in frames]), "times": np.asarray(times), "extent": extent,
            "gray": np.array(lut)[ph.labels[np.ix_(rows, cols)]]}


def _crop(ph: Phantom, x0: float, x1: float, z1: float) -> Phantom:
    """Recorta el fantoma a ``[x0, x1]`` y desde arriba hasta ``z1`` (m)."""
    g = ph.grid
    i0, i1 = max(int(np.ceil((x0 - g.x0) / g.dx)), 0), min(int((x1 - g.x0) / g.dx) + 1, g.nx)
    j1 = min(int((z1 - g.z0) / g.dx) + 1, g.nz)
    cut = np.s_[:j1, i0:i1]
    grid = Grid2D(i1 - i0, j1, g.dx, g.x0 + i0 * g.dx, g.z0)
    return Phantom(grid, ph.labels[cut], {k: m[cut] for k, m in ph.masks.items()},
                   None if ph.heterogeneity is None else ph.heterogeneity[cut], ph.meta,
                   None if ph.porosity is None else ph.porosity[cut], ph.pore_fill)


class Simulation(SceneObject):
    """Base de las simulaciones: se calcula al construirla y guarda los datos en ``data`` (``None`` al comprobar)."""

    main = "imagen"  # propiedades que enseña «mostrar», separadas por espacios

    def __init__(self, type_: str, args: Args, ctx: Context, name: str | None):
        super().__init__(type_, args)
        self.name = name
        self.warn = ctx.warn
        self.body = self.find_body()
        self.prepare()
        self.data = ctx.simulate(self, self.estimate(), self.compute)

    def find_body(self) -> Body:
        return self.args["cuerpo"]

    def device(self) -> str:
        """Para la estimación: dónde se calcula, si no es en el procesador (con la opción «calculo»)."""
        return ", en la tarjeta gráfica" if self.args["calculo"] == "grafica" else ""

    def prepare(self) -> None:
        """Comprueba los parámetros y elige la malla."""

    def estimate(self) -> Estimate:
        raise NotImplementedError

    def compute(self, progress) -> dict:
        raise NotImplementedError

    @property
    def ready(self) -> bool:
        return self.data is not None

    def views(self) -> list:
        return [v for p in self.main.split() for v in self.get(p).views()]

    def equipment(self) -> list[Marker]:
        """Aparatos que se colocan sobre el cuerpo."""
        return []

    def setup_view(self) -> View:
        """El montaje: el cuerpo con los aparatos en su sitio. No hace falta haber simulado."""
        ph = self.body.phantom(self.body.view_dx)
        return BodyView(self.titled("montaje"), ph, tuple(outlines(ph)), tuple(self.equipment()))

    def titled(self, what: str) -> str:
        return f"{self.label}: {what}" if self.name else what[0].upper() + what[1:]

    def elastic_dx(self, f0: float, tissues: list[str] | None = None) -> float:
        """Celda para ondas mecánicas: 8 puntos por longitud de onda en tejido blando y 6 en la onda más lenta.

        El aire no cuenta: casi todo el sonido rebota en él y afinar la malla hasta su velocidad no aporta nada.
        """
        slowest = min(c for k in tissues or self.body.tissue_keys() if k != "air"
                      for c in (ACOUSTIC[k].c_p, ACOUSTIC[k].c_s) if c > 0)
        return min(C_SOFT / f0 / 8, slowest / f0 / 6)

    def dx_or(self, auto: float) -> float:
        """Celda (m): la de la simulación, la del cuerpo o la recomendada, en ese orden."""
        for fixed in (self.args["resolucion"], self.body.args["resolucion"]):
            if fixed:
                if fixed * MM > 1.5 * auto:
                    self.warn(f"con celdas de {fixed:.3g} mm el resultado de «{self.type}» será poco preciso: se "
                              f"recomiendan {auto / MM:.2g} mm")
                return fixed * MM
        return auto


_BODIES = ("cuerpo", "seccion")
_BODY = Param("cuerpo", "objeto", "lo que se examina", types=_BODIES, required=True)
_RESOLUTION = Param("resolucion", "cantidad", "tamaño de celda del cálculo", "mm", low=0.002, high=5.0,
                    auto="la que necesita la frecuencia", advanced=True)
_NOISE_SEED = Param("semilla_ruido", "entero", "otra semilla da otra realización del ruido", default=0, low=0,
                    advanced=True)
#: Dónde se calcula lo que también sabe hacer la tarjeta gráfica.
DEVICE = Param("calculo", "opcion", "en el procesador o en la tarjeta gráfica, que pide «pip install wavesim[gpu]»",
               default="procesador", options=("procesador", "grafica"), advanced=True)


def backend(args: Args) -> str:
    """El ``backend`` de los simuladores, comprobando que haya tarjeta si se ha pedido."""
    if args["calculo"] == "procesador":
        return "auto"
    try:
        gpu()
    except RuntimeError as e:
        raise _param_error(str(e), "calculo", "Quita «calculo» para usar el procesador.") from None
    return "gpu"


def _elastic_dt(dx: float, keys: list[str], f_nonlinear: float | None = None, dims: int = 2) -> float:
    """Paso temporal aproximado del solver elástico (el exacto depende del medio).

    ``f_nonlinear``: frecuencia emitida si la propagación es no lineal, que pide pasos más cortos.
    """
    dt = 0.9 * dx / (1.03 * max(ACOUSTIC[k].c_p for k in keys) * np.sqrt(dims) * (9 / 8 + 1 / 24))
    return min(dt, max(1.5 * np.pi * f_nonlinear * (dx / 1540.0) ** 2, dt / 3)) if f_nonlinear else dt


def _shock_ratio(keys: list[str], f0: float, pressure: float, length: float) -> float:
    """Distancia recorrida entre la de choque, en el tejido más no lineal y contando con la atenuación a ``f0``.

    Es la de una onda plana (sin apertura del haz ni foco): a partir de 1 la onda llega a tener frentes verticales,
    con más armónicos de los que caben en la malla.
    """
    worst = 0.0
    for m in (ACOUSTIC[k] for k in keys if k != "air" and ACOUSTIC[k].beta > 0):
        alpha = m.alpha_np_per_m(f0)
        effective = (1.0 - np.exp(-alpha * length)) / alpha if alpha > 0 else length
        worst = max(worst, m.beta * 2 * np.pi * f0 * pressure * effective / (m.density * m.c_p**3))
    return worst


_SHOCK = ("con esta presión y a esta distancia la onda puede llegar a formar frentes de choque, que la malla no "
          "resuelve: los armónicos altos saldrán mal. Baja la presión o la frecuencia")
_PROFILES = {"parabolico": "poiseuille", "tapon": "tapon"}
#: Potencia por debajo de la cual no se pinta color ni cuenta para el espectro (dB bajo el máximo), como el umbral de
#: color de un ecógrafo.
DOPPLER_FLOOR = 30.0


def _shot_progress(progress, shot: int, total: int):
    """Reparte la barra de progreso entre las emisiones de la tanda, para que no vuelva a empezar en cada una."""
    if not progress or total == 1:
        return progress
    if callable(progress):
        return lambda frac: progress((shot + frac) / total)
    return progress if shot == 0 else False


def _elastic_estimate(cells: int, steps: int, shots: int, detail: str) -> Estimate:
    # Campos, memorias, coeficientes y medida del calor: entre 70 y 80 matrices de 4 bytes por celda (medido)
    return Estimate(float(cells) * steps * shots, _rate("elastico"), cells * 75 * 4 / 1e6, detail)


def _movie(d: dict, label: str, name: str) -> Movie:
    return Movie(d["frames"], d["times"], d["extent"], d["gray"], label, name)


# --------------------------------------------------------------------------
# Equipo
# --------------------------------------------------------------------------
@component("sonda", "Equipo", "Sonda lineal de ecografía.", [
    Param("frecuencia", "cantidad", "frecuencia central", "MHz", default=5.0, low=0.05, high=30.0),
    Param("elementos", "entero", "número de elementos", low=2, high=1024, auto="los que quepan en el cuerpo"),
    Param("paso", "cantidad", "distancia entre elementos", "mm", low=0.01, high=10.0, auto="media longitud de onda"),
    Param("ancho_elemento", "cantidad", "anchura de cada elemento", "mm", low=0.005, high=10.0,
          auto="el 85 % del paso", advanced=True),
    Param("ancho_banda", "cantidad", "ancho de banda a -6 dB respecto a la frecuencia central", "%", default=60.0,
          low=5.0, high=150.0),
    Param("posicion", "cantidad", "coordenada x del centro de la sonda", "mm", default=0.0),
], example="sonda lineal { frecuencia: 7.5 MHz, elementos: 128, paso: 0.2 mm }")
def _build_probe(args: Args, ctx, name):
    return SceneObject("sonda", args)


@component("emisor", "Equipo", "Fuente de ondas mecánicas para la simulación «onda».", [
    Param("posicion", "punto", "centro del emisor [x, z]", "mm", required=True),
    Param("frecuencia", "cantidad", "frecuencia central", "MHz", default=1.0, low=0.01, high=30.0),
    Param("ancho", "cantidad", "longitud del emisor; 0 es un punto", "mm", default=0.0, low=0.0, high=500.0),
    Param("orientacion", "opcion", "cómo está colocado", default="horizontal", options=("horizontal", "vertical")),
    Param("tipo", "opcion", "qué aplica sobre el medio: presión o una fuerza en x o en z", default="presion",
          options=("presion", "fuerza_x", "fuerza_z")),
    Param("senal", "opcion", "pulso corto o seno continuo", default="pulso", options=("pulso", "continua")),
    Param("ancho_banda", "cantidad", "ancho de banda del pulso a -6 dB", "%", default=60.0, low=5.0, high=150.0),
    Param("angulo", "cantidad", "inclina el haz respecto a la perpendicular al emisor", "grados", default=0.0,
          low=-80.0, high=80.0),
    Param("foco", "punto", "punto [x, z] en el que se concentra el haz", "mm", auto="sin enfocar"),
    Param("retardo", "cantidad", "cuánto tarda en empezar", "us", default=0.0, low=0.0),
    Param("amplitud", "cantidad", "presión emitida; todo el campo escala con ella, salvo en una onda «no_lineal»",
          "kPa", default=1.0),
], example="emisor plano { posicion: [0, 2] mm, ancho: 20 mm, frecuencia: 2 MHz }")
def _build_emitter(args: Args, ctx, name):
    if args["foco"] is not None and args["angulo"]:
        raise _param_error("un emisor se enfoca o se inclina, no las dos cosas", "foco")
    if args["ancho"] == 0 and (args["foco"] is not None or args["angulo"]):
        raise _param_error("un emisor puntual no se puede enfocar ni inclinar", "ancho", "Dale un «ancho».")
    return SceneObject("emisor", args)


@component("receptor", "Equipo", "Punto o tramo que registra la señal en la simulación «onda».", [
    Param("posicion", "punto", "centro del receptor [x, z]", "mm", required=True),
    Param("ancho", "cantidad", "longitud sobre la que se promedia; 0 es un punto", "mm", default=0.0, low=0.0,
          high=500.0),
    Param("orientacion", "opcion", "cómo está colocado", default="horizontal", options=("horizontal", "vertical")),
    Param("mide", "opcion", "qué registra", default="presion", options=("presion", "velocidad_x", "velocidad_z")),
], example="receptor detras { posicion: [0, 35] mm, ancho: 5 mm }")
def _build_receiver(args: Args, ctx, name):
    return SceneObject("receptor", args)


@component("tubo", "Equipo", "Tubo de rayos X con ánodo de wolframio.", [
    Param("tension", "cantidad", "tensión de pico", "kV", low=20.0, high=150.0,
          auto="60 kV en radiografía, 120 kV en TAC"),
    Param("filtro_aluminio", "cantidad", "filtración de aluminio", "mm", low=0.0, high=50.0,
          auto="2.5 mm en radiografía, 6 mm en TAC"),
    Param("filtro_cobre", "cantidad", "filtración adicional de cobre", "mm", default=0.0, low=0.0, high=5.0,
          advanced=True),
    Param("energia", "cantidad", "haz de una sola energía, en lugar del espectro del tubo", "keV", low=10.0,
          high=1000.0, auto="el espectro del tubo", advanced=True),
], example="tubo blando { tension: 45 kV, filtro_aluminio: 2 mm }")
def _build_tube(args: Args, ctx, name):
    return SceneObject("tubo", args)


@component("electrodos", "Equipo", "Electrodos sobre la piel para medir impedancia.", [
    Param("numero", "entero", "cuántos hay, repartidos por igual", default=16, low=4, high=64),
    Param("ancho", "cantidad", "anchura de cada uno", "mm", default=8.0, low=0.5, high=100.0),
    Param("corriente", "cantidad", "corriente inyectada por metro de extremidad", "mA", default=1.0, low=0.0),
    Param("contacto", "cantidad", "impedancia de contacto con la piel", "ohm·m2", low=0.0, high=10.0,
          auto="contacto ideal", advanced=True),
], example="electrodos corona { numero: 32, ancho: 5 mm }")
def _build_electrodes(args: Args, ctx, name):
    return SceneObject("electrodos", args)


# --------------------------------------------------------------------------
# Ecografía
# --------------------------------------------------------------------------
_MODES = {"plana": "plane", "focalizada": "focused", "sintetica": "sta"}
#: Ángulos (grados) de las dos ondas planas del Doppler vectorial si no se dan.
VECTOR_ANGLES = (-15.0, 15.0)


class Ultrasound(Simulation):
    def prepare(self) -> None:
        self.backend = backend(self.args)
        probe = self.args["sonda"]
        p = probe.args if probe is not None else None
        self.f0 = (self.args["frecuencia"] or (p["frecuencia"] if p else 5.0)) * 1e6
        self.harmonic = self.args["armonico"]
        if self.args.given("presion") and not self.harmonic:
            raise _param_error("la presión sólo cuenta en la imagen armónica: sin ella la propagación es lineal y la "
                               "imagen no depende de lo fuerte que se emita", "presion", "Pon «armonico: verdadero».")
        self.pressure = (self.args["presion"] or 1000.0) * 1e3 if self.harmonic else 1e5
        f_rx = 2 * self.f0 if self.harmonic else self.f0  # la frecuencia que se escucha
        self.dx = self.dx_or(self.elastic_dx(f_rx))
        w, d = self.body.size
        x0, z0 = self.body.origin
        self.pitch = p["paso"] * MM if p and p["paso"] else 1540.0 / f_rx / 2
        self.width = p["ancho_elemento"] * MM if p and p["ancho_elemento"] else None
        self.center = p["posicion"] * MM if p else 0.0
        self.bandwidth = p["ancho_banda"] / 100 if p else 0.6
        n = p["elementos"] if p else None
        # En un corte transversal basta la parte que queda bajo la sonda
        span = min(w, n * self.pitch / 0.85 if n else 40e-3) if self.body.cross else w
        self.x_range = (self.center - span / 2, self.center + span / 2) if self.body.cross else (x0, x0 + w)
        usable = 2 * min(self.center - self.x_range[0], self.x_range[1] - self.center)
        self.n = n or max(int(0.85 * usable / self.pitch), 8)
        if self.n * self.pitch > usable:
            raise _param_error(f"la sonda mide {self.n * self.pitch * 1e3:.3g} mm y no cabe: en su posición el cuerpo "
                               f"deja {max(usable, 0) * 1e3:.3g} mm", "sonda",
                               "Usa menos elementos, un paso menor o un cuerpo más ancho.")
        self.probe_z = z0 + self.dx
        depth = self.args["profundidad"]
        if depth is not None:
            bottom = z0 + depth * MM
        else:
            bottom = self.body.deepest_echo()
        self.bottom = min(bottom, z0 + d)
        if self.bottom <= self.probe_z + 2 * MM:
            raise _param_error("la profundidad es demasiado pequeña", "profundidad")
        if self.harmonic and _shock_ratio(self.body.tissue_keys(), self.f0, self.pressure,
                                          self.bottom - self.probe_z) > 1:
            self.warn(_SHOCK)
        self.angles = self.args["angulos"]
        if self.args["vectorial"] and not self.args.given("angulos"):
            self.angles = VECTOR_ANGLES
        self.mode = _MODES[self.args["emision"]]
        if self.mode != "plane" and self.args.given("angulos"):
            raise _param_error("los ángulos son para la emisión plana", "angulos")
        if self.mode != "focused" and self.args.given("foco"):
            raise _param_error("el foco es para la emisión focalizada", "foco", "Pon «emision: focalizada».")
        self._prepare_flow()

    def _prepare_flow(self) -> None:
        """La sangre en movimiento del Doppler: dirección, tanda y aviso si se pasa de Nyquist."""
        a = self.args
        self.prf = a["prf"] * 1e3
        self.shots = a["emisiones"]
        self.vector = a["vectorial"]
        self.phase = a["fase_latido"] / 100
        if a["flujo"] is None:
            self.flow = None
            for key in ("angulo_flujo", "perfil_flujo", "prf", "emisiones", "filtro_pared", "pulso", "fase_latido",
                        "indice_resistencia", "vectorial"):
                if a.given(key):
                    raise _param_error("eso es del Doppler, y aquí la sangre está quieta", key,
                                       "Añade «flujo: 0.3 m/s».")
            return
        if a["pulso"] is None:
            for key in ("fase_latido", "indice_resistencia"):
                if a.given(key):
                    raise _param_error("eso es del latido, y aquí la sangre corre siempre igual", key,
                                       "Añade «pulso: 1.2 Hz».")
        if self.harmonic:
            raise _param_error("el Doppler de este simulador escucha la frecuencia que emite", "flujo",
                               "Quita «armonico».")
        if self.mode != "plane":
            raise _param_error(f"la tanda Doppler son {self.shots} emisiones, y con «{a['emision']}» haría falta una "
                               "tanda por línea", "flujo", "Pon «emision: plana».")
        if self.vector and len(set(self.angles)) < 2:
            raise _param_error("el Doppler vectorial necesita dos ángulos distintos o más", "angulos",
                               "Pon, por ejemplo, «angulos: [-15, 15] grados».")
        if not self.vector and len(self.angles) > 1:
            raise _param_error("la tanda Doppler compone un solo ángulo", "angulos",
                               "Deja un ángulo solo o pon «vectorial: verdadero».")
        angle = np.radians(a["angulo_flujo"])
        way = (float(np.sin(angle)), -float(np.cos(angle)))  # 0 grados: de frente a la sonda, o sea hacia -z
        pulse = Pulse.arterial(a["pulso"], a["indice_resistencia"]) if a["pulso"] is not None else None
        self.flow = BloodFlow(a["flujo"], way, profile=_PROFILES[a["perfil_flujo"]], pulse=pulse)
        speed = self.flow.speed_at(self.phase)
        # lo que se envuelve es la velocidad que mide cada onda plana: la componente a lo largo de su bisectriz
        angles = np.radians(self.angles) if self.vector else np.zeros(1)
        along = np.abs(0.5 * speed * (np.sin(angle) * np.sin(angles) * -1 + np.cos(angle) * (1 + np.cos(angles))))
        axial = float(along.max())
        limit = self.flow.nyquist(self.f0, self.prf)
        if axial > limit:
            self.warn(f"la sangre va a {axial:.2g} m/s a lo largo del haz y a esta frecuencia con esta prf sólo se "
                      f"distinguen {limit:.2g} m/s: el color dará la vuelta. Sube «prf» o baja «frecuencia»")

    def estimate(self) -> Estimate:
        cells = int((self.x_range[1] - self.x_range[0]) / self.dx + 2 * BORDER) * int(
            (self.bottom - self.body.origin[1]) / self.dx + 2 * BORDER)
        steps = self._steps(self.body.tissue_keys())
        shots = {"plane": len(self.angles), "focused": -(-self.n // self.args["salto"]),
                 "sta": -(-self.n // self.args["salto"])}[self.mode] * (2 if self.harmonic else 1)
        if self.flow is not None:
            shots *= self.shots
        return _elastic_estimate(cells, steps, shots, f"{self.f0 / 1e6:.3g} MHz, {self.n} elementos, {shots} "
                                                      f"emisión(es), {cells / 1e6:.2g} millones de celdas"
                                                      f"{self.device()}")

    def equipment(self) -> list[Marker]:
        half, z = 0.5e3 * self.n * self.pitch, self.probe_z * 1e3
        return [Marker("sonda", [(self.center * 1e3 - half, z), (self.center * 1e3 + half, z)])]

    def _duration(self) -> float:
        """Tiempo aproximado de cada emisión (s): el pulso y la ida y vuelta al elemento más lejano."""
        depth, aperture = self.bottom - self.probe_z, self.n * self.pitch
        back = np.hypot(depth, aperture) if self.mode == "plane" else 1.12 * depth
        tilt = aperture * np.sin(np.radians(max(map(abs, self.angles), default=0.0))) / 1540.0
        return pulse_duration(self.f0, self.bandwidth) + tilt + (depth + back) / 1400.0

    def _steps(self, keys: list[str]) -> int:
        return int(self._duration() / _elastic_dt(self.dx, keys, self.f0 if self.harmonic else None))

    def phantom(self) -> Phantom:
        return _pad(_crop(self.body.phantom(self.dx, self.warn), *self.x_range, self.bottom), BORDER)

    def compute(self, progress) -> dict:
        ph = self.phantom()
        g = ph.grid
        array = LinearArray(self.n, self.pitch, self.width, z=self.probe_z, x_center=self.center - g.dx / 2,
                            f0=self.f0, bandwidth=self.bandwidth, amplitude=self.pressure)
        a = self.args
        steps = self._steps(ph.present_tissues())
        if self.flow is not None and "blood" not in ph.present_tissues():
            raise _param_error("en lo que se ve no hay ningún vaso, así que no hay sangre que corra", "flujo",
                               "Sube «profundidad», mueve la sonda con «posicion» o usa otra anatomía.")
        shots = self.shots if self.flow is not None else 1
        # Con el Doppler vectorial cada emisión de la tanda es una onda plana por ángulo
        tilts = [(angle,) for angle in self.angles] if self.vector else [self.angles or (0.0,)]
        fraction = flow_fraction(ph, self.flow) if self.flow is not None else None
        frames, scan = [[] for _ in tilts], None
        for k in range(shots):
            # La primera emisión es la del modo B, con la sangre todavía sin mover
            medium = flow_medium(ph, self.f0, self.flow, k / self.prf, fraction, self.phase,
                                 anisotropic_bone=a["hueso_anisotropo"]) if self.flow is not None else None
            for n, tilt in enumerate(tilts):
                shot = simulate_scan(
                    ph, self.f0, self.mode, array, angles=tilt,
                    focus_depth=self.body.origin[1] + a["foco"] * MM if a["foco"] else None, line_step=a["salto"],
                    sta_step=a["salto"], max_depth=self.bottom, npml=NPML, medium=medium,
                    snapshot_every=max(int(steps / MOVIE_FRAMES), 1) if k == n == 0 else None,
                    snapshot_decimate=_movie_step(ph), tgc_db_per_cm=a["ganancia"],
                    anisotropic_bone=a["hueso_anisotropo"], beamformer=a["formador"], noise_db=a["ruido"],
                    rng=np.random.default_rng(a["semilla_ruido"]), harmonic=self.harmonic, backend=self.backend,
                    progress=_shot_progress(progress, k * len(tilts) + n, shots * len(tilts)))
                scan = scan or shot
                frames[n].append(shot.image.iq)
        im = scan.image
        return {**_movie_data(ph, scan.snapshots, scan.snapshot_times, BORDER),
                "envelope": im.envelope, "x": im.x, "z": im.z, "rf": scan.rf[0], "t": scan.t,
                "peak": _inner(scan.peak_pressure, BORDER), "gx": g.x[BORDER:-BORDER], "gz": g.z[BORDER:-BORDER],
                "outlines": _outlines_on(ph, im.x, im.z, self.probe_z), "real_outlines": outlines(ph),
                **self._doppler(frames, im)}

    def _doppler(self, frames: list, im) -> dict:
        """Velocidad, potencia y espectro de la tanda, si hay flujo."""
        if self.flow is None:
            return {}
        order = self.args["filtro_pared"]
        if self.vector:
            maps = [velocity_map(np.array(f), self.f0, self.prf, im.x, im.z, order=order) for f in frames]
            lateral, axial = vector_velocity(np.array([m.velocity for m in maps]), self.angles)
            power = np.mean([m.power for m in maps], axis=0)
            seen = power >= power.max() * 10 ** (-DOPPLER_FLOOR / 10)
            return {"velocity": np.where(seen, axial, 0.0), "lateral": np.where(seen, lateral, 0.0),
                    "flow_power": power, "nyquist": maps[0].nyquist}
        dop = velocity_map(np.array(frames[0]), self.f0, self.prf, im.x, im.z, order=order, keep_frames=True)
        gate = dop.power >= dop.power.max() * 10 ** (-DOPPLER_FLOOR / 10)
        speeds, spectrum = gate_spectrum(dop, gate)
        return {"velocity": dop.coloured(DOPPLER_FLOOR, 0.0), "flow_power": dop.power, "nyquist": dop.nyquist,
                "speeds": speeds, "spectrum": spectrum}

    def prop_imagen(self) -> Image:
        d, r = self.data, self.args["rango"]
        env = d["envelope"] / (d["envelope"].max() + 1e-300)
        db = 20 * np.log10(np.maximum(env, 10 ** (-r / 20)))
        name = self.titled("ecografía armónica" if self.harmonic else "ecografía en modo B")
        return Image(db, d["x"], d["z"], "amplitud [dB]", name=name, vmin=-r, vmax=0.0, outlines=d["outlines"],
                     apparent_depth=True)

    def prop_amplitud(self) -> Image:
        d = self.data
        return Image(d["envelope"], d["x"], d["z"], "amplitud (sin normalizar)", name=self.titled("amplitud del eco"),
                     outlines=d["outlines"], apparent_depth=True)

    def _flow_data(self) -> dict:
        if self.flow is None:
            raise SceneError("el Doppler necesita sangre en movimiento", hint="Añade «flujo: 0.3 m/s».")
        return self.data

    def prop_velocidad(self) -> Image:
        """Doppler color: la velocidad hacia la sonda donde hay eco que se mueve."""
        d = self._flow_data()
        limit = d["nyquist"]
        return Image(d["velocity"], d["x"], d["z"], "velocidad hacia la sonda [m/s]",
                     name=self.titled("Doppler color"), cmap="campo", vmin=-limit, vmax=limit,
                     outlines=d["outlines"], apparent_depth=True)

    def _vector_data(self) -> dict:
        d = self._flow_data()
        if not self.vector:
            raise SceneError("eso es del Doppler vectorial", hint="Añade «vectorial: verdadero».")
        return d

    def prop_velocidad_lateral(self) -> Image:
        """Doppler vectorial: la componente de la velocidad a lo ancho de la imagen, positiva hacia +x."""
        d = self._vector_data()
        limit = d["nyquist"]
        return Image(d["lateral"], d["x"], d["z"], "velocidad lateral [m/s]", name=self.titled("Doppler lateral"),
                     cmap="campo", vmin=-limit, vmax=limit, outlines=d["outlines"], apparent_depth=True)

    def prop_velocidad_total(self) -> Image:
        """Doppler vectorial: el módulo de la velocidad, sin importar hacia dónde va."""
        d = self._vector_data()
        return Image(np.hypot(d["velocity"], d["lateral"]), d["x"], d["z"], "velocidad total [m/s]",
                     name=self.titled("Doppler vectorial"), cmap="calor", vmin=0.0, vmax=d["nyquist"],
                     outlines=d["outlines"], apparent_depth=True)

    def prop_direccion_flujo(self) -> Image:
        """Doppler vectorial: el ángulo de la sangre con el haz, como «angulo_flujo»: 0 de frente a la sonda."""
        d = self._vector_data()
        seen = (d["velocity"] != 0) | (d["lateral"] != 0)
        angle = np.where(seen, np.degrees(np.arctan2(d["lateral"], d["velocity"])), np.nan)
        return Image(angle, d["x"], d["z"], "ángulo del flujo [°]", name=self.titled("dirección del flujo"),
                     cmap="campo", vmin=-180.0, vmax=180.0, outlines=d["outlines"], apparent_depth=True)

    def prop_latido(self) -> Curve:
        """La forma del latido: la velocidad del eje del vaso a lo largo del ciclo, con la fase de la tanda."""
        if self.flow is None or self.flow.pulse is None:
            raise SceneError("el flujo no lleva latido", hint="Añade «flujo: 0.5 m/s» y «pulso: 1.2 Hz».")
        pulse = self.flow.pulse
        phase = np.linspace(0.0, 1.0, 200)
        return Curve(phase / pulse.rate, self.flow.speed * pulse.speed(phase), TIME, tuple(a - b for a, b in zip(
            LENGTH, TIME)), "tiempo", "velocidad del eje [m/s]", self.titled("latido"))

    def prop_potencia_flujo(self) -> Image:
        """Doppler potencia: cuánto eco en movimiento hay, sin su velocidad."""
        d = self._flow_data()
        power = d["flow_power"]
        db = 10 * np.log10(np.maximum(power / (power.max() + 1e-300), 10 ** (-DOPPLER_FLOOR / 10)))
        return Image(db, d["x"], d["z"], "potencia del flujo [dB]", name=self.titled("Doppler potencia"), cmap="calor",
                     vmin=-DOPPLER_FLOOR, vmax=0.0, outlines=d["outlines"], apparent_depth=True)

    def prop_espectro(self) -> Curve:
        """Doppler espectral de todo lo que lleva color: cuánta señal hay a cada velocidad."""
        d = self._flow_data()
        if self.vector:
            raise SceneError("el espectro es de un solo ángulo, y el vectorial usa varios",
                             hint="Mira «velocidad», «velocidad_lateral» y «velocidad_total».")
        power = d["spectrum"] / (d["spectrum"].max() + 1e-300)
        return Curve(d["speeds"], power, NONE, NONE, "velocidad hacia la sonda [m/s]", "potencia",
                     self.titled("espectro Doppler"))

    def prop_pelicula(self) -> Movie:
        return _movie(self.data, "presión", self.titled("propagación del pulso"))

    def prop_presion_maxima(self) -> Image:
        d = self.data
        db = 20 * np.log10(np.maximum(d["peak"] / d["peak"].max(), 1e-3))
        return Image(db, d["gx"], d["gz"], "presión máxima [dB]", name=self.titled("presión máxima"), cmap="calor",
                     outlines=d["real_outlines"])

    def prop_senales(self) -> list:
        d = self.data
        return [Curve(d["t"], rf, TIME, NONE, "tiempo", "señal", f"elemento {k + 1}") for k, rf in enumerate(d["rf"])]


@component("ecografia", "Simulaciones", "Ecografía en modo B con propagación elástica completa.", [
    _BODY,
    Param("sonda", "objeto", "la sonda", types=("sonda",), auto="lineal, tan ancha como quepa"),
    Param("frecuencia", "cantidad", "frecuencia central; manda sobre la de la sonda", "MHz", low=0.05, high=30.0,
          auto="la de la sonda o 5 MHz"),
    Param("emision", "opcion", "ondas planas (rápida), haz focalizado línea a línea (como un ecógrafo clásico) o "
          "apertura sintética (la más nítida y la más lenta)", default="plana", options=tuple(_MODES)),
    Param("angulos", "cantidad", "inclinaciones de las ondas planas que se suman", "grados", default=(0.0,),
          many=True, low=-45.0, high=45.0),
    Param("foco", "cantidad", "profundidad del foco de emisión", "mm", low=0.5, auto="el centro de la imagen"),
    Param("salto", "entero", "emite uno de cada tantos elementos (focalizada y sintética)", default=2, low=1,
          high=64, advanced=True),
    Param("profundidad", "cantidad", "hasta dónde se ve", "mm", low=3.0, high=300.0,
          auto="8 mm bajo la pared del hueso"),
    Param("formador", "opcion", "cómo se combinan los canales: das (retardar y sumar), cf (coherencia), dmas "
          "(retardar, multiplicar y sumar) o slsc (coherencia espacial)", default="das", options=BEAMFORMERS,
          advanced=True),
    Param("rango", "cantidad", "rango dinámico de la imagen", "dB", default=60.0, low=10.0, high=120.0),
    Param("ganancia", "cantidad", "compensación de la atenuación con la profundidad", "dB/cm", low=0.0, high=20.0,
          auto="0.5 dB/cm por MHz", advanced=True),
    Param("ruido", "cantidad", "ruido electrónico respecto al pulso emitido", "dB", low=-200.0, high=0.0,
          auto="sin ruido"),
    Param("armonico", "logico", "imagen armónica: se emite a la frecuencia dada y se escucha al doble, donde sólo está "
          "lo que genera el propio tejido (cuesta unas 30 veces más)", default=False),
    Param("presion", "cantidad", "presión que emite cada elemento, para la imagen armónica", "kPa", low=1.0,
          high=5000.0, auto="1000 kPa", advanced=True),
    Param("hueso_anisotropo", "logico", "el sonido va más deprisa a lo largo del hueso", default=False,
          advanced=True),
    Param("flujo", "cantidad", "velocidad de la sangre en el eje del vaso, que saca además el Doppler; con el perfil "
          "parabólico es la del centro", "m/s", low=0.001, high=10.0, auto="la sangre quieta, sólo modo B"),
    Param("angulo_flujo", "cantidad", "ángulo entre el haz y la sangre: 0 es de frente a la sonda y 180 de espaldas",
          "grados", default=60.0, low=0.0, high=180.0),
    Param("perfil_flujo", "opcion", "parabólico, el de un tubo largo, o tapón, toda la sección a la misma velocidad",
          default="parabolico", options=tuple(_PROFILES)),
    Param("prf", "cantidad", "emisiones por segundo de la tanda Doppler, que marca la velocidad máxima que se "
          "distingue", "kHz", default=4.0, low=0.1, high=50.0),
    Param("emisiones", "entero", "cuántas emisiones tiene la tanda Doppler: cada una es una simulación", default=12,
          low=4, high=64),
    Param("filtro_pared", "entero", "grado del polinomio que se le quita a la tanda para borrar lo que no se mueve",
          default=1, low=0, high=3, advanced=True),
    Param("pulso", "cantidad", "frecuencia del latido: la sangre corre a «flujo» sólo en el pico del latido y más "
          "despacio el resto del ciclo (forma típica, no medida)", "Hz", low=0.2, high=5.0,
          auto="la sangre corre siempre a «flujo»"),
    Param("fase_latido", "cantidad", "punto del latido en que empieza la tanda: 0 es el arranque de la subida y 12 "
          "el pico", "%", default=0.0, low=0.0, high=100.0),
    Param("indice_resistencia", "cantidad", "(pico − fin de diástole) / pico del latido; la carótida común sana da "
          "de 0.56 a 0.75 según el estudio", default=0.7, low=0.0, high=0.95, advanced=True),
    Param("vectorial", "logico", "Doppler vectorial: una onda plana por ángulo en cada emisión de la tanda, y las dos "
          "componentes de la velocidad en vez de sólo la axial (cuesta tantas veces más como ángulos haya)",
          default=False),
    _RESOLUTION, _NOISE_SEED, DEVICE,
], example="ecografia eco { cuerpo: pierna, frecuencia: 5 MHz, angulos: [-8, 0, 8] grados }", properties={
    "imagen": "imagen en modo B (dB)", "amplitud": "amplitud del eco sin comprimir",
    "velocidad": "Doppler color: velocidad hacia la sonda (necesita «flujo»)",
    "potencia_flujo": "Doppler potencia: cuánto eco se mueve (necesita «flujo»)",
    "espectro": "Doppler espectral de lo que lleva color (necesita «flujo»)",
    "velocidad_lateral": "Doppler vectorial: velocidad a lo ancho de la imagen (necesita «vectorial»)",
    "velocidad_total": "Doppler vectorial: módulo de la velocidad (necesita «vectorial»)",
    "direccion_flujo": "Doppler vectorial: ángulo del flujo con el haz (necesita «vectorial»)",
    "latido": "forma del latido: velocidad del eje del vaso en el ciclo (necesita «pulso»)",
    "pelicula": "el pulso propagándose (primera emisión)", "presion_maxima": "presión máxima en cada punto",
    "senales": "señal que recibe cada elemento en la primera emisión"},
    notes="Resuelve las ondas longitudinales y transversales, con atenuación, dentro de un corte: el haz no se abre "
          "ni se enfoca fuera del plano. Con «armonico» la propagación es no lineal: cada emisión se repite con el "
          "pulso invertido y al sumar los ecos se anula la frecuencia emitida. Con «flujo» el moteado de la sangre "
          "corre entre las emisiones de la tanda y la fase de los ecos da la velocidad, como en un ecógrafo: por "
          "encima de «prf» / 4 por la longitud de onda el color da la vuelta. Con «pulso» la sangre sigue la forma de "
          "un latido y la tanda, que dura milisegundos, se toma en la «fase_latido» que se pida: para ver todo el "
          "ciclo hay que repetir la escena en varias fases. Con «vectorial» cada emisión se hace con dos o más ondas "
          "planas inclinadas y sus velocidades axiales dan las dos componentes por mínimos cuadrados; el modo B es "
          "el de la primera onda, sin componer.")
def _build_ultrasound(args: Args, ctx, name):
    return Ultrasound("ecografia", args, ctx, name)


# --------------------------------------------------------------------------
# Onda mecánica libre
# --------------------------------------------------------------------------
_FIELDS = {"presion": ("p", "presión"), "velocidad_x": ("vx", "velocidad en x"),
           "velocidad_z": ("vz", "velocidad en z"), "velocidad": ("vmag", "módulo de la velocidad")}


class Wave(Simulation):
    main = "pelicula senales"

    def prepare(self) -> None:
        self.backend = backend(self.args)
        self.emitters, self.sensors = self.args.of_type("emisor"), self.args.of_type("receptor")
        if not self.emitters:
            raise SceneError("«onda» necesita al menos un emisor",
                             hint="Añade dentro: emisor { posicion: [0, 2] mm, frecuencia: 1 MHz }")
        freqs = [e.args["frecuencia"] * 1e6 for e in self.emitters]
        self.f_max, self.f_min = max(freqs), min(freqs)
        self.nonlinear = self.args["no_lineal"]
        keys = self.body.tissue_keys()
        self.dx = self.dx_or(self.elastic_dx((2 if self.nonlinear else 1) * self.f_max))
        w, d = self.body.size
        x0, z0 = self.body.origin
        for obj in self.emitters + self.sensors:
            x, z = (v * MM for v in obj.args["posicion"])
            if not (x0 <= x <= x0 + w and z0 <= z <= z0 + d):
                raise SceneError(f"«{obj.label}» está fuera del cuerpo", obj.span,
                                 f"x puede ir de {x0 * 1e3:.3g} a {(x0 + w) * 1e3:.3g} mm y z de {z0 * 1e3:.3g} a "
                                 f"{(z0 + d) * 1e3:.3g} mm.")
        pulse = max(e.args["retardo"] * 1e-6 + pulse_duration(f, e.args["ancho_banda"] / 100)
                    for e, f in zip(self.emitters, freqs))
        self.duration = self.args["duracion"] * 1e-6 if self.args["duracion"] else pulse + 1.2 * np.hypot(
            w / 2, d) / 1500.0
        #: con todos los emisores en onda continua el calor es una potencia, y si no, la energía de un disparo
        self.continuous = all(e.args["senal"] == "continua" for e in self.emitters)
        self.pulse = pulse
        self.steps = int(np.ceil(self.duration / _elastic_dt(self.dx, keys, self.f_max if self.nonlinear else None)))
        if self.nonlinear:
            pressure = max(e.args["amplitud"] for e in self.emitters)
            if pressure < 50:
                self.warn(f"con {pressure:.3g} kPa apenas hay efectos no lineales: un ecógrafo emite unos 1000 kPa "
                          "(parámetro «amplitud» del emisor)")
            if _shock_ratio(keys, self.f_max, pressure * 1e3, max(w, d)) > 1:
                self.warn(_SHOCK)

    def estimate(self) -> Estimate:
        cells = self.body.cells(self.dx, BORDER)
        return _elastic_estimate(cells, self.steps, 1, f"{self.f_max / 1e6:.3g} MHz, {self.duration * 1e6:.3g} µs, "
                                                       f"{cells / 1e6:.2g} millones de celdas{self.device()}")

    def equipment(self) -> list[Marker]:
        out = []
        for obj in self.emitters + self.sensors:
            (x, z), half = obj.args["posicion"], obj.args["ancho"] / 2
            along = (half, 0.0) if obj.args["orientacion"] == "horizontal" else (0.0, half)
            ends = [(x - along[0], z - along[1]), (x + along[0], z + along[1])] if half else [(x, z)]
            out.append(Marker(obj.label, ends, obj.type))
        return out

    def _cells(self, g: Grid2D, obj: SceneObject) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Celdas del emisor o receptor y su posición (m) a lo largo de él."""
        x, z = (v * MM for v in obj.args["posicion"])
        j, i = g.index_of(x, z)
        half = int(round(obj.args["ancho"] * MM / 2 / g.dx))
        k = np.arange(-half, half + 1)
        if obj.args["orientacion"] == "horizontal":
            k = k[(i + k >= 0) & (i + k < g.nx)]
            return np.full(k.size, j), i + k, k * g.dx
        k = k[(j + k >= 0) & (j + k < g.nz)]
        return j + k, np.full(k.size, i), k * g.dx

    def _source(self, solver: ElasticSolver, obj: SceneObject, nt: int) -> Source:
        a, g = obj.args, solver.grid
        j, i, along = self._cells(g, obj)
        c = float(np.mean(solver.cp_local[j, i]))
        if a["foco"] is not None:
            fx, fz = (v * MM for v in a["foco"])
            r = np.hypot(g.x[i] - fx, g.z[j] - fz)
            delays = (r.max() - r) / c
        else:
            s = along * np.sin(np.radians(a["angulo"]))
            delays = (s - s.min()) / c
        t = solver.time_axis(nt) - a["retardo"] * 1e-6
        f = a["frecuencia"] * 1e6

        def shape(tau):
            if a["senal"] == "continua":
                return np.where(tau > 0, ramped_sine(np.maximum(tau, 0), f), 0.0)
            return gaussian_pulse(tau, f, a["ancho_banda"] / 100)

        steered = bool(np.ptp(delays) > 0)
        signals = np.stack([shape(t - d) for d in delays]) if steered else shape(t)[None, :]
        channel = np.arange(j.size) if steered else np.zeros(j.size, int)
        kind = {"presion": "pressure", "fuerza_x": "force_x", "fuerza_z": "force_z"}[a["tipo"]]
        # En las fuentes de fuerza la señal es una velocidad: la de una onda plana de esa presión
        z0 = float(np.mean(solver.medium.rho[j, i])) * c
        scale = a["amplitud"] * 1e3 / (1.0 if kind == "pressure" else z0)
        return Source(j, i, channel, scale * signals, kind)

    def compute(self, progress) -> dict:
        ph = _pad(self.body.phantom(self.dx, self.warn), BORDER)
        g = ph.grid
        solver = ElasticSolver(ph, self.f_max, npml=NPML, anisotropic_bone=self.args["hueso_anisotropo"],
                               scattering=1.0 if self.args["moteado"] else 0.0, dispersion_correction=True,
                               nonlinear=self.nonlinear, backend=self.backend)
        nt = int(np.ceil(self.duration / solver.dt))
        for e in self.emitters:
            solver.add_source(self._source(solver, e, nt))
        for k, r in enumerate(self.sensors):
            j, i, _ = self._cells(g, r)
            quantity = {"presion": "p", "velocidad_x": "vx", "velocidad_z": "vz"}[r.args["mide"]]
            solver.add_receiver(str(k), Receiver(j, i, np.zeros(j.size, int), 1, quantity))
        # En onda continua se promedian los últimos cinco periodos, ya en régimen estacionario
        first = max(nt - int(5 / self.f_min / solver.dt), 0) if self.continuous else 0
        res = solver.run(nt, snapshot_every=max(nt // MOVIE_FRAMES, 1), snapshot_field=_FIELDS[self.args["campo"]][0],
                         snapshot_decimate=_movie_step(ph), track_heat=True, heat_from=first, progress=progress)
        heat = _inner(res.heat, BORDER) / ((nt - first) * solver.dt if self.continuous else 1.0)
        peak = _inner(res.peak_pressure, BORDER)
        index = float(mechanical_index(peak.max(), self.f_min))
        if index > MECHANICAL_LIMIT:
            self.warn(f"el índice mecánico llega a {index:.2f}, por encima de {MECHANICAL_LIMIT} (el límite de la FDA "
                      "y el nivel de riesgo no significativo de ITRUSST): ahí la presión negativa podría cavitar un "
                      "tejido con burbujas, que este modelo no simula")
        return {**_movie_data(ph, res.snapshots, res.snapshot_times, BORDER), "t": res.t,
                "peak": peak, "heat": heat, "gx": g.x[BORDER:-BORDER],
                "gz": g.z[BORDER:-BORDER],
                "traces": [res.traces[str(k)][0] for k in range(len(self.sensors))], "outlines": outlines(ph)}

    def prop_pelicula(self) -> Movie:
        return _movie(self.data, _FIELDS[self.args["campo"]][1], self.titled("propagación de la onda"))

    def prop_senales(self) -> Family:
        out = Family("senales")
        for k, (r, trace) in enumerate(zip(self.sensors, self.data["traces"])):
            pressure = r.args["mide"] == "presion"
            dim = PRESSURE if pressure else tuple(a - b for a, b in zip(LENGTH, TIME))
            label = "presión" if pressure else "velocidad"
            out.set(r.name or float(k + 1), Curve(self.data["t"], trace, TIME, dim, "tiempo", label,
                                                  r.name or f"receptor {k + 1}"))
        return out

    def prop_presion_maxima(self) -> Image:
        d = self.data
        return Image(d["peak"], d["gx"], d["gz"], "presión máxima", PRESSURE, self.titled("presión máxima"), "calor",
                     outlines=d["outlines"])

    def prop_indice_mecanico(self) -> Image:
        d = self.data
        return Image(mechanical_index(d["peak"], self.f_min), d["gx"], d["gz"], "índice mecánico", NONE,
                     self.titled("índice mecánico"), "calor", outlines=d["outlines"])

    def prop_absorcion(self) -> Image:
        d = self.data
        name = "potencia absorbida" if self.continuous else "energía absorbida por pulso"
        # Una energía por unidad de volumen es una presión: sin esto se leería en pascales
        dim, label = (_HEAT, name) if self.continuous else (NONE, name + " [J/m³]")
        return Image(d["heat"], d["gx"], d["gz"], label, dim, self.titled(name), "calor", outlines=d["outlines"])

    def views(self) -> list:
        curves = self.get("senales").values()
        from .views import plot_of

        groups: dict = {}
        for c in curves:
            groups.setdefault(c.y_dim, []).append(c)
        return self.get("pelicula").views() + [plot_of(cs, self.titled("señales de los receptores"))
                                               for cs in groups.values()]


@component("onda", "Simulaciones", "Propagación de ondas mecánicas con los emisores y receptores que se quieran.", [
    _BODY,
    Param("duracion", "cantidad", "tiempo que se simula", "us", low=0.01, auto="lo que tarda en cruzar el cuerpo"),
    Param("campo", "opcion", "qué magnitud sale en la película", default="presion", options=tuple(_FIELDS)),
    Param("moteado", "logico", "microestructura de los tejidos, que dispersa el sonido", default=True),
    Param("no_lineal", "logico", "la onda se deforma al avanzar y genera armónicos, como a las presiones de un "
          "ecógrafo; importa la «amplitud» de los emisores", default=False),
    Param("hueso_anisotropo", "logico", "el sonido va más deprisa a lo largo del hueso", default=False,
          advanced=True),
    _RESOLUTION, DEVICE,
], example="""onda transmision {
  cuerpo: pierna
  emisor { posicion: [0, 2] mm, ancho: 15 mm, frecuencia: 1 MHz }
  receptor detras { posicion: [0, 40] mm }
}""", properties={
    "pelicula": "la onda propagándose", "senales": "lo que mide cada receptor: senales[1] o senales[\"nombre\"]",
    "presion_maxima": "presión máxima en cada punto", "indice_mecanico": "presión máxima en MPa entre la raíz de la "
    "frecuencia (la más baja de los emisores) en MHz; pasa de 1.9, el límite de la FDA, donde la presión negativa "
    "podría cavitar un tejido con burbujas",
    "absorcion": "energía que cada pulso deja en los tejidos (J/m³) o, en onda continua, potencia (W/m³)"},
    children=(Child("emisor", "fuente de la onda", starter=True), Child("receptor", "punto de medida")),
    notes="Los bordes absorben la onda. El modelo es bidimensional. Con «no_lineal» la malla resuelve hasta el "
          "segundo armónico; el hueso sigue siendo lineal.")
def _build_wave(args: Args, ctx, name):
    return Wave("onda", args, ctx, name)


# --------------------------------------------------------------------------
# Electromagnetismo
# --------------------------------------------------------------------------
class Microwaves(Simulation):
    main = "campo"

    def prepare(self) -> None:
        self.f0 = self.args["frecuencia"] * 1e9
        self.band = None
        band = self.args["banda"]
        if band is not None:
            if len(band) != 2 or not 0 < band[0] < band[1]:
                raise _param_error("«banda» son dos frecuencias, de menor a mayor: [mínima, máxima]", "banda")
            if band[1] > 100:
                raise _param_error("el modelo de los tejidos llega hasta 100 GHz", "banda")
            if not band[0] <= self.args["frecuencia"] <= band[1]:
                raise _param_error(f"la «frecuencia» ({self.args['frecuencia']:.3g} GHz) tiene que estar dentro de la "
                                   "«banda»", "banda", "El campo, la onda y el SAR salen a la «frecuencia»; el "
                                   "«espectro», en toda la banda.")
            self.band = (band[0] * 1e9, band[1] * 1e9)
            # La frecuencia de las imágenes va entre las del espectro, así que sale de la misma simulación
            self.freqs = np.unique(np.append(np.geomspace(*self.band, self.args["puntos_espectro"]), self.f0))
            self.k0 = int(np.argmin(np.abs(self.freqs - self.f0)))
        # La celda la manda la frecuencia más alta: es donde la onda es más corta
        f_top = self.band[1] if self.band else self.f0
        self.dx = self.dx_or(min(recommended_dx(f_top, self.body.tissue_keys()), 0.5e-3))

    def estimate(self) -> Estimate:
        cells = self.body.cells(self.dx, BORDER)
        w, d = self.body.size
        te = self.args["polarizacion"] == "plano"
        if self.band is None:
            # Arranque, tres tránsitos por el medio más lento (n ≈ 8) y cuatro periodos de medida
            steps = int((7 / self.f0 + 3 * (w + d) * 8 / 3e8) / (0.7 * self.dx / 3e8))
            rate = NUMPY_RATES["maxwell_te"] if te else _rate("maxwell")
            return Estimate(float(cells) * steps, rate, cells * 15 * 8 / 1e6,
                            f"{self.f0 / 1e9:.3g} GHz, {cells / 1e6:.2g} millones de celdas, {steps} pasos")
        # Pulso, diez tránsitos por el medio más lento (el agua, n ≈ 9) y cinco periodos de la frecuencia más baja:
        # el tiempo máximo del solver. Es una cota: el campo decae antes (entre el 30 % y el 100 %, medido en un
        # antebrazo) y entonces para
        t_max = 2 * wideband_pulse_params(*self.band)[2] + 10 * (w + d) * 9 / 3e8 + 5 / self.band[0]
        steps = int(t_max / (0.95 * self.dx / (3e8 * 2 ** 0.5)))
        rate = NUMPY_RATES["maxwell_te_banda"] if te else _rate("maxwell")
        # Por cada frecuencia, tres copias del campo (fasor y dos acumuladores) y tres campos en el modo plano
        memory = cells * (self.freqs.size * 16 * 3 * (3 if te else 1) + 15 * 8) / 1e6
        return Estimate(float(cells) * steps, rate, memory,
                        f"{self.band[0] / 1e9:.3g}-{self.band[1] / 1e9:.3g} GHz en un pulso, {self.freqs.size} "
                        f"frecuencias, {cells / 1e6:.2g} millones de celdas, hasta {steps} pasos")

    def compute(self, progress) -> dict:
        ph = self.body.phantom(self.dx, self.warn, "air" if self.args["exterior"] == "aire" else "water")
        padded = _pad(ph, BORDER)
        te = self.args["polarizacion"] == "plano"
        spectrum = None
        if self.band is not None:
            solver = (BroadbandMaxwellTESolver if te else BroadbandMaxwellTMSolver)(padded, self.band, npml=NPML)
            solver.set_plane_wave_source()
            broadband = solver.run(self.freqs, progress=progress)
            r = broadband.at(self.k0)
            # Potencia por metro de profundidad para 1 V/m incidente a cada frecuencia de la banda
            spectrum = np.array([float((broadband.at(i).sar * broadband.density).sum()) * ph.grid.dx ** 2
                                 for i in range(self.freqs.size)])
        elif te:
            r = simulate_em_plane_wave_te(padded, self.f0, npml=NPML, progress=progress)
        else:
            r = simulate_em_plane_wave(padded, self.f0, npml=NPML, progress=progress)
        if te:
            phasor, amplitude = r.center[0], r.amplitude  # Ex es la componente de la onda que llega
        else:
            phasor, amplitude = r.phasor, np.abs(r.phasor)
        return {"phasor": _inner(phasor, BORDER), "amplitud": _inner(amplitude, BORDER),
                "sar": _inner(r.sar, BORDER), "x": ph.grid.x, "z": ph.grid.z, "outlines": outlines(ph),
                "spectrum": spectrum}

    def _image(self, data, label: str, name: str, cmap: str, **limits) -> Image:
        d = self.data
        return Image(data, d["x"], d["z"], label, name=self.titled(name), cmap=cmap, outlines=d["outlines"], **limits)

    def prop_campo(self) -> Image:
        db = 20 * np.log10(np.maximum(self.data["amplitud"], 1e-6))
        return self._image(db, "campo eléctrico [dB resp. al incidente]", "campo eléctrico", "calor",
                           vmin=max(float(db.min()), -80.0))

    def prop_onda(self) -> Image:
        return self._image(self.data["phasor"].real, "campo eléctrico [V/m]", "campo en un instante", "campo")

    def prop_sar(self) -> Image:
        return self._image(self.data["sar"], "absorción (SAR) [W/kg]", "potencia absorbida para 1 V/m", "calor")

    def prop_espectro(self) -> Curve:
        if self.data["spectrum"] is None:
            raise SceneError("el espectro sale con «banda»", hint="Añade «banda: [1, 3] GHz».")
        return Curve(self.freqs, self.data["spectrum"], FREQUENCY, tuple(a - b for a, b in zip(POWER, LENGTH)),
                     "frecuencia", "potencia absorbida por metro de profundidad", self.titled("espectro de absorción"))

    def views(self) -> list:
        out = super().views()
        if self.band is not None:
            out += self.get("espectro").views()
        return out


@component("microondas", "Simulaciones", "Onda electromagnética plana que incide desde arriba (Maxwell completo).", [
    _BODY, Param("frecuencia", "cantidad", "frecuencia; con «banda», la de las imágenes", "GHz", default=2.45,
                 low=0.05, high=100.0),
    Param("banda", "cantidad", "[mínima, máxima]: un solo pulso que recorre toda la banda, con los tejidos que "
          "cambian con la frecuencia, y saca el «espectro» de absorción", "GHz", many=True,
          auto="una sola frecuencia, la de «frecuencia»"),
    Param("puntos_espectro", "entero", "frecuencias en las que se guarda el campo para el «espectro»; más puntos, más "
          "memoria", default=16, low=3, high=200, advanced=True),
    Param("exterior", "opcion", "lo que rodea al cuerpo: aire, o agua para acoplar mejor la onda", default="aire",
          options=("aire", "agua")),
    Param("polarizacion", "opcion", "hacia dónde apunta el campo eléctrico: perpendicular al corte, como el de una "
          "onda que llega de lado a un cuerpo largo, o dentro de él", default="perpendicular",
          options=("perpendicular", "plano")),
    _RESOLUTION,
], example="microondas horno { cuerpo: pierna, frecuencia: 2.45 GHz }", properties={
    "campo": "amplitud del campo eléctrico (dB respecto a la onda incidente)",
    "onda": "el campo en un instante, con su signo", "sar": "potencia absorbida por kilo para 1 V/m incidente",
    "espectro": "con «banda»: potencia absorbida por metro de profundidad (W/m) para 1 V/m incidente, a cada "
    "frecuencia"},
    notes="Por debajo de unos 50 MHz la onda es mucho mayor que el cuerpo: usa «impedancia». Con «banda» los tejidos "
          "se ajustan a su respuesta de Debye en esa banda (sólo dos dimensiones; las tres dimensiones se barren "
          "frecuencia a frecuencia). Con «polarizacion: "
          "plano» el campo cruza las superficies curvas, donde la malla las dibuja en escalera: el error es mayor que "
          "con la perpendicular, y hace falta «resolucion» más fina.")
def _build_microwaves(args: Args, ctx, name):
    return Microwaves("microondas", args, ctx, name)


class Impedance(Simulation):
    main = "corriente tensiones"

    def prepare(self) -> None:
        e = self.args["electrodos"]
        self.e = e.args if e is not None else {"numero": 16, "ancho": 8.0, "corriente": 1.0, "contacto": None}
        self.dx = self.dx_or(0.5e-3)
        ref = self.args["referencia"]
        if ref is not None and (ref.cross != self.body.cross or ref.size != self.body.size):
            raise _param_error("la referencia tiene que ser el mismo corte y del mismo tamaño", "referencia")
        if not 1 <= self.args["inyeccion"] <= self.e["numero"]:
            raise _param_error(f"hay {self.e['numero']} electrodos", "inyeccion")
        if self.body.empty and self.body.args["relleno"].key in ("water", "air"):
            raise _param_error("los electrodos van sobre tejido, y este cuerpo está hecho de agua o de aire", "cuerpo")

    def estimate(self) -> Estimate:
        cells, bodies = self.body.cells(self.dx), 1 if self.args["referencia"] is None else 2
        detail = f"{self.args['frecuencia']:.3g} kHz, {self.e['numero']} electrodos, "
        if self.args["calculo"] == "elementos":
            nodes = 0.75 * cells  # triángulos de lado una celda, sin contar el aire que rodea al cuerpo
            seconds = bodies * 3.2e-7 * nodes**1.5  # la solución directa por bloques, medida en una pierna
            return Estimate(seconds * RATES["cuasiestatico"], RATES["cuasiestatico"], nodes**1.5 * 32 / 1e6,
                            detail + f"{nodes / 1e3:.2g} mil nodos")
        return Estimate(float(cells) * self.e["numero"] * bodies * 45, _rate("cuasiestatico"),
                        cells * 16 * (self.e["numero"] * bodies + 20) / 1e6,
                        detail + f"{cells / 1e6:.2g} millones de celdas")

    def equipment(self) -> list[Marker]:
        ph = self.body.phantom(self.body.view_dx, outside="air")
        place = ring_electrodes if self.body.cross else surface_electrodes
        electrodes = place(ph, self.e["numero"], self.e["ancho"] * MM)
        return [Marker(str(k + 1), [(float(x) * 1e3, float(z) * 1e3)]) for k, (x, z) in enumerate(electrodes.centers)]

    def _solve(self, body: Body):
        """El corte, sus tensiones, el potencial y la densidad de corriente de la inyección pedida, y su jacobiano."""
        ph = body.phantom(self.dx, self.warn, "air")
        f, frame = self.args["frecuencia"] * 1e3, self.args["inyeccion"] - 1
        current, contact = self.e["corriente"] * 1e-3, self.e["contacto"]
        factor = max(int(round(3e-3 / self.dx)), 1)
        number, width = self.e["numero"], self.e["ancho"] * MM
        if self.args["calculo"] == "elementos":
            mesh = mesh_phantom(ph, self.dx)
            try:
                electrodes = (ring_arcs if body.cross else surface_arcs)(mesh, number, width)
            except ValueError as e:
                raise _param_error(str(e), "electrodos") from None
            fem = simulate_fem(mesh, triangle_admittivity(mesh, ph, f), electrodes, current, contact)
            phi, density = fem.on_pixels(frame, ph.grid.x, ph.grid.z)
            return ph, fem.voltages, phi.real, density, lambda: fem_sensitivity(fem, ph, factor)
        electrodes = (ring_electrodes if body.cross else surface_electrodes)(ph, number, width)
        eit = simulate_eit(QuasiStaticSolver(ph, f), electrodes, current, contact_impedance=contact)
        tissue, field = eit.solver.tissue, eit.fields[frame]
        phi = np.where(tissue, field.real, np.nan)
        density = np.where(tissue, eit.solver.current_density_magnitude(field), np.nan)
        return ph, eit.voltages, phi, density, lambda: sensitivity_matrix(eit, factor=factor)

    def compute(self, progress) -> dict:
        ph, voltages, phi, density, _ = self._solve(self.body)
        progress(0.5)
        out = {"v": voltages, "phi": phi, "j": density, "x": ph.grid.x, "z": ph.grid.z, "outlines": outlines(ph)}
        if self.args["referencia"] is not None:
            _, healthy, _, _, jacobian = self._solve(self.args["referencia"])
            progress(0.8)
            sens = jacobian()
            dv = voltages - healthy
            if self.args["metodo"] == "greit":
                try:
                    values = reconstruct_greit(sens, dv, noise_figure=self.args["cifra_ruido"])
                except ValueError as e:
                    raise _param_error(str(e), "cifra_ruido") from None
            else:
                values = reconstruct_difference(sens, dv, self.args["suavizado"])
            change = sens.to_image(values, np.nan)
            cell = sens.factor * self.dx
            g = ph.grid
            out.update(v_ref=healthy, change=change,
                       cx=g.x0 - g.dx / 2 + (np.arange(change.shape[1]) + 0.5) * cell,
                       cz=g.z0 - g.dx / 2 + (np.arange(change.shape[0]) + 0.5) * cell)
        return out

    def _image(self, key: str, label: str, name: str, cmap: str, dim=NONE) -> Image:
        d = self.data
        vmax = float(np.nanpercentile(d[key], 99.5)) if cmap == "calor" else None  # junto a los electrodos diverge
        return Image(d[key], d["x"], d["z"], label, dim, self.titled(name), cmap, vmax=vmax, outlines=d["outlines"])

    def prop_corriente(self) -> Image:
        return self._image("j", "densidad de corriente [A/m²]", "densidad de corriente", "calor")

    def prop_potencial(self) -> Image:
        return self._image("phi", "potencial", "potencial eléctrico", "campo", VOLTAGE)

    def prop_tensiones(self) -> Curve:
        v = np.abs(self.data["v"])
        return Curve(np.arange(1.0, v.size + 1), v, NONE, VOLTAGE, "medida", "tensión entre electrodos",
                     self.titled("tensiones"))

    def _reference(self) -> dict:
        if "change" not in self.data:
            raise SceneError("esto necesita un cuerpo con el que comparar",
                             hint="Añade «referencia: …» con el cuerpo sano.")
        return self.data

    def prop_cambio(self) -> Curve:
        d = self._reference()
        rel = (np.abs(d["v"]) - np.abs(d["v_ref"])) / np.abs(d["v_ref"])
        return Curve(np.arange(1.0, rel.size + 1), rel, NONE, NONE, "medida", "cambio de la tensión",
                     self.titled("cambio respecto a la referencia"), y_unit="%")

    def prop_reconstruccion(self) -> Image:
        d = self._reference()
        return Image(d["change"], d["cx"], d["cz"], "cambio relativo de la admitancia", NONE,
                     self.titled("tomografía de impedancia"), "campo", outlines=d["outlines"])

    def views(self) -> list:
        names = ["corriente", "tensiones"] if self.args["referencia"] is None else ["reconstruccion", "cambio"]
        return [v for n in names for v in self.get(n).views()]


@component("impedancia", "Simulaciones", "Corrientes de baja frecuencia entre electrodos y su tomografía.", [
    _BODY, Param("electrodos", "objeto", "los electrodos", types=("electrodos",), auto="16 de 8 mm"),
    Param("frecuencia", "cantidad", "frecuencia de la corriente", "kHz", default=50.0, low=0.01, high=10000.0),
    Param("referencia", "objeto", "cuerpo sano con el que comparar: se reconstruye dónde cambia la impedancia",
          types=_BODIES, auto="sin comparar"),
    Param("inyeccion", "entero", "electrodo desde el que se enseña la corriente", default=1, low=1, high=64,
          advanced=True),
    Param("calculo", "opcion", "cómo se calcula el potencial: «diferencias» finitas sobre los píxeles del corte, o "
          "«elementos» finitos, con triángulos que siguen el contorno y electrodos de la anchura exacta. Sobre estos "
          "cuerpos, dibujados en píxeles, ninguno es más exacto: sirven para comprobar uno con otro",
          default="diferencias", options=("diferencias", "elementos"), advanced=True),
    Param("metodo", "opcion", "cómo se reconstruye la tomografía: «greit» se entrena con el cuerpo de referencia y da "
          "una imagen limpia y pareja; «noser» afina más, con ondas y puntos sueltos alrededor", default="greit",
          options=("greit", "noser")),
    Param("suavizado", "cantidad", "regularización de «noser»: más alto, más borroso y más estable",
          default=0.01, low=1e-8, high=100.0, advanced=True),
    Param("cifra_ruido", "cantidad", "cuánto ruido deja pasar «greit»: más alta, más nitidez y más ruido",
          low=1e-3, high=100.0, auto="1, o el doble del mínimo que admita el cuerpo", advanced=True),
    _RESOLUTION,
], example="impedancia z { cuerpo: rota, referencia: rota.intacto, frecuencia: 50 kHz }", properties={
    "corriente": "densidad de corriente de una inyección", "potencial": "potencial de una inyección",
    "tensiones": "tensión medida entre cada par de electrodos",
    "cambio": "cambio de las tensiones respecto a la referencia",
    "reconstruccion": "imagen del cambio de admitancia (necesita «referencia»)"},
    notes="La corriente se inyecta entre electrodos vecinos y se mide entre los demás pares de vecinos.")
def _build_impedance(args: Args, ctx, name):
    return Impedance("impedancia", args, ctx, name)


# --------------------------------------------------------------------------
# Luz
# --------------------------------------------------------------------------
class Light(Simulation):
    main = "fluencia"

    def prepare(self) -> None:
        self.dx = self.dx_or(0.2e-3)
        self.mc = self.args["metodo"] == "montecarlo"
        if self.args["importancia"] != "ninguna":
            if not self.mc:
                raise _param_error("«importancia» sólo vale con «metodo: montecarlo»", "importancia",
                                   "Cambia el método o quita «importancia».")
            if not HAS_NUMBA:
                raise _param_error("«importancia» necesita Numba", "importancia", "Instala wavesim[fast].")

    def estimate(self) -> Estimate:
        cells = self.body.cells(self.dx)
        detail = f"{self.args['longitud_onda']:.0f} nm, {cells / 1e6:.2g} millones de celdas"
        if self.mc:
            n = self.args["fotones"]
            return Estimate(float(n), RATES["montecarlo"] * _threads(), cells * 8 * 25 / 1e6, f"{detail}, {n} fotones")
        return Estimate(float(cells) * 40, _rate("difusion"), cells * 8 * 20 / 1e6, detail)

    def compute(self, progress) -> dict:
        ph = self.body.phantom(self.dx, self.warn, "air")
        nm, point = self.args["longitud_onda"], self.args["fuente"]
        xz = None if point is None else tuple(v * MM for v in point)
        if self.mc:
            r = montecarlo.simulate(montecarlo.medium_from_phantom(ph, nm), self.args["fotones"],
                                    "top" if xz is None else "isotropic", xz, self.args["semilla_ruido"],
                                    importance={"abajo": "bottom", "arriba": "top"}.get(self.args["importancia"]))
            floor = 0.0
            transmitted, resolved = r.transmittance, r.transmittance > 0
        else:
            r = optics.solve_diffusion(ph, nm, "top" if xz is None else xz)
            floor, transmitted, resolved = r.floor, r.transmission, r.transmission_reliable
        return {"fluence": r.fluence, "floor": floor, "transmission": float(transmitted), "resolved": bool(resolved),
                "x": ph.grid.x, "z": ph.grid.z, "outlines": outlines(ph)}

    def prop_fluencia(self) -> Image:
        d = self.data
        phi = np.where(d["fluence"] > max(d["floor"], 0.0), d["fluence"], np.nan)
        db = 10 * np.log10(phi)
        top = float(np.nanmax(db))
        return Image(db, d["x"], d["z"], "fluencia [dB]", name=self.titled("fluencia de luz"), cmap="calor",
                     vmin=max(float(np.nanmin(db)), top - 100.0), vmax=top, outlines=d["outlines"])

    def prop_transmision(self) -> float:
        if not self.data["resolved"]:
            self.warn("la luz que atraviesa el cuerpo es menor de lo que este cálculo puede resolver: 0 significa «por "
                      "debajo del límite»")
            return 0.0
        return self.data["transmission"]


@component("luz", "Simulaciones", "Luz visible o infrarroja dentro del tejido.", [
    _BODY, Param("longitud_onda", "cantidad", "longitud de onda", "nm", default=800.0, low=450.0, high=1100.0),
    Param("metodo", "opcion", "«difusion» es rápido y vale lejos de la superficie; «montecarlo» sigue fotones uno a "
          "uno y vale en todas partes", default="difusion", options=("difusion", "montecarlo")),
    Param("fotones", "entero", "fotones del método de Monte Carlo", default=200_000, low=100, high=10**9),
    Param("fuente", "punto", "fibra óptica dentro del tejido [x, z]", "mm", auto="haz ancho desde arriba"),
    Param("importancia", "opcion", "sólo con «montecarlo»: divide los fotones al acercarse al lado «abajo» o «arriba» "
          "y deja morir los que se alejan, para medir lo que sale por ese lado cuando es muy poco (10⁻⁸ de la luz que "
          "entra) con menos fotones; la media no cambia, lo de lejos sale más ruidoso y cada fotón cuesta más. "
          "Necesita Numba", default="ninguna", options=("ninguna", "abajo", "arriba"), advanced=True),
    _RESOLUTION, _NOISE_SEED,
], example="luz infrarrojo { cuerpo: pierna, longitud_onda: 800 nm }", properties={
    "fluencia": "luz que llega a cada punto (dB respecto a la incidente)",
    "transmision": "fracción de la luz que sale por el lado opuesto"})
def _build_light(args: Args, ctx, name):
    return Light("luz", args, ctx, name)


# --------------------------------------------------------------------------
# Rayos X
# --------------------------------------------------------------------------
def _spectrum(tube: SceneObject | None, kvp: float, al_mm: float):
    a = tube.args if tube is not None else None
    if a and a["energia"]:
        return xray.monoenergetic(a["energia"])
    kvp = a["tension"] or kvp if a else kvp
    al_mm = a["filtro_aluminio"] if a and a["filtro_aluminio"] is not None else al_mm
    return xray.tube_spectrum(kvp, al_mm, cu_filter_mm=a["filtro_cobre"] if a else 0.0, **xray.CLINICAL_TUBE)


_TUBE = Param("tubo", "objeto", "el tubo de rayos X", types=("tubo",), auto="el habitual en clínica")
_PHOTONS = Param("fotones", "cantidad", "fotones por elemento de detector; menos es menos dosis y más ruido",
                 default=1e5, low=1.0, high=1e12)
_SCATTER = Param("dispersa", "logico", "añade la radiación dispersa, calculada por Monte Carlo", default=False,
                 advanced=True)
_BODY_LENGTH = Param("largo", "cantidad", "lo que mide el cuerpo a lo largo del eje del aparato, de pies a cabeza; "
                     "sin él se toma muy largo y la radiación dispersa sale alta", "mm", low=10.0, high=3000.0,
                     auto="muy largo", advanced=True)
_CORRECT_SCATTER = Param("corregir_dispersa", "logico", "estima la radiación dispersa y la resta", default=False,
                         advanced=True)


_SCATTER_ESTIMATOR = Param("estimador_dispersa", "opcion",
                           "cómo se calcula la dispersa que se resta: «montecarlo» es el mismo cálculo que la añade "
                           "a la medida (lo más favorable); «primer_orden» suma de forma determinista una sola "
                           "dispersión, que es otro modelo y deja sin quitar la múltiple (entre un tercio y la mitad)",
                           default="montecarlo", options=("montecarlo", "primer_orden"), advanced=True)


def _check_correction(args: Args) -> None:
    if args["corregir_dispersa"] and not args["dispersa"]:
        raise _param_error("no hay radiación dispersa que corregir", "corregir_dispersa",
                           "Añade «dispersa: verdadero».")


def _check_estimator(args: Args) -> None:
    if args["estimador_dispersa"] == "montecarlo":
        return
    if not args["corregir_dispersa"]:
        raise _param_error("«estimador_dispersa» sólo se usa al corregir la dispersa", "estimador_dispersa",
                           "Añade «corregir_dispersa: verdadero» (y «dispersa: verdadero»).")
    if not HAS_NUMBA:
        raise _param_error("el estimador de primer orden necesita Numba", "estimador_dispersa",
                           "Instala wavesim[fast] o usa «montecarlo».")


class _XraySlice(Simulation):
    """Lo común a la radiografía y al TAC del corte."""

    def _length(self) -> float | None:
        """Lo que mide el cuerpo a lo largo del eje del aparato (m), o ``None`` si no se ha dicho."""
        return self.args["largo"] * MM if self.args["largo"] else None


class Radiograph(_XraySlice):
    main = "perfil"

    def prepare(self) -> None:
        self.dx = self.dx_or(0.1e-3 if not self.body.cross else 0.2e-3)
        self.spectrum = _spectrum(self.args["tubo"], 60.0, 2.5)

    def estimate(self) -> Estimate:
        cells = self.body.cells(self.dx)
        return Estimate(cells * 2.0 + (2e7 if self.args["dispersa"] else 0), _rate("proyeccion"), cells * 60 / 1e6,
                        f"energía media {self.spectrum.mean_energy:.0f} keV")

    def compute(self, progress) -> dict:
        ph = self.body.phantom(self.dx, self.warn, "air")
        p = xray.radiograph(ph, self.args["angulo"], self.spectrum, photons=self.args["fotones"],
                            rng=np.random.default_rng(self.args["semilla_ruido"]),
                            scatter=ScatterOptions(n_views=1, object_length=self._length())
                            if self.args["dispersa"] else None)
        return {"u": p.det, "intensity": p.intensity[0], "line": p.line_integrals[0]}

    def prop_perfil(self) -> Curve:
        return Curve(self.data["u"], self.data["intensity"], LENGTH, NONE, "posición en el detector",
                     "radiación que llega", self.titled("perfil de la radiografía"), y_unit="%")

    def prop_atenuacion(self) -> Curve:
        return Curve(self.data["u"], self.data["line"], LENGTH, NONE, "posición en el detector",
                     "atenuación, −ln(I/I₀)", self.titled("atenuación"))


@component("radiografia", "Simulaciones", "Radiografía del corte: un perfil de la radiación que lo atraviesa.", [
    _BODY, _TUBE, Param("angulo", "cantidad", "dirección del haz (0 = desde arriba)", "grados", default=0.0),
    _PHOTONS, _SCATTER, _BODY_LENGTH, _RESOLUTION, _NOISE_SEED,
], example="radiografia placa { cuerpo: pierna, tubo: tubo { tension: 55 kV } }", properties={
    "perfil": "radiación que llega a cada punto del detector", "atenuacion": "lo mismo en escala logarítmica"},
    notes="El cuerpo es un corte de dos dimensiones, así que la placa es una línea y no una imagen.")
def _build_radiograph(args: Args, ctx, name):
    return Radiograph("radiografia", args, ctx, name)


class Tomography(_XraySlice):
    def prepare(self) -> None:
        self.dx = self.dx_or(0.25e-3 if self.body.cross else 0.15e-3)
        self.spectrum = _spectrum(self.args["tubo"], 120.0, 6.0)
        self.fan = self.args["haz"] == "abanico"
        self.iterative = self.args["reconstruccion"] == "iterativa"
        if self.iterative and not self.fan:
            raise _param_error("la reconstrucción iterativa necesita el haz en abanico", "reconstruccion",
                               "Añade «haz: abanico».")
        if not self.body.cross and not self.body.empty:
            self.warn("en un TAC lo natural es un corte transversal: añade «corte: transversal» al cuerpo")

    def estimate(self) -> Estimate:
        cells = self.body.cells(self.dx)
        passes = 2 * self.args["iteraciones"] if self.iterative else 2
        work = float(cells) * self.args["proyecciones"] * passes * (3 if self.fan else 1)
        return Estimate(work + (5e8 if self.args["dispersa"] else 0), _rate("proyeccion"), cells * 80 / 1e6,
                        f"{self.args['proyecciones']} proyecciones, energía media {self.spectrum.mean_energy:.0f} keV")

    def compute(self, progress) -> dict:
        ph = self.body.phantom(self.dx, self.warn, "air")
        a = self.args
        geometry = FanGeometry.covering(ph.grid, 0.57, 1.04) if self.fan else None  # distancias de un escáner clínico
        extra = {"n_iter": a["iteraciones"], "subset_size": max(a["proyecciones"] // 20, 1)} if self.iterative else {}
        ct = xray.ct_scan(ph, a["proyecciones"], self.spectrum, a["fotones"],
                          rng=np.random.default_rng(a["semilla_ruido"]), geometry=geometry,
                          method="sart" if self.iterative else "fbp",
                          scatter=ScatterOptions(slice_thickness=0.01, object_length=self._length())
                          if a["dispersa"] else None,
                          scatter_correction=2 if a["corregir_dispersa"] else 0,
                          correction_estimator="first_order" if a["estimador_dispersa"] == "primer_orden"
                          else "montecarlo", **extra)
        return {"hu": ct.hu, "x": ph.grid.x, "z": ph.grid.z, "outlines": outlines(ph)}

    def prop_imagen(self) -> Image:
        d = self.data
        center, width = self.args["ventana"]
        return Image(d["hu"], d["x"], d["z"], "densidad [HU]", name=self.titled("TAC"), vmin=center - width / 2,
                     vmax=center + width / 2, outlines=d["outlines"])


@component("tac", "Simulaciones", "Tomografía de rayos X con reconstrucción de la imagen en unidades Hounsfield.", [
    _BODY, _TUBE,
    Param("proyecciones", "entero", "número de ángulos", default=360, low=8, high=5000), _PHOTONS,
    Param("haz", "opcion", "paralelo o en abanico desde un foco, como en un escáner", default="paralelo",
          options=("paralelo", "abanico")),
    Param("reconstruccion", "opcion", "retroproyección filtrada (rápida) o iterativa (aguanta pocos ángulos)",
          default="filtrada", options=("filtrada", "iterativa")),
    Param("iteraciones", "entero", "pasadas de la reconstrucción iterativa", default=10, low=1, high=500,
          advanced=True),
    Param("ventana", "cantidad", "[centro, ancho] de la escala de grises, en HU", default=(400.0, 2000.0),
          many=True),
    _SCATTER, _BODY_LENGTH,
    _CORRECT_SCATTER, _SCATTER_ESTIMATOR, _RESOLUTION, _NOISE_SEED,
], example="tac corte { cuerpo: pierna_transversal, proyecciones: 720, ventana: [400, 2000] }", properties={
    "imagen": "la imagen en unidades Hounsfield"})
def _build_tomography(args: Args, ctx, name):
    if len(args["ventana"]) != 2 or args["ventana"][1] <= 0:
        raise _param_error("«ventana» es [centro, ancho], con el ancho positivo", "ventana")
    _check_correction(args)
    _check_estimator(args)
    return Tomography("tac", args, ctx, name)


BODY_3D = Param("cuerpo", "objeto", "lo que se examina", types=("cuerpo_3d", "segmento_3d"), required=True)


_PHOTON_SECONDS = 1.3e-6  # con un hilo, cada fotón seguido hasta el detector: medido en tórax, abdomen y cabeza
# Los que se siguen en una placa y en cada vista de un TAC, donde se suman muchas y basta con menos
_PLATE_PHOTONS, _SCAN_PHOTONS = 4e6, 2e6
_GRID = Param("rejilla", "cantidad", "rejilla antidifusora ideal delante del detector: altura de sus láminas entre su "
              "separación, de 8 a 12 en un equipo real", auto="sin rejilla", low=1.0, high=30.0, advanced=True)


def _check_grid(args: Args) -> None:
    if args["rejilla"] is not None and not args["dispersa"]:
        raise _param_error("una rejilla sólo quita radiación dispersa, y aquí no la hay", "rejilla",
                           "Añade «dispersa: verdadero».")


class Simulation3D(Simulation):
    """Base de las simulaciones sobre un ``cuerpo_3d`` o un ``segmento_3d``."""

    main = "volumen"

    def find_body(self) -> Body3D | Segment:
        return self.args["cuerpo"]

    def setup_view(self) -> View:
        return self.body.views()[0]


class ConeBeam(Simulation3D):
    """Lo común a las dos simulaciones con haz cónico."""

    tube = (90.0, 2.5)  # kV y mm de aluminio

    def scatter(self) -> ConeScatter | None:
        a = self.args
        photons = _PLATE_PHOTONS if self.views_of_detector() == 1 else _SCAN_PHOTONS
        return ConeScatter(photons, grid_ratio=a["rejilla"], seed=a["semilla_ruido"]) if a["dispersa"] else None

    def prepare(self) -> None:
        self.whole = isinstance(self.body, Body3D)
        self.spectrum = _spectrum(self.args["tubo"], *self.tube)
        self.backend = backend(self.args)

    def geometry(self) -> conebeam.ConeGeometry:
        # Un brazo en C pequeño para una extremidad; para el cuerpo, las distancias de una sala o de un acelerador
        distances = (1.0, 1.5) if self.whole else (0.4, 0.6)
        return conebeam.ConeGeometry.covering(self.body.volume.grid, *distances)

    def views_of_detector(self) -> int:
        return 1

    def estimate(self) -> Estimate:
        n, shots = self.body.cells, self.views_of_detector()
        low, high = self.body.x_range
        length = (high - low) / self.body.dx
        side = (n / length) ** 0.5
        columns, rows = 1.45 * side, 1.1 * length
        # Segundos con un hilo, medidos: proyectar los dos materiales, sumar energías y retroproyectar
        view = 3 * columns * side * (length + rows) / 4.8e8 + columns * rows / 1.5e6 + (n / 1.9e8 if shots > 1 else 0)
        seconds, memory = shots * view, (30 * n + 12 * shots * columns * rows) / 1e6
        detail = f"{n / 1e6:.1f} millones de celdas, energía media {self.spectrum.mean_energy:.0f} keV{self.device()}"
        options = self.scatter()
        if options is not None:
            passes = 3 if shots > 1 and self.args["corregir_dispersa"] else 1
            photons = passes * min(options.n_views, shots) * options.n_photons
            seconds = passes * seconds + photons * _PHOTON_SECONDS * (1.0 if HAS_NUMBA else PYTHON_SLOWDOWN)
            detail += f", {photons:.2g} fotones para la dispersa"
        return Estimate(seconds * RATES["proyeccion"], _rate("proyeccion"), memory, detail)


class Plate(ConeBeam):
    main = "imagen"

    @property
    def tube(self) -> tuple[float, float]:
        return (90.0 if isinstance(self.body, Body3D) and self.body.thick else 60.0), 2.5

    def compute(self, progress) -> dict:
        p = conebeam.radiograph(self.body.volume, self.args["angulo"], self.spectrum, photons=self.args["fotones"],
                                geometry=self.geometry(), backend=self.backend, scatter=self.scatter(),
                                progress=progress, rng=np.random.default_rng(self.args["semilla_ruido"]))
        scale = p.geometry.sid / p.geometry.sdd  # a tamaño real en el eje de giro
        volume = self.body.volume
        x, half = p.geometry.v * scale, volume.grid.nx * volume.grid.dx / 2
        # La proyección alarga lo que toca el borde de la malla. Donde el cuerpo está cortado, la placa acaba ahí
        low, high = (np.inf if volume.mask("air")[..., end].all() else half for end in (0, -1))
        seen = (x >= -low) & (x <= high)
        return {"line": p.line_integrals[0, seen].T, "x": x[seen], "u": p.geometry.u * scale}

    def prop_imagen(self) -> Image:
        d, name = self.data, self.titled("radiografía")
        if self.whole:  # de pie, con la cabeza arriba
            return Image(d["line"].T[::-1], d["u"], -d["x"][::-1], "atenuación, −ln(I/I₀)", name=name,
                         axes=("lateral", "desde el centro, hacia los pies z"))
        return Image(d["line"], d["x"], d["u"], "atenuación, −ln(I/I₀)", name=name, axes=("x", "detector u"))


@component("radiografia_3d", "Simulaciones", "Radiografía del cuerpo o de un segmento, como la de un equipo real.", [
    BODY_3D, _TUBE, Param("angulo", "cantidad", "dirección del haz: 0 entra por delante; 90, de lado", "grados",
                          default=0.0),
    _PHOTONS, _SCATTER, _GRID, _NOISE_SEED, DEVICE,
], example="radiografia_3d de_lado { cuerpo: tramo, angulo: 90 grados }", properties={
    "imagen": "atenuación en el detector, con el hueso en claro; las medidas son las del plano del centro del cuerpo"},
    notes="Sin «dispersa», la placa es la de un detector que sólo viera los rayos directos. En el tronco y la cabeza "
          "el tubo es de 90 kV si no se dice otra cosa. Para la radiografía de un «cuerpo», que es un corte, está "
          "«radiografia».")
def _build_plate(args: Args, ctx, name):
    _check_grid(args)
    return Plate("radiografia_3d", args, ctx, name)


def _halved(a: np.ndarray, limit: float = 1.2e7) -> int:
    """Paso con el que hay que tomar un volumen para guardar menos de ``limit`` celdas."""
    step = 1
    while a.size / step**3 > limit:
        step += 1
    return step


class ConeTomography(ConeBeam):
    def views_of_detector(self) -> int:
        return self.args["proyecciones"]

    def prepare(self) -> None:
        super().prepare()
        a, (low, high) = self.args, self.body.x_range
        self.at = self.body.center
        if a["corte"] is not None:
            if not low <= a["corte"] * MM <= high:
                raise _param_error("ese corte queda fuera del cuerpo", "corte",
                                   f"x va de {low / MM:g} a {high / MM:g} mm.")
            self.at = (a["corte"] * MM, *self.at[1:])
        if self.whole and high - low > 0.35:
            self.warn(f"un haz cónico no reconstruye bien {high - low:.2g} m de una vuelta: los extremos salen con "
                      "sombras. Con una región más corta mejora")

    def compute(self, progress) -> dict:
        a, volume = self.args, self.body.volume
        g = volume.grid
        hu = conebeam.cbct_scan(volume, a["proyecciones"], self.spectrum, a["fotones"], short_scan=a["media_vuelta"],
                                geometry=self.geometry(), backend=self.backend, scatter=self.scatter(),
                                scatter_correction=2 if a["corregir_dispersa"] else 0, progress=progress,
                                rng=np.random.default_rng(a["semilla_ruido"])).hu
        k, j, i = g.index_of(*self.at)
        cuts = {"transversal": outlines(self.body.cut("transversal", self.at[0])[0]),
                "longitudinal": outlines(self.body.cut("longitudinal", self.at[1])[0])}
        x0, x1 = (1e3 * (v + s * g.dx / 2) for v, s in ((g.x[0], -1), (g.x[-1], 1)))
        y0, y1 = (1e3 * (v + s * g.dx / 2) for v, s in ((g.y[0], -1), (g.y[-1], 1)))
        crack = volume.fracture_mask[k]
        cuts["frontal"] = (Outline("fractura", crack, (x0, x1, y0, y1)),) if crack.any() else ()
        step = _halved(hu)
        thin = np.s_[::step, ::step, ::step]
        return {"transversal": hu[:, :, i].copy(), "longitudinal": hu[:, j].copy(), "frontal": hu[k].copy(),
                "x": g.x, "y": g.y, "z": g.z, "outlines": cuts,
                "hu": np.clip(np.round(hu[thin]), -32768, 32767).astype(np.int16), "step": step,
                "masks": {name: m[thin] for name, m in shown_masks(volume).items()}}

    def _plane(self, name: str, x: str, z: str, axes: tuple[str, str]) -> Image:
        center, width = self.args["ventana"]
        d = self.data
        return Image(d[name], d[x], d[z], "densidad [HU]", name=self.titled(f"corte {name}"), vmin=center - width / 2,
                     vmax=center + width / 2, outlines=d["outlines"][name], axes=axes)

    def prop_volumen(self) -> Volume:
        center, width = self.args["ventana"]
        d, step = self.data, self.data["step"]
        nz, ny, nx = d["hu"].shape
        grid = Grid3D(nx, ny, nz, step * float(d["x"][1] - d["x"][0]), *(float(d[a][0]) for a in "xyz"))
        return Volume(d["hu"], grid, "densidad [HU]", name=self.titled("TAC"), vmin=center - width / 2,
                      vmax=center + width / 2, masks=d["masks"], at=self.at, patient=self.whole)

    def prop_transversal(self) -> Image:
        return self._plane("transversal", "y", "z", ("lateral y", "profundidad z"))

    def prop_longitudinal(self) -> Image:
        return self._plane("longitudinal", "x", "z", ("x", "profundidad z"))

    def prop_frontal(self) -> Image:
        return self._plane("frontal", "x", "y", ("x", "lateral y"))


@component("tac_3d", "Simulaciones", "TAC de haz cónico del cuerpo o de un segmento: un volumen en Hounsfield.", [
    BODY_3D, _TUBE, Param("proyecciones", "entero", "radiografías de la vuelta", default=360, low=30, high=2000),
    Param("media_vuelta", "logico", "gira sólo media vuelta más la abertura del haz", default=False, advanced=True),
    Param("fotones", "cantidad", "fotones por píxel y radiografía; menos es menos dosis y más ruido", default=1e4,
          low=1.0, high=1e12),
    Param("corte", "cantidad", "coordenada x del corte transversal", "mm", auto="el centro, o la fractura"),
    Param("ventana", "cantidad", "[centro, ancho] de la escala de grises, en HU", default=(800.0, 3000.0), many=True),
    _SCATTER, _GRID, _CORRECT_SCATTER, _NOISE_SEED, DEVICE,
], example="tac_3d volumen { cuerpo: tramo, proyecciones: 200 }", properties={
    "volumen": "el volumen entero, para recorrerlo", "transversal": "corte de través, en «corte»",
    "longitudinal": "corte a lo largo, visto de lado", "frontal": "corte a lo largo, visto de frente"},
    notes="Una fractura transversal pierde contraste al alejarse del centro: es un límite de "
          "girar en círculo.")
def _build_cone_tomography(args: Args, ctx, name):
    if len(args["ventana"]) != 2 or args["ventana"][1] <= 0:
        raise _param_error("«ventana» es [centro, ancho], con el ancho positivo", "ventana")
    _check_grid(args)
    _check_correction(args)
    return ConeTomography("tac_3d", args, ctx, name)


# --------------------------------------------------------------------------
# Resonancia
# --------------------------------------------------------------------------
_DIFFUSION_MODELS = {"simple": "simple", "completo": "full"}
_GRADIENTS = {"media": "mean", "fibras": "along", "transversal": "across"}
_DIFFUSION = [
    Param("difusion", "cantidad", "el valor b: cuánto pesan los gradientes de difusión, que apagan al tejido por el "
          "que el agua se mueve (la señal cae con exp(-b·ADC)); con él sale también «adc»", "s/mm2", low=0.0,
          high=1e4, auto="1000 en la secuencia DWI, y nada en las demás"),
    Param("modelo_difusion", "opcion", "«simple» da un ADC a cada tejido; «completo» añade la sangre de los capilares "
          "(IVIM), que con b pequeños apaga de más a los órganos irrigados, y la curtosis del encéfalo",
          default="simple", options=tuple(_DIFFUSION_MODELS), advanced=True),
    Param("direccion_difusion", "opcion", "hacia dónde va el gradiente: «media» de tres direcciones, como la imagen "
          "de un equipo; «fibras», a lo largo del miembro, o «transversal». Sólo cambia en el músculo",
          default="media", options=tuple(_GRADIENTS), advanced=True),
]
TRAJECTORIES = {"cartesiana": "cartesian", "radial": "radial", "espiral": "spiral", "epi": "epi"}
MOTIONS = {"respiracion": "breathing", "vaiven": "rigid", "salto": "jump"}

_TRAJECTORY = [
    Param("trayectoria", "opcion", "cómo se recorre la lectura con «bloch»: la cartesiana desplaza la grasa; la radial "
          "y la espiral la emborronan, y con pocos disparos dejan rayas; «epi», la de la difusión, lo lee todo de un "
          "disparo y desplaza la imagen donde el campo se desvía", options=tuple(TRAJECTORIES),
          auto="cartesiana, y radial en UTE", advanced=True),
    Param("disparos", "entero", "radios o espirales de «radial» y «espiral»", low=1, high=5000,
          auto="los que llenan la imagen, o 16 espirales", advanced=True),
    Param("corregir_campo", "logico", "deshace en «radial» y «espiral» lo que emborrona el desvío del campo, con su "
          "mapa", default=False, advanced=True),
]
_DYNAMICS = [
    Param("flujo", "cantidad", "velocidad de la sangre a través del corte, en el eje del vaso: brilla en GRE y se "
          "apaga en un espín-eco", "m/s", low=0.0, high=10.0, auto="quieta", advanced=True),
    Param("perfil_flujo", "opcion", "parabólico, con la del centro el doble de la media, o tapón, toda la sección a la "
          "misma velocidad", default="parabolico", options=tuple(_PROFILES), advanced=True),
    Param("velocidad_maxima", "cantidad", "mide la velocidad de la sangre por contraste de fase, hasta este valor; por "
          "encima da la vuelta", "m/s", low=1e-3, high=100.0, auto="no se mide", advanced=True),
    Param("movimiento", "opcion", "del cuerpo durante la toma: «respiracion» mueve lo de arriba y deja quieto lo "
          "apoyado; «vaiven» y «salto» lo mueven todo", options=tuple(MOTIONS), auto="quieto", advanced=True),
    Param("amplitud_movimiento", "cantidad", "cuánto se mueve", "mm", default=5.0, low=0.0, high=200.0, advanced=True),
    Param("periodo_movimiento", "cantidad", "lo que tarda en repetirse, o cuándo ocurre el salto", "s", default=4.0,
          low=1e-3, high=1e5, advanced=True),
]


def diffusion_sequence(args: Args, sequence):
    """``sequence`` con las opciones de ``_DIFFUSION``, comprobadas."""
    if args["difusion"] is not None:
        sequence = replace(sequence, b=args["difusion"])
    if not sequence.b:
        for key in ("modelo_difusion", "direccion_difusion"):
            if args.given(key):
                raise _param_error(f"«{key}» es de la difusión, y esta secuencia no la pesa", key,
                                   "Añade «difusion: 1000 s/mm2» o usa la secuencia DWI.")
        return sequence
    if args["velocidad_maxima"]:
        raise _param_error("la difusión y el contraste de fase no caben en la misma lectura", "difusion",
                           "Haz dos simulaciones.")
    return replace(sequence, diffusion_model=_DIFFUSION_MODELS[args["modelo_difusion"]],
                   gradient=_GRADIENTS[args["direccion_difusion"]])


def adc_top(sequence) -> float:
    """Tope de la escala del mapa de ADC (1e-3 mm²/s): con perfusión, los órganos irrigados suben mucho más."""
    return 6.0 if sequence.diffusion_model == "full" else 3.5


def spin_options(args: Args) -> dict:
    """Las opciones de ``_TRAJECTORY`` y ``_DYNAMICS``, comprobadas, para el simulador de espines."""
    bloch = args["motor"] == "bloch"
    for k in ("trayectoria", "disparos", "corregir_campo", "ancho_banda", "flujo", "velocidad_maxima", "movimiento"):
        if args[k] and not bloch:
            raise _param_error(f"«{k}» necesita simular los espines", k, "Añade «motor: bloch».")
    # El eco ultracorto no deja tiempo para el desfasador de la lectura cartesiana
    ultrashort = args["secuencia"] == "UTE"
    path = TRAJECTORIES[args["trayectoria"] or ("radial" if ultrashort else "cartesiana")]
    if not bloch:
        return {}
    if ultrashort and path in ("cartesian", "epi"):
        raise _param_error(f"la secuencia UTE no cabe en una lectura {'cartesiana' if path == 'cartesian' else 'EPI'}",
                           "trayectoria", "Usa «radial» o «espiral».")
    if args["disparos"] is not None and path == "cartesian":
        raise _param_error("en la lectura cartesiana hay un disparo por fila de píxeles", "disparos",
                           "Usa «trayectoria: radial» o «espiral», o cambia «voxel».")
    if args["disparos"] is not None and path == "epi":
        raise _param_error("la EPI lee la imagen entera en un solo disparo", "disparos",
                           "Quita «disparos»; para menos distorsión, agranda «voxel».")
    if args["ancho_banda"] is not None and path == "spiral":
        raise _param_error("la velocidad de la espiral la marcan los gradientes del equipo", "ancho_banda",
                           "Para leer más deprisa sube «disparos».")
    if args["corregir_campo"] and path == "cartesian":
        raise _param_error("la lectura cartesiana desplaza en vez de emborronar: no hay nada que deshacer",
                           "corregir_campo", "Usa «trayectoria: radial» o «espiral».")
    if args["corregir_campo"] and path == "epi":
        raise _param_error("la EPI desplaza en vez de emborronar, y esa corrección no lo deshace", "corregir_campo",
                           "Para menos distorsión, agranda «voxel»; o usa «trayectoria: espiral».")
    if args.given("perfil_flujo") and not args["flujo"]:
        raise _param_error("eso es del flujo, y aquí la sangre está quieta", "perfil_flujo", "Añade «flujo».")
    if args["velocidad_maxima"] and not args["flujo"]:
        raise _param_error("no hay velocidad que medir con la sangre quieta", "velocidad_maxima", "Añade «flujo».")
    motion = flow = None
    if args["movimiento"]:
        motion = Motion(args["amplitud_movimiento"] * MM, args["periodo_movimiento"], MOTIONS[args["movimiento"]])
    if args["flujo"]:
        flow = Flow(args["flujo"], args["grosor"] * MM if args["grosor"] else 5e-3, _PROFILES[args["perfil_flujo"]])
    return {"trajectory": path, "shots": args["disparos"], "bandwidth": args["ancho_banda"],
            "correct_field": args["corregir_campo"], "motion": motion, "flow": flow, "venc": args["velocidad_maxima"]}


def velocity_shown(velocity: np.ndarray, image: np.ndarray, top: float) -> np.ndarray:
    """La velocidad donde hay señal: en el aire la fase es ruido."""
    return np.where(image > 0.15 * top, velocity, 0.0)


def epi_line_seconds(cells: float) -> float:
    """Segundos que cuesta una línea de la eco-planar (medido: se ponen al día y se reparten todos los isocromatos)."""
    return 5e-3 + 1.1e-7 * cells


class Resonance(Simulation):
    def prepare(self) -> None:
        self.dx = self.dx_or(0.15e-3 if not self.body.cross else 0.2e-3)
        a = self.args
        self.voxel = max(a["voxel"] * MM, self.dx)
        self.bloch = a["motor"] == "bloch"
        self.spins = spin_options(a)
        self.sequence = diffusion_sequence(a, resolve_sequence(a["secuencia"], a["campo"]))

    def estimate(self) -> Estimate:
        cells, a = self.body.cells(self.dx), self.args
        detail = f"{a['secuencia']}, {a['campo']:.3g} T, vóxel de {self.voxel * 1e3:.2g} mm"
        if self.sequence.b:
            detail += f", b = {self.sequence.b:.0f} s/mm²"
        reads = 2 if a["velocidad_maxima"] or self.sequence.b else 1  # el mapa de ADC necesita la lectura sin peso
        if self.bloch and self.spins["trajectory"] != "cartesian":
            size = float(np.hypot(*self.body.size))
            seq = resolve_sequence(a["secuencia"], a["campo"])
            traj, _ = noncartesian.plan(self.spins["trajectory"], seq, a["campo"], size, self.voxel, a["ancho_banda"],
                                        a["disparos"])
            samples = traj.kx.shape[1]
            pixels = self.body.size[0] * self.body.size[1] / self.voxel**2
            # Medido: productos de matrices al leer y al reconstruir, y poner al día los espines en cada muestra
            tries = 4 if a["corregir_campo"] else 1  # la imagen se reconstruye una vez por tramo de la lectura
            work = traj.kx.size * (cells / 2.6e9 + tries * pixels / 4e9) + samples * cells * 4e-8
            if traj.line:
                work = traj.kx.size // traj.line * epi_line_seconds(cells)
            shots = f"{traj.shots} disparos" if traj.shots > 1 else "un disparo"
            return Estimate(reads * work * RATES["resonancia"], _rate("resonancia"), cells * 400 / 1e6,
                            f"{detail}, {shots} de {samples * traj.dwell * 1e3:.2g} ms")
        lines = self.body.size[1] / self.voxel
        return Estimate(reads * cells * (lines * 0.6 if self.bloch else 0.5), _rate("resonancia"),
                        cells * (400 if self.bloch else 60) / 1e6, detail)

    def compute(self, progress) -> dict:
        ph = self.body.phantom(self.dx, self.warn, "air")
        a = self.args
        options = {"engine": "bloch", **self.spins} if self.bloch else {}

        def scan(seq, seed):
            return mri_scan(ph, seq, a["campo"], self.voxel, a["senal_ruido"],
                            rng=np.random.default_rng(seed), **options)

        try:  # la lectura sin peso lleva su propio ruido: en el equipo son dos adquisiciones distintas
            im = scan(self.sequence, a["semilla_ruido"])
            plain = scan(replace(self.sequence, b=0.0), a["semilla_ruido"] + 1) if self.sequence.b else None
        except ValueError as e:  # tiempos que no caben en la secuencia
            raise SceneError(str(e)) from None
        out = {"image": im.magnitude, "x": im.x, "z": im.z, "outlines": outlines(ph),
               "top": float(np.percentile(im.magnitude, 99.7)), "velocity": getattr(im, "velocity", None)}
        if plain is not None:
            out["adc"] = adc_map(plain.magnitude, im.magnitude, self.sequence.b)
        return out

    def prop_imagen(self) -> Image:
        d = self.data
        return Image(d["image"], d["x"], d["z"], "señal", name=self.titled(f"resonancia {self.args['secuencia']}"),
                     vmin=0.0, vmax=d["top"], outlines=d["outlines"])

    def prop_velocidad(self) -> Image:
        d, venc = self.data, self.args["velocidad_maxima"]
        if venc is None:
            raise SceneError("la velocidad sólo se mide con «velocidad_maxima»")
        return Image(velocity_shown(d["velocity"], d["image"], d["top"]), d["x"], d["z"], "velocidad [m/s]",
                     name=self.titled("velocidad"), cmap="campo", vmin=-venc, vmax=venc, outlines=d["outlines"])

    def prop_adc(self) -> Image:
        d = self.data
        if "adc" not in d:
            raise SceneError("el mapa de difusión sale con «difusion» o con la secuencia DWI")
        return Image(d["adc"], d["x"], d["z"], "ADC [1e-3 mm²/s]", name=self.titled("difusión"), vmin=0.0,
                     vmax=adc_top(self.sequence), outlines=d["outlines"])


@component("resonancia", "Simulaciones", "Imagen de resonancia magnética.", [
    _BODY, Param("secuencia", "opcion", "contraste: T1 y PD para la anatomía, T2, STIR y las de grasa suprimida (FS) "
                 "para el edema, GRE y UTE para el hueso, DWI para el agua que se mueve", default="T1",
                 options=tuple(SEQUENCES)),
    Param("campo", "cantidad", "campo magnético", "T", default=1.5, low=0.05, high=10.0),
    Param("voxel", "cantidad", "tamaño de píxel", "mm", default=0.4, low=0.05, high=10.0),
    Param("senal_ruido", "cantidad", "relación señal a ruido en el músculo; 0 = sin ruido", default=40.0, low=0.0,
          high=1e6),
    *_DIFFUSION,
    Param("motor", "opcion", "«ecuacion» usa la señal de cada tejido; «bloch» simula los espines, con los artefactos "
          "de susceptibilidad y desplazamiento químico", default="ecuacion", options=("ecuacion", "bloch")),
    *_TRAJECTORY,
    Param("ancho_banda", "cantidad", "velocidad de lectura por píxel: más alta, menos desplazamiento de la grasa",
          "Hz", low=1.0, high=1e5, auto="130 Hz; en UTE el máximo del equipo y en EPI hasta 2000 Hz", advanced=True),
    *_DYNAMICS, Param("grosor", "cantidad", "grosor del corte que cruza la sangre", "mm", default=5.0, low=0.1,
                      high=100.0, advanced=True),
    _RESOLUTION, _NOISE_SEED,
], example="resonancia edema { cuerpo: pierna, secuencia: STIR, campo: 3 T }", properties={
    "imagen": "la imagen de resonancia", "velocidad": "la de la sangre, con «velocidad_maxima»",
    "adc": "el mapa de difusión, con «difusion» o la secuencia DWI"})
def _build_resonance(args: Args, ctx, name):
    return Resonance("resonancia", args, ctx, name)


# --------------------------------------------------------------------------
# Penetración en función de la frecuencia
# --------------------------------------------------------------------------
class Heating(Simulation):
    main = "temperatura curva"

    def find_body(self) -> Body:
        return self.args["origen"].body

    def prepare(self) -> None:
        a, origin = self.args, self.args["origen"]
        self.solid = origin.type in ("onda_3d", "luz_3d", "impedancia_3d", "microondas_3d")
        # ``waves``: las que ya dan su calor; las microondas dan el SAR de 1 V/m
        self.waves = origin.type == "onda" or self.solid
        steady = self.solid or not self.waves or origin.continuous
        if self.waves and a["densidad"] is not None:
            raise _param_error("«densidad» es para las microondas; en lo demás manda la potencia de la fuente",
                               "densidad")
        if a["repeticion"] is not None and steady:
            raise _param_error("«repeticion» sólo vale para una «onda» con emisores de pulsos", "repeticion")
        self.density = 10.0 if a["densidad"] is None else a["densidad"]
        self.rate = 1e3 * (1.0 if a["repeticion"] is None else a["repeticion"])
        if a["ciclo"] is not None and not steady:
            raise _param_error("«ciclo» es para lo que emite sin parar; con pulsos manda «repeticion»", "ciclo")
        self.duty = 1.0 if a["ciclo"] is None else a["ciclo"] / 100.0
        if not steady and self.rate * origin.pulse > 1:
            raise _param_error(f"con pulsos de {origin.pulse * 1e6:.3g} µs no caben {self.rate:.4g} por segundo",
                               "repeticion", "Baja la repetición o usa «senal: continua» en los emisores.")
        # en 3D, seis celdas por longitud de onda: el foco no baja mucho de una
        auto = min(1.0, C_SOFT / origin.frequency / 6 / MM) if origin.type == "onda_3d" else 0.25
        self.group = max(int(round((a["resolucion"] or auto) * MM / origin.dx)), 1)

    def estimate(self) -> Estimate:
        origin = self.args["origen"]
        dx, seconds = self.group * origin.dx, self.args["duracion"] + self.args["enfriamiento"]
        cells = origin.grid.size / self.group**3 if self.solid else self.body.cells(dx)
        steps = max(seconds / (0.9 * dx**2 / ((6 if self.solid else 4) * 1.5e-7)), 500)
        return Estimate(cells * steps, RATES["termico"], cells * 140 / 1e6,
                        f"{seconds:.4g} s, {cells / 1e6:.2g} millones de celdas, {steps:.0f} pasos")

    def compute(self, progress) -> dict:
        origin = self.args["origen"]
        if self.solid:
            ph = Phantom3D(origin.data["grid"], origin.data["labels"], origin.data["masks"])
        else:
            outside = "water" if self.waves or origin.args["exterior"] == "agua" else "air"
            ph = self.body.phantom(origin.dx, outside=outside)
        if self.waves:
            power = origin.data["heat"] * (1.0 if self.solid or origin.continuous else self.rate)
        else:
            # El SAR es para 1 V/m: el cuadrado del campo de una onda plana de esa densidad de potencia
            rho = ph.property_map(lambda k: ACOUSTIC[k].density)
            power = origin.data["sar"] * rho * 2 * 376.73 * self.density
        r = simulate_heating(ph, self.duty * power, self.args["duracion"], self.args["enfriamiento"],
                             convection=self.args["conveccion"], dx=self.group * origin.dx,
                             response=self.args["riego"] == "variable",
                             damage=(ARRHENIUS_A, ARRHENIUS_E) if self.args["coagulacion"] == "higado" else None,
                             progress=progress)
        if r.charred.any():
            self.warn(f"hay tejido que pasa de {CARBONIZATION:.0f} °C: queda marcado en «carbonizado», pero conduce "
                      "el calor igual que antes y el vapor ni se mueve ni empuja")
        elif r.peak.max() > BOILING:
            self.warn("pasa de 100 °C: el agua hierve, y más allá de la meseta el modelo se queda corto porque "
                      "el vapor no se mueve ni empuja")
        out = {"peak": r.peak, "dose": r.dose, "t": r.t, "hottest": r.hottest, "point": r.hottest_point,
               "necrosis": r.necrosis, "charred": r.charred.astype(float)}
        if self.solid:
            n = self.group
            thin = tuple(slice(n // 2, n // 2 + n * (size - 1) + 1, n) for size in r.grid.shape)
            masks = {k: m[thin] for k, m in ph.masks.items()}
            return {**out, "grid": r.grid, "labels": ph.labels[thin], "masks": masks}
        return {**out, "x": r.grid.x, "z": r.grid.z, "outlines": outlines(ph)}

    def _image(self, data, label: str, name: str, dim=NONE) -> Image | Volume:
        d = self.data
        if self.solid:
            low = 0.0 if data is not d["peak"] else BODY_TEMPERATURE
            return Volume(data, d["grid"], label, dim, self.titled(name), "calor", low,
                          max(float(data.max()), low + 1e-9), d["labels"], d["masks"], d["point"], True)
        return Image(data, d["x"], d["z"], label, dim, self.titled(name), "calor", outlines=d["outlines"])

    def prop_temperatura(self) -> Image:
        return self._image(self.data["peak"], "temperatura [°C]", "temperatura máxima")

    def prop_aumento(self) -> Image:
        rise = self.data["peak"] - BODY_TEMPERATURE
        return self._image(rise, "aumento de temperatura", "aumento máximo", TEMPERATURE)

    def prop_dosis(self) -> Image:
        return self._image(self.data["dose"], "minutos equivalentes a 43 °C", "dosis térmica")

    def prop_necrosis(self) -> Image:
        return self._image(self.data["necrosis"], "fracción coagulada", "tejido muerto")

    def prop_carbonizado(self) -> Image:
        return self._image(self.data["charred"], "carbonizado (1 = sí)", "tejido carbonizado")

    def prop_curva(self) -> Curve:
        d = self.data
        where = ", ".join(f"{1e3 * v:.{0 if self.solid else 3}{'f' if self.solid else 'g'}}" for v in d["point"])
        return Curve(d["t"], d["hottest"], TIME, NONE, "tiempo", "temperatura [°C]",
                     f"punto más caliente, en ({where}) mm")


@component("calentamiento", "Simulaciones", "Cuánto calienta los tejidos una onda mecánica, de microondas o de luz, o "
           "una corriente.", [
    Param("origen", "objeto", "la simulación que pone el calor",
          types=("onda", "onda_3d", "microondas", "luz_3d", "impedancia_3d", "microondas_3d"), required=True),
    Param("duracion", "cantidad", "tiempo de exposición", "s", default=60.0, low=0.001, high=86400.0),
    Param("enfriamiento", "cantidad", "tiempo que se sigue mirando después", "s", default=0.0, low=0.0, high=86400.0),
    Param("repeticion", "cantidad", "pulsos por segundo, si la onda es de pulsos", "kHz", low=1e-6, auto="1 kHz"),
    Param("ciclo", "cantidad", "parte del tiempo que está encendido lo que emite sin parar", "%", low=0.0, high=100.0,
          auto="100 %"),
    Param("densidad", "cantidad", "densidad de potencia de las microondas", "W/m2", low=0.0, auto="10 W/m2"),
    Param("conveccion", "cantidad", "calor que se lleva el aire de la piel", "W/m2/K", default=10.0, low=0.1,
          advanced=True),
    Param("riego", "opcion", "«variable»: la sangre que llega sube con la temperatura y se para donde el tejido se "
          "coagula, y el agua hierve a 100 °C; «fijo»: el riego de reposo y nada cambia", default="variable",
          options=("variable", "fijo")),
    Param("coagulacion", "opcion", "parámetros de Arrhenius de la coagulación: «tejido»: los propios de la piel, el "
          "músculo y la grasa y los del hígado en los demás; «higado»: los del hígado en todos (lo que hacía la "
          "versión anterior)", default="tejido", options=("tejido", "higado"), advanced=True),
    Param("resolucion", "cantidad", "tamaño de celda, que nunca es menor que el de la onda", "mm", low=0.02, high=5.0,
          auto="0.25 mm; con «onda_3d», un sexto de la longitud de onda y como mucho 1 mm", advanced=True),
], example="""calentamiento fisioterapia {
  origen: ultrasonidos
  duracion: 5 min
}""", properties={
    "temperatura": "la temperatura más alta de cada punto, en °C (se parte de 37 °C)",
    "aumento": "lo mismo, como aumento", "dosis": "minutos equivalentes a 43 °C; se suele tomar como indicio de "
    "daño irreversible 240 en el músculo y 16 en el hueso", "curva": "temperatura del punto más caliente en el tiempo",
    "necrosis": "parte del tejido que queda coagulada, de 0 a 1 (Arrhenius); sirve para la ablación, por encima "
    "de 45 °C", "carbonizado": "1 donde el tejido pasa de 200 °C, y se seca y se quema; 0 en los demás"},
    notes="Ecuación de Pennes: conducción más el calor que se lleva la sangre. Con «riego: variable» la sangre "
          "responde al calor, el tejido coagulado deja de recibirla y el agua hierve a 100 °C. Con un origen en 3D "
          "el resultado es un volumen. En dos dimensiones el calor no escapa hacia los lados del plano, así que en "
          "exposiciones largas sale algo más de lo real.")
def _build_heating(args: Args, ctx, name):
    return Heating("calentamiento", args, ctx, name)


class Penetration(Simulation):
    main = "perdida"

    def prepare(self) -> None:
        lo, hi = self.args["desde"], self.args["hasta"]
        ultrasound = self.args["onda"] == "ultrasonido"
        self.f = np.geomspace(lo or (0.1e6 if ultrasound else 1e6), hi or (20e6 if ultrasound else 1e11),
                              self.args["puntos"])
        if self.f[0] >= self.f[-1]:
            raise _param_error("«desde» tiene que ser menor que «hasta»", "desde")
        if ultrasound and self.f[-1] > 1e9:
            raise _param_error("el ultrasonido no llega a esa frecuencia", "hasta")

    def estimate(self) -> Estimate:
        return Estimate(float(self.f.size), 500.0, 50.0, f"{self.f.size} frecuencias")

    def compute(self, progress) -> dict:
        ph = self.body.phantom(max(self.dx_or(0.1e-3), max(self.body.size) / 2000), self.warn)
        layers = column_layers(ph, self.args["posicion"] * MM)
        if not layers:
            raise SceneError("en esa posición no hay tejido que atravesar")
        modality = "ultrasound" if self.args["onda"] == "ultrasonido" else "em"
        return {"loss": np.array([through_transmission_db(layers, f, modality)["total_db"] for f in self.f])}

    def prop_perdida(self) -> Curve:
        return Curve(self.f, self.data["loss"], FREQUENCY, DECIBEL, "frecuencia", "pérdida al atravesar el cuerpo",
                     self.titled(f"pérdida ({self.args['onda']})"), y_unit="dB")

    def views(self) -> list:
        out = self.get("perdida").views()
        for v in out:
            v.x_log = True
        return out


@component("penetracion", "Simulaciones", "Cuánta señal se pierde al atravesar el cuerpo según la frecuencia.", [
    _BODY, Param("onda", "opcion", "tipo de onda", default="ultrasonido",
                 options=("ultrasonido", "electromagnetica")),
    Param("desde", "cantidad", "frecuencia menor", "Hz", low=1.0, auto="0.1 MHz en ultrasonido, 1 MHz en las demás"),
    Param("hasta", "cantidad", "frecuencia mayor", "Hz", low=1.0, auto="20 MHz en ultrasonido, 100 GHz en las demás"),
    Param("puntos", "entero", "cuántas frecuencias se calculan", default=60, low=2, high=5000),
    Param("posicion", "cantidad", "coordenada x de la línea que se atraviesa", "mm", default=0.0), _RESOLUTION,
], example="penetracion p { cuerpo: pierna, onda: electromagnetica, desde: 100 MHz, hasta: 10 GHz }", properties={
    "perdida": "pérdida en dB para cada frecuencia"})
def _build_penetration(args: Args, ctx, name):
    return Penetration("penetracion", args, ctx, name)



