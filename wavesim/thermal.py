"""Calentamiento de los tejidos: ecuación del calor con riego sanguíneo (Pennes) y dosis térmica.

    rho c dT/dt = div(k grad T) − w (T − T_sangre) + q

``q`` (W/m³) es la potencia que deja una onda: ``SimulationResult.heat`` del ultrasonido (energía de un disparo por
los disparos que haya por segundo) o ``rho · SAR`` de las microondas. ``w = rho · riego · rho_s c_s`` es el calor que
se lleva la sangre.

Se calcula el aumento sobre una temperatura de partida uniforme e igual a la de la sangre (37 °C), en la que el calor
del metabolismo y las pérdidas ya están compensados. El aire no conduce: el calor sale por la superficie en contacto
con él con un coeficiente ``convection``. El agua y el gel conducen como un tejido más, sin moverse.

Vale para un corte y para un volumen. En un corte no hay salida de calor hacia los lados del plano: en exposiciones
largas y focos pequeños el aumento sale mayor que el real.

Con ``response`` (lo normal) el tejido reacciona al calor de tres maneras:

- **El riego sube.** ``w`` se multiplica por una curva que crece con la temperatura hasta ``vasodilation`` veces a
  45 °C y se queda ahí por encima, como en los modelos no lineales que usan los planificadores de hipertermia.
- **El tejido se coagula.** La integral de Arrhenius ``Ω`` da la fracción muerta ``1 − exp(−Ω)``, y los vasos de lo
  que ya está coagulado dejan de llevarse calor.
- **El agua hierve.** Al llegar a 100 °C hace falta el calor latente para evaporarla, así que la temperatura se
  queda en una meseta mientras dura el agua de la celda.
- **Se carboniza.** Seca la celda, la temperatura sigue subiendo, y donde pasa de ``CARBONIZATION`` queda marcada en
  ``HeatingResult.charred``.

La coagulación usa los parámetros de Arrhenius propios del tejido donde hay un valor abierto (piel, músculo, grasa) y
los del hígado en los demás (``materials.thermal``), o los de ``damage`` en todos.

Límites: los vasos están a la temperatura de la sangre, las demás propiedades no cambian al calentarse (tampoco al
carbonizarse), el vapor no se mueve ni empuja y la partida son 37 °C uniformes.

Validación en ``docs/validacion/termico.md``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .core.grid import Grid2D
from .core.grid3d import Grid3D
from .core.progress import Progress, report
from .materials.acoustic import ACOUSTIC
from .materials.thermal import LIVER_DAMAGE, THERMAL, water_fraction
from .phantoms.limb3d import Phantom3D
from .phantoms.phantom import TISSUE_INDEX, Phantom

BODY_TEMPERATURE = 37.0
#: Densidad (kg/m³) y calor específico (J/(kg·K)) de la sangre que riega los tejidos.
BLOOD = (ACOUSTIC["blood"].density, THERMAL["blood"].heat_capacity)
#: Temperatura a la que el riego llega a su máximo, y anchura de la curva que lleva hasta ahí (°C).
VASODILATION_PEAK, VASODILATION_WIDTH = 45.0, 3.5
#: Arrhenius de la coagulación: factor de frecuencia (1/s) y energía de activación (J/mol) del hígado, los valores
#: más usados en los modelos de ablación (doi 10.1038/s41598-022-13420-w, PMC9166745, tabla 1). Son los de los tejidos
#: que no tienen los suyos (``ThermalProps.damage``), y sólo se aplican por encima de ``DAMAGE_FLOOR``: por debajo, un
#: modelo de un solo paso como éste da por muerto en minutos tejido que la clínica da por intacto, y ahí la referencia
#: es el CEM43.
ARRHENIUS_A, ARRHENIUS_E = LIVER_DAMAGE
DAMAGE_FLOOR = 45.0
GAS_CONSTANT = 8.314462618  # J/(mol·K)
#: Temperatura (°C) a partir de la cual el tejido seco se quema: «a más de 200 °C el tejido se deshidrata y luego se
#: quema» (PMC8459055, que cita a Verma 2012). Otras revisiones lo ponen ya por encima de 100 °C, en cuanto se seca
#: (PMC10660479); sin valor medido que los separe, se marca donde llega al más alto.
CARBONIZATION = 200.0
#: Calor latente de vaporización del agua (J/kg) y temperatura a la que hierve (°C).
VAPORIZATION, BOILING = 2.26e6, 100.0


@dataclass
class HeatingResult:
    """Temperaturas en °C sobre ``grid``; ``t`` en s."""

    grid: Grid2D | Grid3D
    peak: np.ndarray  # la más alta que alcanza cada celda
    final: np.ndarray  # al acabar la simulación
    dose: np.ndarray  # minutos equivalentes a 43 °C (CEM43)
    t: np.ndarray
    hottest: np.ndarray  # temperatura del punto más caliente en cada instante
    hottest_point: tuple[float, ...]  # (x, z) o (x, y, z) en m
    necrosis: np.ndarray  # fracción de tejido coagulado al acabar, de 0 a 1 (Arrhenius)
    charred: np.ndarray  # celdas que han pasado de ``CARBONIZATION`` (bool)


def cem43_rate(temperature: np.ndarray) -> np.ndarray:
    """Minutos equivalentes a 43 °C por minuto (Sapareto y Dewey): R = 0.5 por encima de 43 °C y 0.25 por debajo.

    El exponente se corta en 60 (más de 10^18 minutos equivalentes por minuto): por ahí arriba la dosis hace mucho
    que ha perdido sentido, lo que vale es la fracción coagulada, y así no se desborda con las de la ablación.
    """
    d = temperature - 43.0
    return np.exp2(np.minimum(np.where(d > 0, d, 2.0 * d), 60.0))


def arrhenius_rate(temperature: np.ndarray, a: float | np.ndarray = ARRHENIUS_A,
                   e: float | np.ndarray = ARRHENIUS_E) -> np.ndarray:
    """Velocidad de la coagulación (1/s): ``a exp(−e/RT)`` por encima de ``DAMAGE_FLOOR`` y 0 por debajo.

    ``a`` (1/s) y ``e`` (J/mol) valen para todo el campo o son uno por celda; sin ellos, los del hígado.
    """
    kelvin = np.maximum(temperature, DAMAGE_FLOOR) + 273.15
    return np.where(temperature > DAMAGE_FLOOR, a * np.exp(-e / (GAS_CONSTANT * kelvin)), 0.0)


def vasodilation(temperature: np.ndarray, most: np.ndarray) -> np.ndarray:
    """Cuánto se multiplica el riego a cada temperatura: 1 a 37 °C y ``most`` a partir de 45 °C.

    Entre medias, una campana centrada en el máximo, que es la forma que usan los modelos no lineales de la
    hipertermia; queda en 1.9 veces a 40 °C y 3.5 a 43 °C para un tejido que llega a 4.
    """
    d = np.minimum(temperature, VASODILATION_PEAK) - VASODILATION_PEAK
    floor = np.exp(-0.5 * ((BODY_TEMPERATURE - VASODILATION_PEAK) / VASODILATION_WIDTH) ** 2)
    grow = (np.exp(-0.5 * (d / VASODILATION_WIDTH) ** 2) - floor) / (1.0 - floor)
    return 1.0 + (most - 1.0) * np.maximum(grow, 0.0)


def simulate_heating(
    phantom: Phantom | Phantom3D,
    power: np.ndarray,
    exposure: float,
    cooling: float = 0.0,
    *,
    convection: float = 10.0,
    baseline: float = BODY_TEMPERATURE,
    dx: float | None = None,
    samples: int = 200,
    response: bool = True,
    damage: tuple[float, float] | None = None,
    progress: Progress = False,
) -> HeatingResult:
    """Calienta ``phantom`` con ``power`` (W/m³, un valor por celda) durante ``exposure`` segundos y espera ``cooling``.

    ``convection``: W/(m²·K) entre la piel y el aire; 10 es aire en reposo con la radiación incluida. ``dx`` agrupa
    las celdas del fantoma hasta más o menos ese tamaño: el calor se difunde y no necesita la malla de la onda.
    ``samples``: instantes que guarda la curva del punto más caliente. ``response``: el tejido responde al calor
    (riego que sube, coagulación que lo apaga y ebullición); sin ella, riego fijo y propiedades fijas, que es la
    ecuación de Pennes de libro. ``damage``: ``(A, E)`` de Arrhenius para todos los tejidos en vez de los de cada uno.
    """
    if exposure <= 0 or cooling < 0:
        raise ValueError("la exposición tiene que durar algo y el enfriamiento no puede ser negativo")
    if convection <= 0:
        raise ValueError("el coeficiente de convección tiene que ser positivo")
    if power.shape != phantom.labels.shape:
        raise ValueError(f"la potencia tiene {power.shape} celdas y el fantoma {phantom.labels.shape}")
    grid, labels, q = _group(phantom, power, 1 if dx is None else max(int(round(dx / phantom.grid.dx)), 1))
    ph = (Phantom if labels.ndim == 2 else Phantom3D)(grid, labels)
    air = labels == TISSUE_INDEX["air"]
    q = np.where(air, 0.0, q)
    capacity = ph.property_map(lambda key: ACOUSTIC[key].density * THERMAL[key].heat_capacity)
    perfusion = ph.property_map(lambda key: ACOUSTIC[key].density * THERMAL[key].perfusion * 1e-6 / 60
                                * BLOOD[0] * BLOOD[1])
    between, loss = _conductances(ph.property_map(lambda key: THERMAL[key].conductivity), air, convection, grid.dx)
    # cuánto puede llegar a multiplicarse el riego, y la energía que hay que dar para evaporar el agua de cada celda
    most = ph.property_map(lambda key: THERMAL[key].vasodilation) if response else np.ones(grid.shape)
    latent = ph.property_map(lambda key: ACOUSTIC[key].density * water_fraction(THERMAL[key]) * VAPORIZATION)
    # en float64: el factor de frecuencia de la piel (3·10⁹⁸) no cabe en float32, que es lo que da el 3D por defecto
    kinetics = [ph.property_map(lambda key: (damage or THERMAL[key].damage or LIVER_DAMAGE)[i], np.float64)
                for i in (0, 1)]
    total = loss + perfusion * most
    if not response:
        loss = loss + perfusion
    # de x a z: las celdas que tienen vecina detrás y las que la tienen delante, en cada eje
    sides = [(axis, *_neighbours(axis)) for axis in reversed(range(labels.ndim))]
    for axis, first, second in sides:
        total[second] += between[axis]
        total[first] += between[axis]
    # Paso estable y sin sobreoscilaciones, y al menos 500 pasos para que el Euler explícito no pierda precisión
    dt_max = min(0.9 * float(np.min(capacity / np.maximum(total, 1e-30))), (exposure + cooling) / 500)
    n_on = int(np.ceil(exposure / dt_max))
    dt = exposure / n_on
    steps = n_on + int(round(cooling / dt))

    # El estado es la energía que ha entrado en cada celda, no su temperatura: así la ebullición es sólo un tramo en
    # el que la energía va al vapor y la temperatura no se mueve, sin que el paso de tiempo pueda saltárselo.
    boiling_heat = capacity * (BOILING - baseline)

    def warming(heat: np.ndarray) -> np.ndarray:
        """Temperatura sobre ``baseline`` que corresponde a esa energía por unidad de volumen."""
        if not response:
            return heat / capacity
        return np.where(heat <= boiling_heat, heat / capacity,
                        (BOILING - baseline) + np.maximum(heat - boiling_heat - latent, 0.0) / capacity)

    def step(heat: np.ndarray, rise: np.ndarray, omega: np.ndarray, on: bool) -> tuple[np.ndarray, ...]:
        flow = -loss * rise
        for axis, first, second in sides:
            crossing = between[axis] * (rise[second] - rise[first])
            flow[first] += crossing
            flow[second] -= crossing
        if response:
            t = baseline + rise
            # el riego sube con la temperatura, y lo que ya está coagulado deja de tener sangre que circule
            open_vessels = vasodilation(t, most)
            if omega.any():
                open_vessels = open_vessels * np.exp(-omega)
            flow -= perfusion * open_vessels * rise
            if t.max() > DAMAGE_FLOOR:  # por debajo no hay coagulación que seguir
                omega = omega + arrhenius_rate(t, *kinetics) * dt
        if on:
            flow += q
        heat = heat + flow * dt
        return heat, warming(heat), omega

    # Con la fuente constante todo sube hasta que se apaga, y después el máximo ya sólo baja: el punto más caliente es
    # el que lo es en ese momento. Buscarlo antes evita guardar el campo entero de cada instante para su curva.
    heat, rise, omega = (np.zeros(grid.shape) for _ in range(3))
    for n in range(1, n_on + 1):
        heat, rise, omega = step(heat, rise, omega, True)
        report(progress, n, n_on + steps)
    hot = np.unravel_index(int(np.argmax(rise)), rise.shape)

    heat, rise, omega = (np.zeros(grid.shape) for _ in range(3))
    peak, dose = np.zeros(grid.shape), np.zeros(grid.shape)
    kept = np.unique(np.linspace(0, steps, samples + 1).astype(int))
    curve = [0.0]
    for n in range(1, steps + 1):
        heat, rise, omega = step(heat, rise, omega, n <= n_on)
        np.maximum(peak, rise, out=peak)
        dose += cem43_rate(baseline + rise) * (dt / 60)
        if n == kept[len(curve)]:
            curve.append(float(rise[hot]))
        report(progress, n_on + n, n_on + steps)
    axes = (grid.x, grid.z) if peak.ndim == 2 else (grid.x, grid.y, grid.z)
    dose[air] = 0.0
    necrosis = np.where(air, 0.0, -np.expm1(-omega))
    return HeatingResult(grid, baseline + peak, baseline + rise, dose, dt * kept, baseline + np.array(curve),
                         tuple(float(a[i]) for a, i in zip(axes, reversed(hot))), necrosis,
                         ~air & (baseline + peak >= CARBONIZATION))


def _group(ph: Phantom | Phantom3D, power: np.ndarray, k: int) -> tuple[Grid2D | Grid3D, np.ndarray, np.ndarray]:
    """Junta bloques de ``k`` celdas de lado: la potencia se promedia y el tejido es el del centro del bloque."""
    g = ph.grid
    size = [n // k for n in g.shape]
    start = [a + (k - 1) / 2 * g.dx for a in ((g.x0, g.z0) if len(size) == 2 else (g.x0, g.y0, g.z0))]
    grid = (Grid2D if len(size) == 2 else Grid3D)(*reversed(size), k * g.dx, *start)
    blocks = power[tuple(slice(n * k) for n in size)].reshape([m for n in size for m in (n, k)])
    centers = ph.labels[(slice(k // 2, None, k),) * len(size)][tuple(slice(n) for n in size)]
    return grid, centers, blocks.mean(axis=tuple(range(1, 2 * len(size), 2)))


def _neighbours(axis: int) -> tuple[tuple, tuple]:
    """Índices de las celdas con vecina detrás en ``axis`` y de esas vecinas."""
    whole = (slice(None),) * axis
    return (*whole, slice(None, -1)), (*whole, slice(1, None))


def _conductances(k: np.ndarray, air: np.ndarray, convection: float, dx: float) -> tuple[list[np.ndarray], np.ndarray]:
    """Conductancias entre celdas vecinas, por ejes, y hacia el aire, por unidad de volumen: W/(m³·K)."""
    loss, between = np.zeros(k.shape), []
    for axis in range(k.ndim):
        first, second = _neighbours(axis)
        a, b, air_a, air_b = k[first], k[second], air[first], air[second]
        with np.errstate(divide="ignore", invalid="ignore"):
            between.append(np.where(air_a | air_b, 0.0, 2 * a * b / (a + b)) / dx**2)
            # hasta la superficie hay media celda de tejido
            outer = np.where(air_a ^ air_b, 1 / (1 / convection + dx / 2 / np.maximum(a, b)), 0.0) / dx
        loss[first] += outer
        loss[second] += outer
    loss[air] = 0.0
    return between, loss
