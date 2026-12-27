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

Límites: riego constante, vasos a la temperatura de la sangre y sin cambios de los tejidos al calentarse.

Validación en ``docs/validacion/termico.md``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .core.grid import Grid2D
from .core.grid3d import Grid3D
from .core.progress import Progress, report
from .materials.acoustic import ACOUSTIC
from .materials.thermal import THERMAL
from .phantoms.limb3d import Phantom3D
from .phantoms.phantom import TISSUE_INDEX, Phantom

BODY_TEMPERATURE = 37.0
#: Densidad (kg/m³) y calor específico (J/(kg·K)) de la sangre que riega los tejidos.
BLOOD = (ACOUSTIC["blood"].density, THERMAL["blood"].heat_capacity)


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


def cem43_rate(temperature: np.ndarray) -> np.ndarray:
    """Minutos equivalentes a 43 °C por minuto (Sapareto y Dewey): R = 0.5 por encima de 43 °C y 0.25 por debajo."""
    d = temperature - 43.0
    return np.exp2(np.where(d > 0, d, 2.0 * d))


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
    progress: Progress = False,
) -> HeatingResult:
    """Calienta ``phantom`` con ``power`` (W/m³, un valor por celda) durante ``exposure`` segundos y espera ``cooling``.

    ``convection``: W/(m²·K) entre la piel y el aire; 10 es aire en reposo con la radiación incluida. ``dx`` agrupa
    las celdas del fantoma hasta más o menos ese tamaño: el calor se difunde y no necesita la malla de la onda.
    ``samples``: instantes que guarda la curva del punto más caliente.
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
    loss += perfusion
    total = loss.copy()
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

    rate, source = dt / capacity, dt * q / capacity

    def step(rise: np.ndarray, on: bool) -> np.ndarray:
        flow = -loss * rise
        for axis, first, second in sides:
            crossing = between[axis] * (rise[second] - rise[first])
            flow[first] += crossing
            flow[second] -= crossing
        flow *= rate
        flow += rise
        if on:
            flow += source
        return flow

    # Con la fuente constante todo sube hasta que se apaga, y después el máximo ya sólo baja: el punto más caliente es
    # el que lo es en ese momento. Buscarlo antes evita guardar el campo entero de cada instante para su curva.
    rise = np.zeros(grid.shape)
    for n in range(1, n_on + 1):
        rise = step(rise, True)
        report(progress, n, n_on + steps)
    hot = np.unravel_index(int(np.argmax(rise)), rise.shape)

    rise = np.zeros(grid.shape)
    peak, dose = np.zeros(grid.shape), np.zeros(grid.shape)
    kept = np.unique(np.linspace(0, steps, samples + 1).astype(int))
    curve = [0.0]
    for n in range(1, steps + 1):
        rise = step(rise, n <= n_on)
        np.maximum(peak, rise, out=peak)
        dose += cem43_rate(baseline + rise) * (dt / 60)
        if n == kept[len(curve)]:
            curve.append(float(rise[hot]))
        report(progress, n_on + n, n_on + steps)
    axes = (grid.x, grid.z) if peak.ndim == 2 else (grid.x, grid.y, grid.z)
    dose[air] = 0.0
    return HeatingResult(grid, baseline + peak, baseline + rise, dose, dt * kept, baseline + np.array(curve),
                         tuple(float(a[i]) for a, i in zip(axes, reversed(hot))))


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
