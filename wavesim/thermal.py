"""Calentamiento de los tejidos: ecuación del calor con riego sanguíneo (Pennes) y dosis térmica.

    rho c dT/dt = div(k grad T) − w (T − T_sangre) + q

``q`` (W/m³) es la potencia que deja una onda: ``SimulationResult.heat`` del ultrasonido (energía de un disparo por
los disparos que haya por segundo) o ``rho · SAR`` de las microondas. ``w = rho · riego · rho_s c_s`` es el calor que
se lleva la sangre.

Se calcula el aumento sobre una temperatura de partida uniforme e igual a la de la sangre (37 °C), en la que el calor
del metabolismo y las pérdidas ya están compensados. El aire no conduce: el calor sale por la superficie en contacto
con él con un coeficiente ``convection``. El agua y el gel conducen como un tejido más, sin moverse.

Límites: 2D (no hay salida de calor hacia los lados del plano: en exposiciones largas y focos pequeños el aumento
sale mayor que el real), riego constante, vasos a la temperatura de la sangre y sin cambios de los tejidos al
calentarse.

Validación en ``docs/validacion/termico.md``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .core.grid import Grid2D
from .core.progress import Progress, report
from .materials.acoustic import ACOUSTIC
from .materials.thermal import THERMAL
from .phantoms.phantom import TISSUE_INDEX, Phantom

BODY_TEMPERATURE = 37.0
#: Densidad (kg/m³) y calor específico (J/(kg·K)) de la sangre que riega los tejidos.
BLOOD = (ACOUSTIC["blood"].density, THERMAL["blood"].heat_capacity)


@dataclass
class HeatingResult:
    """Temperaturas en °C sobre ``grid``; ``t`` en s."""

    grid: Grid2D
    peak: np.ndarray  # la más alta que alcanza cada celda
    final: np.ndarray  # al acabar la simulación
    dose: np.ndarray  # minutos equivalentes a 43 °C (CEM43)
    t: np.ndarray
    hottest: np.ndarray  # temperatura del punto más caliente en cada instante
    hottest_point: tuple[float, float]  # (x, z) en m


def cem43_rate(temperature: np.ndarray) -> np.ndarray:
    """Minutos equivalentes a 43 °C por minuto (Sapareto y Dewey): R = 0.5 por encima de 43 °C y 0.25 por debajo."""
    d = temperature - 43.0
    return np.exp2(np.where(d > 0, d, 2.0 * d))


def simulate_heating(
    phantom: Phantom,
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
    ph = Phantom(grid, labels)
    air = labels == TISSUE_INDEX["air"]
    q = np.where(air, 0.0, q)
    capacity = ph.property_map(lambda key: ACOUSTIC[key].density * THERMAL[key].heat_capacity)
    perfusion = ph.property_map(lambda key: ACOUSTIC[key].density * THERMAL[key].perfusion * 1e-6 / 60
                                * BLOOD[0] * BLOOD[1])
    kx, kz, loss = _conductances(ph.property_map(lambda key: THERMAL[key].conductivity), air, convection, grid.dx)
    loss += perfusion
    total = loss.copy()
    total[:, 1:] += kx
    total[:, :-1] += kx
    total[1:] += kz
    total[:-1] += kz
    # Paso estable y sin sobreoscilaciones, y al menos 500 pasos para que el Euler explícito no pierda precisión
    dt_max = min(0.9 * float(np.min(capacity / np.maximum(total, 1e-30))), (exposure + cooling) / 500)
    n_on = int(np.ceil(exposure / dt_max))
    dt = exposure / n_on
    steps = n_on + int(round(cooling / dt))

    rise = np.zeros(grid.shape)
    peak, dose = np.zeros(grid.shape), np.zeros(grid.shape)
    rate, source, step_of = dt / capacity, dt * q / capacity, np.unique(np.linspace(0, steps, samples + 1).astype(int))
    history = {0: rise}
    for n in range(1, steps + 1):
        flow = -loss * rise
        fx, fz = kx * np.diff(rise, axis=1), kz * np.diff(rise, axis=0)
        flow[:, :-1] += fx
        flow[:, 1:] -= fx
        flow[:-1] += fz
        flow[1:] -= fz
        rise = rise + rate * flow
        if n <= n_on:
            rise += source
        np.maximum(peak, rise, out=peak)
        dose += cem43_rate(baseline + rise) * (dt / 60)
        if n in step_of:
            history[n] = rise
        report(progress, n, steps)
    j, i = np.unravel_index(int(np.argmax(np.where(air, -np.inf, peak))), peak.shape)
    dose[air] = 0.0
    return HeatingResult(grid, baseline + peak, baseline + rise, dose, dt * np.array(list(history)),
                         baseline + np.array([h[j, i] for h in history.values()]), (float(grid.x[i]), float(grid.z[j])))


def _group(ph: Phantom, power: np.ndarray, k: int) -> tuple[Grid2D, np.ndarray, np.ndarray]:
    """Junta bloques de ``k x k`` celdas: la potencia se promedia y el tejido es el del centro del bloque."""
    g = ph.grid
    nz, nx = g.nz // k, g.nx // k
    grid = Grid2D(nx, nz, k * g.dx, g.x0 + (k - 1) / 2 * g.dx, g.z0 + (k - 1) / 2 * g.dx)
    blocks = power[: nz * k, : nx * k].reshape(nz, k, nx, k).mean(axis=(1, 3))
    return grid, ph.labels[k // 2 :: k, k // 2 :: k][:nz, :nx], blocks


def _conductances(k: np.ndarray, air: np.ndarray, convection: float, dx: float):
    """Conductancias entre celdas vecinas y hacia el aire, por unidad de volumen: W/(m³·K)."""
    loss = np.zeros(k.shape)

    def faces(a, b, air_a, air_b):
        with np.errstate(divide="ignore", invalid="ignore"):
            inner = np.where(air_a | air_b, 0.0, 2 * a * b / (a + b)) / dx**2
            # hasta la superficie hay media celda de tejido
            outer = np.where(air_a ^ air_b, 1 / (1 / convection + dx / 2 / np.maximum(a, b)), 0.0) / dx
        return inner, outer

    kx, out_x = faces(k[:, :-1], k[:, 1:], air[:, :-1], air[:, 1:])
    kz, out_z = faces(k[:-1], k[1:], air[:-1], air[1:])
    loss[:, :-1] += out_x
    loss[:, 1:] += out_x
    loss[:-1] += out_z
    loss[1:] += out_z
    loss[air] = 0.0
    return kx, kz, loss
