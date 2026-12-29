"""Dispersión de primer orden en rayos X: un estimador determinista que no es el Monte Carlo.

``xray_scatter`` simula los fotones con todas sus interacciones. Aquí, en cambio, se suma por cada punto de la
sección y cada elemento del detector la señal de los fotones que **dispersan una sola vez** (Compton con
``S(x, Z)`` y Rayleigh) y llegan sin otra interacción: el flujo que le llega de la fuente, la sección eficaz por el
ángulo sólido del elemento y la atenuación del punto al detector, ésta con la energía ya rebajada por el Compton. Es lo
que hace un escáner con su modelo de dispersión: un cálculo distinto del proceso que genera la medida, por eso sirve
para saber cuánto se corrige con un modelo que no es exactamente el real.

Qué deja fuera: los fotones que interaccionan dos veces o más (la dispersión múltiple), que en un cuerpo grueso es una
parte grande de la dispersa (``docs/validacion/rayos_x.md``), y que un rayo salga por los extremos de un objeto de
longitud finita (se atenúa como si siguiera, así que la señal sale algo baja). Usa las mismas tablas de secciones
eficaces que el Monte Carlo, así que sus datos atómicos no son independientes.

Geometría, convenios del detector y normalización, los de ``xray_scatter``: el resultado es ``S/I0`` por elemento, en
las mismas unidades que ``ScatterResult.scatter_rel``, y se compara con ``ScatterResult.single_scatter_rel`` (los
fotones del Monte Carlo con una sola interacción).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..materials import xray_processes as xpr
from ..phantoms.phantom import Phantom
from .fanbeam import FanGeometry
from .projection import detector_axis
from .xray_scatter import _geometry_vector, prepare

MEC2 = xpr.MEC2_KEV
HC = xpr.HC_KEV_A


@dataclass
class FirstOrderResult:
    compton: np.ndarray  # S/I0 de los fotones con un solo Compton
    rayleigh: np.ndarray  # S/I0 de los fotones con una sola dispersión coherente
    n_points: int  # puntos de dispersión de la sección que se han sumado
    n_det: int

    @property
    def scatter_rel(self) -> np.ndarray:
        return self.compton + self.rayleigh


def energy_bins(spectrum, n: int) -> tuple[np.ndarray, np.ndarray]:
    """``n`` energías y sus probabilidades: el espectro cortado en partes de la misma probabilidad, cada una a su
    energía media (con un espectro monoenergético, una sola)."""
    w = np.asarray(spectrum.weights, float)
    e = np.asarray(spectrum.energies_kev, float)
    group = np.minimum((np.cumsum(w) - 0.5 * w) / w.sum() * n, n - 1).astype(int)
    weight = np.bincount(group, weights=w, minlength=n)
    energy = np.bincount(group, weights=w * e, minlength=n)
    keep = weight > 0
    return energy[keep] / weight[keep], weight[keep] / weight.sum()


def _compton_norm(tb, energies: np.ndarray) -> np.ndarray:
    """``integral de Klein-Nishina · S/Z`` sobre ``cos θ`` de cada material y energía: normaliza la densidad angular."""
    c = np.linspace(-1.0, 1.0, 4001)
    out = np.empty((len(tb.materials), energies.size))
    for k, e in enumerate(energies):
        eps = 1.0 / (1.0 + e / MEC2 * (1.0 - c))
        kn = eps**2 * (eps + 1.0 / eps - (1.0 - c**2))
        x = e / HC * np.sqrt(0.5 * (1.0 - c))
        for m in range(len(tb.materials)):
            f = kn * np.interp(x, tb.x_grid, tb.s_over_z[m])
            out[m, k] = float(np.sum(0.5 * (f[1:] + f[:-1]) * np.diff(c)))
    return out


def first_order_scatter(phantom: Phantom, theta_deg: float, spectrum, geometry: FanGeometry | None = None,
                        det: np.ndarray | None = None, slice_thickness: float = 0.01, det_height: float | None = None,
                        grid_acceptance_deg: float | None = None, object_length: float | None = None,
                        n_energies: int = 12, n_y: int = 3, max_points: int = 6000, prepared=None) -> FirstOrderResult:
    """Una vista: la dispersión de primer orden por elemento, con los argumentos geométricos de ``simulate_scatter``.

    ``n_energies``: partes del espectro que se calculan (cada una con su energía media); ``n_y``: puntos de la integral
    a lo largo del eje del escáner (el haz mide ``slice_thickness`` allí); ``max_points``: como mucho tantos puntos de
    dispersión de la sección (si hay más celdas, se toma una de cada bloque de ``paso x paso``, que da casi lo mismo con
    menos cuenta porque la dispersa varía despacio).
    """
    try:
        from ._numba_first_order import first_order_view
    except ImportError:
        raise ImportError("El estimador de primer orden requiere Numba: instálalo con `pip install wavesim[fast]`."
                          ) from None
    if n_energies < 1 or n_y < 1 or max_points < 1:
        raise ValueError("n_energies, n_y y max_points tienen que ser positivos")
    grid = phantom.grid
    if geometry is None and det is None:
        det = detector_axis(grid)
    prep = prepared or prepare(phantom, spectrum)
    gf, grid_f, kind, n_det = _geometry_vector(grid, theta_deg, geometry, det, slice_thickness, det_height,
                                               grid_acceptance_deg, object_length)
    tb = prep.tables
    e_k, w_k = energy_bins(spectrum, n_energies)
    # Puntos de dispersión: el tejido (tres cuartas partes del presupuesto) y el aire de alrededor, que dispersa mil
    # veces menos por celda pero ocupa mucho más (con un cilindro de 2 cm es un 4 % de la dispersa), y por eso se
    # muestrea más ralo
    f_ref = int(round(float(np.clip(spectrum.mean_energy, tb.energies_kev[0], tb.energies_kev[-1] - 1))
                      - tb.energies_kev[0]))
    strength = prep.scale * (tb.mu_coh[prep.mat, f_ref] + tb.mu_inc[prep.mat, f_ref])
    tissue = strength >= 0.01 * strength.max()
    cj, ci, area = [], [], []
    for mask, budget in ((tissue, 0.75 * max_points), (~tissue, 0.25 * max_points)):
        step = max(int(np.ceil(np.sqrt(mask.sum() / max(budget, 1)))), 1)
        jj, ii = np.nonzero(mask)
        keep = (jj % step == step // 2) & (ii % step == step // 2)  # una celda de cada bloque de paso x paso
        cj.append(jj[keep])
        ci.append(ii[keep])
        area.append(np.full(int(keep.sum()), (step * grid.dx) ** 2))
    cj, ci, area = (np.concatenate(a) for a in (cj, ci, area))
    comp, ray = np.zeros(n_det), np.zeros(n_det)
    first_order_view(prep.mat, prep.scale, grid_f, gf, kind, n_det, ci.astype(np.int64), cj.astype(np.int64), area,
                     e_k, w_k, tb.mu_pe,
                     tb.mu_coh, tb.mu_inc, float(tb.energies_kev[0]), float(tb.x_grid[1] - tb.x_grid[0]),
                     tb.s_over_z, _compton_norm(tb, e_k), tb.ray_cdf, float(tb.ray_energies_kev[0]),
                     float(tb.ray_energies_kev[1] - tb.ray_energies_kev[0]), int(n_y), comp, ray)
    return FirstOrderResult(comp, ray, int(ci.size), n_det)
