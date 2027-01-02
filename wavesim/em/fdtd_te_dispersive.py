"""FDTD de Maxwell 2D con el campo eléctrico en el plano (modo TE) de banda ancha y tejidos dispersivos.

Es el ``em.fdtd_dispersive`` (TM) para la otra polarización: un **pulso** que cubre ``[f_min, f_max]`` y una sola
simulación dan el fasor a muchas frecuencias, con la permitividad de Debye multipolo de cada tejido. Las ecuaciones
de ``em.fdtd_te`` pasan a

    eps0 eps_inf dEx/dt + sigma Ex + sum_k Jx_k = -dHy/dz        eps0 eps_inf dEz/dt + sigma Ez + sum_k Jz_k = dHy/dx
    J_k^{n+1} = kappa_k J_k^n + beta_k (E^{n+1} - E^n)           (ecuación auxiliar de cada polo, por componente)

con los mismos ``kappa`` y ``beta`` que en TM (Taflove y Hagness, cap. 9). El material de cada nodo de E es la media de
las dos celdas que lo comparten, como en banda estrecha, y las corrientes de polarización viven en los nodos de E.

Se acumula la DFT de Ex, Ez (en ``t = (n + 1) dt``) y Hy (en ``(n + 1/2) dt``) por bloques. Con Numba, el paso de
tiempo usa los núcleos de ``em._numba_fdtd``.
"""

from __future__ import annotations

import time
import warnings
from dataclasses import dataclass

import numpy as np

from ..core.progress import Progress, report
from ..materials.acoustic import ACOUSTIC
from ..materials.dispersive import DebyeMedium, TissueDebyeModel
from ..phantoms.phantom import Phantom
from .fdtd_dispersive import debye_medium_for, wideband_pulse, wideband_pulse_params
from .fdtd_te import C0, EPS0, MaxwellTESolver, TEResult


@dataclass
class BroadbandTEResult:
    """Fasores de Ex, Ez y Hy a ``freqs`` (por unidad de la onda incidente, o de la fuente sinusoidal equivalente).

    Cada uno tiene forma ``(nf, nz, nx)`` o, con monitor, ``(nf, n_puntos)`` con las celdas ``points = (j, i)``.
    Mismo convenio que el solver de banda estrecha de esta polarización (``e^{+jwt}``) y nodos de la malla de Yee: Ex
    en la cara de abajo de cada celda, Ez en la de la derecha y Hy en el centro. ``source_spectrum`` es la DFT del
    pulso inyectado.
    """

    freqs: np.ndarray
    ex: np.ndarray
    ez: np.ndarray
    hy: np.ndarray
    points: tuple[np.ndarray, np.ndarray] | None
    medium: DebyeMedium
    source_spectrum: np.ndarray
    dt: float
    steps: int
    elapsed_s: float
    density: np.ndarray
    cell_area: float

    def permittivity(self, i: int) -> np.ndarray:
        """Permitividad compleja de cada celda a ``freqs[i]``."""
        return self.medium.complex_permittivity(self.freqs[i])

    def at(self, i: int) -> TEResult:
        """Resultado a ``freqs[i]`` con el mismo formato que el solver de banda estrecha (con SAR)."""
        if self.points is not None:
            raise ValueError("at() necesita el campo completo (simulación sin monitor)")
        f = float(self.freqs[i])
        eps = self.permittivity(i)
        sigma = -eps.imag * 2.0 * np.pi * f * EPS0
        out = TEResult(f, self.ex[i], self.ez[i], self.hy[i], eps.real, sigma, np.zeros_like(sigma), self.dt,
                       self.steps, self.elapsed_s, cell_area=self.cell_area)
        out.sar = sigma * np.sum(np.abs(out.center) ** 2, axis=0) / (2.0 * self.density)
        return out


class BroadbandMaxwellTESolver(MaxwellTESolver):
    """FDTD con el campo en el plano, tejidos de Debye multipolo y una fuente de pulso de banda ancha.

    - ``band = (f_min, f_max)``: banda del pulso y del ajuste de Debye.
    - ``model`` y ``medium``: como en ``BroadbandMaxwellTMSolver`` (ajuste de los tejidos, o mapas por celda que lo
      sustituyen).

    La CPML usa ``f_ref = f_min`` para el término CFS, de modo que absorbe toda la banda. Fuentes: las de
    ``MaxwellTESolver`` (onda plana, dipolo y espira); con la onda plana se normaliza a 1 V/m incidente a cada
    frecuencia, con las otras, a la respuesta a una excitación sinusoidal de amplitud ``e0`` (como en banda estrecha).
    """

    def __init__(self, phantom: Phantom, band: tuple[float, float], n_poles: int | None = None, npml: int = 20,
                 cfl: float = 0.95, dtype=np.float64, model: TissueDebyeModel | None = None,
                 medium: DebyeMedium | None = None, backend: str = "auto"):
        self.band = (float(band[0]), float(band[1]))
        self.f0, self.phantom, self.grid = self.band[0], phantom, phantom.grid
        g = self.grid
        self.model, self.medium = debye_medium_for(phantom, self.band, n_poles, model, medium)
        medium = self.medium
        n_max = float(np.abs(np.sqrt(medium.complex_permittivity(self.band[1]))).max())
        self.points_per_wavelength = C0 / (self.band[1] * n_max * g.dx)
        if self.points_per_wavelength < 10:
            warnings.warn(f"Sólo {self.points_per_wavelength:.1f} puntos por longitud de onda a f_max en el tejido: "
                          "reduce dx.", stacklevel=2)
        self._setup_yee(npml, cfl, dtype, self.band[0], backend)
        dt = self.dt
        self.eps_r = np.asarray(medium.eps_inf, dtype=float)  # para la normalización de la lámina de la onda plana
        self.sigma = np.asarray(medium.sigma, dtype=float)
        # Sólo se integran los polos que tienen amplitud en alguna celda
        active = [k for k in range(medium.n_poles) if np.any(medium.delta_eps[k] > 0)]
        tau = np.asarray(medium.tau, dtype=float)[active]
        d_eps = np.asarray(medium.delta_eps, dtype=float)[active].reshape((len(active),) + g.shape)
        self._tau = tau  # de los polos activos: los de ``_node`` y ``_j``
        self.kappa = ((2.0 * tau - dt) / (2.0 * tau + dt)).astype(dtype)
        self.g = (0.5 * (1.0 + self.kappa)).astype(dtype)
        self._node: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        self._j: dict[str, np.ndarray] = {}
        self._beta: dict[str, np.ndarray] = {}
        for name, axis in (("x", 0), ("z", 1)):
            # media de las dos celdas que comparten el nodo (la de abajo para Ex, la de la derecha para Ez)
            def node(a, axis=axis):
                return 0.5 * (a + np.roll(a, -1, axis=a.ndim - 2 + axis))
            eps_inf, sigma, dd = node(np.asarray(medium.eps_inf, dtype=float)), node(self.sigma), node(d_eps)
            self._node[name] = (eps_inf, sigma, dd)
            beta = 2.0 * EPS0 * dd / (2.0 * tau[:, None, None] + dt)
            eps_dt = EPS0 * eps_inf / dt
            half_beta = 0.5 * beta.sum(axis=0)
            denom = eps_dt + 0.5 * sigma + half_beta
            setattr(self, f"ca_{name}", ((eps_dt - 0.5 * sigma + half_beta) / denom).astype(dtype))
            setattr(self, f"cb_{name}", (1.0 / denom).astype(dtype))
            self._beta[name] = beta.astype(dtype)
            self._j[name] = np.zeros((len(active),) + g.shape, dtype)
        self._tmp = np.zeros_like(self._j["x"])
        self._e_old = np.zeros(g.shape, dtype)

    # --- fuente -------------------------------------------------------------------------------------------
    def incident_factor(self, freqs: np.ndarray) -> np.ndarray:
        """``eta(w) / eta_inf`` en el primer nodo de la lámina: la onda emitida por unidad de pulso."""
        _, rows, cols, _ = self._src[0]
        j, i = int(rows[0]), int(cols[0])
        eps_inf, sigma, dd = self._node["x"]
        cell = DebyeMedium(float(eps_inf[j, i]), float(sigma[j, i]), dd[:, j, i], self._tau)
        return np.sqrt(cell.eps_inf / cell.complex_permittivity(freqs))

    def _check_sheet(self) -> None:
        _, rows, cols, _ = self._src[0]
        eps_inf, sigma, dd = self._node["x"]
        params = np.vstack([eps_inf[rows, cols], sigma[rows, cols], dd[:, rows, cols]])
        if np.ptp(params, axis=1).max() > 1e-9 * max(float(np.abs(params).max()), 1.0):
            warnings.warn("La fuente cruza medios distintos: la onda emitida no es uniforme en banda ancha. "
                          "Colócala en una zona homogénea (p. ej. el agua o el aire de fuera del fantoma).",
                          stacklevel=3)

    # --- avance -------------------------------------------------------------------------------------------
    def _step_pulse(self, drive: float | None) -> None:
        """Un paso: Hy medio paso, Ex y Ez con sus corrientes de polarización y luego la fuente ``drive``."""
        if self.backend == "numba":
            self._advance_e_numba(self._j["x"], self._j["z"], self.kappa, self._beta["x"], self._beta["z"], self.g)
            if drive is not None:
                for kind, rows, cols, scale in self._src:
                    name = kind[1]
                    src = scale * drive
                    getattr(self, kind)[rows, cols] -= src
                    # J_k es lineal en E^{n+1}: el kernel no vio la fuente, se añade su parte aquí
                    self._j[name][:, rows, cols] -= self._beta[name][:, rows, cols] * src
            return
        self.hy += self.ch * (self._deriv("ez_x", self.ez, 1, False) - self._deriv("ex_z", self.ex, 0, False))
        rot = {"x": -self._deriv("hy_z", self.hy, 0, True), "z": self._deriv("hy_x", self.hy, 1, True)}
        poles = self._j["x"].shape[0] > 0
        for name, field in (("x", self.ex), ("z", self.ez)):
            curl = rot[name]
            if poles:
                curl = curl - np.tensordot(self.g, self._j[name], axes=1)
                np.copyto(self._e_old, field)
            field *= getattr(self, f"ca_{name}")
            field += getattr(self, f"cb_{name}") * curl
            if drive is not None:
                for kind, rows, cols, scale in self._src:
                    if kind == f"e{name}":
                        field[rows, cols] -= scale * drive  # J_k lo recoge al restar E^n a E^{n+1}, ya con la fuente
            if poles:
                self._j[name] *= self.kappa[:, None, None]
                np.subtract(field, self._e_old, out=self._e_old)
                np.multiply(self._beta[name], self._e_old, out=self._tmp)
                self._j[name] += self._tmp

    def run(self, freqs: np.ndarray | None = None, monitor: np.ndarray | None = None, t_max: float | None = None,
            decay: float = 1e-6, edge_db: float = -20.0, block: int = 64,
            progress: Progress = False) -> BroadbandTEResult:
        """Emite el pulso y acumula la DFT de Ex, Ez y Hy hasta que el campo decae.

        - ``freqs``: frecuencias de salida (por defecto 41 log-espaciadas en la banda).
        - ``monitor``: máscara ``(nz, nx)`` de las celdas en las que se guarda el fasor (``None`` = todas).
        - Se para cuando, terminado el pulso, el máximo de ``|E|`` en el monitor durante un bloque baja de ``decay``
          veces el máximo alcanzado, o en ``t_max``.
        """
        if not self._src:
            self.set_plane_wave_source()
        plane = self._kind == "plane"
        if plane:
            self._check_sheet()
        g = self.grid
        f_lo, f_hi = self.band
        freqs = np.geomspace(f_lo, f_hi, 41) if freqs is None else np.atleast_1d(np.asarray(freqs, dtype=float))
        _, _, t0 = wideband_pulse_params(f_lo, f_hi, edge_db)
        t_pulse = 2.0 * t0
        if t_max is None:
            n_max = float(np.abs(np.sqrt(self.medium.complex_permittivity(f_lo))).max())
            t_max = t_pulse + 10.0 * (g.width + g.depth) * n_max / C0 + 5.0 / f_lo
        nt = int(np.ceil(t_max / self.dt))
        stride = max(int(1.0 / (6.0 * 1.5 * max(f_hi, freqs.max()) * self.dt)), 1)
        w = 2.0 * np.pi * freqs
        sel = None if monitor is None else np.asarray(monitor, dtype=bool)
        npts = g.nx * g.nz if sel is None else int(sel.sum())
        acc = {k: (np.zeros((freqs.size, npts)), np.zeros((freqs.size, npts))) for k in ("ex", "ez", "hy")}
        buf = {k: np.zeros((block, npts)) for k in acc}
        t_buf = np.zeros(block)
        nb, peak, steps, t0_wall = 0, 0.0, nt, time.time()
        for n in range(nt):
            t_src = (n + 0.5) * self.dt
            self._step_pulse(wideband_pulse(t_src, f_lo, f_hi, edge_db) if t_src <= t_pulse else None)
            report(progress, n, nt)  # puede acabar antes: el campo decae
            if n % stride == 0:
                for k, field in (("ex", self.ex), ("ez", self.ez), ("hy", self.hy)):
                    buf[k][nb] = field.ravel() if sel is None else field[sel]
                t_buf[nb] = (n + 1) * self.dt
                nb += 1
                if nb == block:
                    self._flush(acc, buf, t_buf, nb, w, stride)
                    nb = 0
                    m = float(max(np.abs(buf["ex"]).max(), np.abs(buf["ez"]).max()))
                    peak = max(peak, m)
                    if t_src > t_pulse and m <= decay * peak:
                        steps = n + 1
                        break
        if nb:
            self._flush(acc, buf, t_buf, nb, w, stride)
        n_src = int(np.ceil(t_pulse / self.dt)) + 1
        t_s = (np.arange(n_src) + 0.5) * self.dt
        spectrum = np.exp(-1j * np.outer(w, t_s)) @ wideband_pulse(t_s, f_lo, f_hi, edge_db) * self.dt
        # Mismo convenio que la banda estrecha: la respuesta a un seno de amplitud 1 (la onda plana, a 1 V/m incidente)
        norm = 1j * spectrum * (self.incident_factor(freqs) if plane else 1.0)
        out = {}
        for k, (re, im) in acc.items():
            ph = (re + 1j * im) / norm[:, None]
            out[k] = ph.reshape((freqs.size,) + g.shape) if sel is None else ph
        # Hy se midió medio paso antes: la fase de e^{-jwt} con (n + 1/2) dt ya está en ``_flush``
        rho = self.phantom.property_map(lambda k: ACOUSTIC[k].density, physics="acoustic")
        return BroadbandTEResult(freqs, out["ex"], out["ez"], out["hy"], None if sel is None else np.nonzero(sel),
                                 self.medium, spectrum, self.dt, steps, time.time() - t0_wall, rho, g.dx**2)

    def _flush(self, acc, buf, t_buf, nb, w, stride) -> None:
        # DFT por bloques: dos productos de matrices reales por campo. Hy se registró después del medio paso de H
        # de este mismo paso, o sea a (n + 1/2) dt: medio paso antes que E.
        h = stride * self.dt
        for k, (re, im) in acc.items():
            t = t_buf[:nb] - (0.5 * self.dt if k == "hy" else 0.0)
            ph = np.outer(w, t)
            re += (np.cos(ph) * h) @ buf[k][:nb]
            im -= (np.sin(ph) * h) @ buf[k][:nb]
