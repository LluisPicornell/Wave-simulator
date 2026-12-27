"""Lo que ``ElasticSolver3D.run`` mide en todas las celdas mientras avanza: amplitud de una onda continua y calor."""

from __future__ import annotations

import numpy as np

from .elastic_fdtd import _back


class PhasorMeter:
    """Amplitud compleja de la presión, con cuatro muestras por periodo.

    En un medio lineal y en régimen estacionario sólo hay una frecuencia: cuatro muestras la separan de una presión
    constante y dan la amplitud y la fase exactas. Repetir varios periodos promedia lo que quede del transitorio.
    """

    def __init__(self, solver, samples: int):
        self.solver, self.samples = solver, samples
        if solver.backend == "gpu":
            self.real, self.imag = (solver._gpu.gpu.zeros(solver.grid.size) for _ in range(2))
        else:
            self.real, self.imag = (np.zeros(solver.grid.shape, solver.dtype) for _ in range(2))

    def add(self, n: int) -> None:
        s = self.solver
        phase = 2.0 * np.pi * ((n + 1) % s.period_steps) / s.period_steps
        # i e^{-iωt}, con lo que un seno que empieza en t = 0 tiene fase cero
        a, b = (s.dtype(2.0 / self.samples * f(phase)) for f in (np.sin, np.cos))
        if s.backend == "gpu":
            s._gpu.add_phasor(self.real, self.imag, a, b)
        elif s.backend == "numba":
            s._nk.add_phasor(s.sxx, s.syy, s.szz, a, b, self.real, self.imag)
        else:
            p = s.pressure()
            self.real += a * p
            self.imag += b * p

    def total(self) -> np.ndarray:
        s = self.solver
        if s.backend == "gpu":
            self.real, self.imag = (s._gpu.gpu.read(v, np.empty(s.grid.shape, np.float32))
                                    for v in (self.real, self.imag))
        return self.real + 1j * self.imag


class HeatMeter3D:
    """Energía disipada en cada celda, a partir de las memorias viscoelásticas.

    Es ``elastic_fdtd._HeatMeter`` en 3D: cada mecanismo es un muelle ``dM`` en serie con un amortiguador de tiempo
    ``tau``, que disipa ``tau r · dM⁻¹ · r``. En un medio isótropo ``dM`` se invierte separando la parte del cambio de
    volumen, de módulo ``3 pi − 2 mu2``, de la del cambio de forma, de módulo ``mu2``.
    """

    def __init__(self, solver):
        if solver.anisotropic:
            raise ValueError("el calor no está implementado con hueso anisótropo en 3D")
        self.solver = solver
        # Los coeficientes y las memorias del solver llevan un factor dt cada uno: en la energía por paso se cancelan
        self.tau = np.asarray(solver.medium.tau_sigma, np.float32)
        if solver.backend == "gpu":
            self.tau, self.heat = solver._gpu.gpu.upload(self.tau), solver._gpu.gpu.zeros(solver.grid.size)
        else:
            self.heat = np.zeros(solver.grid.shape, solver.dtype)

    def add(self) -> None:
        s, mem = self.solver, self.solver.mem
        if s.backend == "gpu":
            s._gpu.add_dissipation(self.tau, self.heat)
            return
        if s.backend == "numba":
            s._nk.add_dissipation(*mem.values(), s.dt_pi_t, s.dt_mu2_t, *s.dt_mu_t.values(), self.tau,
                                  s._nb_shear_rows, self.heat)
            return
        for m, tau in enumerate(self.tau):
            a, b, c = (mem[k][m] for k in ("sxx", "syy", "szz"))
            trace = a + b + c
            pi, mu2 = s.dt_pi_t[m], s.dt_mu2_t[m]
            self.heat += tau * _ratio(trace**2 / 3, 3 * pi - 2 * mu2)
            if not s.has_shear:
                continue
            self.heat += tau * _ratio(a * a + b * b + c * c - trace**2 / 3, mu2)
            for name, axes in (("sxy", (1, 2)), ("sxz", (0, 2)), ("syz", (0, 1))):
                corners = _ratio(mem[name][m] ** 2, s.dt_mu_t[name][m])  # viven en las aristas de las celdas
                for axis in axes:
                    corners = 0.5 * (corners + _back(corners, axis))
                self.heat += tau * corners

    def total(self, every: int) -> np.ndarray:
        """Energía por unidad de volumen (J/m³); ``every`` son los pasos que hay entre dos medidas."""
        s = self.solver
        heat = s._gpu.gpu.read(self.heat, np.empty(s.grid.shape, np.float32)) if s.backend == "gpu" else self.heat
        return every * heat


def _ratio(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """``a / b``, y cero donde no hay pérdidas (``b = 0``)."""
    return np.divide(a, b, out=np.zeros_like(a), where=b != 0)

