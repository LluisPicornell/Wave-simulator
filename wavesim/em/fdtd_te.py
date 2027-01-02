"""Solver FDTD de Maxwell 2D (modo TEy) para radiofrecuencia, microondas y ondas milimétricas.

Campo eléctrico **en el plano** (Ex, Ez) y magnético perpendicular a él (Hy):

    mu0 dHy/dt = dEz/dx - dEx/dz
    eps dEx/dt + sigma Ex = -dHy/dz
    eps dEz/dt + sigma Ez =  dHy/dx

Es la otra polarización del plano: en ``em.fdtd_tm`` el campo eléctrico sale del plano y nunca cruza una interfaz;
aquí tiene componente normal a las interfaces, que es el caso de una antena tumbada en el plano o de una onda que
llega con el campo en él. La malla de Yee pone Hy en el centro de la celda ``(j, i)``, Ex en la cara de abajo
``(j - 1/2, i)`` y Ez en la de la izquierda ``(j, i - 1/2)``; el material de cada nodo de E es la media de las dos
celdas que lo comparten, como en el solver 3D. Dicho de otro modo, Ex vive en la cara de abajo de la celda que
tiene debajo: con el índice ``(j, i)`` de cada array se entiende Hy en ``(j, i)``, Ex en ``(j + 1/2, i)`` y Ez en
``(j, i + 1/2)``.

Cada tejido se describe por su ``eps'`` y su conductividad efectiva a la frecuencia de trabajo (modelo de Gabriel):
una simulación de banda estrecha, con onda continua y el fasor del campo sacado del régimen estacionario con una DFT
de un solo punto. Rango práctico y límites, los mismos que en el modo TM. Validación en
``docs/validacion/maxwell.md``.
"""

from __future__ import annotations

import time
import warnings
from dataclasses import dataclass

import numpy as np

from ..core.pml import CPMLDerivative
from ..core.progress import Progress, report
from ..core.signals import ramped_sine
from ..materials import dielectric
from ..materials.acoustic import ACOUSTIC
from ..phantoms.phantom import Phantom
from .fdtd_tm import YeeTMGrid

C0, EPS0, MU0 = dielectric.C0, dielectric.EPS0, dielectric.MU0
ETA0 = np.sqrt(MU0 / EPS0)


@dataclass
class TEResult:
    """Fasores del régimen estacionario, en los nodos de la malla de Yee.

    ``ex`` y ``ez`` son los de las caras (la de abajo y la de la derecha de cada celda) y ``hy`` el del centro. Son
    los de una onda incidente de 1 V/m, o los de la amplitud que se le haya dado a la fuente. En el centro de cada
    celda hace falta la media de dos nodos, así que la primera fila y la primera columna, que están dentro de la capa
    absorbente, no valen.
    """

    f0: float
    ex: np.ndarray
    ez: np.ndarray
    hy: np.ndarray
    eps_r: np.ndarray
    sigma: np.ndarray
    sar: np.ndarray  # W/kg
    dt: float
    steps: int
    elapsed_s: float
    cell_area: float = 0.0  # dx², para la potencia

    @property
    def center(self) -> np.ndarray:
        """``(2, nz, nx)``: Ex y Ez en el centro de cada celda, media de sus dos nodos."""
        ex = 0.5 * (self.ex + np.roll(self.ex, 1, axis=0))
        ez = 0.5 * (self.ez + np.roll(self.ez, 1, axis=1))
        return np.stack([ex, ez])

    @property
    def amplitude(self) -> np.ndarray:
        """``|E|`` en el centro de cada celda (V/m, amplitud)."""
        return np.sqrt(np.sum(np.abs(self.center) ** 2, axis=0))

    @property
    def heat(self) -> np.ndarray:
        """Potencia media absorbida (W/m³)."""
        return 0.5 * self.sigma * np.sum(np.abs(self.center) ** 2, axis=0)

    @property
    def absorbed_power(self) -> float:
        """W por metro de profundidad."""
        return float(self.heat.sum(dtype=float) * self.cell_area)


class MaxwellTESolver:
    """FDTD de banda estrecha con el campo eléctrico en el plano.

    ``eps_map`` (opcional) sustituye la permitividad relativa compleja ``eps' - j eps''`` por celda que se calcularía
    del fantoma; el fantoma sigue dando la malla y la densidad para el SAR. ``backend``: como en el modo TM
    (``"auto"``, ``"numpy"`` o ``"numba"``).
    """

    def __init__(self, phantom: Phantom, f0: float, npml: int = 20, cfl: float = 0.95, dtype=np.float64,
                 eps_map: np.ndarray | None = None, backend: str = "auto"):
        self.f0, self.phantom, self.grid = float(f0), phantom, phantom.grid
        g = self.grid
        tissues = phantom.property_tissues()
        eps_c = {k: complex(dielectric.complex_permittivity(k, f0)) for k in tissues}
        if eps_map is None:
            eps_map = phantom.property_map(lambda k: eps_c[k], dtype=complex, physics="dielectric")
            n_max = max(abs(np.sqrt(eps_c[k])) for k in tissues)
        else:
            eps_map = np.asarray(eps_map, dtype=complex)
            if eps_map.shape != g.shape:
                raise ValueError(f"eps_map tiene forma {eps_map.shape}, la malla {g.shape}")
            n_max = float(np.abs(np.sqrt(eps_map)).max())
        self.eps_r = eps_map.real.copy()
        self.sigma = -eps_map.imag * 2.0 * np.pi * self.f0 * EPS0
        self.points_per_wavelength = C0 / (self.f0 * n_max * g.dx)
        if self.points_per_wavelength < 10:
            warnings.warn(f"Sólo {self.points_per_wavelength:.1f} puntos por longitud de onda en el tejido: "
                          "reduce dx.", stacklevel=2)
        self._setup_yee(npml, cfl, dtype, self.f0, backend)
        # Material de cada nodo de E: media de las dos celdas que lo comparten (la de abajo para Ex, la de la derecha
        # para Ez); en el último borde se repite la del borde, que está dentro de la capa absorbente.
        for name, axis in (("x", 0), ("z", 1)):
            eps = 0.5 * (self.eps_r + np.roll(self.eps_r, -1, axis=axis)) * EPS0
            lose = 0.25 * (self.sigma + np.roll(self.sigma, -1, axis=axis)) * self.dt
            setattr(self, f"ca_{name}", ((eps - lose) / (eps + lose)).astype(dtype))
            setattr(self, f"cb_{name}", (self.dt / (eps + lose)).astype(dtype))

    def _setup_yee(self, npml: int, cfl: float, dtype, f_ref: float, backend: str) -> None:
        """Paso de tiempo, campos, derivadas y CPML (el término CFS ajustado a ``f_ref``); lo comparten los solvers."""
        g = self.grid
        self.npml, self.dt = npml, cfl * g.dx / (C0 * np.sqrt(2.0))
        self.ch, self.inv_dx = self.dt / MU0, 1.0 / g.dx
        self.hy = np.zeros(g.shape, dtype)
        self.ex, self.ez = np.zeros(g.shape, dtype), np.zeros(g.shape, dtype)
        self.d = {name: np.zeros(g.shape, dtype) for name in ("hy_z", "hy_x", "ex_z", "ez_x")}
        kw = dict(npml=npml, dx=g.dx, dt=self.dt, c_max=C0, f_ref=f_ref, dtype=dtype)
        self.pml = {
            "hy_z": CPMLDerivative(g.shape, 0, True, **kw),
            "hy_x": CPMLDerivative(g.shape, 1, True, **kw),
            "ex_z": CPMLDerivative(g.shape, 0, False, **kw),
            "ez_x": CPMLDerivative(g.shape, 1, False, **kw),
        }
        self._src: list[tuple[str, np.ndarray, np.ndarray, np.ndarray]] = []
        self._kind = ""  # qué fuente hay: "plane", "point" o "loop"
        self.backend = YeeTMGrid._resolve_backend(backend, dtype)
        if self.backend == "numba":
            from . import _numba_fdtd as nk

            self._nk = nk
            # Los kernels actualizan los psi de la CPML in situ: comparten memoria con self.pml
            self._pk = {name: nk.pack_pml(cp) for name, cp in self.pml.items()}

    # --- fuentes --------------------------------------------------------------------------------------------
    def set_plane_wave_source(self, z: float | None = None, e0: float = 1.0) -> None:
        """Lámina de corriente en x que emite una onda plana de amplitud ``e0`` hacia abajo (y hacia arriba)."""
        g = self.grid
        z = z if z is not None else g.z0 + (self.npml + 2) * g.dx
        j = g.index_of(0.0, z)[0]
        rows, cols = np.full(g.nx, j), np.arange(g.nx)
        self._src, self._kind = [("ex", rows, cols, self._sheet_scale(rows, cols, e0))], "plane"

    def set_point_source(self, x: float, z: float, e0: float = 1.0, axis: str = "x") -> None:
        """Dipolo corto tumbado en el plano, a lo largo de ``x`` o de ``z``: una celda de corriente."""
        if axis not in ("x", "z"):
            raise ValueError("axis tiene que ser 'x' o 'z': el dipolo va en el plano")
        j, i = self.grid.index_of(x, z)
        rows, cols = np.array([j]), np.array([i])
        scale = getattr(self, f"cb_{axis}")[rows, cols] * e0 / self.grid.dx
        self._src, self._kind = [(f"e{axis}", rows, cols, scale)], "point"

    def set_loop_source(self, x: float, z: float, radius: float, e0: float = 1.0) -> None:
        """Espira de corriente perpendicular al plano: cuatro tramos de Ex y Ez alrededor de un cuadrado.

        El campo magnético que crea es el de una antena de bucle pequeña, que es como se mide el campo cercano de las
        bobinas de resonancia y de los lectores sin contacto. ``radius``: medio lado del cuadrado (m).
        """
        g = self.grid
        half = max(int(round(radius / g.dx)), 1)
        j, i = g.index_of(x, z)
        along = np.arange(-half, half)
        self._src, self._kind = [], "loop"
        for name, rows, cols, sign in (
                ("ex", np.full(2 * half, j - half), i + along, +1.0),
                ("ex", np.full(2 * half, j + half), i + along, -1.0),
                ("ez", j + along, np.full(2 * half, i - half), -1.0),
                ("ez", j + along, np.full(2 * half, i + half), +1.0)):
            rows, cols = np.clip(rows, 0, g.nz - 1), np.clip(cols, 0, g.nx - 1)
            scale = getattr(self, f"cb_{name[1]}")[rows, cols] * sign * e0 / g.dx
            self._src.append((name, rows, cols, scale))

    def _sheet_scale(self, rows: np.ndarray, cols: np.ndarray, e0: float) -> np.ndarray:
        """Corriente que da ``e0`` a cada lado de la lámina: ``J_s = 2 e0 / eta`` del medio donde está."""
        eta = ETA0 / np.sqrt(self.eps_r[rows, cols])
        return self.cb_x[rows, cols] * 2.0 * e0 / (eta * self.grid.dx)

    # --- avance ---------------------------------------------------------------------------------------------
    def _deriv(self, name: str, f: np.ndarray, axis: int, forward: bool) -> np.ndarray:
        out = self.d[name]
        if axis == 0:
            o = out[:-1, :] if forward else out[1:, :]
            np.subtract(f[1:, :], f[:-1, :], out=o)
        else:
            o = out[:, :-1] if forward else out[:, 1:]
            np.subtract(f[:, 1:], f[:, :-1], out=o)
        o *= self.inv_dx
        self.pml[name].apply(out)
        return out

    def _step(self, drive: float) -> None:
        """Un paso completo: Hy medio paso, luego Ex y Ez."""
        if self.backend == "numba":
            none = np.zeros((0,) + self.grid.shape)  # banda estrecha: sin polos de Debye
            self._advance_e_numba(none, none, none[:, 0, 0], none, none, none[:, 0, 0])
            for name, rows, cols, scale in self._src:
                getattr(self, name)[rows, cols] -= scale * drive
            return
        self.hy += self.ch * (self._deriv("ez_x", self.ez, 1, False) - self._deriv("ex_z", self.ex, 0, False))
        curl_x, curl_z = self._deriv("hy_z", self.hy, 0, True), self._deriv("hy_x", self.hy, 1, True)
        self.ex *= self.ca_x
        self.ex -= self.cb_x * curl_x
        self.ez *= self.ca_z
        self.ez += self.cb_z * curl_z
        for name, rows, cols, scale in self._src:
            getattr(self, name)[rows, cols] -= scale * drive

    def _advance_e_numba(self, jx, jz, kappa, beta_x, beta_z, gk) -> None:
        """Backend Numba: Hy medio paso y luego Ex y Ez, sin las fuentes."""
        self._nk.step_h_te(self.hy, self.ex, self.ez, self.inv_dx, self.ch, self._pk["ex_z"], self._pk["ez_x"])
        self._nk.step_e_te(self.hy, self.ex, self.ez, self.ca_x, self.cb_x, self.ca_z, self.cb_z, self.inv_dx,
                           self._pk["hy_z"], self._pk["hy_x"], jx, jz, kappa, beta_x, beta_z, gk)

    def run(self, n_periods_steady: float = 4.0, settle_time: float | None = None,
            progress: Progress = False) -> TEResult:
        """Emite una onda continua hasta el régimen estacionario y extrae los fasores a ``f0``."""
        if not self._src:
            self.set_plane_wave_source()
        g, period = self.grid, 1.0 / self.f0
        steps_per_period = period / self.dt
        if settle_time is None:
            n_max = np.sqrt(self.eps_r.max())
            settle_time = 3 * period + 3.0 * (g.width + g.depth) * n_max / C0
        nt_settle = int(np.ceil(settle_time / self.dt))
        nt = nt_settle + int(np.ceil(n_periods_steady * steps_per_period))
        if nt > 3_000_000:
            warnings.warn(f"{nt} pasos: la frecuencia es demasiado baja para FDTD; usa el régimen cuasi-estático o "
                          "una malla más gruesa.", stacklevel=2)
        stride = max(int(steps_per_period // 24), 1)
        t = (np.arange(nt) + 1) * self.dt
        drive = ramped_sine(t, self.f0, ramp_cycles=3)
        acc = [np.zeros(g.shape, complex) for _ in range(3)]
        n_acc, t0 = 0, time.time()
        for n in range(nt):
            self._step(drive[n])
            if n >= nt_settle and (n - nt_settle) % stride == 0:
                phase = np.exp(-2j * np.pi * self.f0 * t[n])
                for store, field in zip(acc, (self.ex, self.ez, self.hy)):
                    if self.backend == "numba":
                        self._nk.accumulate_dft(store, field, phase.real, phase.imag)
                    else:
                        store += field * phase
                n_acc += 1
            report(progress, n, nt)
        ex, ez, hy = (2.0 * a / max(n_acc, 1) for a in acc)
        rho = self.phantom.property_map(lambda k: ACOUSTIC[k].density, physics="acoustic")
        result = TEResult(self.f0, ex, ez, hy, self.eps_r, self.sigma, np.zeros(g.shape), self.dt, nt,
                          time.time() - t0, cell_area=g.dx**2)
        result.sar = self.sigma * np.sum(np.abs(result.center) ** 2, axis=0) / (2.0 * rho)
        return result


def simulate_em_plane_wave_te(phantom: Phantom, f0: float, npml: int = 20, progress: Progress = False) -> TEResult:
    """Onda plana de 1 V/m, con el campo eléctrico en el plano, que incide desde arriba sobre el fantoma."""
    solver = MaxwellTESolver(phantom, f0, npml=npml)
    solver.set_plane_wave_source()
    return solver.run(progress=progress)
