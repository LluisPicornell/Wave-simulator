"""EIT 3D: tomografía de impedancia eléctrica cuasi-estática sobre un ``Phantom3D``.

Equivalente 3D de ``quasistatic`` (potencial, electrodos, CEM, sensibilidad) con las mismas ideas:

    div(sigma* grad(phi)) = -s,        sigma* = j w eps0 eps   (S/m)

* Discretización de volúmenes finitos de 7 puntos; la conductancia de cada cara es la media armónica de las
  admitividades de sus dos celdas (conserva la corriente en una interfaz). Hacia el exterior (agua o aire del
  fondo) el flujo es nulo (Neumann). Al ser 3D las corrientes son corrientes totales (A) y la conductancia de
  cada cara es directamente la media armónica de ``sigma*`` por ``dx`` (``sigma* dx`` en S): el factor
  ``dx²/dx`` de una malla cúbica.
* COCG (gradiente conjugado con producto bilineal) sin formar la matriz. Precondicionador por defecto:
  multigrid 3D de agregación (``multigrid3d``, iteraciones ~ independientes de ``dx``); alternativas SSOR (Numba)
  y Jacobi (con la piel 100 veces menos conductora que el músculo necesita del orden de miles de iteraciones;
  es el de sin Numba).
* Electrodos de contacto en anillos de ``n`` electrodos en un plano ``x = cte`` alrededor del miembro (el eje del
  hueso es x) y modelo completo de electrodo (CEM) con impedancia de contacto ``z_c`` (ohm·m²) por el complemento
  de Schur de ``quasistatic._simulate_cem``: un campo por electrodo y cualquier protocolo por superposición.
* Jacobiano por reciprocidad (los campos de inyección sirven de adjuntos, igual que en 2D) agrupado en bloques
  gruesos 3D, y reconstrucción de diferencias de un paso Tikhonov o NOSER (``reconstruct_difference_3d``).
  Gauss-Newton iterativo 3D: ``EIT3DModel`` + ``gauss_newton_3d`` (reutiliza ``eit.gauss_newton``).

Memoria: 16 B por celda y vector complejo; el solver guarda 3 conductancias de cara, la diagonal, el mapa ``y`` y
la derivación (~7 vectores) y el CEM un campo por electrodo: ``(7 + n) * 16 B`` por celda.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..core.grid3d import Grid3D
from ..phantoms.limb3d import Phantom3D
from ..phantoms.phantom import TISSUE_INDEX
from .quasistatic import NON_TISSUE, adjacent_protocol, admittivity, norm2

__all__ = [
    "QuasiStatic3DSolver", "Electrodes3D", "ContactModel3D", "EIT3DResult", "Sensitivity3D", "ring_electrodes_3d",
    "build_contact_3d", "simulate_eit_3d", "sensitivity_matrix_3d", "reconstruct_difference_3d",
    "tissue_mask_3d", "extrude_x", "box_dipole_potential", "EIT3DModel", "gauss_newton_3d",
]


def tissue_mask_3d(phantom: Phantom3D) -> np.ndarray:
    """Celdas por las que puede circular corriente (todo menos el medio exterior)."""
    return ~np.isin(phantom.labels, [TISSUE_INDEX[k] for k in NON_TISSUE])


def _resolve_backend(backend: str) -> str:
    if backend not in ("auto", "numpy", "numba"):
        raise ValueError(f"backend desconocido '{backend}' (use 'auto', 'numpy' o 'numba')")
    if backend == "numpy":
        return "numpy"
    try:
        import numba  # noqa: F401
    except ImportError:
        if backend == "numba":
            raise ImportError("El backend 'numba' requiere Numba: instálalo con `pip install wavesim[fast]`.") from None
        return "numpy"
    return "numba"


def extrude_x(phantom2d, length: float) -> Phantom3D:
    """Extruye un corte transversal 2D ``(z, y)`` a lo largo de x (eje del hueso) en ``length`` metros.

    Sirve de caso de validación frente al 2D: con electrodos que cubren toda la longitud el problema 3D es
    invariante en x y debe dar las mismas tensiones que el corte.
    """
    g2 = phantom2d.grid
    nx = max(int(round(length / g2.dx)), 2)
    grid = Grid3D(nx, g2.nx, g2.nz, g2.dx, x0=0.0, y0=g2.x0, z0=g2.z0)
    labels = np.repeat(phantom2d.labels[:, :, None], nx, axis=2)
    masks = {k: np.repeat(m[:, :, None], nx, axis=2) for k, m in phantom2d.masks.items()}
    return Phantom3D(grid, labels, masks, {"bone_axis": "x"})


@dataclass
class PotentialResult3D:
    phi: np.ndarray  # potencial complejo (V), (nz, ny, nx); media nula en el tejido si es Neumann puro
    iterations: int
    residual: float


class QuasiStatic3DSolver:
    """Resuelve ``div(sigma* grad(phi)) = -s`` en un ``Phantom3D`` a la frecuencia ``f``.

    ``admittivity_map`` sustituye al mapa complejo por tejido (p. ej. para perturbarlo). ``shunt`` (S, forma
    ``(nz, ny, nx)``) es una conductancia extra a tierra por celda: la usa el CEM para el contacto.
    ``backend``: ``"auto"|"numpy"|"numba"``. ``preconditioner``: ``"auto"`` (multigrid con Numba, si no Jacobi),
    ``"mg"`` (multigrid 3D de agregación, ``em.multigrid3d``),
    ``"ssor"`` (ambos sólo Numba) o ``"jacobi"``. Cambian las iteraciones, no la solución.
    """

    def __init__(self, phantom: Phantom3D, f: float, admittivity_map: np.ndarray | None = None,
                 shunt: np.ndarray | None = None, backend: str = "auto", preconditioner: str = "auto"):
        self.backend = _resolve_backend(backend)
        if preconditioner not in ("auto", "ssor", "jacobi", "mg"):
            raise ValueError(f"precondicionador desconocido '{preconditioner}' (use 'auto', 'ssor', 'jacobi' o 'mg')")
        if preconditioner in ("ssor", "mg") and self.backend != "numba":
            raise ValueError(f"el precondicionador '{preconditioner}' requiere el backend numba")
        if preconditioner == "auto":
            preconditioner = "mg" if self.backend == "numba" else "jacobi"
        self.preconditioner = preconditioner
        self.phantom = phantom
        self.grid = phantom.grid
        self.f = float(f)
        self.tissue = tissue_mask_3d(phantom)
        if admittivity_map is None:
            admittivity_map = phantom.property_map(lambda k: admittivity(k, self.f), dtype=complex)
        self.y = np.where(self.tissue, admittivity_map, 0.0).astype(complex)
        tis = self.tissue
        self.face_x = self._face(self.y[:, :, :-1], self.y[:, :, 1:], tis[:, :, :-1] & tis[:, :, 1:])
        self.face_y = self._face(self.y[:, :-1, :], self.y[:, 1:, :], tis[:, :-1, :] & tis[:, 1:, :])
        self.face_z = self._face(self.y[:-1], self.y[1:], tis[:-1] & tis[1:])
        self.has_shunt = shunt is not None
        self._shunt = np.zeros(self.grid.shape, complex) if shunt is None else np.where(tis, shunt, 0.0).astype(complex)
        diag = self._shunt.copy()
        diag[:, :, :-1] += self.face_x
        diag[:, :, 1:] += self.face_x
        diag[:, :-1, :] += self.face_y
        diag[:, 1:, :] += self.face_y
        diag[:-1] += self.face_z
        diag[1:] += self.face_z
        self._diag = np.where(diag != 0, diag, 1.0)  # celdas aisladas: diagonal 1, no aportan ecuación
        self._diag_raw = diag
        self._mg = None
        if self.backend == "numba":
            # Caras en forma completa (último índice nulo) para los kernels
            self._fx = np.ascontiguousarray(np.pad(self.face_x, ((0, 0), (0, 0), (0, 1))))
            self._fy = np.ascontiguousarray(np.pad(self.face_y, ((0, 0), (0, 1), (0, 0))))
            self._fz = np.ascontiguousarray(np.pad(self.face_z, ((0, 1), (0, 0), (0, 0))))

    def _face(self, ya, yb, both):
        with np.errstate(divide="ignore", invalid="ignore"):
            hm = 2.0 * ya * yb / (ya + yb) * self.grid.dx  # S: sigma * área (dx²) / longitud (dx)
        return np.where(both, hm, 0.0)

    def apply(self, phi: np.ndarray) -> np.ndarray:
        """Corriente neta que sale de cada celda hacia sus vecinas (más la derivación): ``A phi``."""
        phi = np.ascontiguousarray(phi, dtype=complex)
        if self.backend == "numba":
            from . import _numba_eit3d as nk

            out = np.empty_like(phi)
            nk.apply(phi, self._fx, self._fy, self._fz, self._shunt, out)
            return out
        out = self._shunt * phi
        for face, ax in ((self.face_x, 2), (self.face_y, 1), (self.face_z, 0)):
            lo, hi = [slice(None)] * 3, [slice(None)] * 3
            lo[ax], hi[ax] = slice(None, -1), slice(1, None)
            lo, hi = tuple(lo), tuple(hi)
            flx = face * (phi[lo] - phi[hi])
            out[lo] += flx
            out[hi] -= flx
        return out

    def _precondition(self, r: np.ndarray) -> np.ndarray:
        if self.preconditioner == "mg":
            if self._mg is None:  # perezoso: sólo se construye si se resuelve (coste ~ una aplicación del operador)
                from .multigrid3d import Multigrid3D

                self._mg = Multigrid3D(self._fx, self._fy, self._fz, self._diag_raw)
            return self._mg.apply(r)
        if self.preconditioner == "ssor":
            from . import _numba_eit3d as nk

            out = np.empty_like(r)
            nk.ssor(r, self._fx, self._fy, self._fz, self._diag, out)
            return out
        return r / self._diag

    def solve(self, source: np.ndarray | None = None, tol: float = 1e-10, max_iter: int = 20_000) -> PotentialResult3D:
        """Potencial para una corriente inyectada ``source`` (A por celda).

        Sin derivación (Neumann puro) el potencial queda definido salvo una constante: se exige corriente total
        nula y se fija la referencia con media nula en el tejido. Con derivación (CEM) el sistema no es singular.
        """
        shape = self.grid.shape
        b = np.zeros(shape, dtype=complex) if source is None else np.asarray(source, dtype=complex)
        b = np.where(self.tissue, b, 0.0)
        neumann = not self.has_shunt
        if neumann and abs(b.sum()) > 1e-9 * max(np.abs(b).sum(), 1e-300):
            raise ValueError("Con Neumann puro la corriente total inyectada debe ser nula.")
        r = np.ascontiguousarray(b)
        bnorm = norm2(r)
        x = np.zeros(shape, dtype=complex)
        it, res = 0, 0.0
        if bnorm > 0.0:
            z = self._precondition(r)
            p = z.copy()
            rz = np.sum(r * z)  # producto bilineal: el sistema es simétrico, no hermítico
            res = 1.0
            for it in range(1, max_iter + 1):  # noqa: B007 (it se usa tras el bucle)
                ap = self.apply(p)
                alpha = rz / np.sum(p * ap)
                x += alpha * p
                r -= alpha * ap
                res = norm2(r) / bnorm
                if res < tol:
                    break
                z = self._precondition(r)
                rz_new = np.sum(r * z)
                p = z + (rz_new / rz) * p
                rz = rz_new
        if neumann:
            x = np.where(self.tissue, x - x[self.tissue].mean(), 0.0)
        return PotentialResult3D(x, it, float(res))


# --------------------------------------------------------------------------
# Electrodos y CEM
# --------------------------------------------------------------------------
@dataclass
class Electrodes3D:
    """Electrodos como conjuntos de celdas de piel (índices planos sobre ``(nz, ny, nx)``).

    ``centers[k]`` = posición ``(x, y, z)`` media (m); ``areas[k]`` el área nominal (m²) que usa el CEM.
    """

    cells: list[np.ndarray]
    centers: np.ndarray
    areas: np.ndarray

    def __len__(self) -> int:
        return len(self.cells)


def ring_electrodes_3d(phantom: Phantom3D, n: int, width: float, height: float, x_center: float | None = None,
                       start_deg: float = 0.0) -> Electrodes3D:
    """Anillo de ``n`` electrodos de ``width`` (arco, m) × ``height`` (a lo largo de x, m) en el plano ``x = x_center``.

    Mismo criterio que ``quasistatic.ring_electrodes`` en cada corte: celdas de tejido que tocan el exterior en
    el plano (y, z), repartidas por ángulo desde el centroide del tejido (0 = arriba, es decir -z, sentido
    horario visto en ``(y, z)``). El ángulo, no la distancia por la piel, hace que sigan el contorno rugoso.
    El eje x no cuenta como exterior: los extremos de la malla no son piel.
    """
    g = phantom.grid
    tis = tissue_mask_3d(phantom)
    xc = g.x[g.nx // 2] if x_center is None else x_center
    band = np.abs(g.x - xc) <= height / 2 + 1e-9 * g.dx
    if not band.any():
        band = np.zeros(g.nx, bool)
        band[int(np.argmin(np.abs(g.x - xc)))] = True
    padded = np.pad(tis, ((1, 1), (1, 1), (0, 0)))
    inner = padded[:-2, 1:-1] & padded[2:, 1:-1] & padded[1:-1, :-2] & padded[1:-1, 2:]
    boundary = tis & ~inner & band[None, None, :]
    if not boundary.any():
        raise ValueError("no hay piel en el plano de los electrodos")
    K, J, _ = np.indices(g.shape)
    sel_t = tis & band[None, None, :]
    cy, cz = g.y0 + J[sel_t].mean() * g.dx, g.z0 + K[sel_t].mean() * g.dx
    flat = np.flatnonzero(boundary)
    yy, zz = g.y0 + J.ravel()[flat] * g.dx, g.z0 + K.ravel()[flat] * g.dx
    theta = np.arctan2(yy - cy, -(zz - cz))
    r_mean = np.hypot(yy - cy, zz - cz).mean()
    half = width / (2.0 * r_mean)
    groups, centers = [], []
    for k in range(n):
        t0 = np.radians(start_deg) + 2.0 * np.pi * k / n
        d = np.abs((theta - t0 + np.pi) % (2.0 * np.pi) - np.pi)
        sel = d <= half
        grp = flat[sel] if sel.any() else flat[[np.argmin(d)]]
        groups.append(grp)
        kk, jj, ii = np.unravel_index(grp, g.shape)
        centers.append((g.x0 + ii.mean() * g.dx, g.y0 + jj.mean() * g.dx, g.z0 + kk.mean() * g.dx))
    return Electrodes3D(groups, np.array(centers), np.full(n, width * height))


@dataclass
class ContactModel3D:
    """Contacto CEM por celda: ``g`` (S), ``dg`` = derivada respecto al cambio relativo de admitividad, ``elec``."""

    z_c: np.ndarray  # (n,) ohm·m²
    g: np.ndarray  # (nz, ny, nx)
    dg: np.ndarray
    elec: np.ndarray  # int, -1 fuera de los electrodos


def build_contact_3d(solver: QuasiStatic3DSolver, electrodes: Electrodes3D, z_c) -> ContactModel3D:
    """Conductancias de contacto: el área nominal del electrodo se reparte a partes iguales entre sus celdas.

    Conductancia de cada celda ``(A_l / N) / (z_c + (dx/2) / sigma*)``: el segundo término suma el camino del
    centro de la celda a la superficie, así ``z_c -> 0`` es un electrodo ideal en la piel (igual que en 2D).
    """
    n = len(electrodes)
    z = np.broadcast_to(np.asarray(z_c, dtype=complex), (n,)).copy()
    shape = solver.grid.shape
    h = 0.5 * solver.grid.dx
    g = np.zeros(shape, complex)
    dg = np.zeros(shape, complex)
    elec = np.full(shape, -1, dtype=int)
    for k, cells in enumerate(electrodes.cells):
        area = electrodes.areas[k] / cells.size
        idx = np.unravel_index(cells, shape)
        y = solver.y[idx]
        gc = area / (z[k] + h / y)
        g[idx] = gc
        dg[idx] = gc**2 * (h / y) / area  # y dg/dy = g² (h/y) / A
        elec[idx] = k
    return ContactModel3D(z, g, dg, elec)


@dataclass
class EIT3DResult:
    solver: QuasiStatic3DSolver
    electrodes: Electrodes3D
    current: float
    fields: np.ndarray  # (n_tramas, nz, ny, nx) potencial de cada inyección (V)
    electrode_potentials: np.ndarray  # (n_tramas, n) tensión de metal U_l
    frames: np.ndarray
    meas: np.ndarray
    voltages: np.ndarray  # (n_datos,) tensiones diferenciales complejas (V)
    iterations: int
    residual: float
    contact: ContactModel3D


def simulate_eit_3d(solver: QuasiStatic3DSolver, electrodes: Electrodes3D, current: float = 1e-3,
                    contact_impedance: float | complex | np.ndarray = 0.02, tol: float = 1e-9) -> EIT3DResult:
    """Problema directo con CEM y protocolo adyacente: tensiones diferenciales (V) para ``current`` (A).

    ``contact_impedance`` en ohm·m². Se resuelve un campo ``psi_l`` por electrodo (``U_l = 1``, el resto 0), con
    ellos la matriz ``S`` de "tensión a corriente" y de ella las tensiones de cualquier patrón de corrientes
    (ver ``quasistatic._simulate_cem``).
    """
    n = len(electrodes)
    contact = build_contact_3d(solver, electrodes, contact_impedance)
    cem = QuasiStatic3DSolver(solver.phantom, solver.f, admittivity_map=solver.y, shunt=contact.g,
                              backend=solver.backend, preconditioner=solver.preconditioner)
    psi = np.zeros((n,) + solver.grid.shape, dtype=complex)
    smat = np.zeros((n, n), dtype=complex)
    its, worst = 0, 0.0
    for lidx in range(n):
        r = cem.solve(np.where(contact.elec == lidx, contact.g, 0.0), tol=tol)
        psi[lidx] = r.phi
        its, worst = max(its, r.iterations), max(worst, r.residual)
        for k in range(n):
            m = contact.elec == k
            smat[k, lidx] = (contact.g[m].sum() if k == lidx else 0.0) - (contact.g[m] * r.phi[m]).sum()
    sreg = smat + np.abs(np.diag(smat)).mean() / n * np.ones((n, n))  # S es singular con núcleo 1: sum U = 0
    pattern = np.zeros((n, n), dtype=complex)
    pattern[np.arange(n), np.arange(n)] = current
    pattern[np.arange(n), (np.arange(n) + 1) % n] = -current
    pots = np.linalg.solve(sreg, pattern.T).T
    fields = np.tensordot(pots, psi, axes=(1, 0))
    frames, meas = adjacent_protocol(n)
    volts = pots[frames, meas[:, 0]] - pots[frames, meas[:, 1]]
    return EIT3DResult(solver, electrodes, current, fields, pots, frames, meas, volts, its, worst, contact)


# --------------------------------------------------------------------------
# Sensibilidad (Jacobiano por reciprocidad) y reconstrucción de diferencias
# --------------------------------------------------------------------------
@dataclass
class Sensitivity3D:
    matrix: np.ndarray  # (n_datos, n_parametros) complejo: dV / (cambio relativo de admitividad del bloque)
    coarse_shape: tuple[int, int, int]  # (nzc, nyc, nxc)
    factor: tuple[int, int, int]  # celdas finas por bloque en (z, y, x)
    active: np.ndarray  # (nzc, nyc, nxc) bloques con tejido

    def to_volume(self, values: np.ndarray, fill: float = 0.0) -> np.ndarray:
        vol = np.full(self.coarse_shape, fill, dtype=values.dtype)
        vol[self.active] = values
        return vol

    def upsample(self, vol: np.ndarray, grid_shape: tuple[int, int, int]) -> np.ndarray:
        big = np.kron(vol, np.ones(self.factor))
        return big[:grid_shape[0], :grid_shape[1], :grid_shape[2]]

    def block_centers(self, grid: Grid3D) -> np.ndarray:
        """Centro ``(x, y, z)`` (m) de cada bloque activo, en el orden del vector de parámetros."""
        k, j, i = np.nonzero(self.active)
        fz, fy, fx = self.factor
        return np.stack([grid.x0 + ((i + 0.5) * fx - 0.5) * grid.dx,
                         grid.y0 + ((j + 0.5) * fy - 0.5) * grid.dx,
                         grid.z0 + ((k + 0.5) * fz - 0.5) * grid.dx], axis=1)


def _block_sum(a: np.ndarray, factor: tuple[int, int, int], coarse: tuple[int, int, int]) -> np.ndarray:
    pad = np.zeros(tuple(c * f for c, f in zip(coarse, factor)), dtype=a.dtype)
    pad[:a.shape[0], :a.shape[1], :a.shape[2]] = a
    (nz, ny, nx), (fz, fy, fx) = coarse, factor
    return pad.reshape(nz, fz, ny, fy, nx, fx).sum(axis=(1, 3, 5))


def sensitivity_matrix_3d(eit: EIT3DResult, factor: int | tuple[int, int, int] = 4) -> Sensitivity3D:
    """Jacobiano de las tensiones respecto al cambio relativo de admitividad de cada bloque grueso 3D.

    ``factor``: celdas por bloque (un entero o ``(z, y, x)``). Igual que en 2D: si la admitividad de las celdas
    de un bloque se multiplica por ``1 + d``, ``dV = -sum_caras (dg/dd) (grad phi_p)(grad phi_q) d`` más el
    término del contacto en las celdas de piel, con ``phi_q`` el campo de inyectar corriente unitaria entre los
    electrodos de la medida (reciprocidad: son los mismos campos ya calculados, no hace falta un adjunto por
    dato). Modelo linealizado alrededor de ``eit`` (típicamente el estado sano).
    """
    s = eit.solver
    g = s.grid
    fac = (factor,) * 3 if isinstance(factor, int) else tuple(factor)
    coarse = tuple(-(-n // f) for n, f in zip(g.shape, fac))
    ws = {}
    for name, face, (ya, yb) in (
        ("x", s.face_x, (s.y[:, :, :-1], s.y[:, :, 1:])),
        ("y", s.face_y, (s.y[:, :-1, :], s.y[:, 1:, :])),
        ("z", s.face_z, (s.y[:-1], s.y[1:])),
    ):
        with np.errstate(divide="ignore", invalid="ignore"):
            wa = np.where(face != 0, face * yb / (ya + yb), 0.0)
            wb = np.where(face != 0, face * ya / (ya + yb), 0.0)
        ws[name] = (wa, wb)
    phi = eit.fields / eit.current  # campo de la medida con corriente unitaria
    grads = {"x": (phi[:, :, :, :-1] - phi[:, :, :, 1:], eit.fields[:, :, :, :-1] - eit.fields[:, :, :, 1:]),
             "y": (phi[:, :, :-1] - phi[:, :, 1:], eit.fields[:, :, :-1] - eit.fields[:, :, 1:]),
             "z": (phi[:, :-1] - phi[:, 1:], eit.fields[:, :-1] - eit.fields[:, 1:])}
    active = _block_sum(s.tissue.astype(float), fac, coarse) > 0
    mat = np.zeros((eit.frames.size, int(active.sum())), dtype=complex)
    c = eit.contact
    e = np.where(c.elec >= 0, c.elec, 0)
    for m in range(eit.frames.size):
        p, q = eit.frames[m], eit.meas[m, 0]  # la medida (q, q+1) equivale a la trama q
        cell = np.zeros(g.shape, dtype=complex)
        for name, ax in (("x", 2), ("y", 1), ("z", 0)):
            gm, gi = grads[name]
            prod = gi[p] * gm[q]
            lo, hi = [slice(None)] * 3, [slice(None)] * 3
            lo[ax], hi[ax] = slice(None, -1), slice(1, None)
            cell[tuple(lo)] += ws[name][0] * prod
            cell[tuple(hi)] += ws[name][1] * prod
        # El contacto también depende de la admitividad de la celda de piel: mismo producto de caídas
        dp = np.where(c.elec >= 0, eit.fields[p] - eit.electrode_potentials[p][e], 0.0)
        dq = np.where(c.elec >= 0, eit.fields[q] - eit.electrode_potentials[q][e], 0.0)
        cell += c.dg * dp * dq / eit.current
        mat[m] = -_block_sum(cell, fac, coarse)[active]
    return Sensitivity3D(mat, coarse, fac, active)


def reconstruct_difference_3d(sens: Sensitivity3D, delta_v: np.ndarray, reg: float = 0.1,
                              kind: str = "tikhonov") -> np.ndarray:
    """Reconstrucción de diferencias de un paso: ``min |J d - dV|² + reg * s * d' W d``.

    ``kind="tikhonov"``: ``W = I``; ``kind="noser"``: ``W = diag(J'J)`` (como ``quasistatic.reconstruct_difference``).
    ``s = tr(J'J) / tr(W)`` normaliza ``reg`` para que sea adimensional (``reg = 1`` pesa igual el ajuste y la
    norma). En 3D NOSER es mala elección: con miles de bloques mal iluminados (lejos del anillo de electrodos) la
    diagonal es casi nula, penalizar con ella apenas los regulariza y el máximo de la imagen cae en un
    extremo de la malla (medido en ``docs/validacion/eit3d.md``); la identidad penaliza todos por igual. Los datos
    complejos se apilan en parte real e imaginaria (el cambio de admitividad se toma real). Devuelve el cambio
    relativo de admitividad por bloque activo (``Sensitivity3D.to_volume`` lo coloca en la malla gruesa).
    """
    if kind not in ("tikhonov", "noser"):
        raise ValueError(f"kind desconocido '{kind}' (use 'tikhonov' o 'noser')")
    jac = np.vstack([sens.matrix.real, sens.matrix.imag])
    data = np.concatenate([np.real(delta_v), np.imag(delta_v)])
    hess = jac.T @ jac
    diag = np.diag(hess)
    if kind == "noser":
        w = np.maximum(diag, 1e-12 * diag.max())  # suelo: un bloque sin sensibilidad no debe hacer singular el sistema
    else:
        w = np.ones_like(diag)
    scale = diag.sum() / w.sum()
    return np.linalg.solve(hess + reg * scale * np.diag(w), jac.T @ data)


# --------------------------------------------------------------------------
# Gauss-Newton 3D (absoluto y de diferencias)
# --------------------------------------------------------------------------
@dataclass
class EIT3DModel:
    """Modelo directo 3D para ``eit.gauss_newton``: misma interfaz que ``eit.EITModel`` (``n_params``, ``active``,
    ``forward``, ``relative_change_image``), con bloques de ``factor``³ celdas.

    Los parámetros ``p`` (uno por bloque con tejido) son el logaritmo del factor de la admitividad de fondo:
    ``y = y0 exp(p)``. ``noser_floor``: suelo de la diagonal de NOSER como fracción de su media (ver
    ``eit._Regularizer``); 3D lo necesita porque los bloques lejos de los electrodos casi no tienen sensibilidad.
    """

    phantom: Phantom3D
    f: float
    electrodes: Electrodes3D
    factor: int = 3
    current: float = 1e-3
    contact_impedance: float | complex | np.ndarray = 0.02
    y0: np.ndarray | None = None
    tol: float = 1e-9
    noser_floor: float = 0.05
    backend: str = "auto"

    def __post_init__(self):
        base = QuasiStatic3DSolver(self.phantom, self.f, admittivity_map=self.y0, backend=self.backend)
        self.y0 = base.y.copy()
        self.tissue = base.tissue
        shape = self.phantom.grid.shape
        self._coarse_shape = tuple(-(-n // self.factor) for n in shape)
        self.active = _block_sum(self.tissue.astype(float), (self.factor,) * 3, self._coarse_shape) > 0

    @property
    def n_params(self) -> int:
        return int(self.active.sum())

    def to_fine(self, values: np.ndarray, fill: float = 0.0) -> np.ndarray:
        """Vector de parámetros -> volumen en la malla fina (bloques constantes)."""
        vol = np.full(self._coarse_shape, fill, dtype=values.dtype)
        vol[self.active] = values
        big = np.kron(vol, np.ones((self.factor,) * 3))
        return big[tuple(slice(0, n) for n in self.phantom.grid.shape)]

    def block_centers(self) -> np.ndarray:
        """Centro ``(x, y, z)`` (m) de cada bloque activo, en el orden de ``p``."""
        g, fac = self.phantom.grid, self.factor
        k, j, i = np.nonzero(self.active)
        return np.stack([g.x0 + ((i + 0.5) * fac - 0.5) * g.dx, g.y0 + ((j + 0.5) * fac - 0.5) * g.dx,
                         g.z0 + ((k + 0.5) * fac - 0.5) * g.dx], axis=1)

    def forward(self, p: np.ndarray, jacobian: bool = False) -> tuple[np.ndarray, np.ndarray | None]:
        """Tensiones (y jacobiano ``dV/dp`` complejo si se pide) con la admitividad ``y0 exp(p)``."""
        y = self.y0 * np.exp(self.to_fine(np.asarray(p, dtype=float)))
        solver = QuasiStatic3DSolver(self.phantom, self.f, admittivity_map=y, backend=self.backend)
        eit = simulate_eit_3d(solver, self.electrodes, self.current, self.contact_impedance, self.tol)
        jac = sensitivity_matrix_3d(eit, self.factor).matrix if jacobian else None
        return eit.voltages, jac

    def relative_change_image(self, p: np.ndarray) -> np.ndarray:
        """Volumen ``exp(p) - 1`` (cambio relativo de admitividad) en la malla fina."""
        return np.where(self.tissue, self.to_fine(np.exp(np.asarray(p, dtype=float)) - 1.0), 0.0)


def gauss_newton_3d(model: EIT3DModel, data: np.ndarray, **kwargs):
    """Gauss-Newton 3D: ``eit.gauss_newton`` con un ``EIT3DModel`` (jacobiano recalculado en cada iteración).

    Imagen absoluta (``data`` = tensiones medidas) o de diferencias (``data_ref`` = medida de referencia); los
    regularizadores (``tikhonov``, ``laplaciano``, ``noser``, ``tv``) y la elección de ``lam`` (número, ``"lcurve"``
    o ``"discrepancy"``) son los del 2D; el Laplaciano y TV usan el grafo de vecinos 3D de 6 conexiones.
    """
    from .eit import gauss_newton

    return gauss_newton(model, data, **kwargs)


# --------------------------------------------------------------------------
# Solución analítica de referencia
# --------------------------------------------------------------------------
def box_dipole_potential(points: np.ndarray, src: np.ndarray, snk: np.ndarray, size: tuple[float, float, float],
                         corner: tuple[float, float, float], sigma: complex, current: float = 1.0,
                         n_images: int = 8) -> np.ndarray:
    """Potencial (V) de una fuente ``+I`` en ``src`` y un sumidero ``-I`` en ``snk`` dentro de una caja homogénea
    de paredes aislantes (Neumann), por el método de las imágenes.

    Para una carga puntual en medio conductor infinito ``phi = I / (4 pi sigma r)``. Una pared plana aislante
    equivale a una carga imagen especular del mismo signo (Jackson, *Classical Electrodynamics*, el problema análogo
    de Neumann en electrostática), así que las seis paredes de la caja dan la red de imágenes ``u = 2 n L ± u0`` por
    eje (``u`` medido desde la pared inferior). La suma sobre ``n`` converge porque la carga total es nula (dipolo);
    el potencial queda definido salvo una constante, por eso sólo se comparan diferencias. ``corner`` = esquina
    inferior de la caja (las paredes de la malla están a media celda del primer centro), ``size`` = ``(Lx, Ly, Lz)``;
    los puntos, ``src`` y ``snk`` son ``(..., 3)`` con orden ``(x, y, z)``.
    """
    pts = np.asarray(points, float)
    n = np.arange(-n_images, n_images + 1)
    out = np.zeros(pts.shape[:-1])
    for q, pos in ((1.0, np.asarray(src, float)), (-1.0, np.asarray(snk, float))):
        u0 = pos - np.asarray(corner)
        # Imágenes por eje: 2 n L + u0 y 2 n L - u0 (índice de posición en cada eje, luego producto cartesiano)
        axes = [np.concatenate([2 * n * L + u, 2 * n * L - u]) + c for L, u, c in zip(size, u0, corner)]
        gx, gy, gz = np.meshgrid(*axes, indexing="ij")
        for idx in np.ndindex(pts.shape[:-1]):
            r = np.sqrt((gx - pts[idx][0]) ** 2 + (gy - pts[idx][1]) ** 2 + (gz - pts[idx][2]) ** 2)
            out[idx] += q * np.sum(1.0 / r)
    return current / (4.0 * np.pi * sigma) * out
