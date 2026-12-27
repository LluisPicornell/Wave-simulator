"""Corrientes de baja frecuencia en un ``Phantom3D``: impedancia, estimulación eléctrica y tomografía (EIT).

El problema es el de ``quasistatic``, ``div(sigma* grad(phi)) = 0`` con la admitividad compleja de cada tejido y sin
corriente hacia el aire, en un volumen: cada celda tiene seis caras de área ``dx²`` y las corrientes van en amperios.

Los electrodos son discos de metal sobre la piel con el modelo completo de electrodo: todo el metal está a la misma
tensión ``U``, la corriente cruza una impedancia de contacto ``z_c`` y se reparte sola (más por el borde que por el
centro). Con ``z_c = 0`` el metal toca la piel.

Se resuelve un campo por electrodo, el de ponerlo a 1 V y los demás a 0. Con ellos sale cualquier reparto de
corrientes, las tensiones de cualquier par, la sensibilidad de cada medida a cada punto y, por reciprocidad, lo que
miden los electrodos si la corriente nace dentro (el corazón o una zona de la corteza), sin más sistemas.

Validación en ``docs/validacion/impedancia3d.md``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..core.grid3d import Grid3D
from ..core.progress import Progress, report
from ..materials.tissues import tissue_keys
from ..particles._transport import HAS_NUMBA
from ..phantoms.limb3d import Phantom3D
from ..phantoms.phantom import TISSUE_INDEX
from .multigrid import Multigrid3D
from .quasistatic import NON_TISSUE, admittivity

#: Conductividad (S/m) de los tejidos de la cabeza por debajo de 1 kHz: las medias que recomiendan McCann et al., Brain
#: Topogr. 32 (2019) 825, tras reunir las medidas publicadas. Las tablas, pensadas para frecuencias más altas, dan ahí
#: un cerebro diez veces más resistente.
HEAD = {"skin": 0.41, "cortical_bone": 0.005, "trabecular_bone": 0.048, "csf": 1.71, "gray_matter": 0.47,
        "white_matter": 0.22}
#: La de la piel por debajo de la capa córnea. La «piel seca» de las tablas reparte esa capa por todo el espesor, y bajo
#: un electrodo con gel sería mil veces más resistente de lo que es.
MOIST_SKIN = HEAD["skin"]


#: Conductividad del músculo a lo largo y a través de las fibras, dividida por la de la tabla. La tabla da una sola, la
#: misma en todas direcciones; estos cocientes la llevan a 0.75 y 0.135 S/m a 1 kHz, los valores de Corović et al., Med.
#: Biol. Eng. Comput. 48 (2010) 637. La anisotropía desaparece hacia 1 MHz: valen por debajo de unos 100 kHz.
FIBRE_ALONG, FIBRE_ACROSS = 0.75 / 0.321, 0.135 / 0.321


def tissue_admittivities(f: float, skin: complex | None = MOIST_SKIN, head: bool = False) -> np.ndarray:
    """Admitividad (S/m) de cada etiqueta de ``TISSUE_INDEX``, y 0 en el aire y el agua, por donde no circula corriente.

    ``skin=None`` deja la piel seca de las tablas. ``head`` pone en la cabeza los valores de ``HEAD``, sin parte
    capacitiva: valen por debajo de 1 kHz.
    """
    y = np.array([0.0 if k in NON_TISSUE else admittivity(k, f) for k in tissue_keys()], complex)
    if head:
        for key, value in HEAD.items():
            y[TISSUE_INDEX[key]] = value
    if skin is not None:
        y[TISSUE_INDEX["skin"]] = skin
    return y


def _shifted(axis: int) -> tuple[tuple, tuple]:
    """Celdas con vecina hacia delante en ``axis`` (0 = z, 1 = y, 2 = x), y esas vecinas."""
    here, there = [slice(None)] * 3, [slice(None)] * 3
    here[axis], there[axis] = slice(None, -1), slice(1, None)
    return tuple(here), tuple(there)


@dataclass(frozen=True)
class Pad:
    """Electrodo de disco: centro en la piel, dirección hacia dentro del cuerpo y diámetro (m)."""

    center: tuple[float, float, float]
    inward: tuple[float, float, float]
    diameter: float
    contact_impedance: float = 0.0  # ohm·m²


def pad_cells(g: Grid3D, tissue: np.ndarray, pad: Pad) -> np.ndarray:
    """Índices planos de las celdas de piel que toca el disco, mirándolo de frente."""
    way = np.asarray(pad.inward, float) / np.linalg.norm(pad.inward)
    radius, center = 0.5 * pad.diameter, np.asarray(pad.center, float)
    side = np.cross(way, np.eye(3)[np.argmin(np.abs(way))])
    side /= np.linalg.norm(side)
    # Rayos paralelos desde el disco, a media celda uno de otro: cada uno toca la primera celda de tejido que encuentra
    steps = np.arange(-radius, radius + 0.25 * g.dx, 0.5 * g.dx)
    a, b = (v.ravel() for v in np.meshgrid(steps, steps))
    inside = a * a + b * b <= radius * radius
    start = center + a[inside, None] * side + b[inside, None] * np.cross(way, side)
    if not len(start):
        start = center[None]
    found = np.full(len(start), -1)
    for s in np.arange(-radius - 2 * g.dx, radius + 2 * g.dx, 0.5 * g.dx):
        at = np.rint((start + s * way - [g.x0, g.y0, g.z0]) / g.dx).astype(int)
        ok = np.all((at >= 0) & (at < [g.nx, g.ny, g.nz]), axis=1) & (found < 0)
        flat = np.ravel_multi_index(np.clip(at[:, ::-1], 0, np.array(g.shape) - 1).T, g.shape)
        hit = ok & tissue.ravel()[flat]
        found[hit] = flat[hit]
    return np.unique(found[found >= 0])


class QuasiStaticSolver3D:
    """``div(sigma* grad(phi)) = 0`` en el fantoma, con los electrodos ``pads`` como contactos.

    - ``coarsen``: lado, en celdas del fantoma, de las celdas en las que se calcula (1 o par). La conductancia entre dos
      sale de las celdas finas que hay entre sus centros, así que la piel y otras capas finas siguen conduciendo.
    - ``admittivities``: la de cada etiqueta del fantoma (S/m); por defecto, ``tissue_admittivities``. Las etiquetas con
      0 no conducen.
    - ``fibres``: celdas del fantoma cuyo músculo tiene las fibras a lo largo de x, y conduce mejor en esa dirección.
    """

    def __init__(self, phantom: Phantom3D, f: float, pads: list[Pad], coarsen: int = 1,
                 admittivities: np.ndarray | None = None, fibres: np.ndarray | None = None):
        if not HAS_NUMBA:
            raise RuntimeError("las corrientes en 3D necesitan Numba: pip install \"wavesim[fast]\"")
        if len(pads) < 2:
            raise ValueError("hacen falta al menos dos electrodos")
        if coarsen != 1 and (coarsen < 1 or coarsen % 2):
            raise ValueError("coarsen tiene que ser 1 o par")
        from . import _numba_mg

        fine, m = phantom.grid, coarsen
        self.f, self.pads, self.coarsen = float(f), pads, m
        shape = [-(-n // m) for n in fine.shape]
        shift = 0.5 * (m - 1) * fine.dx
        self.grid = Grid3D(*shape[::-1], m * fine.dx, fine.x0 + shift, fine.y0 + shift, fine.z0 + shift)
        labels = np.pad(phantom.labels, [(0, m * c - n) for c, n in zip(shape, fine.shape)], mode="edge")
        across = np.asarray(tissue_admittivities(f) if admittivities is None else admittivities, complex)
        along = across
        if fibres is not None:
            muscle, number = TISSUE_INDEX["muscle"], across.size
            labels[: fine.nz, : fine.ny, : fine.nx][fibres & (phantom.labels == muscle)] = number
            across, along = (np.append(across, r * across[muscle]) for r in (FIBRE_ACROSS, FIBRE_ALONG))
        self._labels, self._tables = labels, (along, across, across)  # x, y, z
        self.y = np.empty(self.grid.shape, complex)
        _numba_mg.block_mean(self.y, labels, across, m)
        self.y_along = self.y
        if fibres is not None:
            self.y_along = np.empty_like(self.y)
            _numba_mg.block_mean(self.y_along, labels, along, m)
        self.tissue = self.y != 0
        self.faces, diag = [], np.zeros(self.grid.shape, complex)
        for direction in range(3):
            face = self._face(direction, 0)
            here, there = _shifted(2 - direction)
            diag += face
            diag[there] += face[here]
            self.faces.append(face)
        self.cells = [pad_cells(self.grid, self.tissue, p) for p in pads]
        if any(not c.size for c in self.cells):
            raise ValueError("un electrodo no toca el cuerpo")
        used = np.concatenate(self.cells)
        if np.unique(used).size < used.size:
            raise ValueError("dos electrodos se tocan")
        # El área del disco se reparte entre sus celdas, y al contacto se suma media celda de tejido hasta la piel
        self.contact, self.slope = [], []
        for p, c in zip(pads, self.cells):
            along = p.inward[0] ** 2 / np.dot(p.inward, p.inward)  # lo que entra a lo largo de las fibras
            y = along * self.y_along.ravel()[c] + (1.0 - along) * self.y.ravel()[c]
            area, half = 0.25 * np.pi * p.diameter**2 / c.size, 0.5 * self.grid.dx / y
            g = area / (p.contact_impedance + half)
            self.contact.append(g)
            self.slope.append(g * g * half / area)  # derivada respecto al cambio relativo de la admitividad
            diag.ravel()[c] += g
        self.diag = diag
        self._multigrid = Multigrid3D(*self.faces, diag)

    def _face(self, direction: int, mode: int) -> np.ndarray:
        """Conductancia de las caras hacia +x, +y o +z, o su derivada (``_numba_mg.block_faces``)."""
        from ._numba_mg import block_faces

        out = np.empty(self.grid.shape, complex)
        block_faces(out, self._labels, self._tables[direction], self.coarsen, self.grid.dx / self.coarsen,
                    2 - direction, mode)
        return out

    def apply(self, phi: np.ndarray) -> np.ndarray:
        """Corriente (A) que sale de cada celda hacia sus vecinas y hacia los electrodos puestos a tierra."""
        from ._numba_mg import residual3

        out = np.empty_like(phi)
        residual3(out, np.zeros_like(phi), phi, *self.faces, self.diag)
        return -out

    def electrode_source(self, electrode: int) -> np.ndarray:
        """Lo que recibe cada celda con ``electrode`` a 1 V y los demás a 0 (A)."""
        out = np.zeros(self.grid.shape, complex)
        out.ravel()[self.cells[electrode]] = self.contact[electrode]
        return out

    def dipole_source(self, point: tuple[float, float, float], moment: tuple[float, float, float]) -> np.ndarray:
        """Lo que recibe cada celda (A) de un dipolo de corriente ``moment`` (A·m) en ``point`` (m).

        Son las corrientes que, por cualquier potencial, dan ``moment`` por el gradiente que ``electric_field`` calcula
        en la celda del dipolo.
        """
        at = self.grid.index_of(*point)
        if not self.tissue[at]:
            raise ValueError("el dipolo está fuera del tejido")
        out = np.zeros(self.grid.shape, complex)
        for axis, face, y, part in zip((2, 1, 0), self.faces, (self.y_along, self.y, self.y), moment):
            # Media de las dos caras de la celda en cada eje; si a un lado no hay tejido, sólo la otra
            ahead, behind = (tuple(c + s * (n == axis) for n, c in enumerate(at)) for s in (1, -1))
            sides = [(1.0, ahead, face[at]), (-1.0, behind, face[behind] if behind[axis] >= 0 else 0.0)]
            used = [(sign, there, f) for sign, there, f in sides if f != 0]
            for sign, there, f in used:
                current = part * sign * f / (self.grid.dx**2 * y[at] * len(used))
                out[there] += current
                out[at] -= current
        return out

    def solve(self, source: np.ndarray, tol: float = 1e-8, max_iter: int = 20_000) -> tuple[np.ndarray, int]:
        """Potencial con esas corrientes en las celdas y los electrodos a tierra, e iteraciones (COCG, como en 2D)."""
        r = source.copy()
        x, start = np.zeros_like(r), _norm(r)
        z = self._multigrid.apply(r)
        p, rz = z.copy(), np.sum(r * z)
        for it in range(1, max_iter + 1):
            ap = self.apply(p)
            alpha = rz / np.sum(p * ap)
            x += alpha * p
            r -= alpha * ap
            if _norm(r) < tol * start:
                return x, it
            z = self._multigrid.apply(r)
            rz, old = np.sum(r * z), rz
            p *= rz / old
            p += z
        raise RuntimeError(f"no converge en {max_iter} iteraciones (residuo {_norm(r) / start:.1e})")


def _norm(a: np.ndarray) -> float:
    return float(np.sqrt(np.sum(a.real**2) + np.sum(a.imag**2)))


@dataclass
class ElectrodeFields:
    """Los campos de cada electrodo a 1 V y las corrientes que cruzan todos (``transfer``, en S)."""

    solver: QuasiStaticSolver3D
    unit: np.ndarray  # (n, nz, ny, nx), V por V
    transfer: np.ndarray  # (n, n): corriente que entra por ``k`` con el electrodo ``l`` a 1 V
    iterations: int

    def voltages(self, currents: np.ndarray) -> np.ndarray:
        """Tensión de cada electrodo (V), de media nula, con ``currents`` (A) entrando por ellos: ``(..., n)``."""
        currents = np.asarray(currents, complex)
        n = len(self.transfer)
        if np.any(np.abs(currents.sum(axis=-1)) > 1e-6 * np.abs(currents).sum(axis=-1)):
            raise ValueError("las corrientes de los electrodos tienen que sumar cero")
        # La matriz es singular (sumar una constante no mueve corriente): se completa con el vector de unos
        whole = self.transfer + np.abs(np.diag(self.transfer)).mean() / n
        return np.linalg.solve(whole, currents[..., None])[..., 0]

    def potential(self, currents: np.ndarray) -> np.ndarray:
        """Potencial (V) en cada celda con esas corrientes."""
        return np.tensordot(self.voltages(currents), self.unit, axes=1)

    def electric_field(self, potential: np.ndarray) -> np.ndarray:
        """``(3, nz, ny, nx)``: E (V/m) en x, y, z, media de las caras con corriente de cada celda.

        En cada cara se parte de la densidad de corriente, que es continua, así que a los dos lados de un cambio de
        tejido sale el campo de cada uno y no un promedio.
        """
        s, dx = self.solver, self.solver.grid.dx
        out = np.zeros((3, *potential.shape), complex)
        for m, (face, axis, y) in enumerate(zip(s.faces, (2, 1, 0), (s.y_along, s.y, s.y))):
            here, there = _shifted(axis)
            j = face[here] * (potential[here] - potential[there]) / dx**2
            count = np.zeros(potential.shape)
            out[m][here] += j
            out[m][there] += j
            count[here] += face[here] != 0
            count[there] += face[here] != 0
            out[m] = np.divide(out[m], y * np.maximum(count, 1), out=np.zeros_like(y), where=y != 0)
        return out

    def absorbed_power(self, potential: np.ndarray, voltages: np.ndarray) -> np.ndarray:
        """Potencia media (W/m³) que se queda en cada celda, con esa amplitud del potencial.

        La de cada cara se reparte según la resistencia de sus dos lados. Así la suma es la que ponen los electrodos
        menos la de los contactos, y con el campo medio de la celda se perdería una parte junto a los cambios de tejido.
        """
        s, out = self.solver, np.zeros(potential.shape)
        for face, axis, y in zip(s.faces, (2, 1, 0), (s.y_along, s.y, s.y)):
            here, there = _shifted(axis)
            power = 0.5 * face[here].real * np.abs(potential[here] - potential[there]) ** 2
            r = np.divide(1.0, y, out=np.zeros_like(y), where=y != 0).real
            whole = r[here] + r[there]
            share = np.divide(r[here], whole, out=np.zeros_like(whole), where=whole != 0)
            out[here] += share * power
            out[there] += (1.0 - share) * power
        flat, phi = out.ravel(), potential.ravel()
        for g, slope, c, v in zip(s.contact, s.slope, s.cells, voltages):
            flat[c] += 0.5 * (slope / g**2).real * np.abs(g * (v - phi[c])) ** 2
        return out / s.grid.dx**3


def solve_electrodes(solver: QuasiStaticSolver3D, tol: float = 1e-8, progress: Progress = False) -> ElectrodeFields:
    """El campo de cada electrodo. El último sale de los demás: entre todos suman 1 V en todas partes."""
    n = len(solver.pads)
    unit = np.zeros((n, *solver.grid.shape), np.complex64)
    left, worst = solver.tissue.astype(complex), 0
    contact = np.zeros((n, n), complex)

    def currents(phi: np.ndarray, one: int) -> list[complex]:
        flat, pairs = phi.ravel(), zip(solver.contact, solver.cells)
        return [complex(np.sum(g * ((k == one) - flat[c]))) for k, (g, c) in enumerate(pairs)]

    for m in range(n - 1):
        phi, its = solver.solve(solver.electrode_source(m), tol)
        worst = max(worst, its)
        contact[:, m] = currents(phi, m)
        unit[m] = phi
        left -= phi
        report(progress, m + 1, n - 1)
    contact[:, -1] = currents(left, n - 1)
    unit[-1] = left
    return ElectrodeFields(solver, unit, contact, worst)


def adjacent_patterns(n: int, rings: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Corrientes ``(m, n)`` de la inyección y de la medida (de 1 A) de cada dato del protocolo de vecinos.

    Con varios anillos de ``n / rings`` electrodos se inyecta entre vecinos de uno y se mide entre vecinos de todos, que
    es lo que da la posición a lo largo del cuerpo. Se dejan fuera los pares que tocan un electrodo con corriente.
    """
    each = n // rings
    pairs = [(r * each + k, r * each + (k + 1) % each) for r in range(rings) for k in range(each)]
    patterns = np.zeros((len(pairs), n))
    for row, (a, b) in zip(patterns, pairs):
        row[a], row[b] = 1.0, -1.0
    kept = [(p, q) for p in range(len(pairs)) for q in range(len(pairs)) if not set(pairs[p]) & set(pairs[q])]
    inject, measure = np.array(kept).T
    return patterns[inject], patterns[measure]


def measured_voltages(fields: ElectrodeFields, inject: np.ndarray, measure: np.ndarray) -> np.ndarray:
    """Tensión (V) de cada dato: la que hay en el patrón ``measure`` con las corrientes ``inject`` (A)."""
    return np.sum(fields.voltages(inject) * measure, axis=-1)


def dipole_voltages(fields: ElectrodeFields, source: np.ndarray) -> np.ndarray:
    """Tensión (V), de media nula, que deja en cada electrodo un dipolo (``QuasiStaticSolver3D.dipole_source``).

    Es el problema del electrocardiograma y del electroencefalograma. Por reciprocidad, lo que mide un par de electrodos
    es el producto del dipolo por el campo que habría en su sitio al inyectar 1 A por ellos.
    """
    n, used = len(fields.transfer), np.nonzero(source)
    pairs = np.eye(n) - 1.0 / n
    return fields.voltages(pairs) @ (fields.unit[(slice(None), *used)].astype(complex) @ source[used])


def dipole_potential(fields: ElectrodeFields, source: np.ndarray) -> np.ndarray:
    """Potencial (V) en cada celda con ese dipolo y sin corriente en los electrodos."""
    grounded = fields.solver.solve(source)[0]
    return grounded + np.tensordot(dipole_voltages(fields, source), fields.unit, axes=1)


@dataclass
class Sensitivity3D:
    """``matrix[m, p]``: lo que cambia la tensión ``m`` por el cambio relativo de admitividad del bloque ``p``."""

    matrix: np.ndarray  # (n_datos, n_bloques), complejo
    active: np.ndarray  # (K, J, I) booleano: los bloques con tejido
    factor: int  # celdas por bloque en cada eje

    def to_image(self, values: np.ndarray, fill: float = 0.0) -> np.ndarray:
        out = np.full(self.active.shape, fill, dtype=values.dtype)
        out[self.active] = values
        return out


def sensitivity_3d(fields: ElectrodeFields, inject: np.ndarray, measure: np.ndarray, factor: int,
                   span: tuple[float, float] | None = None) -> Sensitivity3D:
    """Jacobiano de las tensiones respecto a la admitividad de cada bloque de ``factor``³ celdas.

    ``span``: tramo de x (m) del que se toman los bloques; por defecto, toda la malla.

    Es el de ``quasistatic.sensitivity_matrix``: el producto de los campos de inyectar y de medir. Como los dos son
    sumas de los campos de cada electrodo, basta el producto de cada par de estos.
    """
    s, n = fields.solver, len(fields.transfer)
    from ._numba_mg import pair_products3

    shape = [-(-m // factor) for m in s.grid.shape]
    padded = np.pad(s.tissue, [(0, c * factor - m) for c, m in zip(shape, s.grid.shape)])
    active = padded.reshape(shape[0], factor, shape[1], factor, shape[2], factor).any(axis=(1, 3, 5))
    if span is not None:
        x = s.grid.x0 + s.grid.dx * (factor * np.arange(shape[2]) + 0.5 * (factor - 1))
        active &= (x >= span[0]) & (x <= span[1])
    number = np.where(active, np.cumsum(active).reshape(shape) - 1, -1)
    weights = [s._face(direction, mode) for direction in range(3) for mode in (1, 2)]
    first, second = np.triu_indices(n)
    products = np.zeros((int(active.sum()), first.size), complex)
    pair_products3(products, np.ascontiguousarray(np.moveaxis(fields.unit, 0, -1)), *weights, factor, number)
    for k, (cells, slope) in enumerate(zip(s.cells, s.slope)):
        drop = fields.unit.reshape(n, -1)[:, cells].astype(complex)
        drop[k] -= 1.0
        block = number[tuple(c // factor for c in np.unravel_index(cells, s.grid.shape))]
        np.add.at(products, block, (slope * drop[first] * drop[second]).T)
    u, v = fields.voltages(inject), fields.voltages(measure)
    both = u[:, first] * v[:, second] + np.where(first != second, u[:, second] * v[:, first], 0.0)
    return Sensitivity3D(-(products @ both.T).T, active, factor)
