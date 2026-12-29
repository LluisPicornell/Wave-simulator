"""FDTD de Maxwell en 3D, a una frecuencia: una onda plana, un dipolo, una bobina o un parche cerca del cuerpo.

    mu0 dH/dt = -rot(E),     eps0 eps' dE/dt + sigma E = rot(H) - J

En la malla de Yee cada componente de E está en una arista de la celda y cada una de H en una cara. La permitividad de
una arista es la media de las cuatro celdas que la comparten, y la potencia que se pierde en ella se reparte igual entre
las cuatro, así que no se pierde ni sobra nada. Los tejidos llevan su ``eps'`` y ``sigma`` a la frecuencia de trabajo
(Gabriel). Alrededor hay una CPML.

La onda plana entra por las caras de una caja que rodea al cuerpo: dentro está el campo total y fuera sólo el que el
cuerpo dispersa. Se inyecta la que cumple las ecuaciones de la malla, no las del continuo; así no se escapa nada por las
caras.

Se calcula hasta el régimen estacionario, y la amplitud sale del último periodo. Validación en
``docs/validacion/microondas3d.md``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from ..core.grid3d import Grid3D
from ..core.pml import cpml_coefficients
from ..core.progress import Progress, report
from ..materials.acoustic import ACOUSTIC
from ..materials.dielectric import C0, EPS0, MU0, complex_permittivity
from ..materials.tissues import tissue_keys
from ..particles._transport import HAS_NUMBA
from ..phantoms.limb3d import Phantom3D
from ..phantoms.phantom import TISSUE_INDEX

#: Capa absorbente y aire entre ella y el cuerpo (celdas). La caja de la onda plana va por el medio de ese aire.
NPML, GAP = 10, 8
#: Resistencia interna de la fuente de la antena (ohm).
RESISTANCE = 50.0


def tissue_permittivities(f: float) -> np.ndarray:
    """Permitividad compleja de cada etiqueta de ``TISSUE_INDEX``."""
    return np.array([complex(complex_permittivity(k, f)) for k in tissue_keys()])


@dataclass(frozen=True)
class PlaneWave:
    """Onda plana de 1 V/m de amplitud. ``direction``: hacia dónde va. ``polarization``: hacia dónde apunta E."""

    direction: tuple[float, float, float]
    polarization: tuple[float, float, float]


@dataclass(frozen=True)
class Dipole:
    """Hilo de metal partido por el medio, con una fuente en el hueco. ``axis``: 0 = x, 1 = y, 2 = z."""

    center: tuple[float, float, float]
    length: float
    axis: int = 0


@dataclass(frozen=True)
class Loop:
    """Espira cuadrada de metal con una fuente en un punto de ella, como las bobinas y los lectores sin contacto.

    ``axis`` es por dónde sale su momento magnético, es decir, la perpendicular al plano de la espira (0 = x, 1 = y,
    2 = z), y ``radius`` el medio lado del cuadrado.

    Con ``turns`` mayor que 1 es una bobina en espiral, como las de NFC o las de carga sin cables: las vueltas van
    hacia dentro separadas ``pitch`` (2 celdas si no se dice), y del extremo de dentro sale un puente que vuelve al
    borde por encima, a una celda, como el de una bobina impresa.
    """

    center: tuple[float, float, float]
    radius: float
    axis: int = 1
    turns: int = 1
    pitch: float | None = None


def spiral_wire(center: Sequence[float], axis: int, half: float, turns: int, step: float,
                rise: float = 1.0) -> list[tuple[float, float, float]]:
    """Los vértices del hilo de la bobina, de fuera hacia dentro y con el puente de vuelta al final.

    Cada vuelta recorre los cuatro lados y entra en la siguiente por una esquina. Con una sola vuelta el cuadrado se
    cierra; con varias, el extremo de dentro sube ``rise``, cruza por encima de las vueltas y baja al lado de fuera,
    con lo que el hilo es uno solo de principio a fin. Sirve tanto en índices de malla como en metros.
    """
    u, v = (m for m in range(3) if m != axis)

    def at(du: float, dv: float, dk: float = 0.0) -> tuple[float, float, float]:
        point = [0.0, 0.0, 0.0]
        point[u], point[v], point[axis] = center[u] + du, center[v] + dv, center[axis] + dk
        return (point[0], point[1], point[2])

    inner = half - (turns - 1) * step
    points = [at(-half if turns == 1 else -inner, -half)]  # con varias vueltas el hilo empieza bajo el puente
    for turn in range(turns):
        h = half - turn * step
        points += [at(h, -h), at(h, h), at(-h, h)]
        if turns > 1:
            points.append(at(-h, -h + step))  # deja libre la esquina por donde entra el puente
        if turn < turns - 1:
            points.append(at(-h + step, -h + step))
    if turns == 1:
        return points + [at(-half, -half)]
    return points + [at(-inner, -inner + step, rise), at(-inner, -half, rise), at(-inner, -half)]


def _wire_edges(points: list[tuple[float, float, float]]) -> list[tuple[int, tuple[np.ndarray, ...]]]:
    """Las aristas de la malla que recorre una polilínea de vértices, cada tramo a lo largo de un solo eje."""
    edges = []
    for start, end in zip(points, points[1:]):
        moved = [m for m in range(3) if start[m] != end[m]]
        if len(moved) != 1:
            raise ValueError("el hilo tiene que ir por un eje cada vez")
        along = moved[0]
        lo, hi = (int(i) for i in sorted((start[along], end[along])))
        node = [np.full(hi - lo, int(start[m])) for m in range(3)]  # la arista i va del vértice i al i + 1
        node[along] = np.arange(lo, hi)
        edges.append((along, tuple(node)))
    return edges


@dataclass(frozen=True)
class Patch:
    """Antena de parche sobre un plano de masa, como las de WiFi o las que llevan dentro los móviles.

    ``center`` es el centro del parche y ``size`` sus dos lados: el primero es el que resuena, que mide cerca de media
    longitud de onda y va a lo largo de ``along`` (el primero de los dos ejes del parche si no se dice). ``height`` lo
    separa del plano de masa, que sobresale ``margin`` por cada lado. ``axis`` es la normal del parche, es decir, hacia
    dónde radia. La sonda que lo alimenta va a ``feed`` del centro, a lo largo del lado que resuena: cuanto más cerca
    del borde, mayor es la impedancia que ve.

    Entre el parche y la masa está lo que haya en la malla, que es aire salvo que ``substrate`` ponga ahí un
    dieléctrico de esa permitividad relativa, tan ancho como el plano de masa: 4.4 es el FR-4 de las placas de circuito
    y 2.2, el politetrafluoretileno con fibra de vidrio. ``loss_tangent``: sus pérdidas, que en el FR-4 rondan 0.02.
    """

    center: tuple[float, float, float]
    size: tuple[float, float]
    height: float
    axis: int = 2
    feed: float = 0.0
    margin: float = 0.0
    along: int | None = None
    substrate: float = 1.0
    loss_tangent: float = 0.0


#: Las formas que puede tener un chasis dentro de su caja.
SHAPES = ("box", "rounded", "cylinder")


@dataclass(frozen=True)
class Slot:
    """Una ranura o ventana cortada en un chasis.

    ``size`` y ``center`` van en los ejes del chasis y desde su centro, así que giran con él. Un lado de cero atraviesa
    el chasis de lado a lado. Se ajusta a las celdas, con una como poco en cada sentido.
    """

    size: tuple[float, float, float]
    center: tuple[float, float, float] = (0.0, 0.0, 0.0)


def _rotation(turn: float, axis: int) -> np.ndarray:
    """Matriz que gira ``turn`` grados alrededor de ``axis`` (0 = x): de los ejes de la pieza a los de la malla."""
    c, s = np.cos(np.radians(turn)), np.sin(np.radians(turn))
    u, v = (axis + 1) % 3, (axis + 2) % 3
    out = np.eye(3)
    out[[u, v, u, v], [u, v, v, u]] = c, c, -s, s
    return out


@dataclass(frozen=True)
class Chassis:
    """Chapa, caja o carcasa al lado de la antena: el chasis de un móvil, un reflector o la caja de un aparato.

    ``size`` son los tres lados; con un lado de cero sale una chapa plana. Se pone después de la antena, así que la
    antena puede ir pegada al metal, como el monopolo de un teléfono sobre la masa de su placa.

    Por defecto es metal macizo, que por fuera se comporta igual que una carcasa de metal hueca. Con ``wall`` sólo son
    chasis las paredes de ese grosor, y el interior queda hueco: eso importa cuando el material tiene pérdidas, o
    cuando algo va metido dentro. Con ``permittivity`` o ``conductivity`` el chasis deja de ser metal y pasa a ser ese
    material, como la carcasa de plástico de un aparato o una tapa de fibra de carbono; el metal de verdad no se
    modela así, porque su profundidad de piel es mucho menor que la celda.

    ``shape`` le da forma dentro de ``size``, que siempre es la caja en la que cabe: ``"box"`` es la caja recta,
    ``"rounded"`` le redondea los cantos con el radio ``corner`` en el plano de los dos lados mayores, que es por
    donde los redondea un móvil, y ``"cylinder"`` le da sección de elipse en el plano de los dos menores, que es
    como está puesto un tubo o una lata. La pared hueca sigue la forma, y la malla la escalona: con celdas de más
    de la mitad del radio, el canto redondeado apenas se distingue del recto.

    ``turn`` lo gira esos grados alrededor de su centro y del eje ``turn_axis``, también escalonado. Con tres ángulos
    gira alrededor de x, luego de y y luego de z, y ``turn_axis`` no cuenta. Una chapa sin grosor sólo puede girar en su
    plano. ``slots``: las ranuras o ventanas que se le cortan.
    """

    center: tuple[float, float, float]
    size: tuple[float, float, float]
    wall: float | None = None  # grosor de las paredes; sin él, macizo
    permittivity: float = 1.0
    conductivity: float = 0.0  # S/m
    shape: str = "box"  # box, rounded o cylinder
    corner: float = 0.0  # radio de los cantos redondeados (m)
    turn: float | tuple[float, float, float] = 0.0  # grados
    turn_axis: int = 2  # 0 = x, 1 = y, 2 = z
    slots: tuple[Slot, ...] = ()
    label: str = ""  # cómo nombrarla en los mensajes, si es una pieza

    @property
    def rotation(self) -> np.ndarray:
        """De los ejes del chasis a los de la malla."""
        if np.ndim(self.turn):
            x, y, z = self.turn
            return _rotation(z, 2) @ _rotation(y, 1) @ _rotation(x, 0)
        return _rotation(self.turn, self.turn_axis)

    @property
    def half_extent(self) -> np.ndarray:
        """Medias anchuras de la caja alineada con la malla en la que cabe, ya girado (m)."""
        return np.abs(self.rotation) @ (0.5 * np.asarray(self.size, float))

    @property
    def metal(self) -> bool:
        """Si es metal (conductor perfecto) y no un material con pérdidas."""
        return self.permittivity == 1.0 and self.conductivity == 0.0


def _from_center(block: tuple[int, int, int], rotation: np.ndarray | None = None) -> list[np.ndarray]:
    """Del centro de un bloque de ``block`` celdas (x, y, z) a cada una, en celdas y en los ejes de la pieza.

    Con ``rotation`` la pieza está girada, y las posiciones se ven desde ella. Las tres componentes se difunden a la
    forma [z][y][x] del bloque.
    """
    away = [np.arange(n).reshape([n if m == along else 1 for m in (2, 1, 0)]) + 0.5 * (1 - n)
            for along, n in enumerate(block)]
    if rotation is None:
        return away
    return [sum(rotation[grid, own] * away[grid] for grid in range(3)) for own in range(3)]


def _chassis_solid(counts: tuple[int, int, int], shape: str, corner: float,
                   away: list[np.ndarray] | None = None) -> np.ndarray:
    """Las celdas que llena una forma maciza que cabe en una caja de ``counts`` celdas, en el orden [z][y][x].

    ``corner`` es el radio del redondeo en celdas. Las esquinas se redondean en el plano de los dos lados mayores,
    que es por donde las redondea un móvil, y el cilindro tiene su sección en el plano de los dos menores, que es
    como está puesto un tubo: así ninguna de las dos formas necesita que se le diga además por dónde va su eje.
    ``away``: dónde está cada celda del bloque (``_from_center``), si no es la propia caja sin girar.
    """
    away = _from_center(counts) if away is None else away
    middle = [0.5 * n for n in counts]
    inside = np.ones(np.broadcast_shapes(*(a.shape for a in away)), bool)
    for at, half in zip(away, middle):
        inside &= np.abs(at) <= half + 1e-9
    if shape == "box":
        return inside
    order = sorted(range(3), key=lambda axis: counts[axis])
    if shape == "cylinder":
        one, two = order[0], order[1]  # los dos lados menores: la sección del tubo
        if min(middle[one], middle[two]) <= 0.0:
            raise ValueError("el cilindro necesita por lo menos una celda en los dos lados de su sección")
        return inside & ((away[one] / middle[one]) ** 2 + (away[two] / middle[two]) ** 2 <= 1.0)
    one, two = order[1], order[2]  # los dos lados mayores: la cara que se redondea
    if corner <= 0.0:
        return inside
    reach = [max(half - corner, 0.0) for half in middle]
    out = [np.maximum(np.abs(away[axis]) - reach[axis], 0.0) for axis in (one, two)]
    return inside & (out[0] ** 2 + out[1] ** 2 <= corner ** 2)


def _slot_range(center: float, size: float) -> tuple[int, int]:
    """De qué celda a qué celda, desde el centro del chasis, corta una ranura; las dos medidas van en celdas."""
    wide = max(int(round(size)), 1)
    low = int(round(center - 0.5 * wide))
    return low, low + wide


def _chassis_cells(counts: tuple[int, int, int], shape: str, corner: float, wall: int,
                   away: list[np.ndarray] | None = None, slots: Sequence = ()) -> np.ndarray:
    """Las celdas del chasis: su forma, menos el hueco que deja una pared de ``wall`` celdas y menos las ranuras.

    El hueco es la misma forma encogida, no la erosión de la de fuera: así las paredes tienen el grosor pedido
    también donde la pieza se curva, y el interior de una caja sale igual que las seis caras de siempre.
    ``slots``: ``(centro, tamaño)`` de cada ranura, en celdas.
    """
    away = _from_center(counts) if away is None else away
    solid = _chassis_solid(counts, shape, corner, away)
    if wall > 0 and min(counts) > 2 * wall:  # si no, es tan gruesa que no deja hueco
        solid &= ~_chassis_solid(tuple(n - 2 * wall for n in counts), shape, corner - wall, away)
    left = solid.copy()
    for center, size in slots:
        cut = np.ones_like(solid)
        for at, middle, wide in zip(away, center, size):
            if wide:  # con cero, de lado a lado
                low, high = _slot_range(middle, wide)
                cut &= (at >= low - 1e-9) & (at < high - 1e-9)
        if not np.any(solid & cut):
            raise ValueError("una ranura no corta el chasis por ningún sitio: revisa su centro y su tamaño")
        left &= ~cut
    return left


def _chassis_edges(cells: np.ndarray, size: tuple[int, int, int]) -> np.ndarray:
    """Las aristas de un bloque de ``size`` que tocan alguna celda del chasis, en el orden [z][y][x].

    Una arista es de metal si la tiene cualquiera de las celdas que la comparten, que es lo que hace del
    cerramiento una superficie conductora cerrada. El bloque es una arista más ancho que las celdas en los ejes
    de los que la arista no va a lo largo, y de esos ejes es de los que hay que correr la máscara.
    """
    edges = np.zeros(size, bool)
    steps = [(0,) if wide == n else (0, 1) for wide, n in zip(size, cells.shape)]
    for first in steps[0]:
        for second in steps[1]:
            for third in steps[2]:
                at = tuple(slice(step, step + n) for step, n in zip((first, second, third), cells.shape))
                edges[at] |= cells
    return edges


def _cell_mean(edges: np.ndarray, axis: int, power: bool) -> np.ndarray:
    """Media en cada celda de sus cuatro aristas a lo largo de ``axis`` (0 = x): de E, o de ``|E|²``."""
    out = edges[axis]
    if power:
        out = out.real**2 + out.imag**2
    for other in (0, 1, 2):
        here, there = [slice(None)] * 3, [slice(None)] * 3
        here[other], there[other] = slice(None, -1), slice(1, None)
        out = out[tuple(here)] if other == 2 - axis else 0.5 * (out[tuple(here)] + out[tuple(there)])
    return out


@dataclass
class _Lossy:
    """Celdas con pérdidas que no son del fantoma: una carcasa, una pieza o el sustrato de un parche."""

    owner: int  # 1 el sustrato, 2 + n la pieza n del chasis
    window: tuple  # el trozo de la malla: las tres componentes y sus vértices
    cells: np.ndarray  # bool, las suyas dentro de ese trozo
    sigma: np.ndarray  # S/m, por celda del trozo
    edges: np.ndarray  # el fasor de E en sus aristas

    def power(self, dx: float, source: tuple | None = None) -> float:
        """W. ``source``: la arista de la fuente ``(componente, z, y, x)``, que lleva la resistencia de la fuente en vez
        de este material."""
        if source is not None:
            at = [i - cut.start for i, cut in zip(source[1:], self.window[1:])]
            if all(0 <= i < n for i, n in zip(at, self.edges.shape[1:])):
                self.edges[(source[0], *at)] = 0.0
        squared = sum(_cell_mean(self.edges, m, True) for m in range(3))
        return float(0.5 * (self.sigma * squared)[self.cells].sum(dtype=float) * dx**3)


@dataclass
class ExposureField:
    """Campo y potencia absorbida en cada celda del fantoma.

    Para la onda plana son los de 1 V/m de amplitud; para la antena, los de 1 V en la fuente, que entrega
    ``input_power`` y ve la impedancia ``impedance``.
    """

    grid: Grid3D
    frequency: float
    edges: np.ndarray  # (3, nz+1, ny+1, nx+1), compleja: Ex, Ey, Ez (V/m) en la arista que sale de cada vértice
    sigma: np.ndarray  # S/m, por celda
    density: np.ndarray  # kg/m³, por celda
    periods: int
    settled: float  # lo que cambió la potencia en el último periodo
    input_power: float = 0.0
    impedance: complex = 0j
    part_power: tuple[float, ...] = ()  # W que se quedan en cada pieza del chasis, por orden; en el metal, nada
    substrate_power: float = 0.0  # W en el sustrato del parche

    @property
    def amplitude(self) -> np.ndarray:
        """|E| en cada celda (V/m, amplitud)."""
        return np.sqrt(sum(_cell_mean(self.edges, m, True) for m in range(3)))

    @property
    def center(self) -> np.ndarray:
        """``(3, nz, ny, nx)``: E en el centro de cada celda."""
        return np.stack([_cell_mean(self.edges, m, False) for m in range(3)])

    @property
    def heat(self) -> np.ndarray:
        """Potencia media absorbida (W/m³)."""
        return 0.5 * self.sigma * sum(_cell_mean(self.edges, m, True) for m in range(3))

    @property
    def absorbed_power(self) -> float:
        """W."""
        return float(self.heat.sum(dtype=float) * self.grid.dx**3)


@dataclass
class _Drive:
    """Lo que la fuente suma en cada paso: ``(componente, celdas, coeficiente, amplitud)`` para E y para H."""

    e: list = field(default_factory=list)
    h: list = field(default_factory=list)


class MaxwellSolver3D:
    """Yee en 3D con los tejidos de ``phantom`` a la frecuencia ``f`` (Hz).

    La malla del cálculo es la del fantoma más ``gap + npml`` celdas de aire por cada lado: un cuerpo cortado en el
    borde del fantoma acaba ahí. ``permittivity``: la compleja de cada etiqueta; por defecto, ``tissue_permittivities``.
    """

    def __init__(self, phantom: Phantom3D, f: float, permittivity: np.ndarray | None = None, npml: int = NPML,
                 gap: int = GAP):
        if not HAS_NUMBA:
            raise RuntimeError("las microondas en 3D necesitan Numba: pip install \"wavesim[fast]\"")
        g, self.pad = phantom.grid, npml + gap
        self.phantom, self.f, self.npml, self.gap = phantom, float(f), npml, gap
        n = [m + 2 * self.pad + 1 for m in g.shape]  # una de más: los vértices del último lado
        self.grid = Grid3D(n[2], n[1], n[0], g.dx, *(o - self.pad * g.dx for o in (g.x0, g.y0, g.z0)))
        self.permittivity = np.asarray(tissue_permittivities(f) if permittivity is None else permittivity, complex)
        # Pasos por periodo: múltiplo de cuatro, para leer la amplitud en cuatro instantes repartidos
        limit = 0.99 * g.dx / (C0 * np.sqrt(3.0))
        self.period_steps = 4 * int(np.ceil(1.0 / (f * limit) / 4))
        self.dt = 1.0 / (f * self.period_steps)
        self.e = np.zeros((3, *self.grid.shape), np.float32)
        self.h = np.zeros_like(self.e)
        self.ch = np.float32(self.dt / (MU0 * g.dx))
        self._gap = None
        # De quién es cada celda con pérdidas fuera del fantoma (0: de nadie); las páginas sin tocar no ocupan
        self._owner = np.zeros(self.e.shape[1:], np.int16)
        self._solid = np.pad(phantom.labels != TISSUE_INDEX["air"], [(self.pad, self.pad + 1)] * 3)  # el cuerpo
        self._material()
        self._layers()

    @property
    def conductivity(self) -> np.ndarray:
        """S/m de cada etiqueta, con las pérdidas dieléctricas."""
        return -2.0 * np.pi * self.f * EPS0 * self.permittivity.imag

    def _cell_maps(self) -> tuple[np.ndarray, np.ndarray]:
        """Lo que guarda y lo que pierde cada celda, de los tejidos del fantoma."""
        labels = np.pad(self.phantom.labels, [(self.pad, self.pad + 1)] * 3, constant_values=TISSUE_INDEX["air"])
        return tuple(t[labels].astype(np.float32) for t in (EPS0 / self.dt * self.permittivity.real,
                                                            0.5 * self.conductivity))

    def _material(self, extra: np.ndarray | None = None, epsilon: float = 1.0, sigma: float = 0.0) -> None:
        """Coeficientes de cada arista. ``extra`` marca celdas con permitividad ``epsilon`` y conductividad ``sigma``,
        que es el sustrato de un parche; el resto sale de los tejidos del fantoma."""
        store, lose = self._cell_maps()
        if extra is not None:
            store = np.where(extra, np.float32(EPS0 / self.dt * epsilon), store)
            lose = np.where(extra, np.float32(0.5 * sigma), lose)
            self._owner[extra] = 1 if sigma > 0.0 else 0
        self._maps = store, lose  # las piezas del chasis se van poniendo encima
        self._edges(store, lose)

    def _edges(self, store_all: np.ndarray, lose_all: np.ndarray) -> None:
        """Pasa de lo que guarda y pierde cada celda a los coeficientes de cada arista, que es la media de las suyas."""
        self.a, self.b = np.empty_like(self.e), np.empty_like(self.e)
        for axis in range(3):
            store, lose = store_all, lose_all
            for other in (0, 1, 2):
                if other != 2 - axis:
                    store, lose = (0.5 * (v + np.roll(v, 1, axis=other)) for v in (store, lose))
            self.a[axis] = (store - lose) / (store + lose)
            self.b[axis] = 1.0 / ((store + lose) * self.grid.dx)

    def _layers(self) -> None:
        """Memoria y coeficientes de la CPML: por cada eje y cada lado, dos derivadas de E y dos de H."""
        self._pml = {"h": [], "e": []}
        for axis in range(3):
            n, along = self.grid.shape[axis], 2 - axis
            one, two = (along + 1) % 3, (along + 2) % 3
            for kind, shift in (("h", 0.5), ("e", 0.0)):
                a, b = cpml_coefficients(np.arange(n) + shift, n, self.npml, self.grid.dx, self.dt, C0, self.f, order=3)
                for first, last in ((0, self.npml + 1), (n - self.npml - 1, n)):
                    shape = list(self.grid.shape)
                    shape[axis] = last - first
                    here = [np.ascontiguousarray(v[first:last], np.float32) for v in (a, b)]
                    for target, source, sign in ((two, one, 1.0), (one, two, -1.0)):
                        weight = np.float32(sign if kind == "e" else -self.ch * sign)
                        memory = np.zeros(shape, np.float32)
                        self._pml[kind].append((target, weight, source, memory, *here, axis, first))

    # --- fuentes -------------------------------------------------------------------------------------------------
    def _plane_wave(self, wave: PlaneWave) -> _Drive:
        """Lo que hay que corregir en las celdas pegadas a la caja, con vecinas al otro lado."""
        g, dx = self.grid, self.grid.dx
        way = np.asarray(wave.direction, float) / np.linalg.norm(wave.direction)
        omega = 2.0 / self.dt * np.sin(np.pi * self.f * self.dt)
        k = 2.0 * np.pi * self.f / C0
        for _ in range(20):  # Newton: el número de onda que tiene en la malla la onda que va en esa dirección
            s, c = np.sin(0.5 * k * way * dx), np.cos(0.5 * k * way * dx)
            k -= (np.sum(s**2) - (0.5 * dx * omega / C0) ** 2) / (dx * np.sum(way * s * c))
        kd = 2.0 / dx * np.sin(0.5 * k * way * dx)
        e0 = np.asarray(wave.polarization, float)
        e0 = e0 / np.linalg.norm(e0)
        e0 = e0 - (e0 @ kd) / (kd @ kd) * kd
        if np.linalg.norm(e0) < 1e-3:
            raise ValueError("el campo eléctrico no puede ir en la dirección de la onda")
        e0 = e0 / np.linalg.norm(e0)
        h0 = np.cross(kd, e0) / (MU0 * omega)
        sizes, wall = (g.nx, g.ny, g.nz), self.npml + self.gap // 2
        turns = [[np.exp(-1j * k * w * dx * (np.arange(n) + half - 0.5 * (n - 1))).astype(np.complex64)
                  for half in (0.0, 0.5)] for w, n in zip(way, sizes)]
        inside = [[(np.arange(n) >= wall) & (np.arange(n) < n - wall - half) for half in (0, 1)] for n in sizes]

        def wave_at(axis: int, electric: bool) -> tuple[np.ndarray, np.ndarray]:
            """La componente ``axis`` de la onda en toda la malla, y dónde guarda la malla el campo total."""
            half = [int((m == axis) == electric) for m in range(3)]
            x, y, z = (turns[m][h] for m, h in enumerate(half))
            mx, my, mz = (inside[m][h] for m, h in enumerate(half))
            value = np.complex64((e0 if electric else h0)[axis])
            return value * z[:, None, None] * (y[:, None] * x), mz[:, None, None] & (my[:, None] & mx)

        out = _Drive()
        for kind, cells_of in (("e", out.e), ("h", out.h)):
            for axis in range(3):
                total = wave_at(axis, kind == "e")[1]
                wrong = np.zeros(g.shape, np.complex64)
                for source, along, sign in (((axis + 2) % 3, (axis + 1) % 3, 1), ((axis + 1) % 3, (axis + 2) % 3, -1)):
                    value, theirs = wave_at(source, kind == "h")
                    # La derivada de H mira a la celda de detrás, y la de E a la de delante
                    for shift, weight in (((0, sign), (1, -sign)) if kind == "e" else ((0, -sign), (-1, sign))):
                        v, t = (np.roll(q, shift, axis=2 - along) for q in (value, theirs))
                        wrong += weight * v * (total.astype(np.int8) - t)
                cells = np.flatnonzero(wrong)
                coef = self.b[axis].ravel()[cells] if kind == "e" else np.full(cells.size, -self.ch, np.float32)
                cells_of.append((axis, cells, coef, wrong.ravel()[cells]))
        return out

    def _dipole(self, antenna: Dipole) -> _Drive:
        """Pone el metal en la malla y devuelve la fuente del hueco: 1 V detrás de ``RESISTANCE``."""
        g, axis = self.grid, antenna.axis
        sizes = (g.nx, g.ny, g.nz)
        # El vértice i está en x0 + (i - 1/2) dx, y la arista i, en x0 + i dx
        at = [int(round((c - o) / g.dx + (0.0 if m == axis else 0.5)))
              for m, (c, o) in enumerate(zip(antenna.center, (g.x0, g.y0, g.z0)))]
        arm = max(int(round(0.5 * (antenna.length / g.dx - 1.0))), 1)
        ends = [(v - arm, v + arm) if m == axis else (v, v) for m, v in enumerate(at)]
        if any(lo <= self.npml + 1 or hi >= n - self.npml - 2 for (lo, hi), n in zip(ends, sizes)):
            raise ValueError("la antena se sale de la malla: hay que ampliar la región")
        line = (axis, *(slice(lo, hi + 1) for lo, hi in ends[::-1]))
        vacuum = EPS0 / self.dt
        if not np.allclose(self.b[line] * vacuum * g.dx, 1.0, atol=1e-3):
            raise ValueError("la antena toca el cuerpo")
        self.a[line] = self.b[line] = 0.0
        self._gap = (axis, *at[::-1])
        lose = 0.5 / (RESISTANCE * g.dx)  # la resistencia de la fuente, como conductividad de esa arista
        self.a[self._gap] = (vacuum - lose) / (vacuum + lose)
        self.b[self._gap] = 1.0 / ((vacuum + lose) * g.dx)
        cell = np.array([np.ravel_multi_index(self._gap[1:], g.shape)])
        current = np.array([-1.0 / (RESISTANCE * g.dx)], np.complex64)
        return _Drive(e=[(axis, cell, np.array([self.b[self._gap]]), current)])

    def _patch(self, antenna: Patch) -> _Drive:
        """Pone el parche y su plano de masa, y devuelve la fuente de la sonda: 1 V detrás de ``RESISTANCE``."""
        g, axis = self.grid, antenna.axis
        sizes = (g.nx, g.ny, g.nz)
        across = [m for m in range(3) if m != axis]
        if antenna.along is not None and antenna.along not in across:
            raise ValueError("el lado que resuena no puede ir a lo largo de la normal del parche")
        u = across[0] if antenna.along is None else antenna.along
        v = next(m for m in across if m != u)
        if min(antenna.size) <= 0 or antenna.height == 0:
            raise ValueError("el parche necesita lados mayores que cero y una altura que no sea cero")
        # La altura es con signo: dice de qué lado del parche queda el plano de masa
        tall = int(round(antenna.height / g.dx)) or (1 if antenna.height > 0 else -1)
        middle = [int(round((c - o) / g.dx + 0.5)) for c, o in zip(antenna.center, (g.x0, g.y0, g.z0))]
        extra = max(int(round(antenna.margin / g.dx)), 0)
        sides = {m: max(int(round(0.5 * s / g.dx)), 1) for m, s in zip((u, v), antenna.size)}
        if abs(antenna.feed) > antenna.size[0] / 2:
            raise ValueError("la sonda se sale del parche")
        plates = []  # (plano, medio lado en u, medio lado en v)
        for plane, grow in ((middle[axis], 0), (middle[axis] - tall, extra)):
            plates.append((plane, sides[u] + grow, sides[v] + grow))
        for plane, du, dv in plates:
            corners = {u: (middle[u] - du, middle[u] + du), v: (middle[v] - dv, middle[v] + dv), axis: (plane, plane)}
            if any(lo <= self.npml + 1 or hi >= n - self.npml - 2
                   for (lo, hi), n in zip((corners[m] for m in range(3)), sizes)):
                raise ValueError("la antena se sale de la malla: hay que ampliar la región")
        if antenna.substrate < 1.0:
            raise ValueError("la permitividad del sustrato no puede ser menor que la del vacío")
        if antenna.loss_tangent < 0.0:
            raise ValueError("las pérdidas del sustrato no pueden ser negativas")
        if antenna.loss_tangent and antenna.substrate == 1.0:
            raise ValueError("las pérdidas son del sustrato: falta su permitividad, «substrate»")
        vacuum = EPS0 / self.dt
        metal = []  # las aristas de dentro de cada chapa, en sus dos direcciones
        for plane, du, dv in plates:
            for along, reach in ((u, (du, dv)), (v, (dv, du))):
                other = v if along == u else u
                where = {along: slice(middle[along] - reach[0], middle[along] + reach[0]),
                         other: slice(middle[other] - reach[1], middle[other] + reach[1] + 1),
                         axis: slice(plane, plane + 1)}
                metal.append((along, *(where[m] for m in (2, 1, 0))))
        for box in metal:  # se mira antes de tocar nada, porque el sustrato cambia los coeficientes
            if not np.allclose(self.b[box] * vacuum * g.dx, 1.0, atol=1e-3):
                raise ValueError("la antena toca el cuerpo")
        if antenna.substrate > 1.0:  # el dieléctrico ocupa de una chapa a la otra, tan ancho como el plano de masa
            inside = np.zeros(self.e.shape[1:], bool)
            _, du, dv = plates[1]
            deep = sorted((middle[axis] - tall, middle[axis]))
            where = {u: slice(middle[u] - du, middle[u] + du + 1), v: slice(middle[v] - dv, middle[v] + dv + 1),
                     axis: slice(deep[0], deep[1])}  # las celdas entre los dos planos de chapa
            inside[tuple(where[m] for m in (2, 1, 0))] = True
            lost = 2.0 * np.pi * self.f * EPS0 * antenna.substrate * antenna.loss_tangent
            self._material(inside, antenna.substrate, lost)
        for box in metal:
            self.a[box] = self.b[box] = 0.0
        low, high = sorted((middle[axis] - tall, middle[axis]))
        probe = {u: middle[u] + int(round(antenna.feed / g.dx)), v: middle[v], axis: low}
        stem = (axis, *(slice(low, high) if m == axis else slice(probe[m], probe[m] + 1) for m in (2, 1, 0)))
        self.a[stem] = self.b[stem] = 0.0  # la sonda, de la masa al parche
        at_ground = low if tall > 0 else high - 1  # la fuente va en la arista pegada a la masa
        self._gap = (axis, *((at_ground if m == axis else probe[m]) for m in (2, 1, 0)))
        lose = 0.5 / (RESISTANCE * g.dx)
        self.a[self._gap] = (vacuum - lose) / (vacuum + lose)
        self.b[self._gap] = 1.0 / ((vacuum + lose) * g.dx)
        cell = np.array([np.ravel_multi_index(self._gap[1:], g.shape)])
        current = np.array([-1.0 / (RESISTANCE * g.dx)], np.complex64)
        return _Drive(e=[(axis, cell, np.array([self.b[self._gap]]), current)])

    def _loop(self, antenna: Loop) -> _Drive:
        """Pone el hilo de metal en la malla y devuelve la fuente de una de sus aristas: 1 V tras ``RESISTANCE``."""
        g, axis = self.grid, antenna.axis
        sizes = (g.nx, g.ny, g.nz)
        if antenna.turns < 1:
            raise ValueError("turns tiene que ser 1 o más")
        half = max(int(round(antenna.radius / g.dx)), 1)
        step = max(int(round((antenna.pitch if antenna.pitch else 2 * g.dx) / g.dx)), 1)
        if half - (antenna.turns - 1) * step < 2:
            raise ValueError("no caben tantas vueltas: hace falta más radio, menos paso o menos vueltas")
        # Índice del vértice más cercano al centro: el vértice i está en x0 + (i - 1/2) dx
        middle = [int(round((c - o) / g.dx + 0.5)) for c, o in zip(antenna.center, (g.x0, g.y0, g.z0))]
        u, v = (m for m in range(3) if m != axis)
        wire = _wire_edges(spiral_wire(middle, axis, half, antenna.turns, step))
        for along, node in wire:
            if any(int(np.min(i)) <= self.npml + 1 or int(np.max(i)) >= n - self.npml - 2
                   for i, n in zip(node, sizes)):
                raise ValueError("la antena se sale de la malla: hay que ampliar la región")
        vacuum = EPS0 / self.dt
        for along, node in wire:
            where = (along, *node[::-1])
            if not np.allclose(self.b[where] * vacuum * g.dx, 1.0, atol=1e-3):
                raise ValueError("la antena toca el cuerpo")
            self.a[where] = self.b[where] = 0.0
        gap = {u: middle[u], v: middle[v] - half, axis: middle[axis]}  # en el centro del lado de fuera
        self._gap = (u, *(gap[m] for m in (2, 1, 0)))
        lose = 0.5 / (RESISTANCE * g.dx)  # la resistencia de la fuente, como conductividad de esa arista
        self.a[self._gap] = (vacuum - lose) / (vacuum + lose)
        self.b[self._gap] = 1.0 / ((vacuum + lose) * g.dx)
        cell = np.array([np.ravel_multi_index(self._gap[1:], g.shape)])
        current = np.array([-1.0 / (RESISTANCE * g.dx)], np.complex64)
        return _Drive(e=[(u, cell, np.array([self.b[self._gap]]), current)])

    def _chassis(self, box: Chassis, number: int = 0) -> None:
        """Pone el chasis, o la pieza ``number`` que va con él, respetando el metal que ya haya en la malla."""
        name = box.label or (f"la pieza {number}" if number else "el chasis")
        of_it = "del chasis" if name == "el chasis" else f"de {name}"
        g = self.grid
        sizes = (g.nx, g.ny, g.nz)
        if min(box.size) < 0:
            raise ValueError(f"{name} no puede tener lados negativos")
        if box.wall is not None and box.wall <= 0:
            raise ValueError(f"la pared {of_it} no puede ser cero ni negativa")
        if box.permittivity < 1.0 or box.conductivity < 0.0:
            raise ValueError(f"el material {of_it} no puede tener menos permitividad que el vacío, ni conductividad "
                             "negativa")
        if box.shape not in SHAPES:
            raise ValueError(f"{name} no puede tener forma de '{box.shape}' (hay: {', '.join(SHAPES)})")
        if box.corner < 0.0 or (box.corner > 0.0 and box.shape != "rounded"):
            raise ValueError("corner es el radio de los cantos, y sólo lo redondeado los tiene")
        if box.shape == "rounded" and box.corner <= 0.0:
            raise ValueError("un chasis redondeado necesita el radio de sus cantos: «corner»")
        if box.shape != "box" and min(box.size) < g.dx:
            raise ValueError("un chasis con forma necesita por lo menos una celda en cada lado")
        if box.shape == "rounded" and box.corner > 0.5 * sorted(box.size)[1]:
            raise ValueError("los cantos no pueden tener más radio que la mitad del lado que redondean")
        if box.turn_axis not in (0, 1, 2):
            raise ValueError("el chasis gira alrededor del eje 0, 1 o 2 (x, y o z)")
        if any(len(s.size) != 3 or min(s.size) < 0 or max(s.size) <= 0 for s in box.slots):
            raise ValueError("cada ranura son tres lados que no sean negativos, y alguno mayor que cero")
        middle = [int(round((c - o) / g.dx + 0.5)) for c, o in zip(box.center, (g.x0, g.y0, g.z0))]
        half = [int(round(0.5 * s / g.dx)) for s in box.size]
        turned = box.rotation
        flat = [m for m in range(3) if half[m] == 0]
        if flat and not any(abs(turned[m, m]) > 1.0 - 1e-9 for m in flat):  # tiene que seguir en su plano
            raise ValueError("una chapa sin grosor sólo puede girar en su plano: el eje del giro es el de su lado de "
                             "cero")
        reach = [int(np.ceil(v - 1e-6)) for v in np.abs(turned) @ half]  # sin girar, las mismas medias anchuras
        ends = [(m - r, m + r) for m, r in zip(middle, reach)]
        if any(lo <= self.npml + 1 or hi >= n - self.npml - 2 for (lo, hi), n in zip(ends, sizes)):
            raise ValueError(f"{name} se sale de la malla: hay que ampliar la región")
        if not box.metal and any(hi == lo for lo, hi in ends):
            raise ValueError(f"{name} de material necesita una celda de grueso por lo menos: una chapa sin grosor "
                             "sólo vale de metal")
        wall = max(int(round(box.wall / g.dx)), 1) if box.wall is not None else 0
        slots = [(np.asarray(s.center, float) / g.dx, np.asarray(s.size, float) / g.dx) for s in box.slots]
        away = _from_center(tuple(max(2 * r, 1) for r in reach), turned if np.any(box.turn) else None)
        cells = _chassis_cells(tuple(max(2 * h, 1) for h in half), box.shape, box.corner / g.dx, wall, away, slots)
        covered = self._gap is not None and self._covers_gap(box, turned, middle, half, slots)
        if covered and (box.wall is None or box.metal and not box.slots):
            raise ValueError(f"{name} tapa el hueco de la fuente de la antena" if box.wall is None else
                             "la antena queda encerrada en una caja de metal, de la que no saldría nada")
        vacuum = EPS0 / self.dt
        for along in range(3):
            cut = {m: slice(lo, hi + (0 if m == along else 1)) for m, (lo, hi) in enumerate(ends)}
            spot = (along, *(cut[m] for m in (2, 1, 0)))
            touch = _chassis_edges(cells, tuple(cut[m].stop - cut[m].start for m in (2, 1, 0)))
            if np.any(self._on_body(spot)[touch]):
                raise ValueError(f"{name} toca el cuerpo")
            if box.metal:
                if self._gap is not None and self._gap[0] == along:  # escalonado, puede asomar fuera de su contorno
                    at = tuple(self._gap[3 - m] - ends[m][0] for m in (2, 1, 0))
                    if all(0 <= i < n for i, n in zip(at, touch.shape)) and touch[at]:
                        raise ValueError(f"{name} tapa el hueco de la fuente de la antena")
                here_a, here_b = self.a[spot], self.b[spot]  # vistas: lo que se marca aquí queda marcado en la malla
                here_a[touch] = here_b[touch] = 0.0
        if not box.metal:  # el material se pone por celdas, para que las caras salgan igual que las de un tejido
            store_all, lose_all = self._maps
            block = tuple(slice(lo, max(hi, lo + 1)) for lo, hi in (ends[m] for m in (2, 1, 0)))
            store_all[block][cells] = np.float32(vacuum * box.permittivity)
            lose_all[block][cells] = np.float32(0.5 * box.conductivity)
            self._owner[block][cells] = 2 + number
            hole = None if self._gap is None else (self._gap, self.a[self._gap], self.b[self._gap])
            metal = self.b == 0.0
            self._edges(store_all, lose_all)  # y se devuelve lo que no es del chasis: metal y hueco de la fuente
            self.a[metal] = self.b[metal] = 0.0
            if hole is not None:
                self.a[hole[0]], self.b[hole[0]] = hole[1], hole[2]

    def _on_body(self, spot: tuple) -> np.ndarray:
        """Qué aristas de ese trozo ``(componente, z, y, x)`` tocan alguna celda del cuerpo: cada una, con cuatro."""
        along, *cut = spot
        u, v = (other for other in (0, 1, 2) if other != 2 - along)
        near = False
        for back_u, back_v in ((0, 0), (1, 0), (0, 1), (1, 1)):
            here = list(cut)
            here[u] = slice(cut[u].start - back_u, cut[u].stop - back_u)
            here[v] = slice(cut[v].start - back_v, cut[v].stop - back_v)
            near = near | self._solid[tuple(here)]
        return near

    def _lossy_parts(self) -> list[_Lossy]:
        """Lo que no es del fantoma y tiene pérdidas, con sitio para el campo que habrá en ello."""
        out = []
        for owner in np.unique(self._owner):
            if owner == 0:
                continue
            at = np.nonzero(self._owner == owner)
            cut = tuple(slice(int(i.min()), int(i.max()) + 1) for i in at)
            sigma = 2.0 * self._maps[1][cut]
            cells = (self._owner[cut] == owner) & (sigma > 0.0)
            if cells.any():
                window = (slice(None), *(slice(s.start, s.stop + 1) for s in cut))
                edges = np.zeros((3, *(s.stop - s.start + 1 for s in cut)), np.complex64)
                out.append(_Lossy(int(owner), window, cells, sigma, edges))
        return out

    def _covers_gap(self, box: Chassis, turned: np.ndarray, middle: list[int], half: list[int], slots: list) -> bool:
        """Si el hueco de la fuente cae dentro del contorno del chasis, y no en una de sus ranuras."""
        along = self._gap[0]
        away = np.array([self._gap[3 - m] - middle[m] for m in range(3)], float)  # del centro al vértice del hueco
        if np.any(np.abs(away @ turned) > np.array(half) + 1e-9):
            return False
        away[along] += 0.5  # el medio de su arista, que es lo que tiene que quedar dentro de una ranura
        for center, size in slots:
            if all(not wide or _slot_range(c, wide)[0] - 1e-9 <= at <= _slot_range(c, wide)[1] + 1e-9
                   for at, c, wide in zip(away @ turned, center, size)):
                return False
        return True

    # --- marcha --------------------------------------------------------------------------------------------------
    def _advance(self, step: int, drive: _Drive) -> None:
        """De ``E(step)`` y ``H(step - 1/2)`` al paso siguiente."""
        from . import _numba_maxwell3d as nk

        def turn(t: float) -> complex:
            rise = 0.5 * (1.0 - np.cos(np.pi * min(0.5 * t / self.period_steps, 1.0)))  # en dos periodos
            return complex(rise * np.exp(2j * np.pi * t / self.period_steps))

        nk.step_h(*self.e, *self.h, self.ch)
        for target, weight, source, *layer in self._pml["h"]:
            nk.absorb_h(self.h[target], weight, self.e[source], *layer)
        for axis, cells, coef, amplitude in drive.h:
            nk.drive(self.h[axis], cells, coef, amplitude, turn(step))
        nk.step_e(*self.e, *self.h, *self.a, *self.b)
        for target, weight, source, *layer in self._pml["e"]:
            nk.absorb_e(self.e[target], weight, self.b[target], self.h[source], *layer)
        for axis, cells, coef, amplitude in drive.e:
            nk.drive(self.e[axis], cells, coef, amplitude, turn(step + 0.5))

    def periods_to_cross(self) -> int:
        """Los que hacen falta como poco: dos de arranque, y lo que tarda la onda en llenar la malla y el cuerpo."""
        g = self.phantom.grid
        present = self.permittivity[np.unique(self.phantom.labels)]
        slow = np.sqrt(present[np.argmax(np.abs(present))])
        depth = min(min(g.shape) * g.dx, 6.0 / max(-slow.imag * 2.0 * np.pi * self.f / C0, 1e-3))
        across = np.linalg.norm(self.grid.shape) * g.dx
        return 2 + int(np.ceil(self.f / C0 * (across + depth * abs(slow))))

    def run(self, source: PlaneWave | Dipole | Loop | Patch, tol: float = 2e-3, max_periods: int = 80,
            progress: Progress = False, chassis: Chassis | Sequence[Chassis] | None = None) -> ExposureField:
        """Avanza hasta que la potencia cambia menos de ``tol`` de un periodo al siguiente, dos veces seguidas.

        ``chassis``: el chasis o, en una lista, el chasis y las piezas que van con él (placa, batería, pantalla), en el
        orden en que se ponen: donde dos se pisan manda la última.
        """
        if isinstance(source, Dipole):
            drive = self._dipole(source)
        elif isinstance(source, Loop):
            drive = self._loop(source)
        elif isinstance(source, Patch):
            drive = self._patch(source)
        else:
            drive = self._plane_wave(source)
        boxes = () if chassis is None else (chassis,) if isinstance(chassis, Chassis) else tuple(chassis)
        for number, box in enumerate(boxes):
            self._chassis(box, number)
        lossy = self._lossy_parts()
        g, n = self.phantom.grid, self.period_steps
        window = (slice(None), *(slice(self.pad, self.pad + m + 1) for m in g.shape))
        density = self.phantom.property_map(lambda k: ACOUSTIC[k].density)
        out = ExposureField(g, self.f, np.zeros((3, *(m + 1 for m in g.shape)), np.complex64),
                            self.conductivity[self.phantom.labels].astype(np.float32), density, 0, np.inf)
        least, last, calm = self.periods_to_cross(), 0.0, 0
        while out.periods < max_periods and (calm < 2 or out.periods < least):
            across_gap = 0j
            seen = [(out.edges, window), *((part.edges, part.window) for part in lossy)]
            for edges, _ in seen:
                edges[:] = 0.0
            for quarter, turn in enumerate((-1j, -1.0, 1j, 1.0)):  # E = Re(fasor · e^{jwt})
                for m in range(n // 4):
                    self._advance(out.periods * n + quarter * n // 4 + m, drive)
                for edges, where in seen:
                    part = edges.imag if quarter % 2 == 0 else edges.real
                    part += np.float32(0.5 * (turn.imag if quarter % 2 == 0 else turn)) * self.e[where]
                if self._gap is not None:
                    across_gap += 0.5 * turn * float(self.e[self._gap])
            out.periods += 1
            if self._gap is not None:
                # La resistencia ve la media de E entre dos pasos; importa si la antena está muy desadaptada
                volts = -across_gap * g.dx * np.cos(np.pi * self.f * self.dt)
                current = (1.0 - volts) / RESISTANCE
                out.impedance, out.input_power = volts / current, 0.5 * (volts * np.conj(current)).real
            power = out.absorbed_power + out.input_power
            out.settled = abs(power - last) / max(power, 1e-300)
            calm, last = calm + 1 if out.settled < tol else 0, power
            report(progress, min(out.periods, least + 3), least + 4)
        power = {part.owner: part.power(g.dx, self._gap) for part in lossy}
        out.substrate_power = power.get(1, 0.0)
        out.part_power = tuple(power.get(2 + number, 0.0) for number in range(len(boxes)))
        return out


__all__ = ["Chassis", "Dipole", "ExposureField", "Loop", "MaxwellSolver3D", "Patch", "PlaneWave", "Slot",
           "spiral_wire", "tissue_permittivities"]
