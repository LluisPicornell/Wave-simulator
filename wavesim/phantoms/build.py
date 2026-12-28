"""Complexión del cuerpo entero: talla, grasa, proporciones y mamas.

El atlas es una sola persona (§ ``docs/validacion/cuerpo_entero.md``): un hombre de 1.72 m y 70.6 kg. Aquí se le
cambia la talla y el grosor de la grasa para llegar a otras complexiones sin otro atlas.

- ``height`` estira el eje largo (la estatura) y ``width``, los dos de través (la anchura y el espesor). La masa va
  entonces como ``height * width²``: son las mismas proporciones a otro tamaño, no otra persona.
- ``fat`` añade o quita grasa debajo de la piel, sólo donde el atlas ya tiene grasa subcutánea, así que no engorda la
  cara ni los dedos. Es lo que de verdad distingue dos complexiones de la misma talla.
- ``legs`` y ``head`` cambian las proporciones: alargan o acortan las piernas (de la entrepierna al suelo) y hacen la
  cabeza mayor o menor, sin tocar el tronco. Son los dos rasgos que más separan a un niño de un adulto. Van antes que
  la talla, así que la estatura que se pida sale entera: lo que cambian es el reparto.
- ``breasts`` añade las mamas, que el atlas no tiene, como dos medios elipsoides de grasa con un núcleo glandular.

Nada de esto es otra persona: los órganos de dentro siguen siendo los del atlas, a otra escala. Un niño de verdad
tiene además otras proporciones de cada víscera, y una mujer, otra pelvis y el útero, que aquí no están. Las medidas
(la estatura, la entrepierna, la masa de las mamas) las pone quien simula; aquí no hay tablas de crecimiento.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..core.grid3d import Grid3D
from ..core.morphology import grow

ATLAS_HEIGHT = 1.72  # lo que mide el cuerpo del atlas a lo largo de x, en metros
ATLAS_MASS = 70.6  # y lo que pesa, en kg
#: Dónde queda el centro de la mama: fracción de la altura del pulmón, desde abajo, y del semiancho del pulmón.
BREAST_AT = (0.42, 0.70)
#: Proporciones del medio elipsoide de la mama: ancho (y), alto (x) y lo que sobresale (z), en parte del ancho.
BREAST_SHAPE = (1.0, 1.0, 0.75)
#: Densidad con la que se pasan los kilos de mama a volumen, en kg/m³ (grasa y glándula a partes iguales).
BREAST_DENSITY = 980.0


@dataclass(frozen=True)
class Build:
    """Complexión: factores sobre el atlas, ``fat`` en metros de grasa bajo la piel y ``breasts`` en kg de mama."""

    height: float = 1.0
    width: float = 1.0
    fat: float = 0.0
    #: Largo de las piernas, de la entrepierna al suelo, en parte del que tiene el atlas.
    legs: float = 1.0
    #: Tamaño de la cabeza, de lado y de alto, en parte del que tiene el atlas.
    head: float = 1.0
    #: Kilos de mama, las dos juntas. El atlas no tiene ninguna.
    breasts: float = 0.0

    def __post_init__(self):
        for name, value in (("height", self.height), ("width", self.width),
                            ("legs", self.legs), ("head", self.head)):
            if not 0.5 <= value <= 2.0:
                raise ValueError(f"{name} es un factor sobre el atlas, de 0.5 a 2: {value}")
        if abs(self.fat) > 0.1:
            raise ValueError("fat son los metros de grasa que se añaden bajo la piel, de -0.1 a 0.1")
        if not 0.0 <= self.breasts <= 5.0:
            raise ValueError(f"breasts son los kilos de las dos mamas, de 0 a 5: {self.breasts}")

    @property
    def plain(self) -> bool:
        """Si no cambia nada, para saltarse el trabajo."""
        return (self.height == 1.0 and self.width == 1.0 and self.fat == 0.0
                and self.legs == 1.0 and self.head == 1.0 and self.breasts == 0.0)

    def stature(self) -> float:
        """Lo que mediría de pies a cabeza, en metros."""
        return self.height * ATLAS_HEIGHT


def stretch(organs: np.ndarray, grid: Grid3D, build: Build, index_of: dict[str, int],
            height: float | None = None) -> tuple[np.ndarray, Grid3D]:
    """El mismo cuerpo a otra talla: ``height`` a lo largo de x y ``width`` en y y z, con la misma celda.

    Los pies se quedan donde estaban (el extremo x0 de la malla) y el ancho crece a los dos lados del centro.
    ``height`` sustituye al del ``build`` cuando se da, para llegar a la talla pedida desde otras proporciones.
    """
    factors = (build.width, build.width, build.height if height is None else height)  # (z, y, x)
    shape = [max(int(round(n * f)), 2) for n, f in zip(organs.shape, factors)]
    taken = [np.minimum((np.arange(m) / f).astype(int), n - 1) for m, n, f in zip(shape, organs.shape, factors)]
    out = organs[np.ix_(*taken)]
    # al encoger, el muestreo se salta alguna celda de piel, que es de una sola: se repone donde deja tejido al aire
    air, skin, fat = (index_of[k] for k in ("outside", "skin", "fat"))
    bare = (out != air) & (out != skin) & (out != fat) & grow(out == air, 1)
    out[bare] = skin
    nz, ny, nx = shape
    center = [0.5 * (a[0] + a[-1]) for a in (grid.z, grid.y)]
    new = Grid3D(nx, ny, nz, grid.dx, grid.x0,
                 center[1] - 0.5 * (ny - 1) * grid.dx, center[0] - 0.5 * (nz - 1) * grid.dx)
    return out, new


def reshape_fat(organs: np.ndarray, grid: Grid3D, meters: float,
                index: dict[str, int]) -> tuple[np.ndarray, Grid3D]:
    """Añade (``meters`` > 0) o quita grasa debajo de la piel, donde el atlas ya la tiene.

    La piel va con ella: queda siempre en la superficie, de una celda, como la dibuja el atlas.
    """
    cells = int(round(abs(meters) / grid.dx))
    if cells == 0:
        return organs, grid
    outside, skin, fat = (index[k] for k in ("outside", "skin", "fat"))
    if meters > 0:
        # sitio para crecer, pero no por las caras donde la región está cortada (el cuerpo llega al borde): si se
        # rodearan de aire, la grasa de alrededor levantaría un reborde y el corte quedaría hundido, con las
        # vísceras al aire
        pad = [(cells + 1 if lo else 0, cells + 1 if hi else 0) for lo, hi in _margins(organs != outside)]
        out = np.pad(organs, pad, constant_values=outside)
        size = [n + a + b for n, (a, b) in zip(organs.shape, pad)]
        new = Grid3D(size[2], size[1], size[0], grid.dx, grid.x0 - pad[2][0] * grid.dx,
                     grid.y0 - pad[1][0] * grid.dx, grid.z0 - pad[0][0] * grid.dx)
        seed = (out == skin) & grow(out == fat, 1)  # la piel que tiene grasa justo debajo
        added = grow(seed, cells) & (out == outside)
        out[seed] = fat  # la piel de antes queda enterrada
        out[added] = fat
        touched = added
    else:
        out, new = organs.copy(), grid
        touched = np.zeros(out.shape, dtype=bool)
        for _ in range(cells):
            # cada pasada se lleva una capa: la piel se come la grasa que tiene debajo y vuelve a salir a la superficie
            eaten = (out == skin) & grow(out == fat, 1)
            out[eaten] = outside
            touched |= eaten
            out[(out == fat) & grow(eaten, 1)] = skin
    # la piel vuelve a la superficie, y sólo alrededor de lo tocado: en el resto queda la que dibujó el atlas
    bare = grow(touched, 1) & (out != outside) & (out != skin) & grow(out == outside, 1)
    out[bare] = skin
    if meters > 0:
        out, new = _trim(out, new, _margins(organs != outside), outside)
    return out, new


def reshape_parts(organs: np.ndarray, grid: Grid3D, build: Build,
                  index_of: dict[str, int]) -> tuple[np.ndarray, Grid3D]:
    """Otras proporciones: ``legs`` las piernas y ``head`` la cabeza, dejando el tronco como está.

    Las piernas son lo que queda por debajo de la entrepierna, y se estiran a lo largo: los pies se quedan en el
    extremo x0 de la malla, así que lo que sube o baja es el resto del cuerpo. La cabeza es lo que queda por encima
    del cuello, y cambia de tamaño en los tres ejes; el cuello hace de transición, para que el contorno no dé un
    escalón.
    """
    air, nx = index_of["outside"], organs.shape[2]
    body = organs != air
    lo, hi = _ends(body.any(axis=(0, 1)))
    neck = _neck(body, lo, hi) if build.head != 1.0 else hi
    long_by, wide_by = np.ones(nx), np.ones(nx)
    if build.legs != 1.0:
        long_by[lo:_crotch(body, grid)] = build.legs
    if build.head != 1.0:
        blend = max(int(round(0.3 * (hi - neck))), 1)
        long_by[neck:] = build.head
        wide_by[neck:] = build.head
        wide_by[neck:neck + blend] = np.linspace(1.0, build.head, blend + 1)[1:]
    # cada plano del atlas ocupa ``long_by`` planos en el resultado; de ahí, de qué plano sale cada uno
    edge = np.concatenate(([0.0], np.cumsum(long_by)))
    taken = np.clip(np.searchsorted(edge, np.arange(int(round(edge[-1]))) + 0.5) - 1, 0, nx - 1)
    room = _room(body[:, :, neck:], wide_by.max())
    grown = np.pad(organs, [(room, room), (room, room), (0, 0)], constant_values=air)
    out = grown[:, :, taken]
    size = grown.shape[:2]
    center = _axis(grown[:, :, neck] != air, size)  # la cabeza crece o encoge alrededor del eje del cuello
    for k, src in enumerate(taken):
        if wide_by[src] == 1.0:
            continue
        at = [(np.arange(n) - c) / wide_by[src] + c for n, c in zip(size, center)]
        good = [(v >= -0.5) & (v <= n - 0.5) for v, n in zip(at, size)]
        plane = grown[:, :, src][np.ix_(*(np.clip(np.rint(v), 0, n - 1).astype(int) for v, n in zip(at, size)))]
        out[:, :, k] = np.where(good[0][:, None] & good[1][None, :], plane, air)
    _reskin(out, index_of)
    new = Grid3D(out.shape[2], size[1], size[0], grid.dx, grid.x0,
                 grid.y0 - room * grid.dx, grid.z0 - room * grid.dx)
    return _trim(out, new, _margins(body), air)


def add_breasts(organs: np.ndarray, grid: Grid3D, kilos: float,
                index_of: dict[str, int]) -> tuple[np.ndarray, Grid3D]:
    """Pone las mamas delante del tórax, que el atlas no tiene: grasa con un núcleo de glándula.

    Dónde van sale del pulmón, que es lo que marca dónde está el tórax y cuánto mide, así que acompañan a la talla y
    a la anchura. Cada mama es un medio elipsoide apoyado en la pared del pecho, y lo que cae dentro del cuerpo no
    cambia nada, así que se pega a la piel sin dejar hueco por los lados. El tamaño se ajusta a los kilos que se
    piden, repartidos entre las dos, contando sólo lo que de verdad se añade.
    """
    air, fat, gland = (index_of[k] for k in ("outside", "fat", "breast"))
    lung = organs == index_of["lung"]
    if not lung.any():
        raise ValueError("las mamas van en el tórax, y en esta región no hay pulmón")
    x_lo, x_hi = _ends(lung.any(axis=(0, 1)))
    y_lo, y_hi = _ends(lung.any(axis=(0, 2)))
    x_c = grid.x[x_lo] + BREAST_AT[0] * (grid.x[x_hi] - grid.x[x_lo])
    off = BREAST_AT[1] * 0.5 * (grid.y[y_hi] - grid.y[y_lo])
    middle = 0.5 * (grid.y[y_lo] + grid.y[y_hi])
    # de medio elipsoide, V = (2/3) pi a b c, con los ejes en la proporción de BREAST_SHAPE
    wide = np.cbrt(1.5 * (0.5 * kilos / BREAST_DENSITY) / (np.pi * BREAST_SHAPE[1] * BREAST_SHAPE[2]))
    axes = tuple(wide * f for f in BREAST_SHAPE)  # (x, y, z)
    room = int(np.ceil(axes[2] / grid.dx)) + 1
    out = np.pad(organs, [(room, 0), (0, 0), (0, 0)], constant_values=air)
    new = Grid3D(out.shape[2], out.shape[1], out.shape[0], grid.dx, grid.x0, grid.y0, grid.z0 - room * grid.dx)
    for side in (-1.0, 1.0):
        y_c = middle + side * off
        if not new.y[0] <= y_c <= new.y[-1]:
            continue  # media región, con una sola mama
        here = [int(round((v - a0) / new.dx)) for v, a0 in ((x_c, new.x0), (y_c, new.y0))]
        chest = np.nonzero(out[:, here[1], here[0]] != air)[0]
        if not len(chest):
            raise ValueError("las mamas van en el tórax, y aquí no hay pared del pecho donde apoyarlas")
        at = (x_c, y_c, float(new.z[chest[0]]))
        cut, box = _around(new, at, axes)
        free = out[cut] == air
        axes = _fit(box, at, axes, free, 0.5 * kilos / BREAST_DENSITY)
        inside = _ball(box, at, axes) & free
        part = out[cut]  # vista: lo que se escriba aquí va al cuerpo
        part[inside] = fat
        part[inside & _ball(box, at, tuple(0.8 * a for a in axes))] = gland
        buried = (part == index_of["skin"]) & grow(inside, 1)  # la piel de antes queda debajo de la mama
        part[buried & ~grow(part == air, 1)] = fat
    _reskin(out, index_of)
    return _trim(out, new, _margins(organs != air), air)


def _around(grid: Grid3D, at: tuple[float, float, float],
            axes: tuple[float, ...]) -> tuple[tuple[slice, ...], Grid3D]:
    """Trozo de malla que rodea a una mama, para no trabajar con el cuerpo entero."""
    cuts, start, size = [], [], []
    for a0, n, c, r in zip((grid.z0, grid.y0, grid.x0), (grid.nz, grid.ny, grid.nx), at[::-1], axes[::-1]):
        reach = int(np.ceil(1.6 * r / grid.dx)) + 1
        mid = int(round((c - a0) / grid.dx))
        cuts.append(slice(max(mid - reach, 0), min(mid + reach + 1, n)))
        start.append(a0 + cuts[-1].start * grid.dx)
        size.append(cuts[-1].stop - cuts[-1].start)
    return tuple(cuts), Grid3D(size[2], size[1], size[0], grid.dx, start[2], start[1], start[0])


def _fit(grid: Grid3D, at: tuple[float, float, float], axes: tuple[float, ...], free: np.ndarray,
         want: float) -> tuple[float, ...]:
    """Ejes con los que la mama añade el volumen pedido, contando sólo las celdas que estaban al aire.

    El medio elipsoide de ese volumen se queda corto: al pegarse a un pecho curvo también rellena el hueco que
    queda a los lados. Tres pasadas bastan, porque lo que se añade va casi con el cubo de los ejes.
    """
    for _ in range(3):
        full = float((_ball(grid, at, axes) & free).sum()) * grid.dx ** 3
        if full <= 0.0:
            return axes
        axes = tuple(a * np.cbrt(want / full) for a in axes)
    return axes


def _ball(grid: Grid3D, at: tuple[float, float, float], axes: tuple[float, ...]) -> np.ndarray:
    """Elipsoide de semiejes ``axes`` (x, y, z) centrado en ``at``, como máscara de la malla."""
    far = [((a - c) / r) ** 2 for a, c, r in zip((grid.z, grid.y, grid.x), at[::-1], axes[::-1])]
    return (far[0][:, None, None] + far[1][None, :, None] + far[2][None, None, :]) <= 1.0


def _reskin(organs: np.ndarray, index_of: dict[str, int]) -> None:
    """Deja la piel en la superficie, de una celda: lo que quedó al aire al mover el cuerpo se vuelve piel."""
    air, skin = index_of["outside"], index_of["skin"]
    bare = (organs != air) & (organs != skin) & grow(organs == air, 1)
    organs[bare] = skin


def _ends(there: np.ndarray) -> tuple[int, int]:
    """Primer y último índice ocupado de una máscara de un eje."""
    at = np.nonzero(there)[0]
    return int(at[0]), int(at[-1])


def _crotch(body: np.ndarray, grid: Grid3D) -> int:
    """Plano x de la entrepierna: el más bajo en el que el cuerpo aún pasa por el plano de simetría."""
    middle = int(round((0.0 - grid.y0) / grid.dx))
    if not 0 <= middle < body.shape[1]:
        raise ValueError("las piernas se miden desde la entrepierna, y esta región no llega al plano de simetría")
    return _ends(body[:, middle, :].any(axis=0))[0]


def _neck(body: np.ndarray, lo: int, hi: int) -> int:
    """Plano x del cuello: donde menos cuerpo hay entre los hombros y la coronilla."""
    a, b = lo + int(0.75 * (hi - lo)), lo + int(0.95 * (hi - lo))
    if b - a < 2:
        raise ValueError("la cabeza se mide desde el cuello, y esta región no llega de los hombros a la coronilla")
    return a + int(np.argmin(body.sum(axis=(0, 1))[a:b]))


def _axis(there: np.ndarray, size: tuple[int, int]) -> tuple[float, float]:
    """Centro (z, y) de un plano del cuerpo, o el de la malla si el plano está vacío."""
    if not there.any():
        return tuple(0.5 * (n - 1) for n in size)
    return tuple(0.5 * (float(at[0]) + float(at[-1])) for at in (np.nonzero(there.any(axis=k))[0] for k in (1, 0)))


def _room(head: np.ndarray, factor: float) -> int:
    """Celdas que hay que añadir de través para que quepa la cabeza agrandada."""
    if factor <= 1.0:
        return 0
    wide = max(np.ptp(np.nonzero(head.any(axis=tuple(a for a in range(3) if a != k)))[0]) for k in (0, 1))
    return int(np.ceil(0.5 * (factor - 1.0) * wide)) + 1


def _margins(mask: np.ndarray) -> list[tuple[int, int]]:
    """Celdas vacías que quedan antes y después del cuerpo en cada eje."""
    out = []
    for axis in range(3):
        there = np.nonzero(mask.any(axis=tuple(a for a in range(3) if a != axis)))[0]
        out.append((int(there[0]), int(mask.shape[axis] - 1 - there[-1])))
    return out


def _trim(organs: np.ndarray, grid: Grid3D, want: list[tuple[int, int]], outside: int) -> tuple[np.ndarray, Grid3D]:
    """Deja alrededor del cuerpo el mismo aire que tenía antes de engordarlo, y no más.

    Sin esto, una región recortada acabaría rodeada de aire por los planos de corte, con las vísceras al aire y la
    malla desplazada respecto a la del atlas.
    """
    cuts, start = [], []
    for (lo, hi), (a, b) in zip(_margins(organs != outside), want):
        take = max(lo - a, 0), max(hi - b, 0)
        cuts.append(slice(take[0], organs.shape[len(cuts)] - take[1]))
        start.append(take[0])
    cut = organs[tuple(cuts)]
    nz, ny, nx = cut.shape
    new = Grid3D(nx, ny, nz, grid.dx, grid.x0 + start[2] * grid.dx,
                 grid.y0 + start[1] * grid.dx, grid.z0 + start[0] * grid.dx)
    return cut, new
