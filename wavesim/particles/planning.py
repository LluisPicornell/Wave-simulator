"""Planificación de un tratamiento: intensidad modulada (IMRT) y dosis biológica.

El reparto: cada haz conformado se parte en pinceles, que son trozos de la abertura de cada lámina; se calcula la
dosis de cada pincel por Monte Carlo, se buscan las intensidades no negativas que mejor cumplen los objetivos y se
convierten en segmentos de láminas (entrega paso a paso). El problema es convexo, mínimos cuadrados con penalizaciones
de un solo lado, así que se resuelve con gradiente proyectado acelerado y no tiene mínimos locales.

    goals = [Goal(tumor, dose=60.0), Goal(cord, maximum=40.0)]
    beams = optimize_beams(phantom, [conform(beam, points, 0.01) for beam in fields], goals)
    dose = simulate_dose(phantom, MultiBeam(beams, tuple(b.flux() for b in beams)), 5e6)

La dosis de ``dose`` hay que escalarla a la prescrita: ``optimize_beams`` sólo decide cómo se reparte.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from ..core.parallel import map_threads
from ..core.progress import Progress, report
from ..phantoms.limb3d import Phantom3D
from .dose import MEV_TO_J, Transporter
from .sources import Beam, Segment
from .tables import Precision

#: Los objetivos se miran celda a celda, porque promediando no se ven los picos de una estructura fina como la médula.
#: Sólo si ocupan más celdas que éstas se promedian en bloques, lo justo para no pasarse.
_MOST = 8000
#: Lado, en celdas, de los bloques que se promedian en el resto del cuerpo, donde basta con lo grueso.
_REST_BLOCK = 4
#: Cuánto pesa no pasarse de la dosis del blanco en el resto del cuerpo, frente a un objetivo.
_REST_WEIGHT = 0.2


@dataclass(frozen=True)
class Goal:
    """Lo que se le pide a unas celdas (máscara [z, y, x]).

    ``dose`` es un blanco: esa dosis, pareja. ``maximum`` es el tope de cada parte y ``mean``, el de la media; un órgano
    puede llevar los dos. ``weight``: cuánto pesa frente a los demás.
    """

    cells: np.ndarray
    dose: float | None = None
    maximum: float | None = None
    mean: float | None = None
    weight: float = 1.0

    def __post_init__(self):
        asked = [v for v in (self.dose, self.maximum, self.mean) if v is not None]
        if not asked or (self.dose is not None and len(asked) > 1):
            raise ValueError("un objetivo es una dosis para un blanco, o un máximo o una media para lo demás")
        if min(asked) < 0 or self.weight < 0 or (self.dose is not None and self.dose <= 0):
            raise ValueError("las dosis y los pesos de los objetivos no pueden ser negativos, ni nula la de un blanco")
        if not self.cells.any():
            raise ValueError("un objetivo no ocupa ninguna celda")


@dataclass(frozen=True)
class _Term:
    """Un objetivo sobre las filas ``rows`` de la matriz: cada una es la media de ``count`` celdas."""

    rows: slice
    count: np.ndarray
    kind: str  # dose, maximum o mean
    value: float
    weight: float


def _blocks(cells: np.ndarray, side: int) -> tuple[np.ndarray, np.ndarray]:
    """Índices planos de las celdas marcadas y a qué bloque de ``side`` celdas de lado pertenece cada una."""
    at = np.nonzero(cells)
    block = np.ravel_multi_index(tuple(a // side for a in at), tuple(n // side + 1 for n in cells.shape))
    return np.ravel_multi_index(at, cells.shape), np.unique(block, return_inverse=True)[1].ravel()


def _pencils(beam: Beam, width: float) -> list[tuple[int, float, float]]:
    """``(lámina, de, a)`` de cada pincel: la abertura de cada lámina, en trozos iguales de cerca de ``width``."""
    out = []
    edge = 0.5 * len(beam.leaves) * beam.leaf_width
    for leaf, (low, high) in enumerate(beam.leaves):
        start = leaf * beam.leaf_width - edge
        half = 0.5 * np.asarray(beam.field, float)
        low, high = max(low, -half[1]), min(high, half[1])  # lo que dejan ver las mordazas
        if high <= low or start >= half[0] or start + beam.leaf_width <= -half[0]:
            continue
        cuts = np.linspace(low, high, max(int(round((high - low) / width)), 1) + 1)
        out += [(leaf, float(a), float(b)) for a, b in zip(cuts[:-1], cuts[1:])]
    return out


def _only(beam: Beam, pencil: tuple[int, float, float]) -> Beam:
    """El haz con sólo ese pincel abierto, sin lo que se cuela por las láminas ni por el cabezal."""
    leaf, low, high = pencil
    leaves = tuple((low, high) if i == leaf else (0.0, 0.0) for i in range(len(beam.leaves)))
    return replace(beam, leaves=leaves, leaf_transmission=0.0, leakage=0.0)


def _influence(phantom: Phantom3D, pencils: list[Beam], groups: list, histories: float, seed: int,
               transport: Transporter, progress: Progress) -> np.ndarray:
    """Matriz (filas de los objetivos, pinceles): dosis (Gy) por cada partícula por m² que sale por el pincel."""
    area = np.array([p.flux() for p in pencils])
    number = np.maximum((histories * area / area.sum()).astype(int), 200)
    first = np.concatenate([[0], np.cumsum(number)[:-1]])
    wanted = np.unique(np.concatenate([cells for cells, *_ in groups]))
    mass = transport.mass().ravel()[wanted]
    places = [np.searchsorted(wanted, cells) for cells, *_ in groups]
    out = np.empty((sum(count.size for *_, count in groups), len(pencils)), np.float32)

    def run(n: int) -> None:
        rng = np.random.default_rng([seed, n, len(pencils)])
        energy = transport(pencils[n].sample(int(number[n]), rng, phantom), seed + 1, int(first[n]))
        dose = energy.ravel()[wanted] * (MEV_TO_J * area[n] / number[n]) / mass
        out[:, n] = np.concatenate([np.bincount(block, weights=dose[place], minlength=count.size) / count
                                    for place, (_, block, count) in zip(places, groups)])

    for begin in range(0, len(pencils), transport.at_once):
        report(progress, begin, len(pencils))
        items = range(begin, min(begin + transport.at_once, len(pencils)))
        list(map_threads(run, items) if transport.at_once > 1 else map(run, items))
    report(progress, len(pencils), len(pencils))
    return out


def _solve(matrix: np.ndarray, terms: list[_Term], pairs: np.ndarray, smooth: float, start: float,
           iterations: int = 2000) -> np.ndarray:
    """Intensidades no negativas que minimizan lo que se incumplen los objetivos (FISTA con búsqueda del paso).

    ``pairs``: parejas de pinceles vecinos, cuya diferencia cuesta ``smooth``. ``start``: la intensidad de partida.
    """
    scale = max(t.value for t in terms if t.kind == "dose")

    def cost(x: np.ndarray) -> tuple[float, np.ndarray]:
        dose = matrix @ x
        total, pull = 0.0, np.zeros_like(dose)
        for t in terms:
            here, share = dose[t.rows], t.count / t.count.sum()
            if t.kind == "mean":
                over = max(float(share @ here) - t.value, 0.0) / scale
                total += t.weight * over ** 2
                pull[t.rows] += 2.0 * t.weight * over / scale * share
                continue
            miss = (here - t.value) / scale
            if t.kind == "maximum":
                miss = np.maximum(miss, 0.0)
            total += t.weight * float(share @ miss ** 2)
            pull[t.rows] += 2.0 * t.weight / scale * share * miss
        gradient = matrix.T @ pull
        if len(pairs) and smooth:
            step = (x[pairs[:, 0]] - x[pairs[:, 1]]) / start
            total += smooth * float(step @ step) / len(pairs)
            push = 2.0 * smooth / (start * len(pairs)) * step
            np.add.at(gradient, pairs[:, 0], push)
            np.subtract.at(gradient, pairs[:, 1], push)
        return total, gradient

    matrix = matrix.astype(float)
    x = best = np.full(matrix.shape[1], start)
    ahead, momentum = x, 1.0
    value, gradient = cost(x)
    bound = max(float(np.linalg.norm(gradient)) / start, 1e-30)
    last = value
    for _ in range(iterations):
        value, gradient = cost(ahead)
        while True:
            trial = np.maximum(ahead - gradient / bound, 0.0)
            move = trial - ahead
            reached = cost(trial)[0]
            if reached <= value + float(gradient @ move) + 0.5 * bound * float(move @ move) + 1e-15:
                break
            bound *= 2.0
        momentum_next = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * momentum ** 2))
        if reached > last:  # se ha pasado: se olvida el impulso
            momentum_next, ahead = 1.0, best
        else:
            ahead = trial + (momentum - 1.0) / momentum_next * (trial - x)
            x = best = trial
            if last - reached <= 1e-10 * max(last, 1e-30):
                break
            last = reached
        momentum = momentum_next
        bound *= 0.9
    return best


def _neighbours(pencils: list[tuple[int, float, float]]) -> list[tuple[int, int]]:
    """Parejas de pinceles que se tocan: seguidos en una lámina, o de láminas vecinas y que se solapan."""
    out = []
    for i, (leaf, low, high) in enumerate(pencils):
        for j in range(i + 1, len(pencils)):
            other, a, b = pencils[j]
            if other == leaf and abs(a - high) < 1e-9:
                out.append((i, j))
            elif abs(other - leaf) == 1 and min(high, b) - max(low, a) > 1e-9:
                out.append((i, j))
    return out


def _sequence(leaves: int, pencils: list[tuple[int, float, float]], intensity: np.ndarray, step: float,
              closed: tuple[tuple[float, float], ...]) -> list[Segment]:
    """Segmentos de láminas cuya suma es ``intensity`` redondeada a escalones de ``step`` (entrega paso a paso).

    Cada escalón de cada lámina es un tramo abierto seguido; el segmento ``n`` lleva el tramo ``n`` de cada lámina, y
    las que ya no tienen más se quedan cerradas. ``closed``: dónde se cierra cada lámina.
    """
    units = np.rint(np.asarray(intensity) / step).astype(int)
    runs = [[] for _ in range(leaves)]
    for leaf in range(leaves):
        here = [(low, high, units[n]) for n, (at, low, high) in enumerate(pencils) if at == leaf]
        for level in range(1, max((u for *_, u in here), default=0) + 1):
            begin = None
            for low, high, u in [*here, (0.0, 0.0, 0)]:  # el último cierra el tramo que quede abierto
                if u >= level:
                    begin, end = (low if begin is None else begin), high
                elif begin is not None:
                    runs[leaf].append((begin, end))
                    begin = None
    together: dict[tuple, float] = {}
    for n in range(max(map(len, runs), default=0)):
        shape = tuple(run[n] if n < len(run) else shut for run, shut in zip(runs, closed))
        together[shape] = together.get(shape, 0.0) + step
    return [Segment(shape, weight) for shape, weight in together.items()]


def optimize_beams(phantom: Phantom3D, beams: list[Beam], goals: list[Goal], histories: float = 1e6, *,
             width: float | None = None, levels: int = 8, smooth: float = 0.02, precision: Precision | None = None,
             seed: int = 0, backend: str = "auto", progress: Progress = False) -> list[Beam]:
    """Los haces repartidos en segmentos para cumplir ``goals``.

    ``beams``: con sus láminas ya puestas sobre el blanco (``conform``). ``width``: largo de cada pincel a lo largo de
    la lámina (por defecto, su ancho). ``levels``: escalones de intensidad de la entrega; ``smooth``: lo que cuesta que
    dos pinceles vecinos difieran. ``histories``: partículas para medir la dosis de todos los pinceles. Los haces a los
    que no les toca nada se quitan, y los pesos de los segmentos quedan en unas unidades comunes a todos: repártanse las
    partículas de un ``MultiBeam`` según ``flux()``.
    """
    if any(beam.leaves is None for beam in beams):
        raise ValueError("primero hay que conformar los haces: se reparte la abertura de sus láminas")
    targets = [g for g in goals if g.dose is not None]
    if not targets:
        raise ValueError("hace falta al menos un blanco: un objetivo con dose")
    if levels < 1:
        raise ValueError("levels es el número de escalones de intensidad: al menos 1")
    pencils = [_pencils(beam, width or beam.leaf_width) for beam in beams]
    single = [_only(beam, p) for beam, group in zip(beams, pencils) for p in group]

    groups, terms, row = [], [], 0

    def add(cells: np.ndarray, side: int, asked: list[tuple[str, float, float]]) -> None:
        nonlocal row
        flat, block = _blocks(cells, side)
        count = np.bincount(block)
        groups.append((flat, block, count))
        terms.extend(_Term(slice(row, row + count.size), count, kind, value, weight) for kind, value, weight in asked)
        row += count.size

    for g in goals:
        asked = [(kind, getattr(g, kind), g.weight) for kind in ("dose", "maximum", "mean") if getattr(g, kind)
                 is not None]
        add(g.cells, int(np.ceil((np.count_nonzero(g.cells) / _MOST) ** (1 / 3))), asked)
    rest = ~phantom.mask("air") if "air" in phantom.present_tissues() else np.ones(phantom.grid.shape, bool)
    for g in targets:
        rest &= ~g.cells
    if rest.any():  # sin esto, lo que no se nombra podría llevarse cualquier cosa
        add(rest, _REST_BLOCK, [("maximum", max(g.dose for g in targets), _REST_WEIGHT)])

    matrix = _influence(phantom, single, groups, histories, seed, Transporter(phantom, precision, backend), progress)
    first = next(t for t in terms if t.kind == "dose")
    flat = float(first.count @ matrix[first.rows].sum(axis=1)) / first.count.sum()
    if flat <= 0:
        raise ValueError("ningún pincel deja dosis en el blanco: revisa los haces")
    start = first.value / flat  # la intensidad pareja que daría la dosis pedida de media

    pairs, edges = [], np.concatenate([[0], np.cumsum([len(group) for group in pencils])])
    for offset, group in zip(edges, pencils):
        pairs += [(i + offset, j + offset) for i, j in _neighbours(group)]
    pairs = np.array(pairs, int).reshape(-1, 2)
    own = [slice(a, b) for a, b in zip(edges[:-1], edges[1:])]

    def deliver(seen: np.ndarray) -> tuple[list[list[Segment]], np.ndarray]:
        intensity = _solve(seen, terms, pairs, smooth, start)
        step = float(intensity.max()) / levels
        closed = [tuple((0.5 * (low + high),) * 2 for low, high in beam.leaves) for beam in beams]
        return [_sequence(len(beam.leaves), group, intensity[part], step, shut) if step > 0 else []
                for beam, group, part, shut in zip(beams, pencils, own, closed)], intensity

    # Por las láminas cerradas pasa algo en cada segmento, así que cuántas unidades de monitor salen de un reparto
    # también cuenta. No es lineal en las intensidades: se mide en una primera vuelta y se corrige en la segunda.
    segments, intensity = deliver(matrix)
    seen = matrix.copy()
    for beam, part, shapes in zip(beams, own, segments):
        mean = float(intensity[part].mean()) if intensity[part].size else 0.0
        if mean > 0:
            units = sum(s.weight for s in shapes) / mean
            seen[:, part] += beam.leaf_transmission * units / (part.stop - part.start) * matrix[:, part].sum(
                axis=1, keepdims=True)
    segments, intensity = deliver(seen)

    out = [replace(beam, leaves=None, segments=tuple(replace(s, weight=s.weight / start) for s in shapes))
           for beam, shapes in zip(beams, segments) if shapes]  # 1 es la intensidad pareja de partida
    if not out:
        raise ValueError("los objetivos sólo se cumplen sin dar nada: relaja los topes o sube su dosis")
    return out


def eqd2(dose: np.ndarray, fractions: float, alpha_beta: np.ndarray | float) -> np.ndarray:
    """Dosis equivalente a la dada en sesiones de 2 Gy, según el modelo lineal cuadrático.

    ``dose`` (Gy) repartida en ``fractions`` sesiones iguales: ``D (D/n + a/b) / (2 + a/b)``. ``alpha_beta`` (Gy) es del
    tejido de cada celda. No cuenta el tiempo total del tratamiento ni la reparación incompleta entre sesiones.
    """
    if fractions < 1:
        raise ValueError("el número de sesiones es al menos 1")
    return dose * (dose / fractions + alpha_beta) / (2.0 + alpha_beta)


__all__ = ["Goal", "eqd2", "optimize_beams"]
