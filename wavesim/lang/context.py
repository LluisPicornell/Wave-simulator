"""Contexto de ejecución: avisos, progreso, caché de resultados, estimación de tiempo y carpeta de trabajo."""

from __future__ import annotations

import time
import warnings
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .errors import SceneError, Span

#: Recibe ``(clase, datos)``. Clases: ``texto``, ``vista``, ``aviso``, ``simulacion``, ``progreso`` y ``archivo``.
Emit = Callable[[str, dict], None]


@dataclass
class Estimate:
    """Coste previsto de una simulación: ``work`` en operaciones de celda y ``rate`` en operaciones por segundo."""

    work: float
    rate: float
    memory_mb: float
    detail: str

    @property
    def seconds(self) -> float:
        return self.work / self.rate


@dataclass
class PlannedRun:
    """Simulación que haría la escena, según la comprobación previa."""

    type: str
    name: str | None
    seconds: float
    memory_mb: float
    detail: str
    cached: bool
    span: Span | None


class ResultCache:
    """Resultados por huella, con un límite de memoria (se tiran los menos usados)."""

    def __init__(self, max_bytes: float = 1.5e9):
        self.max_bytes, self._items = max_bytes, OrderedDict()

    def __contains__(self, key: str) -> bool:
        return key in self._items

    def get(self, key: str):
        if key not in self._items:
            return None
        self._items.move_to_end(key)
        return self._items[key][0]

    def put(self, key: str, value) -> None:
        self._items[key] = (value, size_of(value))
        while sum(size for _, size in self._items.values()) > self.max_bytes and len(self._items) > 1:
            self._items.popitem(last=False)

    def keys(self) -> list[str]:
        return list(self._items)


def size_of(value, depth: int = 0) -> int:
    """Memoria (bytes) de las matrices que hay dentro de ``value``."""
    if isinstance(value, np.ndarray):
        return value.nbytes
    if depth > 4:
        return 0
    if isinstance(value, dict):
        return sum(size_of(v, depth + 1) for v in value.values())
    if isinstance(value, (list, tuple)):
        return sum(size_of(v, depth + 1) for v in value)
    return sum(size_of(v, depth + 1) for v in vars(value).values()) if hasattr(value, "__dict__") else 0


@dataclass
class Context:
    """Lo que comparten el intérprete y las simulaciones durante una ejecución.

    ``dry``: sólo comprobar. Las simulaciones se apuntan en ``planned`` con su coste estimado y no se calculan.
    """

    emit: Emit
    cache: ResultCache
    workdir: Path
    dry: bool = False
    save: bool = True  # False: «guardar» no escribe nada
    #: Cociente entre el tiempo real y el previsto de cada tipo de simulación en este ordenador
    speed: dict[str, float] = field(default_factory=dict)
    planned: list[PlannedRun] = field(default_factory=list)
    warned: list[tuple[str, Span | None]] = field(default_factory=list)
    span: Span | None = None

    def warn(self, message: str) -> None:
        if (message, self.span) in self.warned:
            return
        self.warned.append((message, self.span))
        if not self.dry:
            self.emit("aviso", {"text": message, "line": self.span.line if self.span else None})

    def plan_unknown(self, type_: str, name: str | None) -> None:
        """Apunta una simulación cuyos parámetros dependen de otra, de la que no se puede estimar el coste."""
        self.planned.append(PlannedRun(type_, name, 0.0, 0.0, "depende de un resultado anterior", False, self.span))

    def simulate(self, sim, estimate: Estimate, compute: Callable) -> object | None:
        """Datos de la simulación ``sim``: de la caché, recién calculados o ``None`` si sólo se comprueba."""
        key = sim.digest()
        seconds = estimate.seconds * self.speed.get(sim.type, 1.0)
        cached = key in self.cache
        if self.dry:
            self.planned.append(PlannedRun(sim.type, sim.name, 0.0 if cached else seconds, estimate.memory_mb,
                                           estimate.detail, cached, self.span))
            return None
        info = {"type": sim.type, "name": sim.name, "detail": estimate.detail}
        if cached:
            self.emit("simulacion", {**info, "state": "repetida", "seconds": 0.0})
            return self.cache.get(key)
        self.emit("simulacion", {**info, "state": "empieza", "seconds": seconds})
        start = time.perf_counter()

        def progress(fraction: float) -> None:
            self.emit("progreso", {**info, "fraction": float(fraction), "elapsed": time.perf_counter() - start})

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                data = compute(progress)
            except (ValueError, FloatingPointError, ZeroDivisionError, np.linalg.LinAlgError) as e:
                raise SceneError(f"la simulación «{sim.type}» no se ha podido calcular: {e}") from e
            except MemoryError:
                raise SceneError("no hay memoria suficiente para esta simulación",
                                 hint="Usa una resolución menos fina o un cuerpo más pequeño.") from None
        for w in caught:
            if issubclass(w.category, (UserWarning, RuntimeWarning)):
                self.warn(str(w.message))
        elapsed = time.perf_counter() - start
        if estimate.seconds > 0.5:  # en las cortas manda el arranque, que no dice nada de las largas
            self.speed[sim.type] = elapsed / estimate.seconds
        self.emit("simulacion", {**info, "state": "termina", "seconds": elapsed})
        self.cache.put(key, data)
        return data

    def resolve_output(self, name: str) -> Path:
        """Ruta de un archivo de salida, siempre dentro de la carpeta de trabajo."""
        path = (self.workdir / name).resolve()
        root = self.workdir.resolve()
        if Path(name).is_absolute() or not path.is_relative_to(root) or path == root:
            raise SceneError(f"«{name}» queda fuera de la carpeta de trabajo",
                             hint=f"Usa un nombre relativo; se guarda en {root}.")
        return path
