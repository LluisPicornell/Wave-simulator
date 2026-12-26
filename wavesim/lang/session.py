"""Sesión: comprobar y ejecutar escenas, y consola con memoria."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

from . import analysis, bodies, simulations  # noqa: F401  (registran las instrucciones)
from . import nodes as n
from .context import Context, Emit, PlannedRun, ResultCache
from .errors import SceneCancelled, SceneError
from .interpreter import MATERIALS, Interpreter, Scope
from .parser import parse
from .values import Pending

#: Nombres del lenguaje que siempre están definidos.
CONSTANTS = {"pi": math.pi, **MATERIALS}


@dataclass
class Check:
    """Resultado de comprobar una escena sin simular."""

    errors: list[SceneError] = field(default_factory=list)
    warnings: list[tuple[str, object]] = field(default_factory=list)
    planned: list[PlannedRun] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors

    @property
    def seconds(self) -> float:
        return sum(p.seconds for p in self.planned)

    @property
    def memory_mb(self) -> float:
        return max((p.memory_mb for p in self.planned), default=0.0)

    def as_dict(self) -> dict:
        return {
            "ok": self.ok, "errors": [e.as_dict() for e in self.errors],
            "warnings": [{"text": text, "line": span.line if span else None} for text, span in self.warnings],
            "planned": [{"type": p.type, "name": p.name, "seconds": p.seconds, "memoryMb": p.memory_mb,
                         "detail": p.detail, "cached": p.cached, "line": p.span.line if p.span else None}
                        for p in self.planned],
            "seconds": self.seconds, "memoryMb": self.memory_mb,
        }


def _silent(kind: str, data: dict) -> None:
    """Destino de los avisos cuando no hay nadie escuchando."""


class Session:
    """Ejecuta escenas en una carpeta de trabajo. Los resultados se guardan en memoria entre ejecuciones.

    ``emit(clase, datos)`` recibe lo que va produciendo la escena (ver ``context.Emit``). ``run`` ejecuta una escena
    completa desde cero; ``run_line`` ejecuta una orden de la consola, que ve lo definido antes.
    """

    def __init__(self, workdir: str | Path = ".", emit: Emit = _silent):
        self.workdir, self.emit = Path(workdir), emit
        self.cache = ResultCache()
        self.speed: dict[str, float] = {}
        self.reset()

    def reset(self) -> None:
        """Olvida lo definido (los resultados calculados se conservan)."""
        self._root = Scope()
        self._root.names.update(CONSTANTS)
        self._scope = Scope(self._root)

    def _context(self, dry: bool, emit: Emit | None = None) -> Context:
        return Context(emit or self.emit, self.cache, self.workdir, dry, self.speed)

    def check(self, text: str) -> Check:
        """Revisa la escena entera sin simular: errores, avisos y tiempo previsto."""
        return self._check(text, Scope(self._root))

    def check_line(self, text: str) -> Check:
        """Como ``check``, para una orden de la consola."""
        scope = Scope(self._root)
        scope.names.update(self._scope.names)
        return self._check(text, scope)

    def _check(self, text: str, scope: Scope) -> Check:
        out = Check()
        ctx = self._context(True, _silent)
        interpreter = Interpreter(ctx, scope)
        try:
            body = parse(text)
        except SceneError as e:
            out.errors.append(e)
            return out
        for node in body:
            try:
                interpreter.execute(node)
            except SceneError as e:
                out.errors.append(e)
                # Lo que no se ha podido definir queda pendiente, para no dar un error en cada uso
                name = getattr(node, "name", None) if isinstance(node, (n.Define, n.Let)) else None
                if name:
                    scope.names[name] = Pending(name)
        out.warnings, out.planned = ctx.warned, ctx.planned
        return out

    def run(self, text: str):
        """Ejecuta la escena desde cero. Después, la consola ve lo que ha definido."""
        self._scope = Scope(self._root)
        return self.run_line(text)

    def run_line(self, text: str):
        """Ejecuta una orden conservando lo anterior. Devuelve el valor de la última expresión suelta."""
        body = parse(text)
        try:
            return Interpreter(self._context(False), self._scope).run(body)
        except KeyboardInterrupt:
            raise SceneCancelled("parado") from None

    @property
    def names(self) -> dict[str, object]:
        """Lo que ha definido el usuario."""
        return dict(self._scope.names)
