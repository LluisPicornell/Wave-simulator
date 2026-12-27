"""Aviso del progreso de una simulación larga."""

from __future__ import annotations

from collections.abc import Callable

#: ``False`` = callado, ``True`` = escribe en la salida cada 10 % y, si es una función, se la llama con la fracción
#: hecha (0 a 1) cada 1 %. La función puede lanzar una excepción para cancelar la simulación.
Progress = bool | Callable[[float], None]


def report(progress: Progress, step: int, total: int) -> None:
    """Se llama en cada paso temporal; casi siempre vuelve sin hacer nada."""
    if not progress:
        return
    if callable(progress):
        if step % max(total // 100, 1) == 0:
            progress(step / total)
    elif step % max(total // 10, 1) == 0:
        print(f"  paso {step}/{total} ({100 * step / total:.0f} %)", flush=True)
