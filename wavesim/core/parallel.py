"""Reparto de tareas independientes entre hilos para los kernels Numba compilados con ``nogil``."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor


def map_threads(fn, items) -> list:
    """``[fn(x) for x in items]`` con tantos hilos como use Numba (``NUMBA_NUM_THREADS``), en el orden de ``items``.

    Sólo acelera si ``fn`` pasa casi todo el tiempo en un kernel ``nogil``. Hilos y no ``prange`` porque cada tarea
    siembra el generador de Numba, que es propio de cada hilo: así el resultado no depende de cuántos haya.
    """
    from numba import get_num_threads

    with ThreadPoolExecutor(get_num_threads()) as pool:
        return list(pool.map(fn, items))
