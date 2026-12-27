"""Cálculo en la tarjeta gráfica con OpenCL (opcional: ``pip install wavesim[gpu]``).

OpenCL y no CUDA porque sirve para NVIDIA, AMD e Intel, y porque también corre en un procesador (con pocl), que es como
se prueba este código donde no hay tarjeta.

La variable de entorno ``WAVESIM_GPU`` elige el dispositivo: su número en ``devices()`` o parte de su nombre. Sin ella
se usa la tarjeta con más memoria.
"""

from __future__ import annotations

import os
from functools import lru_cache

import numpy as np

try:
    import pyopencl as cl
except ImportError:
    cl = None

INSTALL = "hace falta pyopencl (`pip install wavesim[gpu]`) y el controlador OpenCL de la tarjeta"


def devices() -> list:
    """Dispositivos OpenCL de la máquina, las tarjetas gráficas primero."""
    if cl is None:
        return []
    try:
        found = [d for p in cl.get_platforms() for d in p.get_devices()]
    except cl.Error:  # ningún controlador instalado
        return []
    return sorted(found, key=lambda d: (not d.type & cl.device_type.GPU, -d.global_mem_size))


def available() -> bool:
    """Si hay una tarjeta gráfica, o un dispositivo elegido a propósito con ``WAVESIM_GPU``."""
    found = devices()
    return bool(found) and (bool(os.environ.get("WAVESIM_GPU")) or bool(found[0].type & cl.device_type.GPU))


def _choose(wanted: str):
    found = devices()
    if not found:
        raise RuntimeError(f"no hay ningún dispositivo OpenCL: {INSTALL}")
    if not wanted:
        if not found[0].type & cl.device_type.GPU:
            raise RuntimeError("no hay ninguna tarjeta gráfica con OpenCL. Para usar el procesador con OpenCL, pon "
                               f"WAVESIM_GPU a parte de su nombre: {found[0].name}")
        return found[0]
    if wanted.isdigit() and int(wanted) < len(found):
        return found[int(wanted)]
    matches = [d for d in found if wanted.lower() in d.name.lower()]
    if not matches:
        raise RuntimeError(f"WAVESIM_GPU = '{wanted}' no es ninguno de: {', '.join(d.name.strip() for d in found)}")
    return matches[0]


class Gpu:
    """Un dispositivo con su cola de trabajo."""

    def __init__(self, device):
        self.device = device
        self.context = cl.Context([device])
        self.queue = cl.CommandQueue(self.context)
        self.doubles = bool(device.double_fp_config)

    @property
    def name(self) -> str:
        return self.device.name.strip()

    def build(self, source: str, options: tuple[str, ...] = (), **constants) -> "cl.Program":
        """Compila ``source`` con esas constantes como macros.

        Se prohíbe juntar productos y sumas en una sola operación para que el redondeo sea el de la versión de CPU.
        """
        head = "".join(f"#define {name} {value}\n" for name, value in constants.items())
        return cl.Program(self.context, f"#pragma OPENCL FP_CONTRACT OFF\n{head}{source}").build(list(options))

    def upload(self, array: np.ndarray) -> "cl.Buffer":
        """Copia un array al dispositivo. Uno vacío ocupa un elemento: OpenCL no admite tamaño cero."""
        array = np.ascontiguousarray(array)
        if array.size == 0:
            array = np.zeros(1, array.dtype)
        self._check(array.nbytes)
        return cl.Buffer(self.context, cl.mem_flags.READ_WRITE | cl.mem_flags.COPY_HOST_PTR, hostbuf=array)

    def zeros(self, count: int, dtype=np.float32) -> "cl.Buffer":
        size = max(int(count), 1) * np.dtype(dtype).itemsize
        self._check(size)
        buffer = cl.Buffer(self.context, cl.mem_flags.READ_WRITE, size)
        cl.enqueue_fill_buffer(self.queue, buffer, np.uint8(0), 0, size)
        return buffer

    def _check(self, size: int) -> None:
        if size > self.device.max_mem_alloc_size:
            limit = self.device.max_mem_alloc_size / 2**30
            raise MemoryError(f"{self.name} no admite bloques de más de {limit:.1f} GB y hacen falta "
                              f"{size / 2**30:.1f} GB: usa una malla más pequeña o el procesador")

    def write(self, buffer, array: np.ndarray) -> None:
        cl.enqueue_copy(self.queue, buffer, np.ascontiguousarray(array))

    def read(self, buffer, out: np.ndarray, offset: int = 0) -> np.ndarray:
        """Trae ``out.size`` elementos desde el número ``offset``."""
        cl.enqueue_copy(self.queue, out, buffer, src_offset=offset * out.itemsize)
        return out


@lru_cache(maxsize=4)
def _open(wanted: str) -> Gpu:
    return Gpu(_choose(wanted))


def gpu() -> Gpu:
    """El dispositivo elegido. Lanza ``RuntimeError`` con lo que falta si no hay ninguno."""
    if cl is None:
        raise RuntimeError(INSTALL)
    return _open(os.environ.get("WAVESIM_GPU", ""))
