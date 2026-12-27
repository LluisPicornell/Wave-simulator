"""``run_batch`` en la tarjeta gráfica (``simulate_dose(..., backend="gpu")``, ver ``core.gpu``).

El núcleo está en ``transport.cl``. Por defecto calcula en float32, que es lo que las tarjetas hacen rápido; con
``doubles`` cada historia sale como en la CPU salvo redondeo, y así se comprueba.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..core.gpu import cl, gpu
from . import _transport as tr
from .atoms import HC_ANGSTROM, MEC2, MPC2
from .stopping import PROTON_MIN
from .tables import Tables

SOURCE = Path(__file__).with_name("transport.cl")
SPILL = 1 << 20  # partículas que caben fuera de las pilas


def _seeds(seed: int, first: int, count: int) -> np.ndarray:
    """El estado inicial de cada historia, ``(count, 2)``: lo mismo que ``_transport.seed_state``."""
    out = np.empty((count, 2), np.uint64)
    with np.errstate(over="ignore"):
        x = np.uint64(seed) * np.uint64(0xD1342543DE82EF95) + np.arange(first, first + count, dtype=np.uint64)
        for k in range(2):
            x, out[:, k] = tr._mix(x) if not tr.HAS_NUMBA else tr._mix.py_func(x)
    return out


def _table_macros(tables: Tables) -> str:
    """``t_nombre(i, j)`` es la fila ``[i, j]`` de esa tabla dentro del bloque único que sube a la tarjeta."""
    lines, offset = [], 0
    for name, values in tables._asdict().items():
        shape = np.shape(values)
        letters = "abc"[:len(shape) - 1]
        place = "0"
        for letter, size in zip(letters, shape):
            place = f"({place}) * {size} + ({letter})"
        head = f"t_{name}({', '.join(letters)})" if letters else f"t_{name}"
        lines += [f"#define {head} (W->tab + {offset} + ({place}) * {shape[-1]})", f"#define n_{name} {shape[-1]}"]
        if letters:
            lines.append(f"#define rows_{name} {shape[-2]}")
        offset += np.size(values)
    return "\n".join(lines) + "\n"


class Transport:
    """Las tablas y el cuerpo en la tarjeta, listos para transportar lote tras lote."""

    def __init__(self, tables: Tables, cells: np.ndarray, size: np.ndarray, h: np.ndarray, cuts: np.ndarray, *,
                 doubles: bool = False, lanes: int | None = None, depth: int = 64):
        self.gpu = g = gpu()
        if doubles and not g.doubles:
            raise ValueError(f"{g.name} no calcula en doble precisión")
        self.real = np.float64 if doubles else np.float32
        on_card = bool(g.device.type & cl.device_type.GPU)
        self.lanes = lanes or (1 << 16 if on_card else 64 * g.device.max_compute_units)
        self.turns = 32
        self.shape, self.box, self.depth = cells.shape, np.concatenate([size, h, cuts]), depth
        constants = dict(
            DOUBLES=int(doubles), N_E=tr.N_E, LOG_E0=tr.LOG_E0, INV_DLOG=tr.INV_DLOG, TWO_PI=tr.TWO_PI, PI=np.pi,
            MEC2=MEC2, MPC2=MPC2, HC_ANGSTROM=HC_ANGSTROM, PROTON_MIN=PROTON_MIN, LOCAL_STOP=tr.LOCAL_STOP,
            PHOTON=tr.PHOTON, ELECTRON=tr.ELECTRON, POSITRON=tr.POSITRON, PROTON=tr.PROTON, DEPTH=depth, SPILL=SPILL,
            NUDGE=1e-9 if doubles else 1e-6)
        kind = "#pragma OPENCL EXTENSION cl_khr_fp64 : enable\ntypedef double real;\n" if doubles \
            else "typedef float real;\n"
        program = g.build(kind + _table_macros(tables) + SOURCE.read_text(encoding="utf-8"),
                          options=() if doubles else ("-cl-single-precision-constant",),
                          **{k: f"({v!r})" if isinstance(v, float) else v for k, v in constants.items()})
        self.kernel = program.transport
        self.tables = g.upload(np.concatenate([np.ravel(v) for v in tables]).astype(self.real))
        self.cells = g.upload(cells)
        self.dose = g.zeros(cells.size, np.int64)
        self.counters = g.zeros(3, np.int32)
        self.lane_rng, self.lane_pending = g.zeros(2 * self.lanes, np.uint64), g.zeros(self.lanes, np.int32)
        self.stack = g.zeros(self.lanes * depth * 9, self.real)

    def run(self, particles: np.ndarray, seed: int, first: int) -> np.ndarray:
        """Energía (MeV) que dejan en cada celda esas partículas."""
        g = self.gpu
        # la unidad de la suma en enteros: que ni toda la energía en una celda desborde los 64 bits
        most = float((particles[:, 8] * (particles[:, 1] + 2.0 * MEC2)).sum())
        unit = 2.0 ** np.floor(60.0 - np.log2(max(most, 1e-300)))
        box = g.upload(np.append(self.box, unit).astype(self.real))
        g.write(self.dose, np.zeros(self.shape, np.int64))
        source, seeds = g.upload(particles.astype(self.real)), g.upload(_seeds(seed, first, len(particles)))
        total = len(particles)
        nz, ny, nx = (np.int32(n) for n in self.shape)
        while total:
            spill, spill_seeds = g.zeros(SPILL * 9, self.real), g.zeros(SPILL * 2, np.uint64)
            state = np.zeros(3, np.int32)
            g.write(self.counters, state)
            while state[0] < total or state[2]:
                g.write(self.counters, np.array([state[0], state[1], 0], np.int32))
                self.kernel(g.queue, (self.lanes,), None, self.tables, self.cells, self.dose, box, nx, ny, nz, source,
                            seeds, np.int32(total), self.counters, self.lane_rng, self.lane_pending, self.stack, spill,
                            spill_seeds, np.int32(self.turns))
                g.read(self.counters, state)
            if state[1] > SPILL:
                raise RuntimeError("demasiadas partículas secundarias: sube los cortes de Precision")
            source, seeds, total = spill, spill_seeds, int(state[1])
        return g.read(self.dose, np.empty(self.shape, np.int64)) / unit
