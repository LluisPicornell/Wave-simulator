"""Resonancia en 3D: cortes de un cuerpo entero, o un volumen con dos codificaciones de fase.

Es el mismo simulador de espines que en 2D (``spatial.py``), con un isocromato de agua y otro de grasa por celda. El
volumen se recorre por planos de celdas perpendiculares al corte: lo que aporta cada plano al espacio k se calcula como
una imagen 2D, y los planos se suman después con lo que los distingue:

- **``"slices"``** (multicorte): un pulso con forma y un gradiente eligen el corte (``spatial.SliceSelection``). Cada
  plano gira según lo lejos que está del centro, así que el perfil del corte, su grosor real y que la grasa salga de un
  corte algo desplazado no se imponen: salen del pulso. Cada corte se calcula por separado; no se incluye que los
  pulsos de uno saturen a sus vecinos.
- **``"volume"``**: pulsos duros que excitan todo y una segunda codificación de fase en la tercera dirección.

El campo de los tejidos (susceptibilidad) es el dipolar en 3D (``susceptibility.dipole_field_3d``), con B0 de los pies a
la cabeza (eje x), como en un equipo de túnel. ``engine="analytic"`` se salta los espines: la ecuación de señal de cada
tejido, cortes de perfil perfecto y la resolución del espacio k.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..core.progress import Progress, report
from ..materials.mri import FAT_FRACTION, GAMMA_BAR, MRI, SUSCEPTIBILITY_PPM
from ..materials.tissues import tissue_keys
from ..phantoms.limb3d import Phantom3D
from ..phantoms.phantom import TISSUE_INDEX
from .noncartesian import G_MAX
from .sequences import Sequence, resolve, tissue_signal
from .spatial import (_WATER_TISSUES, FAT_PPM, Isochromats, SliceSelection, _even, acquire, cartesian_sequence,
                      preparation, reconstruct)
from .susceptibility import dipole_field_3d

#: Ejes de cada orientación: el perpendicular al corte, el de codificación de fase y el de lectura.
PLANES = {"transversal": ("x", "z", "y"), "coronal": ("z", "y", "x"), "sagittal": ("y", "z", "x")}
_AXIS = {"z": 0, "y": 1, "x": 2}

#: Lo más lejos del centro del corte, en grosores, que un pulso deja señal (menos de un 0.5 % de la del centro).
_REACH = 1.25


@dataclass
class MRIVolume:
    """``magnitude[z, y, x]`` con el centro de cada vóxel en ``x``, ``y``, ``z`` (m); no son cúbicos."""

    magnitude: np.ndarray
    x: np.ndarray
    y: np.ndarray
    z: np.ndarray
    plane: str
    thickness: float
    sequence: Sequence
    b0: float
    snr: float
    bandwidth: float | None  # de la lectura (Hz por píxel), con el simulador de espines
    field_hz: np.ndarray | None  # ΔB0 en la malla del cuerpo

    @property
    def normal(self) -> str:
        return PLANES[self.plane][0]


def field_map_3d(phantom: Phantom3D, b0: float, direction="x") -> np.ndarray:
    """ΔB0 (Hz) de la susceptibilidad de los tejidos, con la frecuencia ajustada a la mediana de los acuosos."""
    ppm = dipole_field_3d(phantom.property_map(lambda k: SUSCEPTIBILITY_PPM[k]), direction)
    water = np.isin(phantom.labels, [TISSUE_INDEX[k] for k in _WATER_TISSUES])
    if water.any():
        ppm -= np.median(ppm[water])
    return ppm * np.float32(1e-6 * GAMMA_BAR * b0)


class _Cells:
    """Isocromatos de los planos de celdas, a partir de las propiedades de cada tejido."""

    def __init__(self, b0: float, chemical_shift: bool):
        known = [MRI[k].at_field(b0) for k in tissue_keys()]
        self.pd, self.t1, self.t2 = (np.array([v[n] for v in known]) * f for n, f in ((0, 1.0), (1, 1e-3), (2, 1e-3)))
        self.r2p = np.array([1e3 / (MRI[k].t2_prime_15 * 1.5 / b0) for k in tissue_keys()])
        self.fat = np.array([FAT_FRACTION.get(k, 0.0) for k in tissue_keys()])
        self.shift = 2 * np.pi * FAT_PPM * 1e-6 * GAMMA_BAR * b0
        self.chemical_shift = chemical_shift

    def plane(self, labels: np.ndarray, field: np.ndarray, phase: np.ndarray, read: np.ndarray) -> list[np.ndarray]:
        """Los primeros argumentos de ``Isochromats`` con ``labels[fase, lectura]`` y su ΔB0 en rad/s."""
        columns = []
        for fat in (False, True):
            share = self.pd * (self.fat if fat else 1.0 - self.fat)
            p, r = np.nonzero(share[labels] > 0)
            k, db, off = labels[p, r], field[p, r], self.shift if fat else 0.0
            columns.append((read[r], phase[p], share[k], self.t1[k], self.t2[k], self.r2p[k],
                            db + off * self.chemical_shift, db + off))
        return [np.concatenate(c) for c in zip(*columns)]


def _sharpen(a: np.ndarray, n: int, axis: int) -> np.ndarray:
    """``n`` puntos a lo largo de ``axis`` con sólo las frecuencias centrales: la resolución de ``n`` muestras."""
    size = a.shape[axis]
    first = size // 2 - n // 2
    k = np.fft.fftshift(np.fft.fft(a, axis=axis), axes=axis)
    k = np.take(k, np.arange(first, first + n), axis)
    return np.fft.ifft(np.fft.ifftshift(k, axes=axis), axis=axis) * (n / size)


def slice_centers(phantom: Phantom3D, plane: str, thickness: float, gap: float = 0.0) -> np.ndarray:
    """Centros (m) de los cortes que cubren el cuerpo, repartidos por igual a los dos lados de su centro."""
    along = getattr(phantom.grid, PLANES[plane][0])
    length, step = along.size * phantom.grid.dx, thickness + gap
    n = max(int((length + gap) / step + 1e-6), 1)
    return 0.5 * (along[0] + along[-1]) + (np.arange(n) - 0.5 * (n - 1)) * step


def mri_volume(phantom: Phantom3D, sequence: Sequence | str = "T1", b0: float = 1.5, voxel: float = 1e-3,
               thickness: float = 5e-3, gap: float = 0.0, plane: str = "transversal", acquisition: str = "slices",
               snr: float = 40.0, rng: np.random.Generator | None = None, engine: str = "bloch",
               bandwidth: float | None = None, chemical_shift: bool = True, susceptibility: bool = True,
               centers: np.ndarray | None = None, backend: str = "auto", progress: Progress = False) -> MRIVolume:
    """Resonancia de un volumen.

    ``voxel``: lado del píxel; ``thickness``: grosor del corte, o del vóxel en la tercera dirección con
    ``acquisition="volume"``; ``gap``: hueco entre cortes. ``centers``: posición de los cortes (por defecto, los que
    cubren el cuerpo). ``snr``: señal del músculo entre la desviación del ruido. ``bandwidth``: Hz por píxel; por
    defecto 130, o más si la lectura no cabe en el tiempo de eco. Lo demás, como en ``bloch_scan``.
    """
    if plane not in PLANES:
        raise ValueError(f"orientación desconocida '{plane}' (use {', '.join(PLANES)})")
    if acquisition not in ("slices", "volume") or engine not in ("bloch", "analytic"):
        raise ValueError("«acquisition» es 'slices' o 'volume', y «engine», 'bloch' o 'analytic'")
    g, axes = phantom.grid, PLANES[plane]
    normal, phase, read = (getattr(g, a) for a in axes)
    order = [_AXIS[a] for a in axes]
    labels = phantom.labels.transpose(order)
    seq = resolve(sequence, b0)
    n_phase, n_read = (_even(c.size * g.dx / voxel, 8, max(c.size - c.size % 2, 8)) for c in (phase, read))
    fov = (phase.size * g.dx, read.size * g.dx)
    field = None
    if acquisition == "volume":
        n_normal = _even(normal.size * g.dx / thickness, 2, max(normal.size - normal.size % 2, 2))
        centers = normal[0] + np.arange(n_normal) * normal.size * g.dx / n_normal
        thickness = normal.size * g.dx / n_normal
    elif centers is None:
        centers = slice_centers(phantom, plane, thickness, gap)
    if engine == "analytic":
        out = _analytic(phantom, labels, seq, b0, normal, centers, thickness, acquisition, (n_phase, n_read))
    else:
        if susceptibility:
            field = field_map_3d(phantom, b0)
        selection = SliceSelection(thickness) if acquisition == "slices" else None
        if bandwidth is None:
            room = 2 * preparation(seq, b0, selection)[1]
            bandwidth = 130.0 if room > 1 / 130 or room <= 0 else 10.0 * math.ceil(0.1 / room)
        if bandwidth * n_read / fov[1] > GAMMA_BAR * G_MAX:
            raise ValueError(f"{seq.name}: leer a {bandwidth:g} Hz por píxel pide un gradiente que ningún equipo da")
        cseq = cartesian_sequence(seq, b0, (n_phase, n_read), fov, bandwidth, "x", selection)
        zero = np.zeros(labels.shape[1:], np.float32)
        cells = _Cells(b0, chemical_shift)

        def plane_of(j: int) -> list[np.ndarray]:
            db = zero if field is None else 2 * np.pi * field.transpose(order)[j]
            return cells.plane(labels[j], db, phase, read)

        scale = g.dx**2 / (fov[0] / n_phase * fov[1] / n_read)
        build = _slices if acquisition == "slices" else _slab
        kspace = scale * build(plane_of, cseq, normal, g.dx, centers, thickness, backend, progress)
        out = np.stack([reconstruct(k, cseq, (phase[0], read[0])) for k in kspace])
    if snr:
        present = phantom.present_tissues()
        ref = max(tissue_signal(t, seq, b0) for t in (["muscle"] if "muscle" in present else present))
        rng = rng or np.random.default_rng(0)
        out = out + ref / snr * (rng.standard_normal(out.shape) + 1j * rng.standard_normal(out.shape))
    at = dict(zip(axes, (np.asarray(centers), phase[0] + np.arange(n_phase) * fov[0] / n_phase,
                         read[0] + np.arange(n_read) * fov[1] / n_read)))
    return MRIVolume(np.abs(out).astype(np.float32).transpose(np.argsort(order)), at["x"], at["y"], at["z"], plane,
                     thickness, seq, b0, snr, bandwidth, field)


def _slices(plane_of, cseq, normal, dx, centers, thickness, backend, progress) -> np.ndarray:
    """k-space de cada corte: la suma de los planos a los que llega su pulso.

    Con cortes finos, cada plano de celdas se reparte en varios: cuatro por grosor suman el perfil a 5 partes en 10⁴.
    """
    parts = math.ceil(4 * dx / thickness - 1e-9)
    inside = ((np.arange(parts) + 0.5) / parts - 0.5) * dx
    out = np.zeros((len(centers), *cseq.shape), complex)
    for n, center in enumerate(centers):
        near = np.flatnonzero(np.abs(normal - center) < _REACH * thickness + 0.5 * dx)
        planes = [(plane_of(j), y) for j in near for y in normal[j] + inside - center]
        iso = Isochromats(*(np.concatenate(c) for c in zip(*(columns for columns, _ in planes))),
                          y=np.concatenate([np.full(columns[0].size, y) for columns, y in planes]))
        if iso.n:
            out[n] = acquire(iso, cseq, backend=backend) * (dx / parts / thickness)
        report(progress, n + 1, len(centers))
    return out


def _slab(plane_of, cseq, normal, dx, centers, thickness, backend, progress) -> np.ndarray:
    """k-space del volumen, ya reconstruido en la tercera dirección."""
    n = len(centers)
    k = (np.arange(n) - n // 2) * 2 * np.pi / (n * thickness)
    out = np.zeros((n, *cseq.shape), complex)
    for j, y in enumerate(normal):
        iso = Isochromats(*plane_of(j))
        if iso.n:
            # suma de Fourier directa: lo que este plano de celdas aporta a cada vóxel de la tercera dirección
            weights = np.exp(1j * np.outer(centers - y, k)).mean(axis=1).reshape(-1, 1, 1)
            out += weights * acquire(iso, cseq, backend=backend) * (dx / thickness)
        report(progress, j + 1, normal.size)
    return out


def _analytic(phantom, labels, seq, b0, normal, centers, thickness, acquisition, shape) -> np.ndarray:
    lut = np.zeros(len(tissue_keys()), np.float32)
    for k in phantom.present_tissues():
        lut[TISSUE_INDEX[k]] = tissue_signal(k, seq, b0)
    if acquisition == "volume":
        out = _sharpen(lut[labels], len(centers), 0)
    else:
        out = np.zeros((len(centers), *labels.shape[1:]), np.float32)
        half = 0.5 * phantom.grid.dx
        for n, c in enumerate(centers):
            share = np.minimum(normal + half, c + thickness / 2) - np.maximum(normal - half, c - thickness / 2)
            for j in np.flatnonzero(share > 0):
                out[n] += np.float32(share[j] / thickness) * lut[labels[j]]
    return _sharpen(_sharpen(out, shape[0], 1), shape[1], 2)
