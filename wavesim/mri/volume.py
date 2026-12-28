"""Resonancia en 3D: cortes de un cuerpo entero, o un volumen con dos codificaciones de fase.

Es el mismo simulador de espines que en 2D (``spatial.py``), con un isocromato de agua y otro de grasa por celda. El
volumen se recorre por planos de celdas perpendiculares al corte: lo que aporta cada plano al espacio k se calcula como
una imagen 2D, y los planos se suman después con lo que los distingue:

- **``"slices"``** (multicorte): un pulso con forma y un gradiente eligen el corte (``spatial.SliceSelection``). Cada
  plano gira según lo lejos que está del centro, así que el perfil del corte, su grosor real y que la grasa salga de un
  corte algo desplazado no se imponen: salen del pulso. Cada corte se calcula por separado y, con ``crosstalk``, con los
  pulsos de sus vecinos, que alcanzan sus bordes y los saturan.
- **``"volume"``**: pulsos duros que excitan todo y una segunda codificación de fase en la tercera dirección. Es la que
  admite el eco ultracorto (UTE), con lectura radial en cada partición: no hay tiempo para un pulso que elija el corte.

El campo de los tejidos (susceptibilidad) es el dipolar en 3D (``susceptibility.dipole_field_3d``), con B0 de los pies a
la cabeza (eje x), como en un equipo de túnel. ``engine="analytic"`` se salta los espines: la ecuación de señal de cada
tejido, cortes de perfil perfecto y la resolución del espacio k.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np

from ..core.morphology import parabolic_profile
from ..core.progress import Progress, report
from ..materials.mri import FAT_FRACTION, GAMMA_BAR, MRI, SUSCEPTIBILITY_PPM
from ..materials.tissues import tissue_keys
from ..phantoms.limb3d import Phantom3D
from ..phantoms.phantom import TISSUE_INDEX
from . import noncartesian as nc
from .dynamics import Flow, Motion, velocity_from_phase
from .sequences import Sequence, resolve, tissue_signal, unweighted
from .spatial import (_WATER_TISSUES, FAT_PPM, Free, Isochromats, SliceSelection, Spoil, _even, acquire,
                      cartesian_sequence, preparation, reconstruct)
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
    velocity: np.ndarray | None = None  # la de la sangre (m/s), si se pidió ``venc``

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

    def __init__(self, b0: float, chemical_shift: bool, diffusion: Sequence | None = None):
        known = [MRI[k].at_field(b0) for k in tissue_keys()]
        self.pd, self.t1, self.t2 = (np.array([v[n] for v in known]) * f for n, f in ((0, 1.0), (1, 1e-3), (2, 1e-3)))
        if diffusion is not None and diffusion.b:  # lo que se lleva el agua que se mueve en cada tejido
            self.pd = self.pd * [MRI[k].diffusion_left(diffusion.b, diffusion.diffusion_model, diffusion.gradient)
                                 for k in tissue_keys()]
        self.r2p = np.array([1e3 / (MRI[k].t2_prime_15 * 1.5 / b0) for k in tissue_keys()])
        self.fat = np.array([FAT_FRACTION.get(k, 0.0) for k in tissue_keys()])
        self.shift = 2 * np.pi * FAT_PPM * 1e-6 * GAMMA_BAR * b0
        self.chemical_shift = chemical_shift

    def plane(self, labels: np.ndarray, field: np.ndarray, phase: np.ndarray, read: np.ndarray,
              flowing: np.ndarray) -> list[np.ndarray]:
        """Los ocho primeros argumentos de ``Isochromats`` y su ``blood``, con ``labels[fase, lectura]``, su ΔB0 en
        rad/s y la parte de la velocidad que lleva la sangre de cada celda."""
        columns = []
        for fat in (False, True):
            share = self.pd * (self.fat if fat else 1.0 - self.fat)
            p, r = np.nonzero(share[labels] > 0)
            k, db, off = labels[p, r], field[p, r], self.shift if fat else 0.0
            columns.append((read[r], phase[p], share[k], self.t1[k], self.t2[k], self.r2p[k],
                            db + off * self.chemical_shift, db + off, flowing[p, r]))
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
               centers: np.ndarray | None = None, backend: str = "auto", progress: Progress = False, *,
               trajectory: str | None = None, shots: int | None = None, correct_field: bool = False,
               crosstalk: bool = False, refocusing: float | None = None, motion: Motion | None = None,
               flow: Flow | None = None, venc: float | None = None) -> MRIVolume:
    """Resonancia de un volumen.

    ``voxel``: lado del píxel; ``thickness``: grosor del corte, o del vóxel en la tercera dirección con
    ``acquisition="volume"``; ``gap``: hueco entre cortes. ``centers``: posición de los cortes (por defecto, los que
    cubren el cuerpo). ``snr``: señal del músculo entre la desviación del ruido. ``bandwidth``: Hz por píxel; por
    defecto 130, o más si la lectura no cabe en el tiempo de eco. Lo demás, como en ``bloch_scan``.

    ``crosstalk``: cada corte recibe también los pulsos de los demás, que se excitan por turnos dentro del TR: primero
    los impares y después los pares. ``refocusing``: ancho del pulso de 180° frente al corte, 2.5 veces, o 1.5 con
    ``crosstalk``, como en los equipos: molesta menos a los vecinos, a cambio de un corte algo más fino. ``motion``:
    sólo en cortes transversales y sagitales, que son los que no cruza. ``flow``: el grosor es el del corte, o el del
    volumen entero. ``venc``: velocidad máxima (m/s) del contraste de fase, que lee el volumen dos veces.
    """
    if plane not in PLANES:
        raise ValueError(f"orientación desconocida '{plane}' (use {', '.join(PLANES)})")
    if acquisition not in ("slices", "volume") or engine not in ("bloch", "analytic"):
        raise ValueError("«acquisition» es 'slices' o 'volume', y «engine», 'bloch' o 'analytic'")
    if engine == "analytic" and (trajectory or crosstalk or motion or flow or correct_field):
        raise ValueError("la trayectoria, los cortes vecinos, el movimiento y el flujo necesitan engine='bloch'")
    if acquisition == "volume" and (crosstalk or motion):
        raise ValueError("un volumen no tiene cortes vecinos, y el movimiento sólo se calcula en cortes")
    if motion is not None and plane == "coronal":
        raise ValueError("en un corte coronal el movimiento cruza el corte, y eso no se calcula")
    if venc is not None and (flow is None or venc <= 0):
        raise ValueError("«venc» necesita un «flow» y ser positiva")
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
        images = [_analytic(phantom, labels, seq, b0, normal, centers, thickness, acquisition, (n_phase, n_read))]
    else:
        if susceptibility:
            field = field_map_3d(phantom, b0)
        selection = None
        if acquisition == "slices":
            selection = SliceSelection(thickness, refocusing=refocusing or (1.5 if crosstalk else 2.5))
        trajectory = trajectory or ("radial" if seq.te < 1 else "cartesian")
        if seq.te < 1 and selection is not None:
            raise ValueError(f"{seq.name}: no da tiempo a elegir un corte; usa acquisition='volume'")
        if correct_field and (trajectory in ("cartesian", "epi") or field is None):
            raise ValueError("«correct_field» es para las lecturas radial y espiral con «susceptibility»")
        if flow is not None:
            flow = replace(flow, thickness=thickness if selection is not None else normal.size * g.dx)
        pixels = [phase[0] + np.arange(n_phase) * fov[0] / n_phase, read[0] + np.arange(n_read) * fov[1] / n_read]
        reader = _Reader(seq, b0, (n_phase, n_read), fov, pixels, selection, trajectory, bandwidth, shots, backend,
                         motion, flow)
        bandwidth = reader.bandwidth
        zero = np.zeros(labels.shape[1:], np.float32)
        cells = _Cells(b0, chemical_shift, seq)
        # los vasos van a lo largo de x, el eje del cuerpo: su sección está en los ejes (z, y)
        flowing = parabolic_profile(phantom.labels == TISSUE_INDEX["blood"]).transpose(order)

        def plane_of(j: int) -> list[np.ndarray]:
            db = zero if field is None else 2 * np.pi * field.transpose(order)[j]
            return cells.plane(labels[j], db, phase, read, flowing[j])

        scale = g.dx**2 / (fov[0] / n_phase * fov[1] / n_read)
        build = _slices if acquisition == "slices" else _slab

        def seen(center: float) -> np.ndarray | None:
            if not correct_field:
                return None
            inside = np.abs(normal - center) <= max(0.5 * thickness, 0.51 * g.dx)
            return nc.at_pixels(field.transpose(order)[inside].mean(axis=0), read, phase, pixels[1], pixels[0])

        images = []
        for turn in (0.0,) if venc is None else (0.5, -0.5):
            reader.moving["blood_phase"] = 0.0 if venc is None else turn * np.pi * flow.speed / venc
            kspace = scale * build(plane_of, reader, normal, g.dx, centers, thickness, crosstalk, progress)
            images.append(np.stack([reader.image(k, seen(center)) for k, center in zip(kspace, centers)]))
    if snr:
        present = phantom.present_tissues()
        plain = unweighted(seq)  # el ruido no depende del peso de difusión
        ref = max(tissue_signal(t, plain, b0) for t in (["muscle"] if "muscle" in present else present))
        rng = rng or np.random.default_rng(0)
        images = [image + ref / snr * (rng.standard_normal(image.shape) + 1j * rng.standard_normal(image.shape))
                  for image in images]
    at = dict(zip(axes, (np.asarray(centers), phase[0] + np.arange(n_phase) * fov[0] / n_phase,
                         read[0] + np.arange(n_read) * fov[1] / n_read)))
    back = np.argsort(order)
    return MRIVolume(np.abs(images[0]).astype(np.float32).transpose(back), at["x"], at["y"], at["z"], plane,
                     thickness, seq, b0, snr, bandwidth, field,
                     None if venc is None else velocity_from_phase(*images, venc).transpose(back))


class _Reader:
    """Lee el espacio k de unos isocromatos y reconstruye su imagen, por filas o con una lectura radial o espiral."""

    def __init__(self, seq, b0, shape, fov, pixels, selection, trajectory, bandwidth, shots, backend, motion, flow):
        self.seq, self.b0, self.pixels, self.selection, self.backend = seq, b0, pixels, selection, backend
        self.moving = dict(motion=motion, flow=flow)
        if trajectory == "cartesian":
            if shots is not None:
                raise ValueError("«shots» es de las lecturas radial y espiral")
            if bandwidth is None:
                room = 2 * preparation(seq, b0, selection)[1]
                bandwidth = 130.0 if room > 1 / 130 or room <= 0 else 10.0 * math.ceil(0.1 / room)
            if bandwidth * shape[1] / fov[1] > GAMMA_BAR * nc.G_MAX:
                raise ValueError(f"{seq.name}: leer a {bandwidth:g} Hz por píxel pide un gradiente que ningún equipo "
                                 "da")
            self.cseq, self.path = cartesian_sequence(seq, b0, shape, fov, bandwidth, "x", selection), None
            self.shape, self.busy = shape, self.cseq.tr - self.cseq.post[-1].duration
        elif trajectory in ("radial", "spiral", "epi"):
            voxel = math.sqrt(fov[0] / shape[0] * fov[1] / shape[1])
            self.path, bandwidth = nc.plan(trajectory, seq, b0, fov, voxel, bandwidth, shots, selection)
            self.shape = self.path.kx.shape
            self.busy = (preparation(seq, b0, selection)[2] + seq.te * 1e-3
                         + (self.shape[1] - self.path.echo) * self.path.dwell)
        else:
            raise ValueError(f"trayectoria desconocida '{trajectory}' (use 'cartesian', 'radial', 'spiral' o 'epi')")
        self.bandwidth = bandwidth

    def kspace(self, iso: Isochromats, **timing) -> np.ndarray:
        if self.path is None:
            return acquire(iso, self.cseq, backend=self.backend, **self.moving, **timing)
        return nc.acquire(iso, self.seq, self.b0, self.path, self.selection, **self.moving, **timing)

    def image(self, k: np.ndarray, field_hz: np.ndarray | None) -> np.ndarray:
        phase, read = self.pixels
        if self.path is None:
            return reconstruct(k, self.cseq, (phase[0], read[0]))
        return nc.reconstruct(k, self.path, read, phase, field_hz)


def slice_turns(n: int, tr: float, busy: float) -> tuple[np.ndarray, np.ndarray, int]:
    """Orden de ``n`` cortes que ocupan ``busy`` s cada uno en un TR: ``(tanda, turno, turnos por TR)``.

    Los que no caben en un TR se reparten en varias tandas, y los de una tanda no están juntos. Dentro de ella van
    primero los impares y después los pares, para que entre dos vecinos pase medio TR.
    """
    batches = math.ceil(n / max(int(tr / busy + 1e-9), 1))
    batch, place = np.arange(n) % batches, np.arange(n) // batches
    turn = np.empty(n, int)
    for b in range(batches):
        mine = np.flatnonzero(batch == b)
        turn[mine] = np.argsort(np.argsort(place[mine] + mine.size * (place[mine] % 2), kind="stable"), kind="stable")
    return batch, turn, math.ceil(n / batches)


def _neighbours(reader: _Reader, delays: list[tuple[float, float]]) -> Callable[[float], list]:
    """Lo que pasa en un corte entre su lectura y el final del TR: los pulsos de otros, a ``(retraso, distancia)``.

    Los de inversión y los de saturación de la grasa no se incluyen: se suponen perfectos y sólo del corte que toca.
    """
    seq, selection = reader.seq, reader.selection
    tr, te, long = seq.tr * 1e-3, seq.te * 1e-3, selection.duration
    excitation = selection.pulse(math.radians(seq.flip_deg))
    echo = None if seq.kind == "GRE" else selection.pulse(math.pi, math.pi / 2, selection.refocusing)

    def after(now: float) -> list:
        events: list = [Spoil()]
        for delay, distance in sorted(delays):
            events += [Free(delay - now), replace(excitation, center=distance), Spoil()]
            now = delay + long
            if echo is not None:
                events += [Free(te / 2 - long), replace(echo, center=distance), Spoil()]
                now += te / 2
        return [*events, Free(tr - now)]

    return after


def _slices(plane_of, reader, normal, dx, centers, thickness, crosstalk, progress) -> np.ndarray:
    """k-space de cada corte: la suma de los planos a los que llega su pulso.

    Con cortes finos, cada plano de celdas se reparte en varios: cuatro por grosor suman el perfil a 5 partes en 10⁴.
    """
    parts = math.ceil(4 * dx / thickness - 1e-9)
    inside = ((np.arange(parts) + 0.5) / parts - 0.5) * dx
    out = np.zeros((len(centers), *reader.shape), complex)
    tr = reader.seq.tr * 1e-3
    batch, turn, turns = slice_turns(len(centers), tr, reader.busy)
    reach = _REACH * thickness * (1 + (1 if reader.seq.kind == "GRE" else reader.selection.refocusing))
    for n, center in enumerate(centers):
        after = None
        if crosstalk:
            others = [m for m in np.flatnonzero((batch == batch[n]) & (np.abs(centers - center) < reach)) if m != n]
            after = _neighbours(reader, [((turn[m] - turn[n]) % turns * tr / turns, float(centers[m] - center))
                                         for m in others])
        near = np.flatnonzero(np.abs(normal - center) < _REACH * thickness + 0.5 * dx)
        planes = [(plane_of(j), y) for j in near for y in normal[j] + inside - center]
        *cells, blood = (np.concatenate(c) for c in zip(*(columns for columns, _ in planes)))
        iso = Isochromats(*cells, y=np.concatenate([np.full(columns[0].size, y) for columns, y in planes]), blood=blood)
        if iso.n:
            out[n] = reader.kspace(iso, lag=turn[n] / turns, after=after) * (dx / parts / thickness)
        report(progress, n + 1, len(centers))
    return out


def _slab(plane_of, reader, normal, dx, centers, thickness, _, progress) -> np.ndarray:
    """k-space del volumen, ya reconstruido en la tercera dirección."""
    n = len(centers)
    k = (np.arange(n) - n // 2) * 2 * np.pi / (n * thickness)
    out = np.zeros((n, *reader.shape), complex)
    for j, y in enumerate(normal):
        *cells, blood = plane_of(j)
        iso = Isochromats(*cells, blood=blood)
        if iso.n:
            # suma de Fourier directa: lo que este plano de celdas aporta a cada vóxel de la tercera dirección
            weights = np.exp(1j * np.outer(centers - y, k)).mean(axis=1).reshape(-1, 1, 1)
            out += weights * reader.kspace(iso) * (dx / thickness)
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
