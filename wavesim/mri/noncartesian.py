"""Lecturas no cartesianas del simulador de Bloch espacial: radial y espiral.

El pulso, los isocromatos y sus artefactos son los de ``spatial.py``; aquí sólo cambia el recorrido del espacio k.

- **Radial**: cada disparo lee un diámetro, con el centro del espacio k en TE. Si el eco es tan corto que medio
  diámetro no cabe antes (UTE), cada disparo lee un radio desde el centro y empieza en TE.
- **Espiral**: varias espirales de Arquímedes entrelazadas desde el centro, tan rápidas como permiten el gradiente
  máximo y su velocidad de subida. Empiezan en TE.

Con la destrucción ideal de la coherencia al final del TR todos los disparos parten del mismo estado, así que en cada
instante de la lectura sólo se diferencian en el punto ``k`` que leen. La señal es la suma directa sobre los
isocromatos, sin interpolar en una malla: como están en filas y columnas, ``exp(-i k·r)`` se separa en ``x`` y ``z`` y
la suma son dos productos de matrices por instante.

La imagen es la suma ``sum_m w_m s_m exp(i k_m·r)``, también directa, con ``w_m`` el área del espacio k que representa
cada muestra. Fuera de la frecuencia de resonancia (grasa, susceptibilidad) una lectura cartesiana desplaza y éstas
emborronan. Con menos disparos de los que pide el campo de visión aparecen rayas (radial) o remolinos (espiral).

Los gradientes radiales suben al instante, como los cartesianos de ``spatial.py``. Unidades: SI, ``k`` en rad/m.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from ..materials.mri import GAMMA_BAR
from .dynamics import Flow, Motion
from .sequences import Sequence
from .spatial import (GAMMA, ADC, Free, Isochromats, SliceSelection, Spoil, _apply, _tolerance, carry_blood,
                      preparation, starting_state)

#: Gradiente máximo (T/m) y velocidad de subida (T/m/s) de un equipo clínico corriente.
G_MAX = 40e-3
SLEW_MAX = 150.0


@dataclass(frozen=True)
class Trajectory:
    """Recorrido del espacio k: ``kx``, ``kz`` y ``area`` tienen forma ``(disparos, muestras)``.

    ``area`` es la parte del espacio k que representa cada muestra ((rad/m)²) y ``echo`` la muestra que se lee en TE.
    """

    kind: str
    kx: np.ndarray
    kz: np.ndarray
    area: np.ndarray
    dwell: float
    echo: int

    @property
    def shots(self) -> int:
        return self.kx.shape[0]


def radial_trajectory(fov: float, voxel: float, bandwidth: float, shots: int | None = None,
                      center_out: bool = False) -> Trajectory:
    """Diámetros repartidos en media vuelta o, con ``center_out``, radios repartidos en la vuelta entera.

    ``fov``: diámetro del círculo sin repeticiones. ``shots``: por defecto, los que hacen que en el borde del espacio k
    dos vecinos disten ``2π/fov``. ``bandwidth``: Hz por píxel, como en la lectura cartesiana. A lo largo de cada
    disparo hay dos muestras por ``2π/fov``, como en los equipos: con una, la imagen sale un 5 % más intensa, porque el
    peso ``|k|`` equivale a un filtro de cola larga que se repite cada ``fov``.

    Los diámetros alternan el sentido de la lectura, como en los equipos: la grasa se desplaza hacia un lado en unos y
    hacia el otro en los siguientes. Con todos en el mismo sentido, el primero y el último, casi paralelos, se
    contradirían y dejarían una banda en la imagen.
    """
    pixels = 2 * int(np.ceil(fov / voxel / 2))
    n, step = 2 * pixels, np.pi / fov
    turn = 2 * np.pi if center_out else np.pi
    shots = int(np.ceil(turn * pixels / 2)) if shots is None else int(shots)
    angle = np.arange(shots) * turn / shots
    if not center_out:
        angle = angle + np.pi * (np.arange(shots) % 2)
    m = np.arange(n // 2 + 1) if center_out else np.arange(n) - n // 2
    # Sector de anillo de cada muestra; la del centro representa el disco de radio step/2 entre todos los disparos
    ring = np.where(m == 0, (0.125 if center_out else 0.25), np.abs(m)) * step**2 * turn / shots
    return Trajectory("radial", np.outer(np.cos(angle), m * step), np.outer(np.sin(angle), m * step),
                      np.tile(ring, (shots, 1)), 1.0 / (bandwidth * n), 0 if center_out else n // 2)


def spiral_trajectory(fov: float, voxel: float, shots: int = 16, g_max: float = G_MAX,
                      slew_max: float = SLEW_MAX) -> Trajectory:
    """Espirales ``k = (shots/fov)·θ`` giradas entre sí, que juntas dejan ``2π/fov`` entre vueltas.

    ``θ(t)`` sale de integrar la mayor aceleración que admite ``slew_max`` hasta llegar a ``g_max``, y desde ahí se va
    con el gradiente fijo. Las muestras se separan lo que tarda en recorrerse ``2π/fov`` a gradiente máximo.
    """
    pitch = shots / fov  # rad/m por radián
    theta_end = np.pi / voxel / pitch
    v_max, a_max = GAMMA * g_max / pitch, GAMMA * slew_max / pitch
    dwell = 1.0 / (GAMMA_BAR * g_max * fov)
    fine = 8
    dt = dwell / fine
    theta, speed, path = 0.0, 0.0, [0.0]
    while theta < theta_end:
        # |d²k/dt²| = a_max, con k = θ e^{iθ}: ecuación de segundo grado en la aceleración angular
        q = 1.0 + theta**2
        root = max(theta**2 * speed**4 - q * (speed**4 * (theta**2 + 4) - a_max**2), 0.0)
        speed += dt * (np.sqrt(root) - theta * speed**2) / q
        speed = min(speed, v_max / np.sqrt(q))
        theta += dt * speed
        path.append(theta)
    # Media muestra más allá de cada extremo, para el área que representa cada una
    path = np.asarray(path)
    n = max(path.size // fine, 2)
    t = np.arange(path.size) / fine
    theta = np.interp(np.arange(n), t, path)
    edges = np.interp(np.clip(np.arange(n + 1) - 0.5, 0.0, None), t, path)
    area = 2 * np.pi / fov * pitch * np.diff(edges**2) / 2
    angle = theta + 2 * np.pi * np.arange(shots)[:, None] / shots
    return Trajectory("spiral", pitch * theta * np.cos(angle), pitch * theta * np.sin(angle),
                      np.tile(area, (shots, 1)), dwell, 0)


def plan(kind: str, seq: Sequence, b0: float, fov: float, voxel: float, bandwidth: float | None = None,
         shots: int | None = None, selection: SliceSelection | None = None) -> tuple[Trajectory, float]:
    """Trayectoria ``"radial"`` o ``"spiral"`` con lo que falte por decidir, y su ancho de banda por píxel (Hz).

    El de la radial es 130 Hz, o con ecos ultracortos el que da ``G_MAX``: el hueso pierde la señal en medio
    milisegundo y una lectura lenta lo emborrona. La espiral la marcan los gradientes (NaN) y son 16 por defecto.
    """
    if kind == "spiral":
        return spiral_trajectory(fov, voxel, 16 if shots is None else shots), float("nan")
    if bandwidth is None:
        bandwidth = GAMMA_BAR * G_MAX * voxel if seq.te < 1 else 130.0
    center_out = preparation(seq, b0, selection)[1] < 0.5 / bandwidth
    return radial_trajectory(fov, voxel, bandwidth, shots, center_out), bandwidth


def _turn(phase: np.ndarray) -> np.ndarray:
    """``exp(i fase)``. Con seno y coseno aparte, que NumPy vectoriza, tarda mucho menos que la exponencial."""
    out = np.empty(phase.shape, np.result_type(phase, 1j))
    np.cos(phase, out=out.real)
    np.sin(phase, out=out.imag)
    return out


def _waves(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """``exp(i a_m b_n)``."""
    return _turn(np.outer(a, b))


def acquire(iso: Isochromats, seq: Sequence, b0: float, traj: Trajectory, selection: SliceSelection | None = None, *,
            motion: Motion | None = None, lag: float = 0.0, flow: Flow | None = None, blood_phase: float = 0.0,
            after=None) -> np.ndarray:
    """Señal ``(disparos, muestras)`` en el estado estacionario exacto de la secuencia.

    ``motion``, ``lag``, ``flow``, ``blood_phase`` y ``after``: como en ``spatial.acquire``, con un disparo por TR.
    """
    pre, gap, before = preparation(seq, b0, selection)
    n = traj.kx.shape[1]
    delay = gap - traj.echo * traj.dwell
    rest = seq.tr * 1e-3 - (before + seq.te * 1e-3 + (n - traj.echo) * traj.dwell)
    if delay < 0:
        raise ValueError(f"{seq.name}: la lectura empieza antes del último pulso; sube el ancho de banda")
    if rest < 0:
        raise ValueError(f"{seq.name}: la lectura ({n * traj.dwell * 1e3:.1f} ms) no cabe con TR = {seq.tr:g} ms; usa "
                         "más disparos o más ancho de banda")
    events = [*pre, Free(delay)]
    close = [Spoil(), Free(rest)] if after is None else after(seq.tr * 1e-3 - rest)
    st = starting_state(iso, [*events, ADC(n, traj.dwell), *close], seq, flow)
    tol, cache = _tolerance(iso), {}
    for ev in events:
        _apply(st, iso, ev, tol, cache)
    carry_blood(st, iso, seq, flow, blood_phase)
    xs, ix = np.unique(iso.x, return_inverse=True)
    zs, iz = np.unique(iso.z, return_inverse=True)
    cell, size = iz.ravel() * xs.size + ix.ravel(), xs.size * zs.size
    weight = st.f * iso.coil
    turn = np.exp(-(1j * iso.dw + 1.0 / iso.t2) * traj.dwell)
    out = np.empty(traj.kx.shape, complex)
    place = zs[:, None]
    if motion is not None:
        moved = motion.displacement((np.arange(traj.shots) + lag) * seq.tr * 1e-3)
        place = place + np.outer(motion.share(zs), moved)
    for m in range(n):
        spread = np.exp(-np.abs(st.tf + m * traj.dwell)[:, None] * iso.r2p)
        now = (weight * spread).sum(0)
        plane = np.bincount(cell, now.real, size) + 1j * np.bincount(cell, now.imag, size)
        columns = plane.reshape(zs.size, xs.size) @ _waves(-xs, traj.kx[:, m])
        out[:, m] = (_turn(-place * traj.kz[:, m]) * columns).sum(0)
        weight *= turn
    return out


def at_pixels(field: np.ndarray, x: np.ndarray, z: np.ndarray, px: np.ndarray, pz: np.ndarray) -> np.ndarray:
    """``field[z, x]`` en los píxeles ``pz``, ``px``, con interpolación lineal."""
    rows = np.stack([np.interp(px, x, row) for row in field])
    return np.stack([np.interp(pz, z, column) for column in rows.T], axis=1)


def reconstruct(signal: np.ndarray, traj: Trajectory, x: np.ndarray, z: np.ndarray,
                field_hz: np.ndarray | None = None) -> np.ndarray:
    """Imagen compleja en los píxeles ``x``, ``z`` (m), con la misma escala que ``spatial.reconstruct``.

    ``field_hz[z, x]``: desvío del campo en cada píxel. Mientras dura la lectura, un punto desviado acumula una fase
    que emborrona su imagen; con él se le quita (fase conjugada, Noll et al., IEEE TMI 10:629, 1991). El tiempo se
    parte en tramos en los que esa fase gira menos de un cuarto de vuelta, y entre ellos se interpola.

    En precisión simple, que va el doble de rápido: el error de fase es de 1e-5 rad.
    """
    if field_hz is not None:
        t = (np.arange(signal.shape[1]) - traj.echo) * traj.dwell
        middle = 0.5 * (float(field_hz.min()) + float(field_hz.max()))
        widest = float(np.abs(field_hz - middle).max())
        knots = np.linspace(t[0], t[-1], int(np.ceil(8 * widest * (t[-1] - t[0]))) + 2)
        signal = signal * np.exp(2j * np.pi * middle * t)
        out = 0.0
        for n, knot in enumerate(knots):
            share = np.interp(t, knots, np.eye(knots.size)[n])
            use = share > 0
            part = replace(traj, kx=traj.kx[:, use], kz=traj.kz[:, use], area=traj.area[:, use])
            image = reconstruct((signal * share)[:, use], part, x, z)
            out = out + image * np.exp(2j * np.pi * (field_hz - middle) * knot)
        return out
    scale = (x[1] - x[0]) * (z[1] - z[0]) / (4 * np.pi**2)
    s = ((signal * traj.area).ravel() * scale).astype(np.complex64)
    out = np.zeros((z.size, x.size), np.complex64)
    block = 8192  # por bloques, para no guardar píxeles x muestras enteros
    kx, kz, x, z = (v.ravel().astype(np.float32) for v in (traj.kx, traj.kz, x, z))
    for i in range(0, s.size, block):
        part = slice(i, i + block)
        out += (_waves(z, kz[part]) * s[part]) @ _waves(kx[part], x)
    return out


def image_noise(traj: Trajectory, x: np.ndarray, z: np.ndarray) -> float:
    """Ruido de la imagen por unidad de ruido de las muestras (desviación típica de la parte real o la imaginaria)."""
    return float((x[1] - x[0]) * (z[1] - z[0]) / (4 * np.pi**2) * np.sqrt((traj.area**2).sum()))
