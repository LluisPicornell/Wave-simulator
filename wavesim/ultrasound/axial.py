"""Transmisión axial (AT) a baja frecuencia: simulación, primer arribo y rasgos de la señal.

Técnica de los equipos de ultrasonometría ósea y del dispositivo portátil de cribado de
``docs/estudio_emisores_receptores.md``: un emisor y uno o varios receptores sobre la piel, alineados
con el eje del hueso, a 0.5-1.5 MHz. La onda que entra en el hueso con el ángulo crítico viaja por la
cortical cercana más deprisa que por el tejido blando y vuelve a la piel antes que la onda directa:
es el primer arribo (*first arriving signal*, FAS). Una fractura en el camino lo retrasa y lo atenúa.

Aquí está lo común al estudio (``benchmarks/estudio_emisores_receptores.py``) y al generador de
datasets (``wavesim.datasets.axial``): la simulación de un disparo (``simulate_axial``), el detector de
primer arribo (``first_arrival``), el apilado de varios receptores (``stacked_arrival``) y los rasgos
derivados por emisor (``axial_features``).
"""

from __future__ import annotations

import numpy as np

from ..core.signals import pulse_duration, pulse_peak_time
from ..phantoms.phantom import Phantom
from .elastic_fdtd import ElasticSolver, Receiver
from .fmc import fractional_delay
from .transducer import LinearArray

#: Velocidad de la onda directa más rápida por el tejido blando (piel): marca el final de la ventana del FAS.
C_SKIN = 1615.0
#: Velocidades de prueba del apilado (velocidad aparente del FAS medida en las piernas sanas: 2500-3600 m/s).
C_STACK = np.arange(2400.0, 4201.0, 200.0)
#: Velocidad aparente mínima que se espera del FAS: fija la duración de la simulación (una fractura lo frena).
C_FAS_MIN = 2400.0


def emitter_width(f0: float) -> float:
    """Anchura del emisor: λ/2 en el agua (fuente casi omnidireccional), como mucho 2 mm."""
    return min(1500.0 / f0 / 2, 2e-3)


def direct_wave_limit(f0: float, offset, c_skin: float = C_SKIN):
    """Último instante (s) en que el FAS a ``offset`` metros del emisor se separa de la onda directa por la piel.

    Pico del pulso más el tiempo de la onda directa, menos 2.2 periodos (lo que dura el frente del pulso):
    el criterio del ejemplo 11 y del estudio.
    """
    return pulse_peak_time(f0) + np.asarray(offset) / c_skin - 2.2 / f0


def axial_duration(f0: float, soft: float, max_offset: float) -> float:
    """Duración (s) de una simulación que recoge el FAS hasta ``max_offset``: pulso, ida y vuelta por el
    tejido blando de grosor ``soft`` a 1400 m/s, el recorrido por el hueso a ``C_FAS_MIN`` y 3 periodos."""
    return pulse_duration(f0) + 2 * soft / 1400 + max_offset / C_FAS_MIN + 3 / f0


def simulate_axial(phantom: Phantom, f0: float, tx_x: float, rx_x, z_tx: float, z_rx, nt: int | None = None,
                   duration: float | None = None, npml: int = 20, solver_kw: dict | None = None) -> dict:
    """Un disparo de transmisión axial: emisor de anchura ``emitter_width(f0)`` en ``(tx_x, z_tx)`` y
    receptores puntuales de presión en ``(rx_x, z_rx)`` (cada uno en el nodo más próximo de la malla).

    ``nt`` (pasos) o ``duration`` (s) fijan la longitud; sin ninguno, ``axial_duration`` con el grosor de
    tejido blando ``meta["bone_top_depth"] − z_tx``. Devuelve ``{"t", "traces" (n_rx, nt), "dt", "rx_i",
    "rx_j"}`` a la resolución temporal del solver.
    """
    g = phantom.grid
    rx_x = np.atleast_1d(np.asarray(rx_x, dtype=float))
    z_rx = np.broadcast_to(np.asarray(z_rx, dtype=float), rx_x.shape)
    solver = ElasticSolver(phantom, f0, npml=npml, **(solver_kw or {}))
    w = emitter_width(f0)
    arr = LinearArray(n_elements=1, pitch=w, element_width=w, z=z_tx, x_center=tx_x, f0=f0)
    if nt is None:
        if duration is None:
            soft = phantom.meta["bone_top_depth"] - z_tx
            max_off = float(np.max(np.abs(rx_x - tx_x)))
            duration = axial_duration(f0, soft, max_off)
        nt = int(duration / solver.dt)
    t = solver.time_axis(nt)
    solver.add_source(arr.transmit_source(g, t, np.zeros(1)))
    i = np.clip(np.round((rx_x - g.x0) / g.dx).astype(int), 0, g.nx - 1)
    j = np.clip(np.round((z_rx - g.z0) / g.dx).astype(int), 0, g.nz - 1)
    solver.add_receiver("rx", Receiver(j, i, np.arange(i.size), i.size, "p"))
    res = solver.run(nt, track_peak=False)
    return {"t": t, "traces": res.traces["rx"], "dt": solver.dt, "rx_i": i, "rx_j": j}


def first_arrival(s: np.ndarray, t: np.ndarray, t_max: float, sigma: float, f0: float) -> tuple[float, float]:
    """Instante del primer arribo (umbral) y su amplitud (dB) antes de ``t_max``; (nan, nan) si no se detecta
    o si no queda 1.5 periodos antes de ``t_max`` (criterio del ejemplo 11).

    Umbral = máx(25 % del máximo del tramo, 4σ del ruido): un detector de umbral fijo
    referido a la señal, como el de los equipos de ultrasonometría axial.
    """
    seg = np.abs(s[t < t_max])
    if seg.size < 4:
        return np.nan, np.nan
    peak = seg.max()
    floor = max(4 * sigma, 10 ** (-50 / 20) * np.abs(s).max())  # como el ejemplo 11: -50 dB del máximo
    if peak < floor:
        return np.nan, np.nan
    thr = max(0.25 * peak, floor)
    k = int(np.argmax(seg >= thr))
    if k == 0:
        return np.nan, np.nan
    frac = (thr - seg[k - 1]) / (seg[k] - seg[k - 1] + 1e-30)
    dt = t[1] - t[0]
    tof = t[k - 1] + frac * dt
    if tof > t_max - 1.5 / f0:  # el pulso no cabe antes de t_max (la onda directa): no separable
        return np.nan, np.nan
    win = (t >= tof) & (t < tof + 1.5 / f0)
    return float(tof), float(20 * np.log10(np.abs(s[win]).max() + 1e-30))


def stacked_arrival(tr: np.ndarray, t: np.ndarray, off: np.ndarray, idx: np.ndarray, sigma: float,
                    f0: float, c_skin: float = C_SKIN, c_stack: np.ndarray = C_STACK) -> float:
    """Tiempo del primer arribo de las trazas ``idx`` apiladas, referido al receptor más lejano.

    Cada traza se retrasa ``(off_ref − off_j)/c`` para alinear una onda de velocidad aparente
    ``c`` y se promedian: el ruido independiente de n canales baja √n, que es lo que un
    equipo con varios receptores gana frente a uno solo. ``c`` se elige entre ``c_stack`` por
    la mayor amplitud del primer arribo (apilado inclinado). Con un receptor es su primer arribo.
    """
    tp = pulse_peak_time(f0)
    ref = off[idx].max()
    if idx.size == 1:
        return first_arrival(tr[idx[0]], t, tp + ref / c_skin - 2.2 / f0, sigma, f0)[0]
    best_tof, best_amp = np.nan, -np.inf
    for c in c_stack:
        lag = (ref - off[idx]) / c
        stack = fractional_delay(tr[idx], lag, t[1] - t[0]).mean(0)
        # la onda directa por la piel de cada receptor, retrasada igual que su traza, marca el límite
        t_max = tp + np.min(off[idx] / c_skin + lag) - 2.2 / f0
        tof, amp = first_arrival(stack, t, t_max, sigma / np.sqrt(idx.size), f0)
        if np.isfinite(tof) and amp > best_amp:
            best_tof, best_amp = tof, amp
    return best_tof


def linear_fit(x: np.ndarray, y: np.ndarray) -> tuple[float, np.ndarray]:
    """Pendiente de la recta de mínimos cuadrados por los puntos finitos y residuos (nan con < 2 puntos)."""
    ok = np.isfinite(y)
    if ok.sum() < 2:
        return np.nan, np.full_like(y, np.nan)
    a, b = np.polyfit(x[ok], y[ok], 1)
    return float(a), y - (a * x + b)


def axial_features(traces: np.ndarray, t: np.ndarray, offsets: np.ndarray, f0: float, sigma: float = 0.0,
                   c_skin: float = C_SKIN) -> dict:
    """Rasgos del FAS de los disparos ``traces`` (n_tx, n_rx, nt) con receptores a ``offsets`` (n_tx, n_rx) m.

    Por emisor y receptor: ``tof`` (s) y ``amp_db`` (dB, de la escala de las trazas) del primer arribo
    (``first_arrival`` con la onda directa como límite). Por emisor: ``stack_tof`` (apilado de sus
    receptores, referido al más lejano) y ``stack_n`` (cuántos: los ``m`` más lejanos con el mayor ``m`` que da
    FAS; un receptor cercano cuyo FAS no se separa de la onda directa acortaría la ventana de todo el
    apilado), ``velocity`` (m/s, inversa de la pendiente tiempo-distancia; nan con
    menos de 2 receptores con FAS) y ``atten_db_m`` (dB/m, pendiente de la amplitud con la distancia, cambiada
    de signo: positiva si la señal decae). ``sigma``: ruido de canal, fija el umbral (4σ). NaN = no detectado.
    """
    n_tx, n_rx = traces.shape[:2]
    tof = np.full((n_tx, n_rx), np.nan)
    amp = np.full((n_tx, n_rx), np.nan)
    stack = np.full(n_tx, np.nan)
    stack_n = np.zeros(n_tx, dtype=int)
    vel = np.full(n_tx, np.nan)
    att = np.full(n_tx, np.nan)
    for a in range(n_tx):
        off = np.asarray(offsets[a], dtype=float)
        lim = direct_wave_limit(f0, off, c_skin)
        for r in range(n_rx):
            tof[a, r], amp[a, r] = first_arrival(traces[a, r], t, lim[r], sigma, f0)
        far = np.argsort(off)[::-1]
        for m in range(n_rx, 0, -1):
            stack[a] = stacked_arrival(traces[a], t, off, np.sort(far[:m]), sigma, f0, c_skin)
            if np.isfinite(stack[a]):
                stack_n[a] = m
                break
        if n_rx >= 2:
            slope, _ = linear_fit(off, tof[a])
            vel[a] = 1.0 / slope if np.isfinite(slope) and slope > 0 else np.nan
            att[a] = -linear_fit(off, amp[a])[0]
    return {"tof": tof, "amp_db": amp, "stack_tof": stack, "stack_n": stack_n, "velocity": vel, "atten_db_m": att}
