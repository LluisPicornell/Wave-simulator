"""Comparación cruzada de la ecografía en volumen con k-Wave: los canales de una sonda matricial y su imagen.

Uso (desde la raíz; k-Wave en un entorno aparte, como en ``kwave_comparison.py``):

    python -m venv venv_kwave && venv_kwave/bin/pip install k-wave-python matplotlib   # probado con 0.6.2
    PYTHONPATH=$(pwd) venv_kwave/bin/python benchmarks/cross_ecografia3d.py --kwave    # ~7 min: rehace los datos
    python benchmarks/cross_ecografia3d.py                                             # con los datos guardados

Una sonda de 12 x 12 elementos emite una onda plana inclinada en las dos direcciones sobre un líquido sin pérdidas con
moteado y una bola de otro tejido. k-Wave no resuelve lo mismo ni de la misma forma (presión y velocidad en un fluido,
con derivadas espectrales), así que lo que tienen en común es la escena: mapas de densidad y velocidad, qué empuja cada
elemento y qué celdas promedia. Se comparan los ecos de los 144 canales, muestra a muestra, y la imagen que
sale de ellos.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wavesim.core.grid3d import Grid3D  # noqa: E402
from wavesim.core.signals import gaussian_pulse, pulse_duration  # noqa: E402
from wavesim.phantoms.limb3d import homogeneous_phantom  # noqa: E402
from wavesim.ultrasound.elastic3d import ElasticMedium3D  # noqa: E402
from wavesim.ultrasound.matrix import (Emission, MatrixArray, array_peak, beamform, image_grid, scan_duration,  # noqa: E402
                                       simulate_volume)

DATA = Path(__file__).resolve().parent / "data" / "cross_ecografia3d"
F0, C0, RHO = 1.5e6, 1540.0, 1000.0
DX, NPML, THIN = C0 / F0 / 8, 16, 4
ARRAY = MatrixArray((12, 12), 4 * DX, f0=F0)
EMISSION, DEPTH = Emission((10.0, -6.0)), 9e-3
BALL, RADIUS = (0.8e-3, -0.6e-3, 6.0e-3), 1.2e-3


def scene() -> tuple[Grid3D, np.ndarray, np.ndarray]:
    """Malla y mapas de densidad y velocidad: 1 % de moteado y una bola un 6 % más rápida y un 8 % más densa."""
    n = 2 * (int(round(0.5 * ARRAY.size[0] / DX)) + 8 + NPML)
    g = Grid3D(n, n, int(DEPTH / DX) + 2 * NPML + 8, DX, -0.5 * (n - 1) * DX, -0.5 * (n - 1) * DX, -(NPML + 3) * DX)
    r2 = (g.x - BALL[0]) ** 2 + (g.y[:, None] - BALL[1]) ** 2 + (g.z[:, None, None] - BALL[2]) ** 2
    ball = r2 <= RADIUS**2
    noise = np.random.default_rng(1).standard_normal(g.shape) * (g.z > 1.5e-3)[:, None, None]
    edge = np.pad(np.ones(tuple(n - 2 * NPML for n in g.shape)), NPML)  # en la capa absorbente cada uno pone lo suyo
    return g, RHO * np.where(ball, 1.08, 1.0) * (1 + 0.01 * noise * edge), np.where(ball, 1.06 * C0, C0)


def run_wavesim() -> tuple[np.ndarray, np.ndarray]:
    g, rho, c = scene()
    none = np.zeros((0, *g.shape), np.float32)
    medium = ElasticMedium3D(rho.astype(np.float32), c.astype(np.float32), np.zeros(g.shape, np.float32), none, none,
                             np.zeros(0), F0)
    s = simulate_volume(homogeneous_phantom(g), ARRAY, (EMISSION,), image_grid(ARRAY, DEPTH), npml=NPML, medium=medium)
    return s.t, s.rf[0].reshape(-1, s.t.size)


def run_kwave() -> tuple[np.ndarray, np.ndarray]:
    """Presión media en cada elemento. La primera dimensión de k-Wave es la profundidad."""
    from kwave.data import Vector
    from kwave.kgrid import kWaveGrid
    from kwave.kmedium import kWaveMedium
    from kwave.ksensor import kSensor
    from kwave.ksource import kSource
    from kwave.kspaceFirstOrder import kspaceFirstOrder

    g, rho, c = scene()
    inner = (slice(NPML, -NPML),) * 3  # la capa absorbente la pone k-Wave
    rho, c = rho[inner], c[inner]
    grid = kWaveGrid(Vector(list(rho.shape)), Vector([DX] * 3))
    dt = 0.3 * DX / c.max()
    steps = int(np.ceil(scan_duration(ARRAY, (EMISSION,), DEPTH) / dt))
    grid.setTime(steps, dt)
    k, j, i, element = ARRAY.cells(g)
    mask = np.zeros(rho.shape, bool)
    mask[k - NPML, j - NPML, i - NPML] = True  # ``cells`` las da en el orden del mapa, que es el de k-Wave
    late = EMISSION.path(ARRAY.x, ARRAY.y[:, None], 0.5 * DX)
    late = ((late - late.min()) / C0).ravel()
    signals = ARRAY.pressure / (RHO * C0) * gaussian_pulse(np.arange(steps) * dt - late[:, None], F0, ARRAY.bandwidth)
    source = kSource()
    source.u_mask, source.ux = mask, signals[element]
    out = kspaceFirstOrder(grid, kWaveMedium(sound_speed=c, density=rho), source, kSensor(mask=mask), pml_size=NPML,
                           pml_inside=False, backend="python", quiet=True, smooth_p0=False, dtype=np.float32)
    p = np.asarray(out["p"], float)
    mean = np.stack([np.bincount(element, p[:, n]) for n in range(steps)], axis=1) / np.bincount(element)[:, None]
    # La fuente empuja medio paso después de lo que dice su señal y la presión se guarda al acabar el paso
    return (np.arange(steps) + 0.5) * dt, mean


def at_times(t: np.ndarray, x: np.ndarray, new: np.ndarray, upsample: int = 16) -> np.ndarray:
    """``x`` en los instantes ``new``, añadiendo ceros a su espectro."""
    n, dt = t.size, t[1] - t[0]
    fine = np.fft.irfft(np.fft.rfft(x, 2 * n), 2 * n * upsample) * upsample
    return np.stack([np.interp(new, t[0] + np.arange(fine.shape[1]) * dt / upsample, a) for a in fine])


def compare() -> dict[str, float]:
    """Diferencias entre los dos programas, sólo en los ecos: lo que emite cada uno no se compara."""
    with np.load(DATA / "kwave.npz") as d:
        t, theirs = d["t"], d["p"].astype(float)
    time, rf = run_wavesim()
    late = EMISSION.path(ARRAY.x, ARRAY.y[:, None], 0.0)
    late = ((late - late.min()) / C0).ravel()
    echo = t > (late[:, None] + array_peak(ARRAY) + 0.75 * pulse_duration(F0, ARRAY.bandwidth))
    shifts = np.arange(-40e-9, 40.1e-9, 2e-9)
    error = [np.linalg.norm((at_times(time, rf, t + s) - theirs)[echo]) / np.linalg.norm(theirs[echo]) for s in shifts]
    best = int(np.argmin(error))
    mine = at_times(time, rf, t + shifts[best])
    grid = image_grid(ARRAY, DEPTH - 1e-3)
    a, b = (np.abs(beamform([np.where(echo, p, 0.0).reshape(12, 12, -1)], t, ARRAY, (EMISSION,), grid, C0))
            for p in (mine, theirs))
    deep = grid.z > 3e-3
    shown = b[deep] > 0.03 * b[deep].max()
    return {"rms": np.std(mine[echo]), "rms_kwave": np.std(theirs[echo]), "error": error[best], "shift": shifts[best],
            "correlation": np.corrcoef(mine[echo], theirs[echo])[0, 1],
            "image": np.linalg.norm(a[deep] - b[deep]) / np.linalg.norm(b[deep]),
            "db95": np.percentile(np.abs(20 * np.log10(a[deep] / b[deep]))[shown], 95)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--kwave", action="store_true", help="vuelve a generar los datos de k-Wave (hace falta tenerlo)")
    if ap.parse_args().kwave:
        t, p = run_kwave()
        DATA.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(DATA / "kwave.npz", t=t[::THIN], p=p[:, ::THIN].astype(np.float32))
    c = compare()
    print(f"ecos en los {ARRAY.x.size * ARRAY.y.size} canales: valor eficaz {c['rms_kwave']:.1f} Pa en k-Wave y "
          f"{c['rms']:.1f} Pa en wavesim; difieren un {100 * c['error']:.1f} % (correlación {c['correlation']:.4f}), "
          f"con {1e9 * c['shift']:+.0f} ns de desfase")
    print(f"imagen a más de 3 mm: difieren un {100 * c['image']:.1f} %; en los vóxeles a menos de 30 dB del máximo, "
          f"{c['db95']:.2f} dB como mucho en el 95 %")


if __name__ == "__main__":
    main()
