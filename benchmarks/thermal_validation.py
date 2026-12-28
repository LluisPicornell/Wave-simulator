"""Validación del calor depositado por el ultrasonido y de la ecuación de Pennes.

    PYTHONPATH=. python benchmarks/thermal_validation.py      # ~1 min

A) Balance de energía: el calor que el solver elástico suma dentro de una caja tiene que ser el flujo neto de energía
   (tensión por velocidad) que entra por su contorno durante todo el pulso. Vale para cualquier onda y tejido.
B) Ecuación del calor frente a soluciones exactas (con ``response=False``, que es la ecuación lineal de libro):
   calentamiento uniforme con riego, foco gaussiano que se difunde y régimen estacionario de dos capas que se
   enfrían por el aire.

Los resultados están en ``docs/validacion/termico.md``.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from wavesim.core.grid import Grid2D
from wavesim.core.grid3d import Grid3D
from wavesim.core.signals import gaussian_pulse
from wavesim.materials.acoustic import ACOUSTIC
from wavesim.materials.thermal import THERMAL
from wavesim.phantoms.limb3d import Phantom3D
from wavesim.phantoms.phantom import TISSUE_INDEX, Phantom
from wavesim.thermal import BLOOD, simulate_heating
from wavesim.ultrasound.elastic_fdtd import ElasticSolver, Source, _HeatMeter

WEIGHTS = np.array([-1.0, 9.0, 9.0, -1.0]) / 16.0  # interpolación de 4 puntos a media celda


def _half(a, axis, forward):
    """``a`` a media celda hacia delante (i+1/2) o hacia atrás (i-1/2); no vale en los tres primeros y últimos."""
    a = np.moveaxis(a, axis, -1)
    out = np.zeros_like(a)
    target = out[..., 1:-2] if forward else out[..., 2:-1]
    for k, w in enumerate(WEIGHTS):
        target += w * a[..., k: a.shape[-1] - 3 + k]
    return np.moveaxis(out, -1, axis)


def energy_balance(layers, dx, kind="pressure", f0=1e6, amplitude=1e3, half=9e-3, **options):
    """``(calor, flujo neto)`` en J/m dentro de una caja de 8 x 8 mm. ``layers``: ``[(tejido, z donde empieza), …]``."""
    n = int(2 * half / dx)
    g = Grid2D(n, n, dx, -half, -half)
    labels = np.zeros(g.shape, np.uint8)
    for tissue, z in layers:
        labels[g.z >= z] = TISSUE_INDEX[tissue]
    phantom = Phantom(g, labels, meta={"view": "longitudinal"})
    s = ElasticSolver(phantom, f0, npml=16, scattering=0.0, **options)
    nt = int(30e-6 / s.dt)
    jj, ii = g.index_of(0.0, -7e-3)
    pulse = amplitude * gaussian_pulse(s.time_axis(nt), f0, 0.6)[None, :]
    s.add_source(Source(np.array([jj]), np.array([ii]), np.zeros(1, int), pulse, kind))
    (j0, i0), (j1, i1) = g.index_of(-3e-3, -3e-3), g.index_of(5e-3, 5e-3)
    meter, inflow, previous = _HeatMeter(s), 0.0, None
    for k in range(nt):
        s.step(k)
        if k % 3 == 0:
            meter.add()
        faces = []
        for i in (i0 - 1, i1):  # caras verticales, en los nodos de vx
            cut = np.s_[j0 - 3: j1 + 5, i - 3: i + 5]
            sn, st, vn, vt = (a[cut].astype(float) for a in (s.sxx, s.sxz, s.vx, s.vz))
            faces.append((_half(sn, 1, True)[:, 3], _half(st, 0, False)[:, 3], vn[:, 3],
                          _half(_half(vt, 1, True), 0, False)[:, 3]))
        for j in (j0 - 1, j1):
            cut = np.s_[j - 3: j + 5, i0 - 3: i1 + 5]
            sn, st, vn, vt = (a[cut].astype(float) for a in (s.szz, s.sxz, s.vz, s.vx))
            faces.append((_half(sn, 0, True)[3], _half(st, 1, False)[3], vn[3],
                          _half(_half(vt, 0, True), 1, False)[3]))
        if previous:
            # las velocidades viven a medio paso: les toca la media de las tensiones de los dos instantes
            for (sn, st, vn, vt), (sn0, st0, _, _), sign in zip(faces, previous, (-1, 1, -1, 1)):
                inflow += sign * float(np.sum((0.5 * (sn + sn0) * vn + 0.5 * (st + st0) * vt)[3:-4])) * s.dt * dx
        previous = faces
    return float(meter.total(3)[j0: j1 + 1, i0: i1 + 1].sum()) * dx * dx, inflow


def uniform_heating(tissue="muscle", power=2e4, seconds=600.0):
    """Todo el dominio con la misma potencia: ``(q/w)(1 − exp(−w t/rho c))``."""
    g = Grid2D(12, 12, 1e-3, 0.0, 0.0)
    r = simulate_heating(Phantom(g, np.full(g.shape, TISSUE_INDEX[tissue], np.uint8)), np.full(g.shape, power),
                         seconds, response=False)
    rho, p = ACOUSTIC[tissue].density, THERMAL[tissue]
    w = rho * p.perfusion * 1e-6 / 60 * BLOOD[0] * BLOOD[1]
    exact = power / w * (1 - np.exp(-w * r.t / (rho * p.heat_capacity)))
    return r.hottest - 37.0, exact


def gaussian_spot(dx=0.25e-3, seconds=20.0, cooling=40.0, sigma=1.5e-3, power=1e6, dimensions=2):
    """Foco gaussiano en músculo, que se calienta y se enfría: temperatura en el centro frente a la integral exacta."""
    half = 20e-3 if dimensions == 2 else 12e-3
    n = 2 * round(half / dx) + 1
    a = (np.arange(n) - n // 2) * dx
    r2 = sum(v**2 for v in np.meshgrid(*[a] * dimensions, indexing="ij"))
    g, cls = (Grid2D(n, n, dx, a[0], a[0]), Phantom) if dimensions == 2 else \
        (Grid3D(n, n, n, dx, a[0], a[0], a[0]), Phantom3D)
    r = simulate_heating(cls(g, np.full(g.shape, TISSUE_INDEX["muscle"], np.uint8)),
                         power * np.exp(-r2 / (2 * sigma**2)), seconds, cooling, response=False)
    rho, p = ACOUSTIC["muscle"].density, THERMAL["muscle"]
    capacity = rho * p.heat_capacity
    decay = rho * p.perfusion * 1e-6 / 60 * BLOOD[0] * BLOOD[1] / capacity
    spread = 2 * p.conductivity / capacity
    exact = []
    for t in r.t:
        # cada instante de calentamiento deja una gaussiana que se ensancha y se enfría con el riego
        age = np.linspace(max(t - seconds, 0.0), t, 4001)
        f = (sigma**2 / (sigma**2 + spread * age)) ** (dimensions / 2) * np.exp(-decay * age)
        exact.append(float(np.sum(f[1:] + f[:-1])) / 2 * (age[1] - age[0]) * power / capacity)
    return r.hottest - 37.0, np.array(exact)


def cooled_layers(dx=0.5e-3, power=2e5, convection=100.0):
    """4 mm de cortical que se enfrían por el aire sobre 4 mm de cartílago caliente, sin riego: perfil estacionario."""
    saved = {k: THERMAL[k] for k in ("cortical_bone", "soft_callus")}
    try:
        for k, p in saved.items():
            THERMAL[k] = replace(p, perfusion=0.0)
        nz, n_air = int(round(8e-3 / dx)), 4
        g = Grid2D(3, nz + n_air, dx, 0.0, -n_air * dx + dx / 2)
        labels = np.full(g.shape, TISSUE_INDEX["soft_callus"], np.uint8)
        labels[g.z < 4e-3] = TISSUE_INDEX["cortical_bone"]
        labels[g.z < 0] = TISSUE_INDEX["air"]
        q = np.where((g.z >= 4e-3)[:, None], power, 0.0) * np.ones(g.shape)
        r = simulate_heating(Phantom(g, labels), q, 5e3, convection=convection, response=False)
    finally:
        THERMAL.update(saved)
    k1, k2 = saved["cortical_bone"].conductivity, saved["soft_callus"].conductivity
    flux, z = power * 4e-3, g.z[n_air:]
    y = np.maximum(z - 4e-3, 0)  # todo el calor sale por la superficie de arriba
    exact = flux / convection + flux * np.minimum(z, 4e-3) / k1 + (flux * y - power * y**2 / 2) / k2
    return r.final[n_air:, 1] - 37.0, exact


def main():
    print("A) calor en una caja de 8 x 8 mm frente al flujo neto de energía")
    bone, both = [("cortical_bone", -1.0)], [("muscle", -1.0), ("cortical_bone", -1e-3)]
    for name, layers, dx, options in [
        ("grasa", [("fat", -1.0)], 0.08e-3, {}),
        ("músculo", [("muscle", -1.0)], 0.08e-3, {}),
        ("músculo, 1 MPa no lineal", [("muscle", -1.0)], 0.08e-3, {"nonlinear": True, "amplitude": 1e6}),
        ("cortical, onda P", bone, 0.1e-3, {}),
        ("cortical, ondas P y S (fuerza)", bone, 0.1e-3, {"kind": "force_x"}),
        ("cortical anisótropa, P y S", bone, 0.1e-3, {"kind": "force_x", "anisotropic_bone": True}),
        ("músculo y cortical", both, 0.1e-3, {}),
        ("músculo y cortical", both, 0.06e-3, {}),
    ]:
        heat, inflow = energy_balance(layers, dx, **options)
        print(f"  {name:32s} dx {dx * 1e3:.2f} mm: {100 * (heat / inflow - 1):+.2f} %", flush=True)
    print("B) ecuación del calor, mayor diferencia respecto al máximo")
    for name, (sim, exact) in [("uniforme con riego", uniform_heating()), ("foco, dx 0.50 mm", gaussian_spot(0.5e-3)),
                               ("foco, dx 0.25 mm", gaussian_spot()),
                               ("foco en 3D, dx 0.50 mm", gaussian_spot(0.5e-3, dimensions=3)),
                               ("dos capas y aire", cooled_layers())]:
        print(f"  {name:20s} {100 * np.abs(sim - exact).max() / exact.max():.2f} %  (máximo {exact.max():.2f} °C)")


if __name__ == "__main__":
    main()
