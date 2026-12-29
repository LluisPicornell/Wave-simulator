"""Contraste del solver elástico 3D (``ElasticSolver3D``) con Devito, un generador de código de diferencias finitas.

Devito (https://www.devitoproject.org, ``pip install devito``; hace falta un compilador de C) genera el esquema
velocidad-tensión de Virieux en 3D a partir de las ecuaciones del movimiento. Aquí se escribe con ``div`` y ``grad`` de
Devito, no con los estencils de wavesim, y se le dan el mismo medio, el mismo ``dt`` y las mismas fuentes. Lo que
cambia:

- las derivadas las genera Devito (``space_order=4`` es el estencil de wavesim; 8, uno más ancho);
- sin corrección de deslizamiento en la interfaz fluido-sólido (la tiene wavesim);
- una esponja en lugar de la CPML, en una franja de ``sponge_lambdas`` longitudes de onda alrededor del dominio.

Las fuentes se inyectan en el mismo orden que wavesim: las de fuerza tras actualizar las velocidades y las de presión
tras actualizar las tensiones. Por eso se compara paso a paso, sin desfase de medio paso.

Uso (desde la raíz; con Devito, numpy y numba):

    python benchmarks/cross_elastico3d.py                  # los dos casos, órdenes 4 y 8 (~8 min con 4 hilos)
    python benchmarks/cross_elastico3d.py --caso solido    # fuerza puntual en un sólido homogéneo
    python benchmarks/cross_elastico3d.py --caso interfaz  # fuente de presión en agua sobre un semiespacio sólido

Se mide la diferencia de las trazas relativa al máximo de la traza de referencia (la de Devito de orden 8, que es la
que menos dispersión numérica tiene). Resultados: ``docs/validacion/cruzada_elastico3d.md``.
"""

from __future__ import annotations

import argparse
import sys
import time
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from elastic3d_validation import BONE, WATER, medium, solver, table  # noqa: E402

from wavesim.core.grid3d import Grid3D  # noqa: E402
from wavesim.core.signals import gaussian_pulse  # noqa: E402
from wavesim.ultrasound.elastic3d import Receiver3D, Source3D, _harmonic, _shift  # noqa: E402

F0 = 0.5e6
DX = 0.3e-3
DATA = Path(__file__).resolve().parent / "data" / "cross_elastico3d"


class DevitoElastic3D:
    """Velocidad-tensión en malla escalonada 3D generado por Devito, con las posiciones y el paso de wavesim.

    ``sxx``, ``syy``, ``szz`` en (i, j, k); ``vx`` en (i+1/2, j, k), ``vy`` en (i, j+1/2, k), ``vz`` en
    (i, j, k+1/2); ``sxy``, ``sxz``, ``syz`` en los puntos medios de las aristas. Densidad media aritmética en los
    nodos de velocidad y ``mu`` media armónica de 4 celdas (nula si alguna es fluida) en los de cizalla, como wavesim.
    """

    def __init__(self, rho, cp, cs, dx, dt, space_order=4, npml=12, sponge_lambdas=2.0, r_sponge=1e-4, f0=F0):
        from devito import (NODE, Eq, Function, Grid, Operator, TensorTimeFunction, VectorTimeFunction,
                            configuration, div, grad)

        configuration["log-level"] = "WARNING"
        rho, cp, cs = (np.asarray(a, float) for a in (rho, cp, cs))
        # la esponja alrededor del dominio, replicando el borde: unas ``sponge_lambdas`` longitudes de onda P
        width = max(npml + 20, int(np.ceil(sponge_lambdas * cp.max() / (f0 * dx))))
        e = self.e = width
        self.dt = dt
        rho, cp, cs = (np.pad(a, e, mode="edge") for a in (rho, cp, cs))
        nz, ny, nx = rho.shape
        grid = Grid(shape=(nx, ny, nz), extent=((nx - 1) * dx, (ny - 1) * dx, (nz - 1) * dx), dtype=np.float32)
        x, y, z = grid.dimensions
        so = space_order
        self._v = VectorTimeFunction(name="v", grid=grid, space_order=so, time_order=1)
        self._t = TensorTimeFunction(name="t", grid=grid, space_order=so, time_order=1)

        def fun(name, values, staggered):
            f = Function(name=name, grid=grid, space_order=so, staggered=staggered)
            f.data[:] = np.asarray(values, np.float32).T  # (z, y, x) de wavesim -> (x, y, z) de Devito
            return f

        mu = rho * cs**2
        lam = rho * cp**2 - 2 * mu
        b = [fun(f"b{c}", 2.0 / (rho + _shift(rho, ax)), d) for c, ax, d in (("x", 2, x), ("y", 1, y), ("z", 0, z))]
        f_lam, f_mu = fun("lam", lam, NODE), fun("mu", mu, NODE)
        shear = {(0, 1): fun("muxy", _harmonic(mu, (1, 2)), (x, y)), (0, 2): fun("muxz", _harmonic(mu, (0, 2)), (x, z)),
                 (1, 2): fun("muyz", _harmonic(mu, (0, 1)), (y, z))}
        # esponja: d(r) = d0 (r/W)², con d0 de la fórmula de la PML para un reflejo teórico ``r_sponge``
        dist = np.zeros(rho.shape)
        for axis, n in enumerate(rho.shape):
            to_edge = np.maximum(width - np.arange(n), np.arange(n) - (n - 1 - width)).clip(0)
            dist = np.maximum(dist, to_edge.reshape([-1 if a == axis else 1 for a in range(3)]))
        d0 = 3.0 * float(cp.max()) * np.log(1.0 / r_sponge) / (2.0 * width * dx)
        damp = fun("damp", np.exp(-d0 * (dist / width) ** 2 * dt), NODE)
        s = grid.stepping_dim.spacing
        v, t = self._v, self._t
        dvt, dvf = div(t), div(v.forward)
        strain = grad(v.forward) + grad(v.forward).transpose(inner=False)
        # Dos operadores para poder inyectar las fuerzas entre la actualización de v y la de las tensiones
        self._op_v = Operator([Eq(v[i].forward, damp * (v[i] + s * b[i] * dvt[i])) for i in range(3)])
        eqs = [Eq(t[i, i].forward, damp * (t[i, i] + s * (f_lam * dvf + f_mu * strain[i, i]))) for i in range(3)]
        eqs += [Eq(t[i, j].forward, damp * (t[i, j] + s * m * strain[i, j])) for (i, j), m in shear.items()]
        self._op_t = Operator(eqs)
        self._buf = 0

    def _field(self, f):
        e = self.e
        return f.data[self._buf].view(np.ndarray)[e:-e, e:-e, e:-e].transpose(2, 1, 0)

    def pressure(self, k, j, i):
        t = self._t
        return -sum(self._field(t[a, a])[k, j, i] for a in range(3)) / 3.0

    def field(self, name):
        return self._field({"vx": self._v[0], "vy": self._v[1], "vz": self._v[2]}[name])

    def run(self, sources, receivers, nt):
        """``sources``: ``(Source3D, escala)`` de ``ElasticSolver3D.sources``;
        ``receivers``: ``{nombre: Receiver3D}``."""
        traces = {k: np.zeros((r.n_channels, nt)) for k, r in receivers.items()}
        dt = np.float32(self.dt)
        for n in range(nt):
            self._op_v.apply(time_m=n, time_M=n, dt=dt)
            self._buf = (n + 1) % 2
            for src, scale in sources:
                if src.kind != "pressure":
                    inc = src.signals[src.channel, n] * scale
                    np.add.at(self.field("v" + src.kind[-1]), (src.k, src.j, src.i), inc)
            self._op_t.apply(time_m=n, time_M=n, dt=dt)
            for src, scale in sources:
                if src.kind == "pressure":
                    for a in range(3):
                        np.subtract.at(self._field(self._t[a, a]), (src.k, src.j, src.i),
                                       src.signals[src.channel, n] * scale)
            for name, r in receivers.items():
                idx = (r.k, r.j, r.i)
                vals = self.pressure(*idx) if r.quantity == "p" else self.field(r.quantity)[idx]
                sums = np.bincount(r.channel, weights=vals, minlength=r.n_channels)
                traces[name][:, n] = sums / np.maximum(np.bincount(r.channel, minlength=r.n_channels), 1)
        return traces


def cell(n):
    return np.array([n], dtype=int)


def stored_name(case, run, receiver):
    """Nombre de una traza en ``devito.npz`` (sin barras, que son separadores de ruta dentro del zip)."""
    return f"{case}|{run}|{receiver.replace('/', '~')}"


def case_solid():
    """Fuerza puntual en z en el centro de un bloque de cortical isótropa; receptores en distintos azimuts."""
    n = 80
    grid = Grid3D(n, n, n, DX)
    c = n // 2
    med = medium(grid.shape, *BONE)
    # (k, j, i) de los receptores a ~5.5 mm del centro, fuera de la capa absorbente (que empieza a 28 celdas):
    # sobre los ejes z, x e y y en la diagonal
    d = 18
    spots = {"eje z": (c + d, c, c), "eje x": (c, c, c + d), "eje y": (c, c + d, c),
             "diagonal": (c + 10, c + 10, c + 10)}
    return grid, med, {"kind": "force_z", "at": (c, c, c)}, spots, ("vx", "vy", "vz"), 14e-6


def case_interface():
    """Fuente de presión en agua a 6 mm de un semiespacio de cortical isótropa; receptores en el agua y en el sólido."""
    grid = Grid3D(96, 96, 80, DX)
    ks = np.arange(grid.nz)[:, None, None]
    solid = np.broadcast_to(ks >= 36, grid.shape)
    rho, cp, cs = (np.where(solid, a, b) for a, b in zip(BONE, WATER))
    med = medium(grid.shape, rho, cp, cs)
    c = 48
    spots = {"agua, cerca": (24, c, c + 16), "agua, lejos": (18, c, c + 26), "sólido, bajo la fuente": (52, c, c),
             "sólido, oblicuo": (50, c, c + 20), "sólido, lejos": (58, c + 10, c + 24)}
    return grid, med, {"kind": "pressure", "at": (16, c, c)}, spots, ("p", "vz"), 14e-6


def run_wavesim(case, npml=12):
    """Las dos variantes de wavesim (con y sin la corrección de interfaz): trazas, tiempos y el solver de la última."""
    grid, med, src, spots, quantities, duration = case
    # la presión -(sxx+syy+szz)/3 sólo es la presión acústica en un fluido
    recs = {f"{label} / {q}": Receiver3D(cell(rk), cell(rj), cell(ri), np.zeros(1, int), 1, q)
            for label, (rk, rj, ri) in spots.items() for q in quantities if q != "p" or label.startswith("agua")}
    runs, elapsed = {}, {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for name, kw in {"wavesim": {}, "wavesim sin corrección": {"interface_correction": False}}.items():
            s = solver(grid, med, npml=npml, **kw)
            nt = int(duration / s.dt)
            k, j, i = (cell(a) for a in src["at"])
            s.add_source(Source3D(k, j, i, np.zeros(1, int), gaussian_pulse(s.time_axis(nt), F0)[None, :], src["kind"]))
            for key, r in recs.items():
                s.add_receiver(key, r)
            t0 = time.time()
            runs[name] = {key: v[0] for key, v in s.run(nt).traces.items()}
            elapsed[name] = time.time() - t0
    return runs, elapsed, recs, s, nt


def run_devito(case, recs, s, nt, orders, npml=12):
    """Devito con el medio, el ``dt`` y las fuentes de ``s`` (el solver de wavesim ya preparado)."""
    grid, med = case[:2]
    rho, cp, cs = (np.asarray(a) for a in (med.rho, med.cp, med.cs))
    runs, elapsed = {}, {}
    for order in orders:
        t0 = time.time()
        dev = DevitoElastic3D(rho, cp, cs, grid.dx, s.dt, space_order=order, npml=npml)
        runs[f"Devito orden {order}"] = {key: v[0] for key, v in dev.run(s.sources, recs, nt).items()}
        elapsed[f"Devito orden {order}"] = time.time() - t0
    return runs, elapsed


#: Pares que se comparan: (a, b) da la diferencia máxima entre las trazas de a y de b
PAIRS = (("wavesim sin corrección", "Devito orden 4"), ("wavesim", "Devito orden 4"),
         ("Devito orden 4", "Devito orden 8"), ("wavesim", "Devito orden 8"))


def differences(a, b, ref):
    """Diferencia máxima entre las trazas ``a`` y ``b`` de cada receptor, en % del mayor máximo de ``ref`` en su punto.

    Las componentes que valen casi cero por simetría tienen un máximo diminuto; con su propio máximo como
    denominador cualquier diferencia pequeña parecería grande. Se agrupan por punto y por magnitud (presión o
    velocidad)."""

    def family(key):
        spot, q = key.split(" / ")
        return spot, q == "p"

    scale = {}
    for key, trace in ref.items():
        scale[family(key)] = max(scale.get(family(key), 0.0), np.abs(trace).max())
    return {key: 100 * np.abs(a[key] - b[key]).max() / scale[family(key)] for key in ref}


def report(runs, elapsed, reference="Devito orden 8"):
    """Tabla de ``differences`` de cada par de ``PAIRS``, con ``reference`` de denominador."""
    ref = runs[reference]
    pairs = [(a, b) for a, b in PAIRS if a in runs and b in runs]
    diff = {(a, b): differences(runs[a], runs[b], ref) for a, b in pairs}
    rows = [(key, f"{np.abs(trace).max():.3g}", *(f"{diff[p][key]:.2f} %" for p in pairs))
            for key, trace in ref.items()]
    table(("receptor", f"máx. de {reference}", *(f"{a} − {b}" for a, b in pairs)), rows)
    print("Tiempos: " + ", ".join(f"{n} {t:.0f} s" for n, t in elapsed.items()) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--caso", choices=("solido", "interfaz", "todos"), default="todos")
    parser.add_argument("--orden", type=int, nargs="+", default=[4, 8])
    parser.add_argument("--guardar", action="store_true", help=f"guarda las trazas de Devito en {DATA}")
    args = parser.parse_args()
    saved = {}
    cases = {"solido": ("Fuerza puntual en un sólido homogéneo", case_solid),
             "interfaz": ("Fuente de presión en agua sobre un semiespacio sólido", case_interface)}
    for key, (title, build) in cases.items():
        if args.caso in (key, "todos"):
            print(f"## {title}\n")
            case = build()
            runs, elapsed, recs, s, nt = run_wavesim(case)
            dev_runs, dev_elapsed = run_devito(case, recs, s, nt, args.orden)
            runs.update(dev_runs)
            elapsed.update(dev_elapsed)
            report(runs, elapsed, f"Devito orden {max(args.orden)}")
            if args.guardar:
                # una entrada por traza de Devito; las claves llevan el caso y el orden
                DATA.mkdir(parents=True, exist_ok=True)
                saved.update({stored_name(key, name, label): np.float32(trace) for name, run in dev_runs.items()
                              for label, trace in run.items()})
                saved[f"{key}|dt"] = s.dt
    if args.guardar:
        np.savez_compressed(DATA / "devito.npz", **saved)
        print("Guardado:", DATA / "devito.npz")
