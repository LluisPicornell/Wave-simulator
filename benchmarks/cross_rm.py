"""Comparación cruzada de la resonancia con MRzeroCore (señal de la secuencia entera) y Sycomore (pulsos con forma).

Uso (desde la raíz; cada programa en un entorno aparte, nunca en ``pyproject.toml``):

    pip install MRzeroCore          # pide PyTorch; basta la versión para CPU
    PYTHONPATH=$(pwd) python benchmarks/cross_rm.py --save mrzero      # ~1 min
    PYTHONPATH=$(pwd) python benchmarks/cross_rm.py --leg              # lo mismo con la pierna, sin guardar
    conda install -c conda-forge sycomore
    PYTHONPATH=$(pwd) python benchmarks/cross_rm.py --save sycomore    # segundos

Sin ``--save`` ni ``--leg`` compara wavesim con lo guardado en ``benchmarks/data/cross_rm/``, que es lo que usa
``tests/test_cross_rm.py``. Las tablas están en ``docs/validacion/cruzada_rm.md``.

MRzeroCore (Endres et al., Magn. Reson. Med. 2024) calcula la señal con grafos de distribución de fase y PyTorch.
Recibe los mismos isocromatos y la misma lista de pulsos, gradientes y tiempos. Todo lo demás es código suyo: giros,
relajación, desfase, estado estacionario y suma de la señal.

Convenciones (comprobadas, no supuestas):
- MRzeroCore precesa como ``exp(-i w t)``, igual que wavesim, pero gira al revés alrededor del pulso: a la fase de cada
  uno se le suma π. Sycomore lo hace todo al revés y da la magnetización conjugada;
- MRzeroCore no tiene destrucción ideal de la coherencia. En cada ``Spoil`` se pone un gradiente en y de un área al
  azar en un margen muy ancho (si es estrecho, varias se cancelan de vez en cuando y reenfocan un eco);
- parte del equilibrio, así que lleva ciclos de preparación hasta el estado estacionario que wavesim da exacto.
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from wavesim.materials.mri import FAT_PEAKS
from wavesim.mri import noncartesian as nc
from wavesim.mri import spatial as sp
from wavesim.mri.sequences import SEQUENCES, Sequence, resolve
from wavesim.phantoms import cross_section_limb

DATA = Path(__file__).parent / "data" / "cross_rm"
B0 = 1.5
SIZE, FOV = 32, 0.12  # matriz y campo de visión (m)
GRE = Sequence("GRE", "GRE", tr=300.0, te=12.0, flip_deg=40.0)  # TR largo: con 30 ms harían falta 200 ciclos previos


@dataclass(frozen=True)
class Case:
    sequence: Sequence
    trajectory: str = "cartesian"
    dummies: int = 40


CASES = {
    "T1": Case(SEQUENCES["T1"]),
    "T2": Case(SEQUENCES["T2"], dummies=12),
    "STIR": Case(resolve("STIR", B0), dummies=12),
    "GRE": Case(GRE),
    "radial": Case(replace(GRE, te=0.05), "radial"),
    "espiral": Case(GRE, "spiral"),
}


def disc() -> sp.Isochromats:
    """Grasa, músculo, tendón y líquido en círculos, con B0 y bobina no uniformes; no usa las tablas de tejidos."""
    n, step = 96, FOV / 96
    q = (np.arange(n) - (n - 1) / 2) * step
    x, z = np.meshgrid(q, q)
    kind = np.full(x.shape, -1)
    kind[np.hypot(x, z) < 55e-3] = 0
    kind[np.hypot(x, z) < 48e-3] = 1
    kind[np.hypot(x - 12e-3, z + 8e-3) < 14e-3] = 2
    kind[np.hypot(x - 12e-3, z + 8e-3) < 9e-3] = 0
    kind[np.hypot(x + 20e-3, z - 15e-3) < 9e-3] = 3
    inside = kind >= 0
    kind, x, z = kind[inside], x[inside], z[inside]
    m0, t1, t2, t2p, shift = np.array([  # PD, T1, T2 y T2' (s), desplazamiento químico (Hz)
        (0.95, 0.29, 0.085, 0.05, -217.0), (0.80, 1.0, 0.05, 0.06, 0.0),
        (0.20, 0.60, 0.010, 0.02, 0.0), (1.00, 3.5, 1.2, 0.4, 0.0)]).T
    hz = 30 * (x / 0.05) ** 2 - 20 * z / 0.05 + shift[kind]
    coil = np.exp(-((x + 0.06) ** 2 + (z + 0.05) ** 2) / (2 * 0.09**2) + 1j * (8 * x - 5 * z))
    return sp.Isochromats(x, z, m0[kind], t1[kind], t2[kind], 1 / t2p[kind], 2 * np.pi * hz, coil=coil)


def leg() -> sp.Isochromats:
    """La pierna de wavesim con los seis picos de la grasa, B0 cruzando el hueso, bobina de superficie y T2'."""
    phantom = cross_section_limb("pierna", dx=1e-3)
    physics = sp.BlochPhysics(fat_model="multipeak", b0_direction="z")
    coil = sp.SurfaceCoil((0.0, -50e-3), 50e-3).sensitivity(*phantom.grid.meshgrid())
    return sp.phantom_isochromats(phantom, B0, chemical_shift=True, fat_peaks=FAT_PEAKS["multipeak"],
                                  field_hz=sp.field_map_hz(phantom, B0, physics), coil=coil)


# --------------------------------------------------------------------------
# wavesim
# --------------------------------------------------------------------------
def path_of(case: Case) -> nc.Trajectory:
    voxel = FOV / SIZE
    if case.trajectory == "spiral":
        return nc.spiral_trajectory(FOV, voxel, 4)
    return nc.plan("radial", case.sequence, B0, FOV, voxel, 1000.0, 12)[0]


def cartesian(case: Case) -> sp.CartesianSequence:
    return sp.cartesian_sequence(case.sequence, B0, (SIZE, SIZE), (FOV, FOV), 260.0)


def wavesim_signal(iso: sp.Isochromats, case: Case) -> np.ndarray:
    if case.trajectory == "cartesian":
        return sp.acquire(iso, cartesian(case))
    return nc.acquire(iso, case.sequence, B0, path_of(case))


def error(a: np.ndarray, ref: np.ndarray) -> tuple[float, float]:
    """Diferencia cuadrática media relativa y diferencia máxima entre el máximo."""
    return float(np.linalg.norm(a - ref) / np.linalg.norm(ref)), float(np.abs(a - ref).max() / np.abs(ref).max())


# --------------------------------------------------------------------------
# MRzeroCore
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Reading:
    """Lectura con el movimiento ``(n, 2)`` en el espacio k (rad/m) después de cada muestra."""

    dwell: float
    moves: np.ndarray


def cycles(case: Case) -> list[list]:
    """Los eventos de cada TR, con la lectura como ``Reading``."""
    if case.trajectory == "cartesian":
        seq = cartesian(case)
        move = np.array([[seq.adc.gx, seq.adc.gz]]) * sp.GAMMA * seq.adc.dwell
        reading = Reading(seq.adc.dwell, np.repeat(move, seq.adc.n, axis=0))
        return [[reading if isinstance(e, sp.ADC) else e for e in seq.events(line)] for line in range(SIZE)]
    path, seq = path_of(case), case.sequence
    pre, gap, before = sp.preparation(seq, B0)
    n = path.kx.shape[1]
    rest = seq.tr * 1e-3 - (before + seq.te * 1e-3 + (n - path.echo) * path.dwell)
    out = []
    for kx, kz in zip(path.kx, path.kz):
        start = sp.Free(gap - path.echo * path.dwell, kx[0] / sp.GAMMA, kz[0] / sp.GAMMA)
        moves = np.stack([np.diff(kx, append=kx[-1]), np.diff(kz, append=kz[-1])], axis=1)
        out.append([*pre, start, Reading(path.dwell, moves), sp.Spoil(), sp.Free(rest)])
    return out


def mrzero_signal(iso: sp.Isochromats, trs: list[list], dummies: int = 0) -> np.ndarray:
    """La señal de MRzeroCore, ``(TR, muestras)``, sin la de los ``dummies`` primeros ciclos."""
    import MRzeroCore as mr0
    import torch

    rng = np.random.default_rng(0)
    pulses = []  # (pulso, duración, movimiento en k y si se lee al acabar, de cada intervalo que le sigue)
    for event in (e for tr in [trs[0]] * dummies + trs for e in tr):
        if isinstance(event, sp.RF):
            pulses.append((event, [], [], []))
            continue
        _, times, moves, reads = pulses[-1]
        if isinstance(event, Reading):
            reads[-1] = 1  # la primera muestra se toma al empezar la lectura
            times += [event.dwell] * len(event.moves)
            moves += [(kx, 0.0, kz) for kx, kz in event.moves]
            reads += [1] * (len(event.moves) - 1) + [0]
        elif isinstance(event, sp.Spoil):
            times.append(0.0)
            moves.append((0.0, 2 * np.pi * rng.uniform(1e2, 1e5), 0.0))
            reads.append(0)
        else:
            times.append(event.duration)
            moves.append((event.area_x * sp.GAMMA, 0.0, event.area_z * sp.GAMMA))
            reads.append(0)

    seq = mr0.Sequence(normalized_grads=False)
    for rf, times, moves, reads in pulses:
        rep = seq.new_rep(len(times))
        rep.pulse.usage = mr0.PulseUsage.EXCIT
        rep.pulse.angle, rep.pulse.phase = torch.tensor(rf.flip), torch.tensor(rf.phase + np.pi)
        rep.event_time[:] = torch.tensor(times)
        rep.gradm[:] = torch.tensor(np.array(moves) / (2 * np.pi))
        rep.adc_usage[:] = torch.tensor(reads)

    sign = np.where(iso.m0 < 0, -1.0, 1.0)  # los pesos de una mezcla porosa pueden ser negativos, y su PD no
    with np.errstate(divide="ignore"):
        t2p = np.minimum(1 / iso.r2p, 1e9)
    # Voxeles sin tamaño en el corte y de 1 m en y: sólo los desfasa el gradiente de destrucción
    data = mr0.CustomVoxelPhantom(
        pos=np.stack([iso.x, 0 * iso.x, iso.z], axis=1).tolist(), PD=np.abs(iso.m0).tolist(), T1=iso.t1.tolist(),
        T2=iso.t2.tolist(), T2dash=t2p.tolist(), D=0.0, B0=(iso.dw / (2 * np.pi)).tolist(), B1=iso.b1.tolist(),
        voxel_size=[1e-9, 1.0, 1e-9], voxel_shape="exact_sinc").build()
    data.coil_sens = torch.tensor((iso.coil * sign)[None], dtype=torch.cfloat)
    data.nyquist = torch.tensor([np.inf, 0.5, np.inf])
    graph = mr0.compute_graph(seq, data, 2000, 1e-6)
    signal = mr0.execute_graph(graph, seq, data, 1e-6, 1e-6, print_progress=False)[:, 0].numpy()
    return signal.reshape(dummies + len(trs), -1)[dummies:]


# --------------------------------------------------------------------------
# Sycomore: un pulso con forma
# --------------------------------------------------------------------------
PULSE = dict(flip=np.pi / 2, duration=3e-3, n=300, gradient=10e-3, t1=1.0, t2=0.05)
POSITION = np.linspace(-10e-3, 10e-3, 161)  # a lo largo del gradiente (m)
OFFSET = 100.0  # Hz


def envelope() -> np.ndarray:
    """Sinc de dos lóbulos por lado con ventana de Hamming."""
    t = (np.arange(PULSE["n"]) + 0.5) / PULSE["n"] - 0.5
    return np.sinc(4 * t) * (0.54 + 0.46 * np.cos(2 * np.pi * t))


def wavesim_pulse() -> np.ndarray:
    """``(3, posiciones)``: Mx, My y Mz tras el pulso y el gradiente que lo reenfoca."""
    p = PULSE
    iso = sp.Isochromats(0 * POSITION, POSITION, 1.0, p["t1"], p["t2"], dw=2 * np.pi * OFFSET)
    events = [sp.RF(p["flip"], 0.0, p["duration"], envelope(), gz=p["gradient"]),
              sp.Free(1e-3, 0.0, -p["gradient"] * p["duration"] / 2)]
    state = sp.simulate(iso, events)[1]
    transverse = state.f.sum(0)
    return np.stack([transverse.real, transverse.imag, state.mz()])


def sycomore_pulse() -> np.ndarray:
    import sycomore
    from sycomore.units import Hz, T, m, rad, s

    p, shape = PULSE, envelope()
    where = np.array([[0 * m, 0 * m, z * m] for z in POSITION])
    model = sycomore.isochromat.Model(p["t1"] * s, p["t2"] * s, np.array([0.0, 0.0, 1.0]), where)
    dt = p["duration"] / p["n"]
    offset = OFFSET * Hz
    slope = np.array([0 * T / m, 0 * T / m, p["gradient"] * T / m])
    for flip in p["flip"] * shape / shape.sum():
        for operator in (model.build_time_interval(dt / 2 * s, offset, slope), model.build_pulse(flip * rad),
                         model.build_time_interval(dt / 2 * s, offset, slope)):
            model.apply(operator)
    back = np.array([0 * T / m, 0 * T / m, -p["gradient"] * p["duration"] / 2 / 1e-3 * T / m])
    model.apply(model.build_time_interval(1e-3 * s, offset, back))
    # Sycomore gira y precesa al revés que wavesim: es la magnetización conjugada
    return np.asarray(model.magnetization, dtype=float).T * [[1.0], [-1.0], [1.0]]


# --------------------------------------------------------------------------
def save_mrzero() -> None:
    iso, out = disc(), {}
    for name, case in CASES.items():
        t0 = time.time()
        out[name] = mrzero_signal(iso, cycles(case), case.dummies).astype(np.complex64)
        print(f"{name}: {time.time() - t0:.0f} s", flush=True)
    np.savez_compressed(DATA / "mrzero.npz", **out)


def show(iso: sp.Isochromats, reference) -> None:
    print("| caso | media cuadrática | máxima |\n|---|---|---|")
    for name, case in CASES.items():
        rms, worst = error(wavesim_signal(iso, case), reference(name, case))
        print(f"| {name} | {rms:.1e} | {worst:.1e} |", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--save", choices=["mrzero", "sycomore"], help="ejecuta el otro programa y guarda su resultado")
    ap.add_argument("--leg", action="store_true", help="compara con MRzeroCore en la pierna, sin guardar nada")
    args = ap.parse_args()
    DATA.mkdir(parents=True, exist_ok=True)
    if args.save == "mrzero":
        save_mrzero()
    elif args.save == "sycomore":
        np.save(DATA / "sycomore.npy", sycomore_pulse().astype(np.float32))
    elif args.leg:
        iso = leg()
        print(iso.n, "isocromatos")
        show(iso, lambda name, case: mrzero_signal(iso, cycles(case), case.dummies))
    else:
        saved = np.load(DATA / "mrzero.npz")
        show(disc(), lambda name, case: saved[name])
        print("pulso con forma:", error(wavesim_pulse(), np.load(DATA / "sycomore.npy")))


if __name__ == "__main__":
    main()
