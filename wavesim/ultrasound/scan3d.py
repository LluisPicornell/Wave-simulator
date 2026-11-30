"""Ecografía 3D completa: simulación con ``ElasticSolver3D`` + reconstrucción, en una llamada.

``simulate_scan_3d`` es el equivalente 3D de ``scan.simulate_scan`` (onda
plana, focalizada línea a línea o STA, una simulación por emisión) con una
sonda lineal con lente (``LinearArray3D``) o matricial (``MatrixArray``), y
``simulate_bmode_3d`` el de ``scan.simulate_bmode`` (ondas planas). La imagen es
un plano B (``image="bplane"``, en ``y = y_plane``, con los ejes del 2D), un
plano de elevación (``"eplane"``, en ``x = x_plane``) o un volumen
(``"volume"``). Mismo borrado del pulso emitido, misma duración, mismo TGC y
mismos ejes que el 2D: con un medio extruido y una sonda lineal sin lente que
ocupa toda la malla en y, el plano B coincide con el de ``simulate_bmode``
(con el mismo ``dt``).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..phantoms.limb3d import Phantom3D
from .beamforming import BModeImage
from .beamforming3d import BModeVolume, Transmit3D, apply_tgc, das_3d
from .elastic3d import ElasticMedium3D, ElasticSolver3D, elastic_medium_3d
from .transducer import LinearArray
from .transducer3d import LinearArray3D, MatrixArray

SCAN_MODES_3D = ("plane", "focused", "sta")
IMAGE_KINDS = ("bplane", "eplane", "volume")


@dataclass
class UltrasoundScan3D:
    image: BModeImage | BModeVolume
    probe: LinearArray3D | MatrixArray
    transmits: list[Transmit3D]
    t: np.ndarray
    rf: list[np.ndarray]
    elapsed_s: float = 0.0  # tiempo de las simulaciones FDTD
    nt: int = 0
    dt: float = 0.0
    cells: int = 0
    memory_bytes: int = 0  # memoria del solver (``ElasticSolver3D.memory_bytes``), sin el pico de construcción
    pml_ratio: float = 0.0
    coherence: np.ndarray | None = None
    snapshots: list[np.ndarray] = field(default_factory=list)
    recorded: dict[str, np.ndarray] = field(default_factory=dict)  # trazas de ``record`` (primera emisión)


def default_probe_3d(phantom: Phantom3D, f0: float, kind: str = "linear", npml: int = 10, c0: float = 1540.0,
                     fill: float = 0.85, elevation_focus: float | None = None,
                     height: float | None = None) -> LinearArray3D | MatrixArray:
    """Sonda que ocupa ``fill`` del ancho útil (fuera de la CPML), con paso λ/2, bajo la capa absorbente.

    ``kind="linear"``: ``LinearArray3D`` con elementos de altura ``height``
    (por defecto 10 λ o el ancho útil en y si es menor) y lente de elevación de
    focal ``elevation_focus`` (por defecto, la mitad de la profundidad útil).
    ``kind="matrix"``: ``MatrixArray`` cuadrada que cubre ``fill`` del menor de
    los dos anchos útiles.
    """
    g = phantom.grid
    pitch = c0 / f0 / 2.0
    margin = (npml + 3) * g.dx
    ux, uy = g.nx * g.dx - 2 * margin, g.ny * g.dx - 2 * margin
    z = g.z0 + margin
    xc = g.x0 + (g.nx - 1) * g.dx / 2
    yc = g.y0 + (g.ny - 1) * g.dx / 2
    if kind == "linear":
        n = max(int(fill * ux / pitch), 8)
        arr = LinearArray(n_elements=n, pitch=pitch, z=z, x_center=xc, f0=f0)
        h = height if height is not None else min(10 * c0 / f0, fill * uy)
        depth = g.z0 + g.nz * g.dx - margin - z
        focus = elevation_focus if elevation_focus is not None else 0.5 * depth
        return LinearArray3D(arr, height=h, y_center=yc, elevation_focus=focus, c_lens=c0)
    if kind == "matrix":
        n = max(int(fill * min(ux, uy) / pitch), 4)
        return MatrixArray(nx_el=n, ny_el=n, pitch=pitch, z=z, x_center=xc, y_center=yc, f0=f0)
    raise ValueError(f"Tipo de sonda desconocido {kind!r} (use 'linear' o 'matrix')")


def _image_points(probe, image: str, max_depth: float, pixel: float, y_plane: float | None, x_plane: float | None,
                  y_extent: float | None):
    """Ejes y puntos de la imagen: en el plano B los mismos ejes que ``scan._image_axes`` del 2D."""
    pos = probe.positions
    x_img = np.arange(pos[:, 0].min(), pos[:, 0].max() + pixel / 2, pixel)
    z_img = np.arange(probe.z + 0.5e-3, max_depth, pixel)
    yc = float(pos[:, 1].mean())
    if probe.beamforms_elevation:
        y_img = np.arange(pos[:, 1].min(), pos[:, 1].max() + pixel / 2, pixel)
    else:
        half = (y_extent or 2.0 * (probe.height or 4e-3)) / 2
        y_img = yc + np.arange(-half, half + pixel / 2, pixel)
    if image == "bplane":
        y0 = yc if y_plane is None else y_plane
        Z, X = np.meshgrid(z_img, x_img, indexing="ij")
        return (x_img, np.array([y0]), z_img), (X, np.full_like(X, y0), Z)
    if image == "eplane":
        x0 = float(pos[:, 0].mean()) if x_plane is None else x_plane
        Z, Y = np.meshgrid(z_img, y_img, indexing="ij")
        return (np.array([x0]), y_img, z_img), (np.full_like(Y, x0), Y, Z)
    Z, Y, X = np.meshgrid(z_img, y_img, x_img, indexing="ij")
    return (x_img, y_img, z_img), (X, Y, Z)


def simulate_scan_3d(
    phantom: Phantom3D,
    f0: float = 2e6,
    mode: str = "plane",
    probe: LinearArray3D | MatrixArray | None = None,
    angles: tuple = ((0.0, 0.0),),
    focus_depth: float | None = None,
    tx_f_number: float = 2.0,
    tx_window: str = "hann",
    line_step: int = 2,
    focus_lines: np.ndarray | None = None,
    sta_step: int = 1,
    sta_elements: np.ndarray | None = None,
    image: str = "bplane",
    y_plane: float | None = None,
    x_plane: float | None = None,
    y_extent: float | None = None,
    c0: float = 1540.0,
    max_depth: float | None = None,
    npml: int | tuple[int, int, int] = 10,
    n_mechanisms: int = 2,
    pixel: float | None = None,
    tgc_db_per_cm: float | None = None,
    anisotropic_bone: bool = False,
    f_number: float = 1.5,
    rx_window: str = "hann",
    tx_apodization: np.ndarray | None = None,
    coherence: bool = False,
    medium: ElasticMedium3D | None = None,
    dt: float | None = None,
    pml_ratio: float | None = None,
    snapshot_every: int | None = None,
    snapshot_plane: tuple[str, int] | None = None,
    record: dict | None = None,
    progress: bool = False,
) -> UltrasoundScan3D:
    """Simula una ecografía 3D con la secuencia ``mode`` y reconstruye el plano o volumen ``image``.

    - ``mode="plane"``: una onda plana por ángulo de ``angles``, pares
      ``(azimut, elevación)`` en grados (o sólo el azimut), compuestas
      coherentemente. Con una sonda lineal la elevación no se puede dirigir.
    - ``"focused"``: foco fijo a ``focus_depth`` con apertura ``tx_f_number``,
      una emisión cada ``line_step`` elementos a lo largo de x (en el plano
      ``y_plane``; o en las x de ``focus_lines``); cada punto se reconstruye
      con la línea más cercana. Con la matricial sólo se barre el azimut en ese
      plano.
    - ``"sta"``: un elemento cada ``sta_step`` (o los de ``sta_elements``) emite y todos reciben.

    ``image``: ``"bplane"`` (x-z en ``y_plane``, por defecto el centro de la
    sonda), ``"eplane"`` (y-z en ``x_plane``) o ``"volume"`` (x, y, z; con la
    lineal, ``y_extent`` metros en y alrededor de la sonda). ``coherence``:
    también el factor de coherencia (``UltrasoundScan3D.coherence``; la imagen
    sigue siendo el DAS). ``record``: receptores ``Receiver3D`` adicionales
    (nombre → receptor) cuyas trazas de la primera emisión se guardan en
    ``UltrasoundScan3D.recorded``. ``medium`` sustituye al medio del fantoma (que sólo
    aporta la malla); ``dt`` impone el paso de tiempo (p. ej. el de un 2D con el
    que se compara); ``pml_ratio`` es el de ``ElasticSolver3D``.
    """
    if mode not in SCAN_MODES_3D:
        raise ValueError(f"Modo desconocido: {mode!r} (opciones: {', '.join(SCAN_MODES_3D)})")
    if image not in IMAGE_KINDS:
        raise ValueError(f"Imagen desconocida: {image!r} (opciones: {', '.join(IMAGE_KINDS)})")
    g = phantom.grid
    nz_pml = npml if np.isscalar(npml) else npml[0]
    probe = probe or default_probe_3d(phantom, f0, "linear", int(nz_pml), c0)
    bottom = g.z0 + g.nz * g.dx - (nz_pml + 3) * g.dx
    max_depth = min(max_depth or bottom, bottom)
    if tgc_db_per_cm is None:
        tgc_db_per_cm = 0.5 * f0 / 1e6
    if medium is None:
        medium = elastic_medium_3d(phantom, f0, n_mechanisms, True, anisotropic_bone)
    px = pixel or c0 / f0 / 4.0
    axes, (X, Y, Z) = _image_points(probe, image, max_depth, px, y_plane, x_plane, y_extent)
    pos = probe.positions
    n_el = probe.n_elements
    depth = max_depth - probe.z

    plan = []  # (emisión, retardos, apodización, instante hasta el que se borra cada elemento)
    if mode == "plane":
        for ang in angles:
            az, el = (float(ang), 0.0) if np.isscalar(ang) else (float(ang[0]), float(ang[1]))
            delays = probe.plane_wave_delays(az, el, c0)
            plan.append((Transmit3D("plane", az, el), delays, tx_apodization, delays))
    elif mode == "focused":
        zf = focus_depth if focus_depth is not None else probe.z + 0.5 * depth
        yf = float(pos[:, 1].mean()) if y_plane is None else y_plane
        xs_line = (np.unique(pos[:, 0])[::max(line_step, 1)] if focus_lines is None
                   else np.sort(np.asarray(focus_lines, float)))
        edges = np.concatenate([[-np.inf], 0.5 * (xs_line[1:] + xs_line[:-1]), [np.inf]])
        for k, xl in enumerate(xs_line):
            delays, apod = probe.focused_subaperture((xl, yf, zf), tx_f_number, c0, tx_window)
            if tx_apodization is not None:
                apod = apod * tx_apodization
            active = apod > 0
            t_focus = float(np.linalg.norm(pos[active] - (xl, yf, zf), axis=1).max() / c0)
            mask = (X >= edges[k]) & (X < edges[k + 1])
            plan.append((Transmit3D("focused", focus=(xl, yf, zf), t_focus=t_focus, pixel_mask=mask), delays, apod,
                         np.full(n_el, delays[active].max())))
    else:
        for s in (range(0, n_el, max(sta_step, 1)) if sta_elements is None else sta_elements):
            plan.append((Transmit3D("element", element=s), np.zeros(n_el), np.eye(n_el)[s],
                         np.linalg.norm(pos - pos[s], axis=1) / c0))

    max_delay = max(float(p[1].max()) for p in plan)
    if mode == "plane":  # ida hasta max_depth y vuelta al elemento más lejano (como en 2D)
        t_end = probe.pulse_peak_time + max_delay + (depth + np.hypot(depth, probe.aperture)) / 1400.0
    else:
        t_end = (probe.pulse_peak_time + probe.pulse_length + max_delay
                 + 2.0 * depth * np.sqrt(1.0 + 0.25 / f_number**2) / 1400.0)

    rf_list, transmits, snaps = [], [], []
    blank = probe.pulse_peak_time + 0.6 * probe.pulse_length
    t_sim, nt, mem, ratio = 0.0, 0, 0, 0.0
    t = None
    for k, (tx, delays, apod, blank_delay) in enumerate(plan):
        solver = ElasticSolver3D(phantom, f0, npml=npml, n_mechanisms=n_mechanisms, anisotropic_bone=anisotropic_bone,
                                 medium=medium, dt=dt, pml_ratio=pml_ratio)
        nt = int(np.ceil(t_end / solver.dt))
        t = solver.time_axis(nt)
        solver.add_source(probe.transmit_source(g, t, delays, apod))
        solver.add_receiver("rf", probe.receiver(g))
        for name, rec in (record or {}).items() if k == 0 else ():
            solver.add_receiver(name, rec)
        if progress:
            print(f"Emisión {k + 1}/{len(plan)} ({tx.kind}): {nt} pasos, malla {g.nx}×{g.ny}×{g.nz} "
                  f"({g.size / 1e6:.2f} Mceldas)", flush=True)
        res = solver.run(nt, snapshot_every=snapshot_every if k == 0 else None, snapshot_plane=snapshot_plane,
                         progress=progress)
        t_sim += res.elapsed_s
        mem = max(mem, sum(solver.memory_bytes().values()))
        ratio = solver.pml_ratio
        if k == 0:
            snaps = res.snapshots
            recorded = {name: res.traces[name] for name in (record or {})}
        rf = probe.element_rf(res.traces["rf"], solver.dt)
        rf[t[None, :] < (blank_delay[:, None] + blank + probe.tx_offset)] = 0.0
        rf_list.append(rf)
        transmits.append(tx)
        dt_used = solver.dt
        del solver, res

    iq, cf = das_3d(rf_list, transmits, t, probe, X, Y, Z, c0, f_number, rx_window, coherence)
    env = apply_tgc(np.abs(iq), Z, probe.z, tgc_db_per_cm)
    x_img, y_img, z_img = axes
    if image == "bplane":
        img = BModeImage(env, x_img, z_img, 50.0, iq)
    elif image == "eplane":
        img = BModeImage(env, y_img, z_img, 50.0, iq)
    else:
        img = BModeVolume(env, x_img, y_img, z_img, 50.0, iq, cf)
    return UltrasoundScan3D(img, probe, transmits, t, rf_list, t_sim, nt, dt_used, g.size, mem, ratio, cf, snaps,
                            recorded)


def simulate_bmode_3d(phantom: Phantom3D, f0: float = 2e6, probe: LinearArray3D | MatrixArray | None = None,
                      angles: tuple = ((0.0, 0.0),), image: str = "bplane", **options) -> UltrasoundScan3D:
    """Ecografía 3D de onda plana (equivalente de ``scan.simulate_bmode``); ``options`` van a ``simulate_scan_3d``."""
    return simulate_scan_3d(phantom, f0, "plane", probe, angles, image=image, **options)
