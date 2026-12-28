"""Haz cónico: radiografías de un volumen 3D y TAC con detector plano (reconstrucción FDK).

Es la extensión a 3D de ``fanbeam`` con detector plano, con los mismos convenios. El conjunto fuente-detector gira
alrededor del eje de la extremidad (``axis``, ``"x"`` en ``leg_segment`` e ``"y"`` al extruir un corte transversal).
Con ``t`` la otra dirección lateral, para el ángulo ``theta`` el rayo central va en la dirección
``d = (sin θ, cos θ)`` en ``(t, z)``, las columnas del detector avanzan en ``n = (cos θ, -sin θ)`` y las filas, a lo
largo del eje. El isocentro es el centro de la malla.

Más allá de los extremos de la malla la extremidad continúa como su última rebanada. Un segmento cortado al aire daría
en las filas de los bordes una atenuación que ningún paciente tiene.

Reconstrucción de Feldkamp, Davis y Kress (J Opt Soc Am A 1:612, 1984): coseno, rampa a lo largo de cada fila y
retroproyección cónica con peso ``sid²/U²``. Es exacta en el plano central y en todo objeto que no cambie a lo largo
del eje. Fuera de ese plano una órbita circular no mide todo lo necesario: las caras perpendiculares al eje (una
fractura transversal, por ejemplo) pierden contraste al alejarse del centro. Es un límite de la medida, no del método.

Con ``scatter`` se añade la radiación dispersa (``cone_scatter``), que con haz cónico es mucho mayor que en abanico, y
``cbct_scan`` puede estimarla y quitarla. Con ``detector`` (``xray_detector.DetectorModel``) la imagen pasa por el
panel antes del ruido: su desenfoque, el tamaño del píxel y el ruido electrónico, en las dos direcciones.

``backend``: "numpy", "numba", "auto" (Numba si está) o "gpu" (``_opencl_cone``, pide ``wavesim[gpu]``).
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, replace

import numpy as np

from ..core.grid3d import Grid3D
from ..core.progress import Progress
from ..materials import xray as xd
from ..phantoms.limb3d import Phantom3D
from .cone_scatter import ConeScatter, scatter_images, segment_volume
from .fanbeam import FanGeometry, _filter_rows, parker_weights
from .projection import _resolve_backend
from .xray import CLINICAL_TUBE, XraySpectrum, basis_coefficients, transmission, tube_spectrum, water_linearize
from .xray_detector import DetectorModel, blur_signal

#: Orden de los ejes de un volumen ``(z, y, x)`` que lo deja como ``(z, t, eje)``; cada uno es su propio inverso.
_ORDER = {"x": (0, 1, 2), "y": (0, 2, 1)}


@dataclass(frozen=True)
class ConeGeometry:
    """Fuente puntual a ``sid`` del isocentro y detector plano a ``sdd`` de la fuente.

    ``n_u`` columnas y ``n_v`` filas (estas, a lo largo del eje de giro) de píxeles cuadrados de lado ``det_spacing``.
    """

    sid: float
    sdd: float
    n_u: int
    n_v: int
    det_spacing: float

    def __post_init__(self):
        if not 0 < self.sid < self.sdd:
            raise ValueError("Se exige 0 < sid < sdd")

    @classmethod
    def covering(cls, grid: Grid3D, sid: float = 0.4, sdd: float = 0.6, axis: str = "x",
                 oversample: float = 1.0) -> "ConeGeometry":
        """Geometría que ve toda la malla en cualquier ángulo; el píxel es la celda proyectada al detector."""
        nz, nt, na = np.array(grid.shape)[list(_order(axis))]
        radius = 0.5 * np.hypot(nt, nz) * grid.dx
        if radius >= sid:
            raise ValueError("La fuente debe estar fuera del cilindro que circunscribe a la malla")
        spacing = grid.dx * sdd / sid / oversample
        half_u = sdd * np.tan(np.arcsin(radius / sid))
        half_v = 0.5 * na * grid.dx * sdd / (sid - radius)  # la celda del borde vista desde lo más cerca
        return cls(sid, sdd, int(np.ceil(2 * half_u / spacing)) | 1, int(np.ceil(2 * half_v / spacing)) | 1, spacing)

    @property
    def u(self) -> np.ndarray:
        return (np.arange(self.n_u) - (self.n_u - 1) / 2) * self.det_spacing

    @property
    def v(self) -> np.ndarray:
        return (np.arange(self.n_v) - (self.n_v - 1) / 2) * self.det_spacing

    @property
    def central_fan(self) -> FanGeometry:
        """El abanico del plano central."""
        return FanGeometry(self.sid, self.sdd, self.n_u, self.det_spacing, curved=False)


@dataclass
class ConeProjections:
    """Radiografías ``(n_ángulos, n_v, n_u)``: ``line_integrals`` es ``-ln(I/I0)`` medido, con ruido.

    ``scatter``: la parte de ``I/I0`` que es radiación dispersa, sin ruido; ``None`` si no se pidió.
    """

    angles_deg: np.ndarray
    line_integrals: np.ndarray
    spectrum: XraySpectrum
    geometry: ConeGeometry
    axis: str
    scatter: np.ndarray | None = None


@dataclass
class CBCTImage:
    """Volumen reconstruido, en la malla y con los ejes ``(z, y, x)`` del fantoma."""

    mu: np.ndarray  # 1/m
    hu: np.ndarray
    projections: ConeProjections


def _order(axis: str) -> tuple[int, int, int]:
    if axis not in _ORDER:
        raise ValueError(f"eje de giro desconocido '{axis}' (use 'x' o 'y')")
    return _ORDER[axis]


def _blend(columns: np.ndarray, j: np.ndarray, i: np.ndarray) -> np.ndarray:
    """Columnas ``columns[j, i, :]`` en índices fraccionarios, con interpolación bilineal en ``(j, i)``."""
    j0, i0 = j.astype(int), i.astype(int)
    fj, fi = (j - j0)[:, None], (i - i0)[:, None]
    return ((1 - fj) * ((1 - fi) * columns[j0, i0] + fi * columns[j0, i0 + 1])
            + fj * ((1 - fi) * columns[j0 + 1, i0] + fi * columns[j0 + 1, i0 + 1]))


def _along(columns: np.ndarray, pos: np.ndarray) -> np.ndarray:
    """Interpola cada fila de ``columns`` en sus posiciones fraccionarias ``pos``."""
    k = np.minimum(pos.astype(int), columns.shape[1] - 2)
    f = pos - k
    return (1 - f) * np.take_along_axis(columns, k, 1) + f * np.take_along_axis(columns, k + 1, 1)


def cone_project(maps: np.ndarray, grid: Grid3D, geom: ConeGeometry, angles_deg, axis: str = "x",
                 step: float | None = None, backend: str = "auto") -> np.ndarray:
    """Integrales de línea de uno o varios volúmenes: ``(n_mapas, n_ángulos, n_v, n_u)``.

    Muestreo trilineal, con el paso ``step`` medido en el plano de giro. Los rayos de una misma columna del detector
    pasan por los mismos puntos de ese plano y sólo cambian de altura: se interpola en el plano una vez para todos.
    """
    return np.stack(list(_views(maps, grid, geom, angles_deg, axis, step, backend)), axis=1)


def _views(maps: np.ndarray, grid: Grid3D, geom: ConeGeometry, angles_deg, axis: str, step: float | None,
           backend: str) -> Iterator[np.ndarray]:
    """Las proyecciones de ``cone_project`` de una en una, ``(n_mapas, n_v, n_u)``: todas a la vez pueden no caber."""
    maps = maps if maps.ndim == 4 else maps[None]
    order = _order(axis)
    # Borde de una celda: ceros alrededor y, a lo largo del eje, la última rebanada repetida
    padded = [np.pad(np.pad(m.transpose(order), ((1, 1), (1, 1), (0, 0))), ((0, 0), (0, 0), (1, 1)), "edge")
              for m in maps]
    padded = np.ascontiguousarray(np.stack(padded))
    nz, nt, na = (n - 2 for n in padded.shape[1:])
    step = step or grid.dx / 1.5
    radius = 0.5 * np.hypot(nt, nz) * grid.dx
    n = int(np.ceil(2 * radius / step)) + 1
    gamma = np.arctan(geom.u / geom.sdd)
    first = geom.sid * np.cos(gamma) - radius  # de la fuente a la primera muestra, en el plano
    slope = np.cos(gamma)[:, None] * geom.v / geom.sdd  # subida por unidad de recorrido en el plano
    length = step * np.sqrt(1 + slope**2)
    backend = "gpu" if backend == "gpu" else _resolve_backend(backend)
    if backend == "gpu":
        from ._opencl_cone import Projector

        projector = Projector(padded, geom.n_u, geom.n_v)
    for th in np.radians(np.atleast_1d(np.asarray(angles_deg, float))):
        # Rayo de la columna u en el plano, en celdas y con el borde ya sumado: posición inicial y avance
        dt, dz = np.sin(th + gamma), np.cos(th + gamma)
        t0 = (first * dt - geom.sid * np.sin(th)) / grid.dx + (nt - 1) / 2 + 1
        z0 = (first * dz - geom.sid * np.cos(th)) / grid.dx + (nz - 1) / 2 + 1
        rise0, rise = first[:, None] * slope / grid.dx + (na - 1) / 2 + 1, slope * step / grid.dx
        dz, dt = dz * step / grid.dx, dt * step / grid.dx
        if backend == "gpu":
            yield projector(z0, t0, dz, dt, rise0, rise, length, n)
            continue
        if backend == "numba":
            from . import _numba_proj

            sums = _numba_proj.project_cone(padded, z0, t0, dz, dt, rise0, rise, n)
        else:
            sums = np.zeros((len(maps), geom.n_u, geom.n_v), padded.dtype)
            for u in range(geom.n_u):
                k = np.arange(n)
                j, i = z0[u] + k * dz[u], t0[u] + k * dt[u]
                ok = (j >= 0) & (j < nz + 1) & (i >= 0) & (i < nt + 1)
                if ok.any():
                    height = np.clip(rise0[u] + k[ok, None] * rise[u], 0, na + 1)
                    for m, volume in enumerate(padded):
                        sums[m, u] = _along(_blend(volume, j[ok], i[ok]), height).sum(axis=0)
        yield (sums * length).transpose(0, 2, 1).astype(padded.dtype)


def fdk(projections: np.ndarray, angles_deg, geom: ConeGeometry, grid: Grid3D, axis: str = "x",
        window: str = "shepp-logan", short_scan: bool = False, backend: str = "auto") -> np.ndarray:
    """Reconstrucción FDK de ``(n_ángulos, n_v, n_u)`` en ``grid``, con ejes ``(z, y, x)``.

    Ángulos uniformes en 360° o, con ``short_scan``, en ``geom.central_fan.short_scan_deg``. Los pesos de Parker son
    los del plano central, lo habitual; fuera de él son una aproximación.
    """
    angles = np.radians(np.asarray(angles_deg, float))
    weight = np.pi / angles.size
    parker = None
    if short_scan:
        parker = parker_weights(angles_deg, geom.central_fan)
        weight = angles[1] - angles[0]
    scale = geom.sid / geom.sdd  # todo se refiere al plano que pasa por el isocentro
    ds = geom.det_spacing * scale
    cosine = geom.sid / np.sqrt(geom.sid**2 + (geom.u * scale) ** 2 + (geom.v[:, None] * scale) ** 2)
    nz, nt, na = np.array(grid.shape)[list(_order(axis))]
    t, z, height = ((np.arange(m) - (m - 1) / 2) * grid.dx for m in (nt, nz, na))
    backend = "gpu" if backend == "gpu" else _resolve_backend(backend)
    if backend == "gpu":
        from ._opencl_cone import Backprojector

        card = Backprojector((nz, nt, na), geom.n_u, geom.n_v, grid.dx, geom.sid, ds)
    image = np.zeros((nz, nt, na), projections.dtype)
    for a, th in enumerate(angles):
        view = projections[a] * cosine
        if parker is not None:
            view = view * parker[a]
        view = _filter_rows(view, np.ones_like, ds, window)
        if backend == "gpu":
            card.add(view, th)
            continue
        view = np.ascontiguousarray(view.T.astype(image.dtype))
        if backend == "numba":
            from . import _numba_proj

            _numba_proj.backproject_cone(image, view, np.cos(th), np.sin(th), t, z, height, geom.sid, ds)
            continue
        tt, zz = np.meshgrid(t, z)
        magnify = (geom.sid / (geom.sid + tt * np.sin(th) + zz * np.cos(th))).ravel()
        col = (tt * np.cos(th) - zz * np.sin(th)).ravel() * magnify / ds + (geom.n_u - 1) / 2
        row = magnify[:, None] * height / ds + (geom.n_v - 1) / 2
        seen = (col >= 0) & (col <= geom.n_u - 1)
        col = np.clip(col, 0, geom.n_u - 1)
        k = np.minimum(col.astype(int), geom.n_u - 2)
        f = (col - k)[:, None]
        columns = (1 - f) * view[k] + f * view[k + 1]
        inside = seen[:, None] & (row >= 0) & (row <= geom.n_v - 1)
        values = _along(columns, np.clip(row, 0, geom.n_v - 1)) * magnify[:, None] ** 2
        image += np.where(inside, values, 0.0).reshape(image.shape)
    if backend == "gpu":
        image = card.result()
    return (image * weight).transpose(_order(axis))


def _through_panel(image: np.ndarray, spacing: float, detector: DetectorModel | None) -> np.ndarray:
    """Desenfoque del panel en las dos direcciones (las filas y las columnas llevan el mismo píxel)."""
    if detector is None:
        return image
    blurred = blur_signal(blur_signal(image, spacing, detector).T, spacing, detector).T
    # la MTF de la apertura cambia de signo, así que donde no llega casi nada puede dar valores negativos:
    # se deja el mínimo que distingue un panel de verdad, como el suelo de una cuenta del camino con ruido
    return np.maximum(blurred, 1e-6)


def acquire(phantom: Phantom3D, angles_deg, spectrum: XraySpectrum | None = None, photons: float | None = 1e4,
            geometry: ConeGeometry | None = None, axis: str | None = None,
            rng: np.random.Generator | None = None, backend: str = "auto", scatter: ConeScatter | None = None,
            progress: Progress = False, detector: DetectorModel | None = None) -> ConeProjections:
    """Radiografías de un volumen, una por ángulo. ``photons``: por píxel y vista sin objeto (None = sin ruido).

    ``scatter`` suma la radiación dispersa antes del ruido; ``progress`` cuenta su cálculo, que es lo que más tarda.
    ``detector`` (``DetectorModel``) desenfoca la imagen como el panel y le suma su ruido electrónico.
    """
    spectrum = spectrum or tube_spectrum(90.0, 2.5, **CLINICAL_TUBE)
    axis = axis or phantom.meta.get("bone_axis") or "x"
    geometry = geometry or ConeGeometry.covering(phantom.grid, axis=axis)
    rng = rng or np.random.default_rng(0)
    coef = {k: basis_coefficients(k, spectrum) for k in phantom.present_tissues()}
    maps = np.stack([phantom.property_map(lambda k: coef[k][b]) for b in (0, 1)])
    angles = np.atleast_1d(np.asarray(angles_deg, float))
    out = np.empty((angles.size, geometry.n_v, geometry.n_u), np.float32)
    dispersed = None
    if scatter is not None:
        image, dispersed = scatter_images(phantom, angles, spectrum, geometry, axis, scatter, progress), out.copy()
    for a, (water, bone) in enumerate(_views(maps, phantom.grid, geometry, angles, axis, None, backend)):
        intensity = transmission(water, bone, spectrum)
        if scatter is not None:
            dispersed[a] = image(a)
            intensity = intensity + dispersed[a]
        intensity = _through_panel(intensity, geometry.det_spacing, detector)
        if photons is not None:
            counts = np.maximum(rng.poisson(intensity * photons), 1.0)
            if detector is not None and detector.electronic_noise > 0:
                counts = np.maximum(counts + rng.normal(0.0, detector.electronic_noise, counts.shape), 1.0)
            intensity = counts / photons
        out[a] = -np.log(intensity)
    return ConeProjections(angles, out, spectrum, geometry, axis, dispersed)


def radiograph(phantom: Phantom3D, angle_deg: float = 0.0, spectrum: XraySpectrum | None = None,
               **kw) -> ConeProjections:
    """Una radiografía del volumen (por defecto 60 kVp, típico de extremidades)."""
    return acquire(phantom, [angle_deg], spectrum or tube_spectrum(60.0, 2.5, **CLINICAL_TUBE), **kw)


def cbct_scan(phantom: Phantom3D, n_angles: int = 360, spectrum: XraySpectrum | None = None,
              photons: float | None = 1e4, geometry: ConeGeometry | None = None, axis: str | None = None,
              short_scan: bool = False, beam_hardening_correction: bool = True, window: str = "shepp-logan",
              rng: np.random.Generator | None = None, backend: str = "auto", scatter: ConeScatter | None = None,
              scatter_correction: int = 0, progress: Progress = False,
              detector: DetectorModel | None = None) -> CBCTImage:
    """TAC de haz cónico: ``n_angles`` radiografías en 360° (o media vuelta más el abanico) y FDK.

    ``beam_hardening_correction`` linealiza las proyecciones para agua, como en ``xray.ct_scan``. ``scatter`` añade la
    radiación dispersa y ``scatter_correction`` es cuántas veces se estima y se quita: se separan los tejidos de la
    imagen reconstruida, se calcula la que darían y se reconstruye otra vez sin ella. ``detector`` es el panel: su
    desenfoque y su ruido electrónico.
    """
    if scatter_correction and scatter is None:
        raise ValueError("scatter_correction requiere scatter: la medida no tiene nada que corregir")
    axis = axis or phantom.meta.get("bone_axis") or "x"
    geometry = geometry or ConeGeometry.covering(phantom.grid, axis=axis)
    arc = geometry.central_fan.short_scan_deg if short_scan else 360.0
    angles = np.arange(n_angles) * arc / n_angles
    proj = acquire(phantom, angles, spectrum, photons, geometry, axis, rng, backend, scatter, progress, detector)
    e_ref = float(np.clip(proj.spectrum.mean_energy, *xd.ENERGY_RANGE_KEV))
    mu_water = float(xd.linear_attenuation("water", e_ref))

    def reconstruct(sino: np.ndarray) -> np.ndarray:
        if beam_hardening_correction and proj.spectrum.energies_kev.size > 1:
            sino = water_linearize(sino, proj.spectrum, mu_water).astype(np.float32)
        return fdk(sino, angles, geometry, phantom.grid, axis, window, short_scan, backend)

    mu = reconstruct(proj.line_integrals)
    for n in range(scatter_correction):
        # Otra semilla que la medida: el ruido Monte Carlo de la estimación es independiente
        options = replace(scatter, seed=scatter.seed + 1000 * (n + 1))
        model = acquire(segment_volume(mu, phantom, e_ref), angles, proj.spectrum, None, geometry, axis,
                        backend=backend, scatter=options)
        # Se quita la fracción dispersa y no la cantidad: la primera imagen parece menos densa de lo que es y deja
        # pasar fotones de más. Restarlos tal cual se pasa de largo, sobre todo en un cuerpo grueso
        fraction = model.scatter * np.exp(model.line_integrals)
        mu = reconstruct(proj.line_integrals - np.log(np.maximum(1.0 - fraction, 1e-3)))
    return CBCTImage(mu, xd.hounsfield(mu, mu_water, 0.0), proj)
