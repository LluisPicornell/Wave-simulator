"""Sondas de ultrasonido sobre una malla 3D: lineal 1D con lente de elevación y matricial 2D.

Las dos se apoyan en ``transducer.LinearArray`` para todo lo que no depende de
la geometría (pulso emitido, ``ElementResponse``, filtro de recepción, pulso
de ida y vuelta) y tienen la misma normalización que el 2D: cada celda de un
elemento es una fuente de presión con ``amplitude · pulso`` (un plano de celdas
emite una onda de ~``amplitude`` Pa) y la señal recibida por un elemento es la
presión media sobre sus celdas.

- ``LinearArray3D``: los elementos de un ``LinearArray`` (a lo largo de x, a la
  profundidad ``array.z``) con altura ``height`` en y (elevación) y, opcional,
  una lente de elevación de focal ``elevation_focus``. La lente se modela con
  sus retardos geométricos (una lente cilíndrica delgada): la fila de celdas a
  la altura ``y`` emite con un retardo ``(F − √(F² + y²))/c`` respecto al
  centro (los bordes antes) y en recepción su señal se adelanta lo mismo antes
  de promediar las filas. En el foco las contribuciones de todas las filas
  llegan a la vez. No hay refracción ni atenuación de una lente real.
- ``MatrixArray``: ``nx_el × ny_el`` elementos rectangulares en el plano
  ``z = cte`` (imagen volumétrica), sin lente.

Disposición de los elementos de ``MatrixArray``: el índice ``e = m · nx_el + n``
(``n`` a lo largo de x, ``m`` a lo largo de y). Ángulos de una onda plana:
``azimuth`` en el plano x-z y ``elevation`` hacia y, con dirección de
propagación ``(sin a · cos e, sin e, cos a · cos e)`` (con ``e = 0``, la de
``LinearArray.plane_wave_delays``).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..core.grid3d import Grid3D
from .elastic3d import Receiver3D, Source3D
from .fmc import fractional_delay
from .transducer import ElementResponse, LinearArray, window_function


def plane_wave_direction(azimuth_deg: float, elevation_deg: float = 0.0) -> np.ndarray:
    """Vector unitario de propagación ``(ux, uy, uz)`` de una onda plana (``uz > 0``, hacia dentro)."""
    a, e = np.radians(azimuth_deg), np.radians(elevation_deg)
    return np.array([np.sin(a) * np.cos(e), np.sin(e), np.cos(a) * np.cos(e)])


class _Probe3D:
    """Lo común a las sondas 3D. Las subclases dan ``positions``, ``_cells``, ``_pulse_model`` y la apertura."""

    #: ¿Restringe la apertura de recepción en y (elevación)? Sólo si hay elementos en varias y.
    beamforms_elevation = False

    # --- pulso (delegado en el modelo 2D)
    @property
    def pulse_peak_time(self) -> float:
        return self._pulse_model.pulse_peak_time

    @property
    def pulse_length(self) -> float:
        return self._pulse_model.pulse_length

    def pulse(self, t: np.ndarray) -> np.ndarray:
        return self._pulse_model.pulse(t)

    def receive_filter(self, rf: np.ndarray, dt: float) -> np.ndarray:
        return self._pulse_model.receive_filter(rf, dt)

    def round_trip_pulse(self, dt: float) -> np.ndarray:
        return self._pulse_model.round_trip_pulse(dt)

    @property
    def n_elements(self) -> int:
        return self.positions.shape[0]

    @property
    def z(self) -> float:
        return float(self.positions[0, 2])

    # --- retardos de emisión
    def plane_wave_delays(self, azimuth_deg: float = 0.0, elevation_deg: float = 0.0, c0: float = 1540.0
                          ) -> np.ndarray:
        """Retardos de una onda plana inclinada (``plane_wave_direction``); el primer elemento en disparar, 0."""
        s = self.positions @ plane_wave_direction(azimuth_deg, elevation_deg)
        return (s - s.min()) / c0

    def focused_delays(self, focus: tuple[float, float, float], c0: float = 1540.0,
                       active: np.ndarray | None = None) -> np.ndarray:
        """Retardos para focalizar en ``focus = (x, y, z)``; los inactivos quedan con 0 (como en 2D)."""
        d = np.linalg.norm(self.positions - np.asarray(focus, float), axis=1)
        if active is None:
            return (d.max() - d) / c0
        return np.where(active, (d[active].max() - d) / c0, 0.0)

    def focused_subaperture(self, focus: tuple[float, float, float], f_number: float, c0: float = 1540.0,
                            window: str = "hann") -> tuple[np.ndarray, np.ndarray]:
        """Retardos y apodización de una emisión focalizada con apertura ``F#`` (en x y, si la hay, en y)."""
        p = self.positions
        half = max(focus[2] - self.z, 1e-9) / (2.0 * f_number)
        ux = (p[:, 0] - focus[0]) / half
        apod = window_function(ux, window)
        active = np.abs(ux) <= 1.0
        if self.beamforms_elevation:
            uy = (p[:, 1] - focus[1]) / half
            apod = apod * window_function(uy, window)
            active &= np.abs(uy) <= 1.0
        if not active.any():
            active[np.argmin(np.linalg.norm(p[:, :2] - np.asarray(focus[:2]), axis=1))] = True
            apod = active.astype(float)
        return self.focused_delays(focus, c0, active), apod

    # --- fuentes y receptores sobre la malla
    def transmit_source(self, grid: Grid3D, t: np.ndarray, delays: np.ndarray,
                        apodization: np.ndarray | None = None) -> Source3D:
        """Fuente de presión de una emisión con ``delays`` y ``apodization`` por elemento (más la lente)."""
        k, j, i, sub_el, sub_delay = self._cells(grid)
        apod = np.ones(self.n_elements) if apodization is None else np.asarray(apodization, float)
        nsub = sub_el.size
        sig = np.zeros((nsub, t.size))
        for c in range(nsub):
            e = sub_el[c]
            if apod[e] != 0.0:
                sig[c] = self.amplitude * apod[e] * self.pulse(t - delays[e] - sub_delay[c])
        return Source3D(k, j, i, self._cell_channel, sig, "pressure")

    def single_element_source(self, grid: Grid3D, t: np.ndarray, element: int) -> Source3D:
        apod = np.zeros(self.n_elements)
        apod[element] = 1.0
        return self.transmit_source(grid, t, np.zeros(self.n_elements), apod)

    def receiver(self, grid: Grid3D) -> Receiver3D:
        """Receptor de presión con un canal por subcanal (fila de la lente de cada elemento)."""
        k, j, i, sub_el, _ = self._cells(grid)
        return Receiver3D(k, j, i, self._cell_channel, sub_el.size, "p")

    def element_rf(self, traces: np.ndarray, dt: float) -> np.ndarray:
        """Señal de cada elemento ``(n_elementos, nt)`` a partir de las trazas del ``receiver``.

        Se deshacen los retardos de la lente (adelantando cada fila lo que se
        retrasa en emisión respecto al centro), se promedian las filas de cada
        elemento (todas tienen las mismas celdas) y se aplica el filtro de
        recepción del elemento.
        """
        _, _, _, sub_el, sub_delay = self._sub
        tr = np.asarray(traces, float)
        rx_shift = sub_delay - self.tx_offset  # 0 en la fila central, < 0 en los bordes
        if np.any(rx_shift != 0.0):
            tr = fractional_delay(tr, rx_shift, dt)
        out = np.zeros((self.n_elements, tr.shape[1]))
        np.add.at(out, sub_el, tr)
        out /= np.bincount(sub_el, minlength=self.n_elements)[:, None]
        return self.receive_filter(out, dt)

    @property
    def tx_offset(self) -> float:
        """Retardo de emisión de la fila central de la lente (0 sin lente): se suma al tiempo de ida."""
        return 0.0

    def rx_weights(self, X: np.ndarray, Y: np.ndarray, Z: np.ndarray, f_number: float,
                   window: str = "hann") -> np.ndarray:
        """Peso de la apertura dinámica de recepción de cada elemento en cada punto ``(n_el, *X.shape)``."""
        p = self.positions
        half = np.maximum(Z - self.z, 1e-6) / (2.0 * f_number)
        out = np.empty((self.n_elements, *X.shape))
        for e in range(self.n_elements):
            w = window_function(np.abs(X - p[e, 0]) / half, window)
            if self.beamforms_elevation:
                w = w * window_function(np.abs(Y - p[e, 1]) / half, window)
            out[e] = w
        return out


def _rect_cells(coord: np.ndarray, center: float, size: float, grid_index: int) -> np.ndarray:
    """Índices de las celdas con ``|coord − center| ≤ size/2`` (la más cercana si no hay ninguna)."""
    sel = np.nonzero(np.abs(coord - center) <= size / 2 + 1e-12)[0]
    return sel if sel.size else np.array([grid_index])


@dataclass
class LinearArray3D(_Probe3D):
    """Sonda lineal 1D en 3D: los elementos de ``array`` con altura ``height`` en y y lente de elevación opcional.

    - ``array``: la sonda 2D (número de elementos, paso, ancho, ``z``,
      ``x_center``, pulso y respuesta); todo lo del azimut se toma de ella.
    - ``height``: altura de cada elemento en y (m); ``None`` = toda la malla en y
      (con un medio extruido y sin lente, el 3D reproduce entonces el 2D).
    - ``y_center``: posición en y de la sonda.
    - ``elevation_focus``: focal de la lente de elevación (m, desde la cara de
      la sonda); ``None`` = sin lente (apertura plana en elevación).
    - ``c_lens``: velocidad con la que se calculan los retardos de la lente.

    La reconstrucción no puede focalizar en elevación (todos los elementos
    están en la misma ``y``): el espesor del corte lo fija la lente.
    """

    array: LinearArray = field(default_factory=LinearArray)
    height: float | None = 4e-3
    y_center: float = 0.0
    elevation_focus: float | None = None
    c_lens: float = 1540.0

    def __post_init__(self):
        self._cache = None

    @property
    def _pulse_model(self) -> LinearArray:
        return self.array

    @property
    def amplitude(self) -> float:
        return self.array.amplitude

    @property
    def f0(self) -> float:
        return self.array.f0

    @property
    def element_x(self) -> np.ndarray:
        return self.array.element_x

    @property
    def positions(self) -> np.ndarray:
        x = self.array.element_x
        return np.stack([x, np.full(x.size, self.y_center), np.full(x.size, self.array.z)], axis=1)

    @property
    def aperture(self) -> float:
        """Apertura del formador de haz (azimut: la elevación no se reconstruye)."""
        return self.array.aperture

    def lens_delay(self, y: np.ndarray) -> np.ndarray:
        """Retardo geométrico de la lente ``(F − √(F² + (y − y_c)²))/c`` (≤ 0, 0 en el centro; 0 sin lente)."""
        y = np.asarray(y, float) - self.y_center
        if self.elevation_focus is None:
            return np.zeros_like(y)
        f = self.elevation_focus
        return (f - np.sqrt(f**2 + y**2)) / self.c_lens

    @property
    def tx_offset(self) -> float:
        return self._tx_offset if self._cache is not None else 0.0

    def _cells(self, grid: Grid3D):
        """Celdas ``(k, j, i)``, elemento y retardo de lente de cada subcanal (cacheado por malla)."""
        if self._cache is not None and self._cache[0] == grid:
            return self._sub
        kz = grid.index_of(grid.x0, grid.y0, self.array.z)[0]
        jy = grid.index_of(grid.x0, self.y_center, grid.z0)[1]
        rows = np.arange(grid.ny) if self.height is None else _rect_cells(grid.y, self.y_center, self.height, jy)
        lens = self.lens_delay(grid.y[rows])
        # emisión: τ − min τ ≥ 0 (los bordes disparan primero; la fila central, ``tx_offset`` después)
        self._tx_offset = float(-lens.min())
        w = self.array.width
        js, is_, ch, sub_el, sub_delay = [], [], [], [], []
        for e, xe in enumerate(self.array.element_x):
            cols = _rect_cells(grid.x, xe, w, grid.index_of(xe, grid.y0, grid.z0)[2])
            for r, jr in enumerate(rows):
                c = e * rows.size + r
                is_.append(cols)
                js.append(np.full(cols.size, jr))
                ch.append(np.full(cols.size, c))
                sub_el.append(e)
                sub_delay.append(lens[r] + self._tx_offset)
        i = np.concatenate(is_)
        self._cell_channel = np.concatenate(ch)
        self._sub = (np.full(i.size, kz), np.concatenate(js), i, np.array(sub_el), np.array(sub_delay))
        self._cache = (grid,)
        return self._sub


@dataclass
class MatrixArray(_Probe3D):
    """Sonda matricial de ``nx_el × ny_el`` elementos en el plano ``z`` (imagen volumétrica).

    ``pitch`` y ``pitch_y`` (por defecto el mismo) separan los elementos;
    ``element_width`` (x) y ``element_height`` (y) miden por defecto 0.85·pitch,
    como ``LinearArray``. Pulso, respuesta y amplitud como en ``LinearArray``.
    """

    nx_el: int = 16
    ny_el: int = 16
    pitch: float = 0.3e-3
    pitch_y: float | None = None
    element_width: float | None = None
    element_height: float | None = None
    z: float = 1.0e-3
    x_center: float = 0.0
    y_center: float = 0.0
    f0: float = 3e6
    bandwidth: float = 0.6
    amplitude: float = 1e5
    response: ElementResponse | None = None

    beamforms_elevation = True

    def __post_init__(self):
        self._cache = None

    @property
    def _pulse_model(self) -> LinearArray:
        return LinearArray(n_elements=1, f0=self.f0, bandwidth=self.bandwidth, amplitude=self.amplitude,
                           response=self.response)

    @property
    def _py(self) -> float:
        return self.pitch if self.pitch_y is None else self.pitch_y

    @property
    def positions(self) -> np.ndarray:
        n, m = np.meshgrid(np.arange(self.nx_el), np.arange(self.ny_el))
        x = self.x_center + (n.ravel() - (self.nx_el - 1) / 2) * self.pitch
        y = self.y_center + (m.ravel() - (self.ny_el - 1) / 2) * self._py
        return np.stack([x, y, np.full(x.size, self.z)], axis=1)

    @property
    def aperture(self) -> float:
        """Diagonal de la apertura (para la duración de la adquisición)."""
        return float(np.hypot(self.nx_el * self.pitch, self.ny_el * self._py))

    def _cells(self, grid: Grid3D):
        if self._cache is not None and self._cache[0] == grid:
            return self._sub
        kz = grid.index_of(grid.x0, grid.y0, self.z)[0]
        w = 0.85 * self.pitch if self.element_width is None else self.element_width
        h = 0.85 * self._py if self.element_height is None else self.element_height
        js, is_, ch = [], [], []
        for e, (xe, ye, _) in enumerate(self.positions):
            cols = _rect_cells(grid.x, xe, w, grid.index_of(xe, ye, self.z)[2])
            rows = _rect_cells(grid.y, ye, h, grid.index_of(xe, ye, self.z)[1])
            jj, ii = np.meshgrid(rows, cols, indexing="ij")
            js.append(jj.ravel())
            is_.append(ii.ravel())
            ch.append(np.full(jj.size, e))
        i = np.concatenate(is_)
        self._cell_channel = np.concatenate(ch)
        n = self.n_elements
        self._sub = (np.full(i.size, kz), np.concatenate(js), i, np.arange(n), np.zeros(n))
        self._cache = (grid,)
        return self._sub
