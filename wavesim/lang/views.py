"""Vistas: lo que se enseña con ``mostrar`` y lo que se escribe con ``guardar``.

Cada vista sabe dibujarse con matplotlib (``draw``, para los archivos) y convertirse en datos para el visor de la
aplicación (``payload``). Los mapas de color son los mismos en los dos sitios porque la tabla de colores sale de aquí.
"""

from __future__ import annotations

import base64
import csv
import io
import threading
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np

from ..core.grid3d import Grid3D
from ..materials.acoustic import ACOUSTIC
from ..materials.tissues import TISSUES, tissue_keys
from .errors import SceneError, listing
from .units import NONE, best_unit, format_number, format_quantity, is_number, make, parse_unit, split
from .values import Curve, Image, Volume, curve_units, display

#: Colores de las series, en orden fijo (claro, oscuro). El orden evita que dos vecinas se confundan con daltonismo.
SERIES_COLORS = (("#257de0", "#338ced"), ("#f47230", "#e76624"), ("#00b894", "#00a888"), ("#f2a600", "#d28e05"),
                 ("#ee7fac", "#e24d8b"), ("#008a17", "#0aac23"), ("#6a4ce2", "#9887ef"), ("#ec4647", "#eb6263"))

#: Mapas de color: ``gris`` para imagen médica, ``campo`` para magnitudes con signo (el cero, neutro) y ``calor`` para
#: magnitudes positivas (luminosidad creciente).
COLORMAPS = ("gris", "campo", "calor")

#: Tamaño máximo de lo que se manda al visor (píxeles por lado, fotogramas y celdas de un volumen).
MAX_PIXELS, MAX_MOVIE_PIXELS, MAX_FRAMES, MAX_VOXELS = 900, 400, 90, 5_000_000
FEW_POINTS = 25  # las curvas con tan pocos puntos los marcan: la línea entre ellos no está calculada
#: Nombre y color de las lesiones en los dibujos.
MASK_COLORS = {"fracture": ("fractura", "#ec4647"), "hematoma": ("hematoma", "#f2a600"), "edema": ("edema", "#00b894"),
               "callus": ("callo", "#6a4ce2")}
#: Rango dinámico de las películas (dB): se ven a la vez el pulso y ecos cien veces más débiles.
MOVIE_DB = 40.0


@lru_cache(maxsize=None)
def colormap(name: str):
    import matplotlib as mpl
    from matplotlib.colors import LinearSegmentedColormap

    if name == "campo":
        return LinearSegmentedColormap.from_list("campo", ["#0e3d7e", "#257de0", "#efefef", "#ec4647", "#8c1d1e"])
    return mpl.colormaps[{"gris": "gray", "calor": "inferno"}[name]]


def _b64(a: np.ndarray, dtype: str) -> str:
    return base64.b64encode(np.ascontiguousarray(a).astype(dtype).tobytes()).decode("ascii")


@lru_cache(maxsize=None)
def lut(name: str) -> str:
    """Tabla de 256 colores RGB del mapa, en base64."""
    return _b64(np.round(colormap(name)(np.arange(256))[:, :3] * 255), "u1")


def _thin(a: np.ndarray, limit: int) -> np.ndarray:
    """Submuestrea ``(..., z, x)`` para que ningún lado pase de ``limit``."""
    step = max(int(np.ceil(max(a.shape[-2:]) / limit)), 1)
    return a[..., ::step, ::step]


@dataclass
class Outline:
    """Contorno de una máscara, con su propia malla (bordes en mm)."""

    label: str
    mask: np.ndarray
    extent_mm: tuple[float, float, float, float]
    color: str = "#ec4647"

    def on(self, x: np.ndarray, z: np.ndarray) -> np.ndarray:
        """La máscara en los puntos ``x`` por ``z`` (m)."""
        x0, x1, z0, z1 = self.extent_mm
        nz, nx = self.mask.shape
        i = np.clip(((x * 1e3 - x0) / (x1 - x0) * nx).astype(int), 0, nx - 1)
        j = np.clip(((z * 1e3 - z0) / (z1 - z0) * nz).astype(int), 0, nz - 1)
        return self.mask[np.ix_(j, i)]

    def payload(self) -> dict:
        m = _thin(self.mask, MAX_PIXELS)
        return {"label": self.label, "color": self.color, "extent": list(self.extent_mm), "shape": list(m.shape),
                "data": _b64(m, "u1")}

    def draw(self, ax) -> None:
        if not self.mask.any() or self.mask.all():
            return
        x0, x1, z0, z1 = self.extent_mm
        nz, nx = self.mask.shape
        x = x0 + (np.arange(nx) + 0.5) * (x1 - x0) / nx
        z = z0 + (np.arange(nz) + 0.5) * (z1 - z0) / nz
        ax.contour(x, z, self.mask.astype(float), levels=[0.5], colors=self.color, linewidths=0.9)


@dataclass
class Marker:
    """Aparato sobre el mapa de tejidos: los puntos (x, z) en mm de una línea o, si sólo hay uno, un punto."""

    label: str
    points: list[tuple[float, float]]
    role: str = "emisor"  # "emisor" o "receptor"

    COLORS = {"emisor": "#ffffff", "receptor": "#7ee0ff"}

    def draw(self, ax) -> None:
        x, z = zip(*self.points)
        ax.plot(x, z, "o-" if len(x) == 1 else "-", color="#191919", lw=5, ms=8, solid_capstyle="round")
        ax.plot(x, z, "o-" if len(x) == 1 else "-", color=self.COLORS[self.role], lw=2.5, ms=5,
                solid_capstyle="round")
        if self.label:
            ax.annotate(self.label, (x[len(x) // 2], z[len(z) // 2]), xytext=(4, -14), textcoords="offset points",
                        fontsize=8, color="#191919", bbox={"fc": "white", "ec": "none", "alpha": 0.75, "pad": 1.5})


class View:
    """Base de las vistas. ``size``: tamaño de la figura en pulgadas."""

    kind = ""
    title: str
    size = (7.0, 5.5)

    def payload(self) -> dict:
        raise NotImplementedError

    def draw(self, ax) -> None:
        raise NotImplementedError

    def arrays(self) -> dict[str, np.ndarray]:
        """Datos para ``.npz``."""
        raise SceneError("esta vista no tiene datos numéricos que guardar")

    def rows(self) -> tuple[list[str], list[list]]:
        """Cabecera y filas para ``.csv``."""
        raise SceneError("sólo las gráficas y las tablas se guardan en .csv")


def _mm_axes(ax, title: str, axes: tuple[str, str] = ("x", "profundidad z")) -> None:
    ax.set_xlabel(f"{axes[0]} [mm]")
    ax.set_ylabel(f"{axes[1]} [mm]")
    ax.set_title(title)


def _mpl_extent(extent) -> tuple[float, float, float, float]:
    x0, x1, z0, z1 = extent
    return x0, x1, z1, z0


@dataclass
class ImageView(View):
    title: str
    data: np.ndarray
    extent_mm: tuple[float, float, float, float]
    label: str
    cmap: str
    vmin: float
    vmax: float
    outlines: tuple[Outline, ...] = ()
    note: str = ""
    axes: tuple[str, str] = ("x", "profundidad z")

    kind = "imagen"

    @classmethod
    def of(cls, im: Image) -> "ImageView":
        data, label = im.data, im.label
        vmin, vmax = im.vmin, im.vmax
        if im.dim != NONE:  # se pasa a la unidad que mejor se lea
            finite = np.abs(data[np.isfinite(data)])
            unit, factor = best_unit(float(finite.max()) if finite.size else 0.0, im.dim)
            data = data / factor
            vmin, vmax = (None if v is None else v / factor for v in (vmin, vmax))
            label = f"{label} [{unit}]"
        finite = data[np.isfinite(data)]
        lo, hi = (float(finite.min()), float(finite.max())) if finite.size else (0.0, 1.0)
        if im.cmap == "campo":
            hi = max(abs(lo), abs(hi))
            lo = -hi
        lo, hi = lo if vmin is None else vmin, hi if vmax is None else vmax
        note = "Profundidad aparente: la que calcula el ecógrafo con velocidad constante." if im.apparent_depth else ""
        return cls(im.name or im.label, data, im.extent_mm, label, im.cmap, lo, hi if hi > lo else lo + 1.0,
                   im.outlines, note, im.axes)

    def payload(self) -> dict:
        d = _thin(self.data, MAX_PIXELS)
        return {"kind": self.kind, "title": self.title, "shape": list(d.shape), "data": _b64(d, "<f4"),
                "extent": list(self.extent_mm), "label": self.label, "lut": lut(self.cmap), "vmin": self.vmin,
                "vmax": self.vmax, "outlines": [o.payload() for o in self.outlines], "note": self.note,
                "axes": list(self.axes)}

    def draw(self, ax) -> None:
        im = ax.imshow(self.data, cmap=colormap(self.cmap), vmin=self.vmin, vmax=self.vmax,
                       extent=_mpl_extent(self.extent_mm), interpolation="nearest")
        for o in self.outlines:
            o.draw(ax)
        ax.set(xlim=self.extent_mm[:2], ylim=self.extent_mm[:1:-1])  # un contorno puede seguir fuera de la imagen
        _mm_axes(ax, self.title, self.axes)
        ax.figure.colorbar(im, ax=ax, label=self.label, fraction=0.046, pad=0.02)

    def arrays(self) -> dict[str, np.ndarray]:
        return {"imagen": self.data, "bordes_mm": np.array(self.extent_mm)}


@dataclass
class BodyView(View):
    """Mapa de tejidos con su leyenda."""

    title: str
    phantom: object
    outlines: tuple[Outline, ...] = ()
    markers: tuple[Marker, ...] = ()
    axes: tuple[str, str] = ("x", "profundidad z")

    kind = "cuerpo"

    @property
    def extent_mm(self) -> tuple[float, float, float, float]:
        x0, x1, z1, z0 = self.phantom.grid.extent_mm()
        return x0, x1, z0, z1

    def _indexed(self) -> tuple[np.ndarray, list[dict]]:
        labels = self.phantom.display_labels()
        present, inverse = np.unique(labels, return_inverse=True)
        keys = tissue_keys()
        legend = [{"name": TISSUES[keys[i]].name, "color": TISSUES[keys[i]].color} for i in present]
        return inverse.reshape(labels.shape), legend

    def payload(self) -> dict:
        index, legend = self._indexed()
        index = _thin(index, MAX_PIXELS)
        return {"kind": self.kind, "title": self.title, "shape": list(index.shape), "data": _b64(index, "u1"),
                "extent": list(self.extent_mm), "legend": legend, "outlines": [o.payload() for o in self.outlines],
                "markers": [{"label": m.label, "points": m.points, "role": m.role} for m in self.markers], "note": "",
                "axes": list(self.axes)}

    def draw(self, ax) -> None:
        from matplotlib.colors import ListedColormap
        from matplotlib.patches import Patch

        index, legend = self._indexed()
        ax.imshow(index, cmap=ListedColormap([t["color"] for t in legend]), vmin=-0.5, vmax=len(legend) - 0.5,
                  extent=_mpl_extent(self.extent_mm), interpolation="nearest")
        for o in self.outlines + self.markers:
            o.draw(ax)
        ax.legend(handles=[Patch(facecolor=t["color"], edgecolor="k", lw=0.3, label=t["name"]) for t in legend],
                  loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=8, frameon=False)
        _mm_axes(ax, self.title, self.axes)

    def arrays(self) -> dict[str, np.ndarray]:
        keys = tissue_keys()
        return {"tejidos": self.phantom.labels, "claves": np.array(keys), "bordes_mm": np.array(self.extent_mm),
                **{f"mascara_{k}": m for k, m in self.phantom.masks.items()}}


@dataclass
class MovieView(View):
    """Película de un campo con signo sobre la anatomía, en escala logarítmica."""

    title: str
    frames: np.ndarray  # (fotograma, z, x)
    times: np.ndarray  # s
    extent_mm: tuple[float, float, float, float]
    background: np.ndarray  # tejidos en gris, 0..1
    label: str = "presión"
    axes: tuple[str, str] = ("x", "profundidad z")

    kind = "pelicula"

    def _compressed(self) -> tuple[np.ndarray, np.ndarray]:
        step = max(int(np.ceil(len(self.frames) / MAX_FRAMES)), 1)
        f = _thin(self.frames[::step], MAX_MOVIE_PIXELS)
        top = float(np.percentile(np.abs(f), 99.95)) or 1.0
        floor = 10.0 ** (-MOVIE_DB / 20.0)
        a = np.clip(np.abs(f) / top, floor, 1.0)
        # el recorte final: con float32 el logaritmo puede dar 1 + 6e-8, que no vale como opacidad
        return np.sign(f) * np.clip(np.log10(a / floor) / np.log10(1.0 / floor), 0.0, 1.0), self.times[::step]

    def payload(self) -> dict:
        c, times = self._compressed()
        bg = _thin(self.background, MAX_MOVIE_PIXELS)
        return {"kind": self.kind, "title": self.title, "shape": list(c.shape), "data": _b64(np.round(c * 127), "i1"),
                "times": [float(t) for t in times], "extent": list(self.extent_mm), "lut": lut("campo"),
                "background": {"shape": list(bg.shape), "data": _b64(np.round(bg * 255), "u1")}, "label": self.label,
                "axes": list(self.axes), "rangeDb": MOVIE_DB,
                "note": f"Escala logarítmica de {MOVIE_DB:.0f} dB: el color indica el signo."}

    def _frame(self, ax, k: int):
        c, times = self._compressed()
        ax.imshow(self.background, cmap="gray", vmin=0, vmax=1, extent=_mpl_extent(self.extent_mm), alpha=0.45,
                  interpolation="nearest")
        im = ax.imshow(c[k], cmap=colormap("campo"), vmin=-1, vmax=1, extent=_mpl_extent(self.extent_mm),
                       alpha=np.abs(c[k]) ** 0.5, interpolation="bilinear")
        _mm_axes(ax, f"{self.title}, t = {format_quantity(make(times[k], parse_unit('s')[1]))}", self.axes)
        return im, c, times

    def draw(self, ax) -> None:
        """En una imagen fija, el fotograma con más energía fuera del emisor: hacia la mitad de la película."""
        self._frame(ax, len(self._compressed()[1]) // 2)

    def save_gif(self, path: Path) -> None:
        import matplotlib.pyplot as plt
        from matplotlib import animation

        fig, ax = plt.subplots(figsize=self.size)
        im, c, times = self._frame(ax, 0)

        def update(k):
            im.set_data(c[k])
            im.set_alpha(np.abs(c[k]) ** 0.5)
            ax.set_title(f"{self.title}, t = {times[k] * 1e6:.2f} µs")
            return (im,)

        anim = animation.FuncAnimation(fig, update, frames=len(c), blit=False)
        anim.save(path, writer=animation.PillowWriter(fps=15), dpi=90)
        plt.close(fig)

    def arrays(self) -> dict[str, np.ndarray]:
        return {"fotogramas": self.frames, "tiempos_s": self.times, "bordes_mm": np.array(self.extent_mm)}


#: Cortes de un volumen: eje que se fija, ejes horizontal y vertical, y si el vertical crece hacia arriba. Así los
#: transversales se ven como en un TAC y los otros dos, con la cabeza arriba.
#: Capas del visor en tres dimensiones, para poder quitar lo de fuera. Lo demás es un órgano o, si es denso, hueso.
_LAYERS = {"aire": ("air", "water"), "piel": ("skin",), "blando": ("fat", "muscle", "fascia"),
           "hueso": ("trabecular_bone", "marrow", "edema", "periosteum", "soft_callus")}
_BONE_DENSITY = 1300.0
#: Lo que hay en el extremo bajo y en el alto de cada eje de un cuerpo entero.
_SIDES = {"x": ["pies", "cabeza"], "y": ["dcha.", "izq."], "z": ["delante", "detrás"]}


def _layer(key: str) -> str:
    return next((name for name, keys in _LAYERS.items() if key in keys),
                "hueso" if ACOUSTIC[key].density > _BONE_DENSITY else "organo")


@dataclass
class Beamlines:
    """Haz sobre un volumen: líneas en el espacio, cada una como una lista de puntos (x, y, z) en mm."""

    label: str
    lines: list[list[tuple[float, float, float]]]

    COLOR = "#ffb224"


PLANES = {"transversal": ("x", "y", "z", False), "sagital": ("y", "z", "x", True), "coronal": ("z", "y", "x", True)}
#: Los de una sonda matricial, con la profundidad (z) hacia abajo y el último visto desde ella.
PROBE_PLANES = {"plano A": ("y", "x", "z", False), "plano B": ("x", "y", "z", False), "plano C": ("z", "x", "y", False)}
_PROBE_SIDES = {"x": ["−x", "+x"], "y": ["−y", "+y"], "z": ["sonda", "fondo"]}


@dataclass
class VolumeView(View):
    """Un volumen: tejidos, un mapa de valores, o el mapa encima de los tejidos."""

    title: str
    grid: Grid3D
    tissues: np.ndarray | None
    data: np.ndarray | None
    label: str
    cmap: str
    vmin: float
    vmax: float
    masks: dict[str, np.ndarray]
    at: tuple[float, float, float]
    patient: bool = False
    beams: tuple[Beamlines, ...] = ()
    probe: bool = False

    kind = "volumen"
    #: Hueco entre los cortes y a los lados, y lo que se reserva para la leyenda (fracciones del ancho).
    GAP, ASIDE = 0.055, 0.16
    #: Partes del rango entre las que el mapa pasa de no verse sobre los tejidos (taparía la anatomía sin decir nada) a
    #: verse del todo. Se cuentan desde el valor más bajo o, en los mapas con signo, desde el cero.
    FLOOR, FULL = 0.03, 0.15
    COVER = 0.65  # lo que tapa el mapa a los tejidos

    @classmethod
    def of(cls, v: Volume) -> "VolumeView":
        data, label, vmin, vmax = v.data, v.label, v.vmin, v.vmax
        if data is not None:
            if v.dim != NONE:
                unit, factor = best_unit(float(np.nanmax(np.abs(data)) if vmax is None else vmax), v.dim)
                data = data / factor
                vmin, vmax = (None if x is None else x / factor for x in (vmin, vmax))
                label = f"{label} [{unit}]"
            vmin = float(np.nanmin(data)) if vmin is None else vmin
            vmax = float(np.nanmax(data)) if vmax is None else vmax
        g = v.grid
        middle = tuple(float(0.5 * (a[0] + a[-1])) for a in (g.x, g.y, g.z))
        vmin, vmax = vmin or 0.0, 1.0 if vmax is None else vmax
        return cls(v.name or v.label, g, v.tissues, data, label, v.cmap, vmin, vmax if vmax > vmin else vmin + 1.0,
                   v.masks, v.at or middle, v.patient, v.beams, v.probe)

    def _legend(self) -> tuple[np.ndarray, list[dict]]:
        present, inverse = np.unique(self.tissues, return_inverse=True)
        keys = tissue_keys()
        legend = [{"name": TISSUES[keys[i]].name, "color": TISSUES[keys[i]].color, "layer": _layer(keys[i])}
                  for i in present]
        return inverse.reshape(self.tissues.shape).astype(np.uint8), legend

    @property
    def rest(self) -> float:
        """Sitio del rango (de 0 a 1) desde el que se cuenta lo que se ve el mapa."""
        return float(np.clip(-self.vmin / (self.vmax - self.vmin), 0.0, 0.5)) if self.cmap == "campo" else 0.0

    def payload(self) -> dict:
        g = self.grid
        step = 1
        while np.prod([-(-n // step) for n in g.shape]) > MAX_VOXELS:
            step += 1
        thin = np.s_[::step, ::step, ::step]
        out = {"kind": self.kind, "title": self.title, "shape": [-(-n // step) for n in g.shape],
               "dx": 1e3 * step * g.dx, "origin": [1e3 * (v - 0.5 * g.dx) for v in (g.x0, g.y0, g.z0)],
               "at": [1e3 * v for v in self.at], "probe": self.probe, "note": "",
               "sides": _SIDES if self.patient else _PROBE_SIDES if self.probe else None,
               "beams": [{"label": b.label, "color": b.COLOR, "lines": b.lines} for b in self.beams],
               "tissues": None, "values": None, "masks": []}
        if self.tissues is not None:
            index, legend = self._legend()
            out["tissues"] = {"data": _b64(index[thin], "u1"), "legend": legend}
        if self.data is not None:
            span = self.vmax - self.vmin
            scaled = np.clip((self.data[thin] - self.vmin) / span, 0.0, 1.0)
            out["values"] = {"data": _b64(np.round(scaled * 65535.0), "<u2"), "vmin": self.vmin, "vmax": self.vmax,
                             "label": self.label, "lut": lut(self.cmap), "floor": self.FLOOR,
                             "full": self.FULL, "rest": self.rest}
        for name, mask in self.masks.items():
            label, color = MASK_COLORS.get(name, (name, "#257de0"))
            bits = np.packbits(mask[thin], bitorder="little")  # ocho veces menos: casi todo son ceros
            out["masks"].append({"label": label, "color": color, "bits": _b64(bits, "u1")})
        return out

    @property
    def planes(self) -> dict[str, tuple[str, str, str, bool]]:
        return PROBE_PLANES if self.probe else PLANES

    def plane(self, a: np.ndarray, name: str) -> np.ndarray:
        """Corte de ``a`` por ``at``, con filas en el eje vertical del dibujo."""
        fixed, across, up, _ = self.planes[name]
        axis = "zyx".index(fixed)
        cut = np.take(a, self.grid.index_of(*self.at)[axis], axis=axis)
        return cut if "zyx".index(up) < "zyx".index(across) else cut.T

    def _layout(self) -> tuple[dict[str, float], float, float]:
        """Longitud de cada eje (m) y, con los tres cortes en fila, lo que ocupan a lo ancho y a lo alto."""
        g = self.grid
        length = {"x": g.nx * g.dx, "y": g.ny * g.dx, "z": g.nz * g.dx}
        return (length, sum(length[h] for _, h, _, _ in self.planes.values()),
                max(length[v] for _, _, v, _ in self.planes.values()))

    @property
    def size(self) -> tuple[float, float]:  # type: ignore[override]
        _, wide, tall = self._layout()
        width = 12.0
        return width, float(np.clip(width * (1.0 - self.ASIDE - 3 * self.GAP) * tall / wide / 0.72, 3.6, 10.0))

    def draw(self, ax) -> None:
        from matplotlib.colors import ListedColormap
        from matplotlib.patches import Patch

        ax.axis("off")
        ax.set_title(self.title)
        g, gap = self.grid, self.GAP
        half, axes = 0.5 * g.dx, {"x": g.x, "y": g.y, "z": g.z}
        length, wide, tall = self._layout()
        fig = ax.get_position()  # el dibujo puede ser una celda de una rejilla
        width, height = (a * b for a, b in zip(ax.figure.get_size_inches(), (fig.width, fig.height)))
        scale = min(width * (1.0 - self.ASIDE - 3 * gap) / wide, height * 0.78 / tall)
        left, painted = gap, None
        if self.tissues is not None:
            index, legend = self._legend()
            colors = ListedColormap([t["color"] for t in legend])
        for name, (fixed, across, up, grows) in self.planes.items():
            w, h = length[across] * scale / width, length[up] * scale / height
            sub = ax.inset_axes([left, 0.5 - 0.5 * h, w, h])
            left += w + gap
            a, b = axes[across], axes[up]
            extent = [1e3 * v for v in (a[0] - half, a[-1] + half, b[0] - half, b[-1] + half)]
            if self.tissues is not None:
                sub.imshow(self.plane(index, name), cmap=colors, vmin=-0.5, vmax=len(legend) - 0.5, extent=extent,
                           origin="lower", interpolation="nearest")
            if self.data is not None:
                values, cover = self.plane(self.data, name), 1.0
                if self.tissues is not None:
                    part = np.abs((values - self.vmin) / (self.vmax - self.vmin) - self.rest) / (1.0 - self.rest)
                    cover = self.COVER * np.clip((part - self.FLOOR) / (self.FULL - self.FLOOR), 0.0, 1.0)
                painted = sub.imshow(values, cmap=colormap(self.cmap), vmin=self.vmin, vmax=self.vmax, extent=extent,
                                     origin="lower", interpolation="nearest", alpha=cover)
            for key, mask in self.masks.items():
                cut = self.plane(mask, name)
                if cut.any() and not cut.all():
                    sub.contour(1e3 * a, 1e3 * b, cut.astype(float), levels=[0.5], linewidths=0.9,
                                colors=MASK_COLORS.get(key, (key, "#257de0"))[1])
            for beam in self.beams:
                for line in beam.lines:
                    p = np.array(line).T
                    sub.plot(p["xyz".index(across)], p["xyz".index(up)], color=beam.COLOR, lw=1.0)
            sub.set(xlim=extent[:2], ylim=extent[2:] if grows else extent[:1:-1])
            where = 1e3 * self.at["xyz".index(fixed)]
            sub.set_title(f"{name}, {fixed} = {format_number(round(where) + 0.0)} mm", fontsize=9)
            sub.set_xlabel(f"{across} [mm]", fontsize=8)
            sub.set_ylabel(f"{up} [mm]", fontsize=8)
            sub.tick_params(labelsize=7)
        if painted is not None:
            bar = ax.inset_axes([left, 0.5 - 0.5 * h, 0.015, h])
            ax.figure.colorbar(painted, cax=bar, label=self.label)
        else:
            ax.legend(handles=[Patch(facecolor=t["color"], edgecolor="k", lw=0.3, label=t["name"]) for t in legend],
                      loc="center left", bbox_to_anchor=(left - 0.02, 0.5), fontsize=6.5, frameon=False)

    def arrays(self) -> dict[str, np.ndarray]:
        g = self.grid
        out = {"origen_m": np.array([g.x0, g.y0, g.z0]), "celda_m": np.array(g.dx)}
        if self.data is not None:
            out["valores"] = self.data
        if self.tissues is not None:
            out |= {"tejidos": self.tissues, "claves": np.array(tissue_keys())}
        return out | {f"mascara_{k}": m for k, m in self.masks.items()}


@dataclass
class Series:
    name: str
    x: np.ndarray
    y: np.ndarray
    style: str = "linea"  # "linea" o "puntos"


@dataclass
class PlotView(View):
    title: str
    series: list[Series]
    x_label: str = ""
    y_label: str = ""
    x_log: bool = False
    y_log: bool = False
    marks: list[tuple[float, str]] = field(default_factory=list)  # líneas verticales con rótulo

    kind = "grafica"
    size = (8.0, 4.8)

    def payload(self) -> dict:
        def clean(a: np.ndarray) -> list:
            return [float(v) if np.isfinite(v) else None for v in a]

        series = []
        for s in self.series:
            step = max(int(np.ceil(s.x.size / 4000)), 1)
            series.append({"name": s.name, "x": clean(s.x[::step]), "y": clean(s.y[::step]), "style": s.style})
        return {"kind": self.kind, "title": self.title, "series": series, "xLabel": self.x_label,
                "yLabel": self.y_label, "xLog": self.x_log, "yLog": self.y_log, "marks": self.marks,
                "colors": [list(c) for c in SERIES_COLORS]}

    def draw(self, ax) -> None:
        for k, s in enumerate(self.series):
            color = SERIES_COLORS[k % len(SERIES_COLORS)][0]
            dashes = "-" if k < len(SERIES_COLORS) else "--"  # más de ocho series: se repite el color con otro trazo
            if s.style == "puntos":
                ax.plot(s.x, s.y, "o", ms=6, color=color, label=s.name)
            else:
                ax.plot(s.x, s.y, dashes, lw=1.6, color=color, label=s.name, ms=5,
                        marker="o" if len(s.x) <= FEW_POINTS else None)
        for x, text in self.marks:
            ax.axvline(x, color="#666666", lw=0.8, ls=":")
            ax.annotate(text, (x, 1.0), xycoords=("data", "axes fraction"), fontsize=8, rotation=90, va="top",
                        ha="right", color="#666666")
        ax.set_xscale("log" if self.x_log else "linear")
        ax.set_yscale("log" if self.y_log else "linear")
        ax.set_xlabel(self.x_label)
        ax.set_ylabel(self.y_label)
        ax.set_title(self.title)
        ax.grid(True, color="#e4e4e4", lw=0.6)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        if len(self.series) > 1:
            ax.legend(fontsize=8, frameon=False)

    def arrays(self) -> dict[str, np.ndarray]:
        out = {}
        for k, s in enumerate(self.series):
            out[f"x{k}"], out[f"y{k}"] = s.x, s.y
        return {**out, "nombres": np.array([s.name for s in self.series])}

    def rows(self) -> tuple[list[str], list[list]]:
        return (["serie", self.x_label or "x", self.y_label or "y"],
                [[s.name, float(x), float(y)] for s in self.series for x, y in zip(s.x, s.y)])


@dataclass
class TableView(View):
    title: str
    columns: list[str]
    data: list[list]

    kind = "tabla"

    def cells(self) -> list[list[str]]:
        return [[display(v) if not isinstance(v, float) else format_number(v) for v in row] for row in self.data]

    def payload(self) -> dict:
        numeric = [bool(self.data) and all(is_number(r[k]) for r in self.data) for k in range(len(self.columns))]
        raw = [[split(v)[0] if is_number(v) else None for v in r] for r in self.data]
        return {"kind": self.kind, "title": self.title, "columns": self.columns, "rows": self.cells(),
                "numeric": numeric, "raw": raw}

    def text(self) -> str:
        """La tabla alineada, para la terminal."""
        cells = [self.columns] + self.cells()
        widths = [max(len(r[k]) for r in cells) for k in range(len(self.columns))]
        lines = ["  ".join(c.ljust(w) for c, w in zip(r, widths)).rstrip() for r in cells]
        return "\n".join([self.title, lines[0], "  ".join("─" * w for w in widths), *lines[1:]])

    @property
    def size(self) -> tuple[float, float]:  # type: ignore[override]
        return max(4.0, 0.1 * sum(self._widths())), 0.8 + 0.32 * len(self.data)

    def _widths(self) -> list[int]:
        """Letras que necesita cada columna."""
        return [max(len(r[k]) for r in [self.columns, *self.cells()]) + 4 for k in range(len(self.columns))]

    def draw(self, ax) -> None:
        ax.axis("off")
        ax.set_title(self.title)
        if self.data:
            widths = self._widths()
            t = ax.table(cellText=self.cells(), colLabels=self.columns, loc="center", cellLoc="left",
                         colWidths=[w / sum(widths) for w in widths])
            t.auto_set_font_size(False)
            t.set_fontsize(9)
            t.scale(1.0, 1.4)

    def rows(self) -> tuple[list[str], list[list]]:
        """Los números van en SI sin redondear, con las unidades en el texto de la vista."""
        return self.columns, [[split(v)[0] if is_number(v) else display(v) for v in r] for r in self.data]


def plot_of(curves: list[Curve], title: str, names: list[str] | None = None, x_label: str = "", y_label: str = "",
            x_log: bool = False, y_log: bool = False, styles: list[str] | None = None,
            marks: list | None = None) -> PlotView:
    """Gráfica de varias curvas en las mismas unidades (las que mejor se leen en la de mayor rango)."""
    first = curves[0]
    for c in curves[1:]:
        if c.x_dim != first.x_dim or c.y_dim != first.y_dim or c.y_unit != first.y_unit:
            raise SceneError("las curvas de una misma gráfica tienen que estar en las mismas magnitudes",
                             hint="Haz dos gráficas: un eje con dos escalas engaña.")
    whole = Curve(np.concatenate([c.x for c in curves]), np.concatenate([c.y for c in curves]), first.x_dim,
                  first.y_dim, x_unit=first.x_unit, y_unit=first.y_unit)
    (xu, xf), (yu, yf) = curve_units(whole)
    names = names or [c.name or f"curva {k + 1}" for k, c in enumerate(curves)]
    styles = styles or ["linea"] * len(curves)
    series = [Series(n, np.asarray(c.x, float) / xf, np.asarray(c.y, float) / yf, s)
              for n, c, s in zip(names, curves, styles)]

    def axis(label: str, unit: str) -> str:
        return f"{label} [{unit}]" if unit else label

    marks = [(split(x)[0] / xf, text) for x, text in marks or []]
    return PlotView(title, series, axis(x_label or first.x_label, xu), axis(y_label or first.y_label, yu), x_log,
                    y_log, marks)


def montage(views: list[View], columns: int = 3):
    """Figura de matplotlib con varias vistas en rejilla."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = len(views)
    cols = 1 if any(isinstance(v, VolumeView) for v in views) else min(columns, n)  # un volumen ya son tres cortes
    rows = -(-n // cols)
    w = max(v.size[0] for v in views)
    heights = [max(v.size[1] for v in views[cols * r:cols * (r + 1)]) for r in range(rows)]
    fig, axs = plt.subplots(rows, cols, figsize=(w * cols, sum(heights)), squeeze=False,
                            gridspec_kw={"height_ratios": heights})
    for ax, v in zip(axs.ravel(), views):
        v.draw(ax)
    for ax in axs.ravel()[n:]:
        ax.axis("off")
    fig.tight_layout()
    return fig


#: Formatos que admite ``guardar``.
FORMATS = {".png": "imagen", ".pdf": "documento", ".svg": "dibujo vectorial", ".gif": "película", ".csv": "números de "
           "gráficas y tablas", ".npz": "datos para NumPy"}


_DRAWING = threading.Lock()  # pyplot es global: no admite dos figuras a la vez desde hilos distintos


def save_views(views: list[View], path: Path) -> None:
    """Escribe las vistas en ``path``; el formato lo decide la extensión."""
    with _DRAWING:
        _save_views(views, path)


def _save_views(views: list[View], path: Path) -> None:
    suffix = path.suffix.lower()
    if suffix not in FORMATS:
        raise SceneError(f"no sé guardar en «{suffix or path.name}»", hint=f"Extensiones: {listing(FORMATS)}.")
    path.parent.mkdir(parents=True, exist_ok=True)
    if suffix == ".gif":
        movies = [v for v in views if isinstance(v, MovieView)]
        if not movies:
            raise SceneError("en .gif sólo se guardan películas", hint="Pon «pelicula: verdadero» en la simulación.")
        movies[0].save_gif(path)
    elif suffix == ".csv":
        buffer = io.StringIO()
        writer = csv.writer(buffer)
        tables = [v for v in views if isinstance(v, (PlotView, TableView))]
        if not tables:
            views[0].rows()  # lanza el error que explica qué se puede guardar
        for v in tables:
            header, rows = v.rows()
            writer.writerow(header)
            writer.writerows(rows)
        path.write_text(buffer.getvalue(), encoding="utf-8")
    elif suffix == ".npz":
        arrays = [(k, v.arrays()) for k, v in enumerate(views)]
        single = len(arrays) == 1
        np.savez_compressed(path, **{name if single else f"{k}_{name}": a for k, d in arrays for name, a in d.items()})
    else:
        import matplotlib.pyplot as plt

        fig = montage(views)
        fig.savefig(path, dpi=130, bbox_inches="tight")
        plt.close(fig)
