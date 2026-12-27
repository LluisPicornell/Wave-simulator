"""Resonancia magnética del cuerpo en tres dimensiones: cortes o volumen."""

from __future__ import annotations

import numpy as np

from ..core.grid3d import Grid3D
from ..mri import SEQUENCES, mri_volume
from ..mri.volume import PLANES, slice_centers
from .bodies import MM, outlines
from .context import Estimate
from .errors import SceneError
from .registry import Param, component
from .simulations import _NOISE_SEED, BODY_3D, Simulation3D, _param_error
from .sonication import _PLANES
from .units import LENGTH, Quantity
from .values import Args, Image, Volume
from .volumes import Body3D, shown_masks

ORIENTATIONS = {"transversal": "transversal", "coronal": "coronal", "sagital": "sagittal"}
_SECONDS = 1.1e-6  # por celda y plano simulado, más otro tanto cada 100 muestras de lectura: medido en la cabeza


class Resonance3D(Simulation3D):
    def device(self) -> str:
        return ""

    def prepare(self) -> None:
        a, body = self.args, self.body
        self.plane = ORIENTATIONS[a["orientacion"]]
        self.normal = PLANES[self.plane][0]
        self.voxel = max(a["voxel"] * MM if a["voxel"] else 1e-3, body.dx)
        self.bloch, self.slab = a["motor"] == "bloch", a["modo"] == "volumen"
        self.thickness = a["grosor"] * MM if a["grosor"] else (self.voxel if self.slab else 5e-3)
        for k in ("ancho_banda", "susceptibilidad"):
            if a[k] is not None and not self.bloch:
                raise _param_error(f"«{k}» necesita simular los espines", k, "Añade «motor: bloch».")
        if self.bloch and a["secuencia"] == "UTE":
            raise _param_error("la secuencia UTE necesita una lectura radial, y en 3D se lee por filas", "secuencia",
                               "Usa «motor: ecuacion», o «resonancia» sobre una «seccion» del cuerpo.")
        if self.slab and a["separacion"]:
            raise _param_error("un volumen no deja huecos: «separacion» es para los cortes", "separacion")
        if self.thickness < 0.999 * body.dx:
            self.warn(f"el cuerpo tiene celdas de {body.dx / MM:.3g} mm: cortes más finos no enseñan más")
        axis = getattr(body.volume.grid, self.normal)
        self.at = float(a["corte"] * MM if a["corte"] is not None else body.center["xyz".index(self.normal)])
        if not axis[0] - body.dx <= self.at <= axis[-1] + body.dx:
            raise _param_error("ese corte queda fuera del cuerpo", "corte",
                               f"{self.normal} va de {axis[0] / MM:.0f} a {axis[-1] / MM:.0f} mm.")

    def estimate(self) -> Estimate:
        a, grid = self.args, self.body.volume.grid
        read = getattr(grid, PLANES[self.plane][2]).size * grid.dx / self.voxel
        planes = 1.0
        if not self.slab:
            planes = 2.5 * np.ceil(4 * grid.dx / self.thickness) / (1 + a["separacion"] * MM / self.thickness)
            many = f"{slice_centers(self.body.volume, self.plane, self.thickness, a['separacion'] * MM).size} cortes"
        else:
            many = f"{getattr(grid, self.normal).size * grid.dx / self.thickness:.0f} planos"
        seconds = grid.size * (_SECONDS * planes * (1 + read / 100) if self.bloch else 1e-7)
        return Estimate(float(seconds), 1.0, grid.size * (100 if self.bloch else 40) / 1e6,
                        f"{a['secuencia']}, {a['campo']:.3g} T, {many} de {self.thickness / MM:.3g} mm, píxel de "
                        f"{self.voxel / MM:.2g} mm")

    def compute(self, progress) -> dict:
        a, body = self.args, self.body.volume
        try:
            r = mri_volume(body, a["secuencia"], a["campo"], self.voxel, self.thickness, a["separacion"] * MM,
                           self.plane, "volume" if self.slab else "slices", a["senal_ruido"],
                           np.random.default_rng(a["semilla_ruido"]), "bloch" if self.bloch else "analytic",
                           a["ancho_banda"], susceptibility=a["susceptibilidad"] is not False, progress=progress)
        except ValueError as e:  # tiempos que no caben en la secuencia
            raise SceneError(str(e)) from None
        n = int(np.argmin(np.abs(getattr(r, self.normal) - self.at)))
        flat = getattr(body, f"slice_{self.normal}")(float(getattr(r, self.normal)[n]))
        return {"image": r.magnitude, "x": r.x, "y": r.y, "z": r.z, "slice": n, "outlines": outlines(flat),
                "top": float(np.percentile(r.magnitude, 99.5)), "field": r.field_hz}

    def prop_volumen(self) -> Volume:
        """En celdas cúbicas: un corte grueso se ve como un escalón, que es lo que es."""
        d, body = self.data, self.body.volume
        dx = min(float(d[a][1] - d[a][0]) for a in "xyz" if d[a].size > 1)
        ends = [(d[a][0], d[a][-1]) for a in "xyz"]
        axes = {a: np.arange(low, high + 0.5 * dx, dx) for a, (low, high) in zip("xyz", ends)}
        nearest = [np.abs(axes[a][:, None] - d[a]).argmin(axis=1) for a in "zyx"]
        grid = Grid3D(*(axes[a].size for a in "xyz"), dx, *(float(axes[a][0]) for a in "xyz"))
        cells = np.ix_(*(np.abs(axes[a][:, None] - getattr(body.grid, a)).argmin(axis=1) for a in "zyx"))
        at = dict(zip("xyz", self.body.center)) | {self.normal: self.at}
        return Volume(d["image"][np.ix_(*nearest)], grid, "señal", name=self.titled(self._name()), vmin=0.0,
                      vmax=d["top"], masks={name: m[cells] for name, m in shown_masks(body).items()},
                      at=tuple(float(at[a]) for a in "xyz"), patient=isinstance(self.body, Body3D))

    def _name(self) -> str:
        return f"resonancia {self.args['secuencia']}"

    def prop_imagen(self) -> Image:
        d = self.data
        name, across, down = _PLANES[self.normal]
        where = Quantity(float(d[self.normal][d["slice"]]), LENGTH)
        cut = np.take(d["image"], d["slice"], {"z": 0, "y": 1, "x": 2}[self.normal])
        return Image(cut, d[across], d[down], "señal", name=self.titled(f"{self._name()}, {name} en {where}"), vmin=0.0,
                     vmax=d["top"], outlines=d["outlines"], axes=(across, down))

    def prop_campo(self) -> Volume:
        if self.data["field"] is None:
            raise SceneError("el campo sólo se calcula con «motor: bloch» y «susceptibilidad: verdadero»")
        body = self.body.volume
        ppm = self.data["field"] / (42.577 * self.args["campo"])
        top = float(np.percentile(np.abs(ppm), 99.5))
        return Volume(ppm, body.grid, "desvío del campo [ppm]", name=self.titled("campo"), cmap="campo", vmin=-top,
                      vmax=top, masks=shown_masks(body), at=self.body.center, patient=isinstance(self.body, Body3D))


@component("resonancia_3d", "Simulaciones", "Resonancia magnética del cuerpo: cortes en cualquier orientación o un "
           "volumen.", [
    BODY_3D, Param("secuencia", "opcion", "contraste, como en «resonancia»", default="T1", options=tuple(SEQUENCES)),
    Param("campo", "cantidad", "campo magnético, de los pies a la cabeza", "T", default=1.5, low=0.05, high=10.0),
    Param("orientacion", "opcion", "la de los cortes", default="transversal", options=tuple(ORIENTATIONS)),
    Param("modo", "opcion", "«cortes», uno a uno, o «volumen», todo a la vez y con vóxeles más finos",
          default="cortes", options=("cortes", "volumen")),
    Param("voxel", "cantidad", "lado del píxel", "mm", low=0.05, high=20.0, auto="1 mm, o la celda del cuerpo"),
    Param("grosor", "cantidad", "grosor del corte", "mm", low=0.1, high=100.0, auto="5 mm, y en un volumen, el píxel"),
    Param("separacion", "cantidad", "hueco entre un corte y el siguiente", "mm", default=0.0, low=0.0, high=100.0),
    Param("corte", "cantidad", "coordenada del corte que enseña «imagen»: x en los transversales, y en los sagitales, "
          "z en los coronales", "mm", auto="el centro, o la fractura"),
    Param("senal_ruido", "cantidad", "relación señal a ruido en el músculo; 0 = sin ruido", default=40.0, low=0.0,
          high=1e6),
    Param("motor", "opcion", "«ecuacion» usa la señal de cada tejido; «bloch» simula los espines, con el perfil del "
          "corte, la grasa desplazada y el campo que deforman los tejidos y el aire", default="ecuacion",
          options=("ecuacion", "bloch")),
    Param("ancho_banda", "cantidad", "velocidad de lectura por píxel: más alta, menos desplazamiento de la grasa",
          "Hz", low=1.0, high=1e5, auto="130 Hz, o lo que quepa en el eco", advanced=True),
    Param("susceptibilidad", "logico", "si los tejidos y el aire deforman el campo", auto="sí, con «bloch»",
          advanced=True),
    _NOISE_SEED,
], example="resonancia_3d craneo { cuerpo: cabeza, secuencia: T2, orientacion: sagital }", properties={
    "volumen": "el volumen entero, para recorrerlo", "imagen": "el corte más cercano a «corte»",
    "campo": "cuánto se desvía el campo en cada punto (con «bloch»)"},
    notes="Cada corte se calcula como si se adquiriera solo: los pulsos de uno no saturan a sus vecinos.")
def _build_resonance_3d(args: Args, ctx, name):
    return Resonance3D("resonancia_3d", args, ctx, name)
