"""Ultrasonido focalizado en el cuerpo en tres dimensiones: transductor y campo de presión."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from ..core.grid import Grid2D
from ..core.grid3d import Grid3D
from ..materials.acoustic import ACOUSTIC
from ..materials.tissues import tissue_keys
from ..particles.sources import gantry
from ..phantoms import Phantom
from ..phantoms.limb3d import CutCells
from ..phantoms.variability3d import roughen, with_bone_porosity
from ..phantoms.organs import ORGAN_INDEX
from ..ultrasound.focused import Transducer, settling_time, simulate_focused
from ..ultrasound.safety import MECHANICAL_LIMIT, mechanical_index
from .bodies import MM, outlines
from .context import Estimate
from .errors import SceneError
from .registry import Child, Param, component
from .simulations import (_HEAT, _RESOLUTION, DEVICE, MOVIE_FRAMES, Simulation3D, _movie, _movie_data, _movie_step,
                          _param_error, _rate, backend)
from .units import LENGTH, NONE, PRESSURE, Quantity, make
from .values import Args, Curve, Curves, Image, Movie, SceneObject, Volume
from .views import Beamlines, VolumeView
from .volumes import shown_masks

NPML = 10
_BORDER = NPML + 4  # la capa absorbente y las celdas entre las que se reparte la superficie del transductor
_FARTHEST = 500.0  # mm
_PLANES = {"x": ("transversal", "y", "z"), "y": ("sagital", "x", "z"), "z": ("coronal", "x", "y")}


@component("transductor", "Equipo", "Transductor de ultrasonido focalizado: un cuenco, o un disco plano.", [
    Param("foco", "punto_3d", "dónde se concentra el haz; con un disco, el punto al que apunta", "mm",
          auto="el centro del cuerpo, de la fractura o de la primera lesión"),
    Param("angulo", "cantidad", "desde dónde: 0 es por delante, 90 por la izquierda del paciente, 180 por detrás",
          "grados", default=0.0, low=-360.0, high=360.0),
    Param("direccion", "cantidad", "hacia dónde emite, como vector [x, y, z]; sustituye a «angulo». [-1, 0, 0] es "
          "desde lo alto de la cabeza", many=True, auto="la del ángulo"),
    Param("forma", "opcion", "cuenco, que se enfoca solo, o disco plano", default="cuenco",
          options=("cuenco", "disco")),
    Param("diametro", "cantidad", "de borde a borde", "mm", default=64.0, low=1.0, high=400.0),
    Param("distancia", "cantidad", "del centro del transductor al foco; en un cuenco es también su radio de curvatura",
          "mm", low=1.0, high=_FARTHEST, auto="64 mm (o el diámetro, si es mayor), y más si hace falta para que quede "
          "fuera del cuerpo"),
    Param("frecuencia", "cantidad", "frecuencia; el tiempo de cálculo crece con su cuarta potencia", "kHz",
          default=250.0, low=20.0, high=5000.0),
    Param("presion", "cantidad", "la que emite, en su superficie", "kPa", default=100.0, low=0.0, high=1e4),
    Param("elementos", "entero", "piezas en las que se divide, cada una con su fase", default=1, low=1, high=2048),
    Param("corregir", "logico", "adelanta o retrasa cada elemento para que todas las ondas lleguen al foco a la vez, "
          "compensando el hueso que atraviesan", default=False),
], example="transductor { foco: [1655, 30, 165] mm, angulo: 90 grados, frecuencia: 250 kHz }",
    notes="Va dentro de «onda_3d». Con «corregir» se simula antes la onda al revés, desde el foco: tarda el doble.")
def _build_transducer(args: Args, ctx, name):
    if args["direccion"] is not None and (len(args["direccion"]) != 3 or not any(args["direccion"])):
        raise _param_error("«direccion» son tres números, y no todos cero: [x, y, z]", "direccion")
    if args["forma"] == "cuenco" and args["distancia"] and args["diametro"] > 2 * args["distancia"]:
        raise _param_error(f"un cuenco de {args['distancia']:g} mm de radio no puede medir más de "
                           f"{2 * args['distancia']:g} mm", "diametro")
    if args["corregir"] and args["elementos"] < 2:
        raise _param_error("para corregir hacen falta varios elementos", "corregir", "Por ejemplo, «elementos: 128».")
    return SceneObject("transductor", args)


class Sonication(Simulation3D):
    main = "presion eje resumen"

    def prepare(self) -> None:
        inside = self.args.of_type("transductor")
        if not inside:
            raise SceneError("«onda_3d» necesita un transductor", hint="Añade dentro: transductor { }")
        self.source = inside[0]
        a = self.a = self.source.args
        self.backend = backend(self.args)
        self.frequency = 1e3 * a["frecuencia"]
        solids = self.body.solids
        self.focus = MM * np.array(a["foco"]) if a["foco"] is not None else np.array(
            solids[0].center if solids and self.body.fracture is None else self.body.center)
        for v, name, axis in zip(self.focus, "xyz", (self.body.native.x, self.body.native.y, self.body.native.z)):
            if not axis[0] <= v <= axis[-1]:
                raise SceneError(f"el foco queda fuera de la región «{self.body.region}»", self.source.span,
                                 f"{name} va de {1e3 * axis[0]:.0f} a {1e3 * axis[-1]:.0f} mm.")
        way = np.array(a["direccion"] if a["direccion"] is not None else gantry(a["angulo"]), float)
        self.way = way / np.linalg.norm(way)
        near = max(64.0, a["diametro"])
        distance = a["distancia"] or self._free_distance(near) or near
        self.transducer, self.distance = self._at(distance), distance * MM
        self.dx = self._cell()
        rough = self.args["rugosidad_hueso"]
        if rough is not None and rough * MM > 0.5 * self.dx:
            raise _param_error(f"con celdas de {1e3 * self.dx:.3g} mm no cabe una rugosidad de {rough:g} mm: el máximo "
                               f"es media celda, {0.5e3 * self.dx:.3g} mm", "rugosidad_hueso",
                               "Baja la rugosidad o la «resolucion».")
        self.grid = self._grid()
        self._check_place()
        self.wait = self.args["duracion"] * 1e-6 if self.args["duracion"] else settling_time(self.grid, self.transducer)

    def _at(self, distance: float) -> Transducer:
        """El transductor a ``distance`` mm del foco."""
        a, far = self.a, distance * MM
        return Transducer(tuple(self.focus - far * self.way), tuple(self.way), a["diametro"] * MM,
                          far if a["forma"] == "cuenco" else None, a["elementos"])

    def _overlap(self, transducer: Transducer) -> float:
        """Parte de la superficie del transductor que queda dentro del cuerpo."""
        g, organs = self.body.native, self.body.organs
        where = transducer.points(0.02 * transducer.diameter)[0]
        at = np.rint((where - [g.x0, g.y0, g.z0]) / g.dx).astype(int)
        at = at[np.all((at >= 0) & (at < [g.nx, g.ny, g.nz]), axis=1)]
        return np.count_nonzero(organs[at[:, 2], at[:, 1], at[:, 0]] != ORGAN_INDEX["outside"]) / len(where)

    def _free_distance(self, start: float) -> float | None:
        """La menor distancia (mm), desde ``start`` y de 2 en 2, con la que el transductor no toca el cuerpo."""
        return next((d for d in np.arange(start, _FARTHEST + 1, 2.0) if self._overlap(self._at(d)) <= 0.01), None)

    def _cell(self) -> float:
        # La celda del «cuerpo_3d» es la de sus mapas: aquí manda la frecuencia
        auto, fixed = self.elastic_dx(self.frequency), self.args["resolucion"]
        if fixed and fixed * MM > 1.5 * auto:
            self.warn(f"con celdas de {fixed:.3g} mm el campo será poco preciso: se recomiendan {auto / MM:.2g} mm")
        return fixed * MM if fixed else auto

    def _grid(self) -> Grid3D:
        """La malla: el transductor, el camino hasta el foco y ``margen`` alrededor de él."""
        where, margin = self.transducer.points(0.02 * self.transducer.diameter)[0], self.args["margen"] * MM
        low = np.minimum(where.min(axis=0), self.focus - margin)
        high = np.maximum(where.max(axis=0), self.focus + margin)
        n = np.ceil((high - low) / self.dx).astype(int) + 1 + 2 * _BORDER
        start = 0.5 * (low + high) - 0.5 * (n - 1) * self.dx
        return Grid3D(*(int(v) for v in n), self.dx, *(float(v) for v in start))

    def _check_place(self) -> None:
        body, native = self.body, self.body.native
        inside = self._overlap(self.transducer)
        if inside > 0.01:
            free = self._free_distance(self.a["distancia"] or _FARTHEST)
            hint = "" if free is None else f"con «distancia: {free:.0f} mm» queda fuera"
            if inside > 0.3:
                raise SceneError("el transductor se mete en el cuerpo", self.source.span,
                                 f"{hint or 'cambia el ángulo o hazlo más pequeño'}.".capitalize())
            self.warn(f"un {100 * inside:.0f} % del transductor queda dentro del cuerpo" + (hint and f": {hint}"))
        filled = body.organs != ORGAN_INDEX["outside"]
        for face, beyond, edge in ((filled[:, :, 0], self.grid.x[0] < native.x[0], native.x[0]),
                                   (filled[:, :, -1], self.grid.x[-1] > native.x[-1], native.x[-1])):
            if beyond and face.any():
                self.warn(f"la región «{body.region}» se acaba en x = {1e3 * edge:.0f} mm y más allá se simula agua: "
                          "usa una región más grande o menos «margen»")

    def estimate(self) -> Estimate:
        keys = self.body.tissue_keys()
        fastest = max(ACOUSTIC[k].c_p for k in keys)
        steps = (self.wait + 7 / self.frequency) * 1.1 * fastest * 2.02 / (0.9 * self.dx)
        shots, cells = 2 if self.a["corregir"] else 1, self.grid.size
        return Estimate(float(cells) * steps * shots, _rate("elastico_3d"), cells * 160 / 1e6,
                        f"{self.a['frecuencia']:g} kHz, celdas de {1e3 * self.dx:.2g} mm, {cells / 1e6:.2g} millones "
                        f"de celdas, {steps * shots:.0f} pasos{self.device()}")

    # --- montaje ------------------------------------------------------------
    def _outline(self) -> Beamlines:
        """El borde del transductor, su perfil en dos planos y los rayos que van del borde al foco (mm)."""
        t, axis = self.transducer, self.transducer.axis
        side = np.cross(axis, np.eye(3)[np.argmin(np.abs(axis))])
        side /= np.linalg.norm(side)
        other = np.cross(axis, side)
        rim_center = np.array(t.vertex) + t.height * axis
        turn = np.linspace(0, 2 * np.pi, 49)
        rim = rim_center + 0.5 * t.diameter * (np.cos(turn)[:, None] * side + np.sin(turn)[:, None] * other)
        lines = [rim]
        across = np.linspace(-0.5, 0.5, 25) * t.diameter
        depth = np.zeros(25) if t.radius is None else t.radius - np.sqrt(np.maximum(t.radius**2 - across**2, 0.0))
        for s in (side, other):
            lines.append(np.array(t.vertex) + depth[:, None] * axis + across[:, None] * s)
        if t.radius is not None:
            lines += [np.array([rim[k], self.focus]) for k in (0, 12, 24, 36)]
        return Beamlines(f"transductor, {self.a['frecuencia']:g} kHz",
                         [[tuple(round(float(1e3 * v), 2) for v in p) for p in line] for line in lines])

    def setup_view(self) -> VolumeView:
        """El cuerpo con el transductor en su sitio."""
        (view,) = self.body.views()
        return replace(view, title=self.titled("montaje"), at=tuple(float(v) for v in self.focus),
                       beams=(self._outline(),))

    # --- cálculo ------------------------------------------------------------
    def _plane(self) -> str:
        """Eje perpendicular al corte de la película: el coronal, sagital o transversal que mejor contiene el haz."""
        return "xyz"[int(np.argmin(np.round(np.abs(self.way), 6)))]

    def compute(self, progress) -> dict:
        ph, _ = self.body.on_grid(self.grid, outside="water")
        a = self.args
        if a["porosidad_cortical"] is not None or a["porosidad_trabecular"] is not None:
            cortical, trabecular = (0.01 * (a[k] or 0.0) for k in ("porosidad_cortical", "porosidad_trabecular"))
            ph = with_bone_porosity(ph, cortical, trabecular, MM * a["correlacion_hueso"], a["semilla_hueso"])
        ph.cut = CutCells.find(self.grid, ph.labels, lambda moved: self.body.on_grid(moved, outside="water")[0].labels)
        if a["rugosidad_hueso"]:
            ph.cut = roughen(ph.cut, self.grid, MM * a["rugosidad_hueso"], MM * a["correlacion_hueso"],
                             a["semilla_hueso"])
        g, normal = self.grid, self._plane()
        k, j, i = g.index_of(*self.focus)
        r = simulate_focused(ph, self.transducer, self.frequency, 1e3 * self.a["presion"],
                             correct_to=tuple(self.focus) if self.a["corregir"] else None, duration=self.wait,
                             npml=NPML, plane=(normal, {"x": i, "y": j, "z": k}[normal]), frames=MOVIE_FRAMES,
                             backend=self.backend, progress=progress)
        cut = {"x": np.s_[:, :, i], "y": np.s_[:, j], "z": np.s_[k]}[normal]
        flat = self._flat(ph, normal, cut)
        step = _movie_step(flat)
        inner = (slice(_BORDER, -_BORDER),) * 3
        axis, water = self._along(r)
        out = {**_movie_data(flat, [f[::step, ::step] for f in r.frames], r.times, _BORDER), "normal": normal,
               "outlines": outlines(flat), "labels": ph.labels[inner].copy(),
               "masks": {name: m[inner].copy() for name, m in shown_masks(ph).items()},
               "outside": (ph.organs == ORGAN_INDEX["outside"])[inner],
               "pressure": r.pressure[inner].astype(np.float32), "heat": r.heat[inner].astype(np.float32),
               "axis": axis, "water": water, "phases": r.phases,
               "grid": Grid3D(*(n - 2 * _BORDER for n in (g.nx, g.ny, g.nz)), g.dx,
                              *(float(a[_BORDER]) for a in (g.x, g.y, g.z)))}
        index = float(mechanical_index(out["pressure"][self._soft(out)].max(initial=0.0), self.frequency))
        if index > MECHANICAL_LIMIT:
            self.warn(f"el índice mecánico llega a {index:.2f} en el tejido blando, por encima de {MECHANICAL_LIMIT} "
                      "(el límite de la FDA y el nivel de riesgo no significativo de ITRUSST): ahí la presión negativa "
                      "podría cavitar un tejido con burbujas, que este modelo no simula")
        return out

    def _flat(self, ph, normal: str, cut) -> Phantom:
        """Corte de ``ph`` por el foco, con los ejes de ``_PLANES``."""
        g = self.grid
        _, across, down = _PLANES[normal]
        size, start = {"x": g.nx, "y": g.ny, "z": g.nz}, {"x": g.x0, "y": g.y0, "z": g.z0}
        labels = ph.labels[cut].copy()
        return Phantom(Grid2D(size[across], size[down], g.dx, start[across], start[down]), labels,
                       {k: m[cut].copy() for k, m in ph.masks.items()}, np.zeros(labels.shape, np.float32), {})

    def _along(self, r) -> tuple[dict, np.ndarray]:
        """Presión en el eje del haz, y la que habría con el mismo transductor en agua."""
        far = self.distance + self.args["margen"] * MM
        s = np.arange(2 * self.dx, far, 0.5 * self.dx)
        points = np.array(self.transducer.vertex) + s[:, None] * self.way
        water = np.abs(self.transducer.in_water(*points.T, self.frequency, 1e3 * self.a["presion"]))
        return {"s": s, "p": _sample(r.pressure, self.grid, points)}, water

    # --- resultados ---------------------------------------------------------
    def _soft(self, d: dict | None = None) -> np.ndarray:
        """Celdas de tejido blando a menos de ``margen`` del foco pedido: donde se busca el máximo."""
        d = self.data if d is None else d
        g = d["grid"]
        soft = np.array([ACOUSTIC[k].c_s == 0 and k != "air" for k in tissue_keys()])[d["labels"]] & ~d["outside"]
        r2 = sum((a - f) ** 2 for a, f in zip(np.meshgrid(g.z, g.y, g.x, indexing="ij", sparse=True), self.focus[::-1]))
        near = soft & (r2 <= (self.args["margen"] * MM) ** 2)
        return near if near.any() else soft

    def _peak(self) -> tuple[np.ndarray, float]:
        """Punto (m) de más presión en el tejido blando, y cuánta (Pa)."""
        p, g = np.where(self._soft(), self.data["pressure"], -1.0), self.data["grid"]
        k, j, i = np.unravel_index(int(np.argmax(p)), p.shape)
        return np.array([g.x[i], g.y[j], g.z[k]]), float(max(p[k, j, i], 0.0))

    def _volume(self, data, label: str, name: str, dim=NONE, *, top: float) -> Volume:
        d = self.data
        return Volume(data, d["grid"], label, dim, self.titled(name), "calor", 0.0, max(top, 1e-30), d["labels"],
                      d["masks"], tuple(float(v) for v in self._peak()[0]), True, (self._outline(),))

    def prop_presion(self) -> Volume:
        return self._volume(self.data["pressure"], "presión", "amplitud de la presión", PRESSURE,
                            top=self._peak()[1])

    def _intensity(self) -> np.ndarray:
        impedance = np.array([ACOUSTIC[k].density * ACOUSTIC[k].c_p for k in tissue_keys()], np.float32)
        return self.data["pressure"] ** 2 / (2.0 * impedance[self.data["labels"]])

    def prop_intensidad(self) -> Volume:
        w = 1e-4 * self._intensity()
        return self._volume(w, "intensidad [W/cm²]", "intensidad", top=float(w[self._soft()].max()))

    def prop_indice_mecanico(self) -> Volume:
        index = mechanical_index(self.data["pressure"], self.frequency)
        return self._volume(index, "índice mecánico", "índice mecánico", top=float(index[self._soft()].max()))

    def prop_absorcion(self) -> Volume:
        q = self.data["heat"]
        return self._volume(q, "potencia absorbida", "potencia absorbida", _HEAT, top=float(q.max()))

    def prop_pelicula(self) -> Movie:
        name, *axes = _PLANES[self.data["normal"]]
        return replace(_movie(self.data, "presión", self.titled(f"la onda en el corte {name}")), axes=tuple(axes))

    def prop_corte(self) -> Image:
        d, g = self.data, self.data["grid"]
        name, across, down = _PLANES[d["normal"]]
        k, j, i = g.index_of(*self.focus)
        cut = {"x": np.s_[:, :, i], "y": np.s_[:, j], "z": np.s_[k]}[d["normal"]]
        return Image(d["pressure"][cut], getattr(g, across), getattr(g, down), "presión", PRESSURE,
                     self.titled(f"presión en el corte {name}"), "calor", outlines=d["outlines"], axes=(across, down))

    def prop_eje(self) -> Curves:
        d = self.data
        s = d["axis"]["s"]
        return Curves([Curve(s, p, LENGTH, PRESSURE, "distancia al transductor", "presión", name)
                       for p, name in ((d["axis"]["p"], "en el cuerpo"), (d["water"], "en agua"))],
                      self.titled("presión en el eje del haz"))

    def prop_foco(self) -> list:
        return [make(float(v), LENGTH) for v in self._peak()[0]]

    def _width(self, at: np.ndarray, way: np.ndarray, peak: float) -> float:
        """Anchura (m) de lo que pasa de la mitad de ``peak`` alrededor de ``at`` en esa dirección."""
        g = self.data["grid"]
        s = np.arange(0.0, g.dx * max(g.shape), 0.1 * g.dx)
        total = 0.0
        for sign in (1.0, -1.0):
            p = _sample(self.data["pressure"], g, at + sign * s[:, None] * way)
            total += s[np.argmax(p < 0.5 * peak)] if np.any(p < 0.5 * peak) else np.inf
        return total

    def prop_resumen(self) -> SceneObject:
        from .analysis import Table

        d, g = self.data, self.data["grid"]
        at, peak = self._peak()
        k, j, i = g.index_of(*self.focus)
        side = np.cross(self.way, np.eye(3)[np.argmin(np.abs(self.way))])
        side /= np.linalg.norm(side)
        across = np.mean([self._width(at, v, peak) for v in (side, np.cross(self.way, side))])
        kk, jj, ii = g.index_of(*at)
        bone = np.array([ACOUSTIC[key].c_s > 0 for key in tissue_keys()])[d["labels"]]
        in_water = float(np.interp(self.distance, d["axis"]["s"], d["water"]))
        rows = [("del transductor al foco elegido", make(self.distance, LENGTH)),
                ("presión en el foco elegido", make(float(d["pressure"][k, j, i]), PRESSURE)),
                ("la misma, en agua", make(in_water, PRESSURE)),
                ("presión más alta en tejido blando cerca del foco", make(peak, PRESSURE)),
                ("lo que se ha desplazado el máximo", make(float(np.linalg.norm(at - self.focus)), LENGTH)),
                ("largo del foco a −6 dB", make(self._width(at, self.way, peak), LENGTH)),
                ("ancho del foco a −6 dB", make(float(across), LENGTH)),
                ("intensidad en el máximo [W/cm²]", 1e-4 * float(self._intensity()[kk, jj, ii])),
                ("índice mecánico", float(mechanical_index(peak, self.frequency)))]
        if bone.any():
            rows.append(("presión más alta en hueso", make(float(d["pressure"][bone].max()), PRESSURE)))
        rows = [(name, "más de lo simulado" if isinstance(v, Quantity) and np.isinf(v.value) else v)
                for name, v in rows]
        return Table("tabla", Args({"columnas": ("", "valor"), "fila": tuple(rows),
                                    "titulo": self.titled("resumen")}, {}, []))


def _sample(a: np.ndarray, g: Grid3D, points: np.ndarray) -> np.ndarray:
    """Valor de ``a`` en ``points`` ``(n, 3)`` (x, y, z en m), interpolando entre celdas; cero fuera de la malla."""
    at = (points - [g.x0, g.y0, g.z0]) / g.dx
    base = np.floor(at).astype(int)
    t = at - base
    out = np.zeros(len(points))
    for n in np.ndindex(2, 2, 2):
        cell = base + n
        valid = np.all((cell >= 0) & (cell < [g.nx, g.ny, g.nz]), axis=1)
        w = np.prod(np.where(n, t, 1 - t), axis=1)
        i, j, k = cell[valid].T
        out[valid] += w[valid] * a[k, j, i]
    return out


@component("onda_3d", "Simulaciones", "Ultrasonido focalizado en el cuerpo en tres dimensiones, con su paso por el "
           "hueso.", [
    Param("cuerpo", "objeto", "lo que se examina", types=("cuerpo_3d",), required=True),
    Param("margen", "cantidad", "lo que se simula alrededor del foco y más allá de él", "mm", default=20.0, low=5.0,
          high=200.0),
    Param("duracion", "cantidad", "lo que se deja propagar la onda antes de medir", "us", low=1.0,
          auto="el doble de lo que tarda en cruzarlo todo", advanced=True),
    Param("porosidad_cortical", "cantidad", "cuánto varía la porosidad de la cortical de una celda a otra (desviación "
          "típica, en puntos de porcentaje) en torno al 5 % de la tabla", "%", low=0.0, high=30.0,
          auto="la de la tabla en todas las celdas", advanced=True),
    Param("porosidad_trabecular", "cantidad", "lo mismo para el hueso esponjoso, en torno al 80 % de poros de la "
          "tabla", "%", low=0.0, high=30.0, auto="la de la tabla en todas las celdas", advanced=True),
    Param("rugosidad_hueso", "cantidad", "desviación típica de la rugosidad de la superficie del hueso; no puede "
          "pasar de media celda", "mm", low=0.0, high=5.0, auto="superficie lisa", advanced=True),
    Param("correlacion_hueso", "cantidad", "tamaño de las manchas de la porosidad y la rugosidad del hueso", "mm",
          default=5.0, low=0.5, high=50.0, advanced=True),
    Param("semilla_hueso", "entero", "otra semilla da otro hueso con la misma estadística", default=0, low=0,
          advanced=True),
    replace(_RESOLUTION, high=20.0), DEVICE,
], example="""onda_3d foco {
  cuerpo: cabeza
  transductor { foco: [1655, 30, 165] mm, angulo: 90 grados, frecuencia: 250 kHz }
}""", properties={
    "presion": "amplitud de la presión sobre la anatomía", "eje": "presión en el eje del haz, y la que habría en agua",
    "resumen": "tabla con la presión, el tamaño y el desplazamiento del foco", "intensidad": "en W/cm²",
    "indice_mecanico": "presión máxima en MPa entre la raíz de la frecuencia en MHz; pasa de 1.9, el límite de la FDA, "
    "donde la presión negativa podría cavitar un tejido con burbujas",
    "absorcion": "potencia que se queda en los tejidos (W/m³); es lo que usa «calentamiento»",
    "corte": "la presión en el corte por el foco", "pelicula": "la onda propagándose en ese corte",
    "foco": "punto [x, y, z] del tejido blando con más presión"},
    children=(Child("transductor", "la fuente", many=False, starter=True),),
    notes="Onda continua, con el cuerpo rodeado de agua como en una bolsa de acoplamiento. El hueso lleva sus ondas "
          "transversales. La porosidad y la rugosidad del hueso son estadísticas, no las de un hueso medido: varían "
          "de una celda a otra, no se dibujan poros. El modelo es lineal: por encima de unos megapascales en el foco "
          "la onda real tiene armónicos que aquí no salen. Es una herramienta para aprender e investigar, no para "
          "tratar a nadie.")
def _build_sonication(args: Args, ctx, name):
    return Sonication("onda_3d", args, ctx, name)
