"""Ecografía del cuerpo en volumen: sonda matricial apoyada en la piel e imagen en tres dimensiones."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from ..core.grid import Grid2D
from ..core.grid3d import Grid3D
from ..materials.acoustic import ACOUSTIC
from ..phantoms import Phantom
from ..phantoms.limb3d import Phantom3D
from ..phantoms.organs import ORGAN_INDEX, ORGANS
from ..phantoms.phantom import TISSUE_INDEX
from ..ultrasound.elastic3d import elastic_medium_3d
from ..ultrasound.medium import default_mechanisms
from ..ultrasound.matrix import (METHODS, Emission, MatrixArray, image_grid, scan_duration, simulate_volume,
                                 speckle_density)
from .bodies import MM, outlines
from .context import Estimate
from .errors import SceneError
from .light3d import facing
from .registry import Child, Param, component
from .simulations import (_NOISE_SEED, _RESOLUTION, _SHOCK, BODY_3D, DEVICE, MOVIE_FRAMES, Simulation3D, _elastic_dt,
                          _movie, _movie_data, _movie_step, _param_error, _rate, _shock_ratio, backend)
from .units import NONE, TIME
from .values import Args, Curve, Curves, Image, Movie, SceneObject, Volume
from .views import Beamlines, VolumeView
from .volumes import Body3D, lines_in_mm, shown_masks, skin_point

C0 = 1540.0
NPML = 16
_EDGE = NPML + 3  # celdas por encima de la sonda, y a los lados de lo que se ve
_GEL = 1e-3  # m entre la sonda y el punto más saliente de la piel
_BEYOND, _DEEPEST = 10e-3, 40e-3  # m: lo que se ve más allá del punto al que se apunta, y el máximo si no se pide más
_SOFT_SPEEDUP = 5.0  # lo que se gana si no hay hueso: ni ondas transversales ni M-PML en la capa (medido)


@component("sonda_matricial", "Equipo", "Sonda de ecografía con los elementos en cuadrícula, para ver en volumen.", [
    Param("apunta", "punto_3d", "punto del cuerpo al que mira su centro", "mm",
          auto="el centro del cuerpo, de la fractura o de la primera lesión"),
    Param("angulo", "cantidad", "por qué lado se apoya: 0 es por delante, 90 por la izquierda del paciente, 180 por "
          "detrás", "grados", low=-360.0, high=360.0, auto="0"),
    Param("direccion", "cantidad", "hacia dónde mira, como vector [x, y, z]; sustituye a «angulo». [-1, 0, 0] es "
          "desde lo alto de la cabeza", many=True, auto="la del ángulo"),
    Param("giro", "cantidad", "la gira sobre sí misma; con 0, su primer lado va a lo largo del cuerpo", "grados",
          default=0.0, low=-360.0, high=360.0),
    Param("frecuencia", "cantidad", "frecuencia central; el tiempo de cálculo crece con su cuarta potencia", "MHz",
          default=1.5, low=0.05, high=10.0),
    Param("elementos", "entero", "cuántos tiene en cada lado: uno o dos números", default=(32, 32), many=True, low=2,
          high=256),
    Param("paso", "cantidad", "distancia entre elementos", "mm", low=0.01, high=10.0, auto="media longitud de onda"),
    Param("ancho_banda", "cantidad", "ancho de banda a -6 dB respecto a la frecuencia central", "%", default=60.0,
          low=5.0, high=150.0),
], example="sonda_matricial { apunta: [1080, -60, 110] mm, frecuencia: 1.5 MHz, elementos: [32, 32] }",
    notes="Va dentro de «ecografia_3d».")
def _build_matrix_probe(args: Args, ctx, name):
    if len(args["elementos"]) > 2:
        raise _param_error("«elementos» son uno o dos números", "elementos", "Por ejemplo, [32, 16].")
    return SceneObject("sonda_matricial", args)


class Echo3D(Simulation3D):
    main = "volumen imagen"

    def prepare(self) -> None:
        a, body = self.args, self.body
        probes = a.of_type("sonda_matricial")
        if not probes:
            raise SceneError("«ecografia_3d» necesita una sonda", hint="Añade dentro: sonda_matricial { }")
        self.probe = probes[0]
        p = self.probe.args
        self.backend = backend(a)
        self.whole = isinstance(body, Body3D)
        self.f0 = 1e6 * p["frecuencia"]
        self.harmonic = a["armonico"]
        if a.given("presion") and not self.harmonic:
            raise _param_error("la presión sólo cuenta en la imagen armónica: sin ella la propagación es lineal y la "
                               "imagen no depende de lo fuerte que se emita", "presion", "Pon «armonico: verdadero».")
        self.heard = 2 * self.f0 if self.harmonic else self.f0  # la frecuencia que se escucha
        elements = tuple(p["elementos"]) * (2 if len(p["elementos"]) == 1 else 1)
        self.axes = self._axes(facing(p), p["giro"])
        solids = getattr(body, "solids", [])
        aim = MM * np.array(p["apunta"]) if p["apunta"] is not None else np.array(
            solids[0].center if solids and body.fracture is None else body.center, float)
        rough = p["paso"] * MM if p["paso"] else 0.5 * C0 / self.heard
        self.origin, self.target = self._lean(aim, 0.5 * rough * np.array(elements))
        self.depth = a["profundidad"] * MM if a["profundidad"] else min(self.target + _BEYOND, _DEEPEST)
        if not a["profundidad"] and self.target > self.depth:
            self.warn(f"el punto al que apunta la sonda está a {self.target / MM:.0f} mm y se ve hasta "
                      f"{self.depth / MM:.0f}: para llegar a él, sube «profundidad» (y baja la frecuencia)")
        self.spread = np.tan(np.radians(0.5 * a["campo"])) if a["emision"] == "divergente" else 0.0
        self.focus = a["foco"] * MM if a["foco"] else min(self.target, self.depth)
        reach = 0.5 * rough * np.array(elements) + self.spread * self.depth
        self.tissues = self._below(reach)
        self.dx = self._cell()
        # Si se puede elegir, un número entero de celdas: así todos los elementos son iguales
        pitch = rough if p["paso"] else self.dx * max(round(rough / self.dx), 1)
        pressure = 1e3 * a["presion"] if self.harmonic else MatrixArray.pressure
        self.array = MatrixArray(elements, pitch, f0=self.f0, bandwidth=p["ancho_banda"] / 100, pressure=pressure)
        if self.harmonic and _shock_ratio(self.tissues, self.f0, pressure, self.depth) > 1:
            self.warn(_SHOCK)
        if 0.85 * pitch < self.dx:
            raise _param_error(f"cada elemento sería más estrecho que una celda de {self.dx / MM:.2g} mm", "resolucion",
                               "Sube «paso» o baja «resolucion».")
        self.emissions = self._emissions()
        half = 0.5 * np.array(self.array.size) + self.spread * self.depth
        nx, ny = (2 * (int(np.ceil(h / self.dx)) + _EDGE) for h in half)
        nz = int(np.ceil(self.depth / self.dx)) + 2 * _EDGE
        self.grid = Grid3D(nx, ny, nz, self.dx, -0.5 * (nx - 1) * self.dx, -0.5 * (ny - 1) * self.dx, -_EDGE * self.dx)

    @staticmethod
    def _axes(way: np.ndarray, turn: float) -> np.ndarray:
        """Ejes de la sonda, por filas: sus dos lados y hacia dónde mira."""
        # Con 0 grados el primer lado sigue el eje del cuerpo; mirando a lo largo de él, va de derecha a izquierda
        along = np.eye(3)[0 if abs(way[0]) < 0.9 else 1]
        first = along - (along @ way) * way
        first /= np.linalg.norm(first)
        second = np.cross(way, first)
        c, s = np.cos(np.radians(turn)), np.sin(np.radians(turn))
        return np.array([c * first + s * second, c * second - s * first, way])

    def _lean(self, aim: np.ndarray, half: np.ndarray) -> tuple[np.ndarray, float]:
        """Centro de la sonda apoyada en la piel, y a qué profundidad queda ``aim``."""
        body = self.body
        grid, solid = (body.native, body.organs != ORGAN_INDEX["outside"]) if self.whole else (
            body.volume.grid, ~body.volume.mask("air"))
        way = self.axes[2]
        entry = skin_point(grid, solid, aim, way)
        if entry is None:
            raise SceneError("la sonda no apunta al cuerpo", self.probe.span,
                             "Cambia «apunta» o «angulo» para que apunte a él.")
        before = np.rint((entry - 1.5 * grid.dx * way - [grid.x0, grid.y0, grid.z0]) / grid.dx)
        if self.whole and not np.all((before >= 0) & (before < [grid.nx, grid.ny, grid.nz])):
            raise SceneError("la sonda quedaría dentro del cuerpo: por ese lado se acaba la región, no el paciente",
                             self.probe.span, "Entra por la piel o usa una región más grande.")
        # La piel que antes toca la cara de la sonda, que es plana, sin saltarse ninguna celda del cuerpo
        u, v = (np.linspace(-h, h, int(np.ceil(2 * h / grid.dx)) + 1) for h in half)
        across = [aim + a * self.axes[0] + b * self.axes[1] for a in u for b in v]
        skin = [at for point in across if (at := skin_point(grid, solid, point, way)) is not None]
        # Al afinar la malla el contorno se suaviza, y la piel puede quedar media celda más afuera
        target = max((aim - at) @ way for at in skin) + _GEL + 0.5 * grid.dx
        return aim - target * way, float(target)

    def _below(self, reach: np.ndarray) -> list[str]:
        """Tejidos que hay bajo la sonda: de ellos salen la celda y el paso de tiempo."""
        body, step = self.body, max(self.body.dx, 1e-3)
        u, v = (np.append(np.arange(-r, r, step), r) for r in reach)
        w = np.arange(0.0, self.depth + step, step)
        points = (self.origin + u[:, None, None, None] * self.axes[0] + v[:, None, None] * self.axes[1]
                  + w[:, None] * self.axes[2])
        labels, g = (body.organs, body.native) if self.whole else (body.volume.labels, body.volume.grid)
        n = np.rint((points - [g.x0, g.y0, g.z0]) / g.dx).astype(int)
        n = np.clip(n, 0, np.array([g.nx, g.ny, g.nz]) - 1)
        there = np.unique(labels[n[..., 2], n[..., 1], n[..., 0]])
        if not self.whole:
            return [k for k in body.volume.present_tissues() if TISSUE_INDEX[k] in there and k != "air"] + ["water"]
        added = ["hematoma"] if body.fracture is not None else []
        added += [s.args["material"].key for s in body.solids]
        return list(dict.fromkeys(["water", *(ORGANS[i].tissue for i in there if i), *added]))

    def _cell(self) -> float:
        auto, fixed = self.elastic_dx(self.heard, self.tissues), self.args["resolucion"]
        if fixed and fixed * MM > 1.5 * auto:
            self.warn(f"con celdas de {fixed:.3g} mm la imagen será poco precisa: se recomiendan {auto / MM:.2g} mm")
        return fixed * MM if fixed else auto

    def _emissions(self) -> tuple[Emission, ...]:
        a, kind, array = self.args, self.args["emision"], self.array
        for param, needed, what in (("angulos", ("plana",), "los ángulos son para la emisión plana"),
                                    ("campo", ("divergente",), "«campo» es para la emisión divergente"),
                                    ("foco", ("focalizada",), "el foco es para la emisión focalizada"),
                                    ("disparos", ("focalizada", "sintetica"),
                                     "«disparos» es para las emisiones focalizada y sintética")):
            if a.given(param) and kind not in needed:
                raise _param_error(what, param, f"Pon «emision: {needed[-1]}».")
        if kind == "divergente":
            return (Emission(source=0.5 * max(array.size) / self.spread),)
        if kind != "plana":
            shots = a["disparos"] or [1 if kind == "focalizada" else 4]
            if len(shots) > 2:
                raise _param_error("«disparos» son uno o dos números", "disparos", "Por ejemplo, [4, 1].")
            if kind == "sintetica" and any(n > m for n, m in zip(tuple(shots) * 2, array.elements)):
                raise _param_error("hay más disparos que elementos en un lado de la sonda", "disparos")
            across, down = ((np.arange(n) - 0.5 * (n - 1)) * size / n for n, size in zip(tuple(shots) * 2, array.size))
            if kind == "focalizada":
                return tuple(Emission(focus=(float(u), float(v), self.focus)) for v in down for u in across)
            half = 0.5 * array.pitch  # cada una sale de uno a cuatro elementos vecinos, centrada en ellos
            return tuple(Emission(source=half, center=(float(u), float(v)), aperture=2 * half)
                         for v in half * np.rint(down / half) for u in half * np.rint(across / half))
        tilts = [t for angle in dict.fromkeys(a["angulos"])
                 for t in ([(angle, 0.0), (0.0, angle)] if angle else [(0.0, 0.0)])]
        return tuple(Emission(t) for t in tilts)

    def estimate(self) -> Estimate:
        dt = _elastic_dt(self.dx, self.tissues, self.f0 if self.harmonic else None, dims=3)
        shots, cells = len(self.emissions) * (2 if self.harmonic else 1), self.grid.size
        steps = scan_duration(self.array, self.emissions, self.depth) / dt
        bone = any(ACOUSTIC[k].c_s > 0 for k in self.tissues)
        speed = (1.0 if bone else _SOFT_SPEEDUP) * (0.8 if self.harmonic else 1.0)  # un mecanismo más (medido)
        return Estimate(float(cells) * steps * shots, _rate("elastico_3d") * speed,
                        cells * (300 if self.harmonic else 230) / 1e6,
                        f"{self.f0 / 1e6:.3g} MHz, {self.array.elements[0]} x {self.array.elements[1]} elementos, "
                        f"{shots} emisión(es), {cells / 1e6:.2g} millones de celdas, "
                        f"{steps * shots:.0f} pasos{self.device()}")

    # --- montaje ------------------------------------------------------------
    def _place(self, u: float, v: float, w: float) -> np.ndarray:
        """Punto del cuerpo que está en (u, v, w) para la sonda."""
        return self.origin + np.array([u, v, w]) @ self.axes

    def _gear(self) -> tuple[Beamlines, ...]:
        (a, b), depth = 0.5 * np.array(self.array.size), self.depth
        wide = self.spread * depth
        corners = [(-1, -1), (1, -1), (1, 1), (-1, 1), (-1, -1)]
        face = np.array([self._place(u * a, v * b, 0.0) for u, v in corners])
        back = np.array([self._place(u * a, v * b, -8 * MM) for u, v in corners])
        far = np.array([self._place(u * (a + wide), v * (b + wide), depth) for u, v in corners])
        mark = np.array([self._place(a, 0.0, 0.0), self._place(a, 0.0, -8 * MM)])  # hacia donde crece la x de la imagen
        probe = [face, back, *(np.array(p) for p in zip(face[:4], back[:4])), mark]
        return (Beamlines(f"sonda matricial, {self.f0 / 1e6:g} MHz", lines_in_mm(probe)),
                Beamlines("lo que se ve", lines_in_mm([far, *(np.array(p) for p in zip(face[:4], far[:4]))])))

    def setup_view(self) -> VolumeView:
        if self.whole:
            (view, *_) = self.body.views()
        else:
            ph = self.body.volume
            view = VolumeView.of(Volume(None, ph.grid, tissues=ph.labels, masks=shown_masks(ph)))
        look = self._place(0.0, 0.0, min(self.depth, 15 * MM))
        return replace(view, title=self.titled("montaje"), at=tuple(float(v) for v in look), beams=self._gear())

    # --- cálculo ------------------------------------------------------------
    def _phantom(self) -> Phantom3D:
        """El cuerpo en la malla de la sonda, rodeado de gel."""
        g = self.grid
        steps = [axis[:, None] * way for axis, way in zip((g.x, g.y, g.z), self.axes)]
        if self.whole:
            low = self.origin + sum(s.min(axis=0) for s in steps)
            size = np.rint(sum(np.ptp(s, axis=0) for s in steps) / g.dx + 0.49).astype(int) + 1
            own = Grid3D(*(int(n) for n in size), g.dx, *(float(v) for v in low))
            source = self.body.on_grid(own, outside="water")[0]
        else:
            source = self.body.drawn(g.dx, "water")
            own = source.grid
        corner = (self.origin - [own.x0, own.y0, own.z0]) / own.dx
        last = np.array([own.nx, own.ny, own.nz]) - 1
        masks = {name: np.empty(g.shape, bool) for name in shown_masks(source)}
        labels = np.empty(g.shape, source.labels.dtype)
        flat = steps[1][:, None] + steps[0]
        for k, down in enumerate(steps[2]):
            i, j, n = np.moveaxis(np.clip(np.rint(corner + (flat + down) / own.dx).astype(int), 0, last), -1, 0)
            labels[k] = source.labels[n, j, i]
            for name, m in masks.items():
                m[k] = source.masks[name][n, j, i]
        return Phantom3D(g, labels, masks)

    def compute(self, progress) -> dict:
        a, ph, g = self.args, self._phantom(), self.grid
        medium = elastic_medium_3d(ph, self.f0, default_mechanisms(self.harmonic), nonlinear=self.harmonic)
        medium = speckle_density(ph, medium, rng=np.random.default_rng(a["semilla"]), heard=self.heard)
        half = 0.5 * (np.array(self.array.size) - self.array.pitch) + self.spread * self.depth
        image = image_grid(self.array, self.depth, C0, tuple(half), self.heard)
        shots = len(self.emissions) * (2 if self.harmonic else 1)
        frames = max(int(self.estimate().work / g.size / shots / MOVIE_FRAMES), 1)
        s = simulate_volume(ph, self.array, self.emissions, image, C0, NPML, medium=medium, beamformer=a["formador"],
                            tgc_db_per_cm=a["ganancia"], noise_db=a["ruido"],
                            rng=np.random.default_rng(a["semilla_ruido"]), backend=self.backend, snapshot_every=frames,
                            progress=progress, harmonic=self.harmonic)
        envelope = s.envelope
        if self.spread:  # fuera de la pirámide no llega el haz
            for axis, half in ((image.x, self.array.size[0]), (image.y[:, None], self.array.size[1])):
                envelope = np.where(np.abs(axis) <= 0.5 * half + self.spread * image.z[:, None, None], envelope, 0.0)
        middle = ph.slice_y(0.0)
        flat = Phantom(middle.grid, middle.labels, middle.masks, middle.heterogeneity, {})
        step = _movie_step(flat)
        apparent = self._apparent(ph, image)
        return {**_movie_data(flat, [f[::step, ::step] for f in s.snapshots], s.snapshot_times, _EDGE),
                "envelope": envelope, "image": image, "labels": apparent(ph.labels),
                "masks": {name: apparent(m) for name, m in ph.masks.items()},
                "rf": s.rf[0][self.array.elements[1] // 2].astype(np.float32), "t": s.t}

    @staticmethod
    def _apparent(ph: Phantom3D, image: Grid3D):
        """Función que lleva un mapa a los vóxeles de la imagen, en la profundidad a la que los pone el ecógrafo.

        El ecógrafo pasa el tiempo a profundidad como si todo fuera a 1540 m/s, igual que en 2D
        (``analysis.resample_mask_apparent_depth``).
        """
        g = ph.grid
        i, j = (np.abs(axis[:, None] - own).argmin(axis=1) for axis, own in ((image.x, g.x), (image.y, g.y)))
        slowness = C0 * g.dx / ph.property_map(lambda k: ACOUSTIC[k].c_p)[:, j][:, :, i]
        seen = np.cumsum(slowness, axis=0) - 0.5 * slowness
        seen -= seen[g.index_of(0.0, 0.0, 0.0)[0]].copy()
        k = np.empty(image.shape, int)
        for n, m in np.ndindex(image.ny, image.nx):
            k[:, n, m] = np.clip(np.searchsorted(seen[:, n, m], image.z), 0, g.nz - 1)
        return lambda a: a[k, j[:, None], i]

    # --- resultados ---------------------------------------------------------
    def _db(self) -> np.ndarray:
        envelope = self.data["envelope"]
        return np.maximum(20 * np.log10(envelope / envelope.max() + 1e-12), -self.args["rango"])

    def _volume(self, data, label: str, name: str, **options) -> Volume:
        d = self.data
        return Volume(data, d["image"], label, NONE, self.titled(name), masks=d["masks"],
                      at=(0.0, 0.0, min(self.target, float(d["image"].z[-1]))), probe=True, **options)

    def prop_volumen(self) -> Volume:
        name = "ecografía armónica en volumen" if self.harmonic else "ecografía en volumen"
        return self._volume(self._db(), "amplitud [dB]", name, vmin=-self.args["rango"], vmax=0.0)

    def prop_amplitud(self) -> Volume:
        envelope = self.data["envelope"]
        return self._volume(envelope, "amplitud (sin normalizar)", "amplitud del eco", vmin=0.0,
                            vmax=float(np.percentile(envelope, 99.9)))

    def prop_tejidos(self) -> Volume:
        return self._volume(None, "", "tejidos bajo la sonda", tissues=self.data["labels"])

    def _cut(self, normal: str, name: str) -> Image:
        """Corte de la imagen por el eje de la sonda, con ``normal`` el lado que queda perpendicular a él."""
        d, g = self.data, self.data["image"]
        across = {"x": "y", "y": "x"}[normal]
        cut = np.s_[:, g.ny // 2] if normal == "y" else np.s_[:, :, g.nx // 2]
        size = {"x": g.nx, "y": g.ny}[across]
        flat = Phantom(Grid2D(size, g.nz, g.dx, {"x": g.x0, "y": g.y0}[across], g.z0), d["labels"][cut],
                       {k: m[cut] for k, m in d["masks"].items()}, None, {})
        return Image(self._db()[cut], getattr(g, across), g.z, "amplitud [dB]", name=self.titled(name),
                     vmin=-self.args["rango"], vmax=0.0, outlines=outlines(flat), axes=(across, "z"))

    def prop_imagen(self) -> Image:
        return self._cut("y", "corte por el primer lado de la sonda")

    def prop_transversal(self) -> Image:
        return self._cut("x", "corte por el segundo lado de la sonda")

    def prop_pelicula(self) -> Movie:
        return replace(_movie(self.data, "presión", self.titled("propagación del pulso")), axes=("x", "z"))

    def prop_senales(self) -> Curves:
        d = self.data
        return Curves([Curve(d["t"], rf, TIME, NONE, "tiempo", "presión [Pa]", f"elemento {n + 1}")
                       for n, rf in enumerate(d["rf"])], self.titled("lo que oye la fila central"))


@component("ecografia_3d", "Simulaciones", "Ecografía en volumen con una sonda matricial.", [
    BODY_3D, Param("emision", "opcion", "«plana» ilumina lo que queda justo debajo de la sonda; «divergente», una "
                   "pirámide que se abre con la profundidad; «focalizada» concentra la onda en un punto, y sólo se ve "
                   "el doble cono que ilumina; «sintetica» emite desde varios puntos de la sonda, uno tras otro, y al "
                   "sumarlos queda enfocado todo el volumen", default="plana",
                   options=("plana", "divergente", "focalizada", "sintetica")),
    Param("angulos", "cantidad", "inclinaciones de las ondas planas que se suman; cada una se emite dos veces, "
          "inclinada hacia cada lado de la sonda", "grados", default=(0.0,), many=True, low=-45.0, high=45.0),
    Param("campo", "cantidad", "ángulo entero de la pirámide, con «emision: divergente»", "grados", default=40.0,
          low=5.0, high=100.0),
    Param("foco", "cantidad", "profundidad del foco, con «emision: focalizada»", "mm", low=1.0, high=300.0,
          auto="la del punto al que apunta la sonda"),
    Param("disparos", "entero", "cuántos haces, o puntos desde los que se emite, se reparten a lo largo de cada lado "
          "de la sonda: uno o dos números. Cada uno es una simulación", many=True, low=1, high=64,
          auto="uno con «focalizada» y cuatro por lado, 16 en total, con «sintetica»"),
    Param("profundidad", "cantidad", "hasta dónde se ve, desde la sonda", "mm", low=3.0, high=300.0,
          auto="10 mm más allá del punto al que apunta, sin pasar de 40"),
    Param("formador", "opcion", "cómo se combinan los canales: das (retardar y sumar), cf (coherencia) o dmas "
          "(retardar, multiplicar y sumar)", default="das", options=METHODS, advanced=True),
    Param("rango", "cantidad", "rango dinámico de la imagen", "dB", default=60.0, low=10.0, high=120.0),
    Param("ganancia", "cantidad", "compensación de la atenuación con la profundidad", "dB/cm", low=0.0, high=20.0,
          auto="0.5 dB/cm por MHz", advanced=True),
    Param("ruido", "cantidad", "ruido electrónico de cada canal respecto a la presión emitida", "dB", low=-200.0,
          high=0.0, auto="sin ruido"),
    Param("armonico", "logico", "imagen armónica: se emite a la frecuencia de la sonda y se escucha al doble, donde "
          "sólo está lo que genera el propio tejido (cuesta unas 30 veces más)", default=False),
    Param("presion", "cantidad", "presión que emite cada elemento, para la imagen armónica", "kPa", default=1000.0,
          low=1.0, high=5000.0, advanced=True),
    Param("semilla", "entero", "otra semilla cambia el grano de la imagen", default=0, low=0, high=2**31,
          advanced=True),
    _RESOLUTION, _NOISE_SEED, DEVICE,
], example="""ecografia_3d eco {
  cuerpo: tramo
  sonda_matricial { frecuencia: 1 MHz, elementos: [24, 24] }
}""", properties={
    "volumen": "la imagen entera (dB), para recorrerla", "imagen": "corte por el centro, a lo largo del primer lado",
    "transversal": "corte por el centro, a lo largo del segundo lado", "amplitud": "amplitud del eco sin comprimir",
    "tejidos": "qué hay de verdad bajo la sonda, en los mismos ejes que la imagen",
    "pelicula": "el pulso propagándose (primera emisión)", "senales": "lo que oye la fila central de elementos"},
    children=(Child("sonda_matricial", "la sonda", many=False, starter=True),),
    notes="Los ejes de la imagen son los de la sonda: x e y a lo largo de sus lados y z en profundidad, con el cero en "
          "el centro de su cara. Cada emisión ilumina todo el volumen, y entre emisión y emisión el tiempo se suma: "
          "tres ángulos son cinco simulaciones, y una apertura sintética de 4 x 4, dieciséis. Con «armonico» la "
          "propagación es no lineal: cada emisión se repite con el pulso invertido y al sumar los ecos se anula la "
          "frecuencia emitida.")
def _build_echo_3d(args: Args, ctx, name):
    return Echo3D("ecografia_3d", args, ctx, name)
