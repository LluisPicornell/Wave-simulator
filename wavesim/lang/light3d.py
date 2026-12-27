"""Luz en el cuerpo en tres dimensiones: láseres, LED y fibras, y lo que recogen los detectores de la piel."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from ..core.grid3d import Grid3D
from ..em.montecarlo3d import LightDetector, LightSource, medium_3d, simulate_light
from ..materials import optical
from ..materials.tissues import TISSUES, tissue_keys
from ..particles._transport import HAS_NUMBA
from ..particles.sources import gantry
from ..phantoms.limb3d import Phantom3D
from ..phantoms.organs import ORGAN_INDEX
from ..phantoms.phantom import TISSUE_INDEX
from .bodies import MM
from .context import Estimate
from .errors import SceneError
from .registry import Child, Param, component
from .simulations import _HEAT, _NOISE_SEED, _RESOLUTION, BODY_3D, PYTHON_SLOWDOWN, Simulation3D, _param_error, _threads
from .units import LENGTH, NONE, POWER, TIME, make
from .values import Args, Curve, SceneObject, Volume
from .views import Beamlines, VolumeView
from .volumes import Body3D, shown_masks, skin_point

_SHOWN_DB = 60.0  # lo que se enseña por debajo del máximo
_AIR = 2  # celdas de aire que se dejan alrededor del cuerpo


def _tissue(number: int) -> str:
    return TISSUES[tissue_keys()[number]].name


def _direction(args: Args, otherwise: np.ndarray | None = None) -> np.ndarray:
    """Hacia dónde mira: su «direccion», su «angulo», o ``otherwise``."""
    if args["direccion"] is not None:
        if len(args["direccion"]) != 3 or not any(args["direccion"]):
            raise _param_error("«direccion» son tres números, y no todos cero: [x, y, z]", "direccion")
        way = np.array(args["direccion"], float)
        return way / np.linalg.norm(way)
    if args["angulo"] is None and otherwise is not None:
        return otherwise
    return np.array(gantry(args["angulo"] or 0.0))


@component("lampara", "Equipo", "Luz que entra en el cuerpo: un láser, un LED o la punta de una fibra.", [
    Param("punto", "punto_3d", "punto al que apunta; con «forma: fibra», donde está la punta", "mm",
          auto="el centro del cuerpo, de la fractura o de la primera lesión"),
    Param("angulo", "cantidad", "desde dónde: 0 es por delante, 90 por la izquierda del paciente, 180 por detrás",
          "grados", low=-360.0, high=360.0, auto="0"),
    Param("direccion", "cantidad", "hacia dónde va, como vector [x, y, z]; sustituye a «angulo». [-1, 0, 0] es "
          "desde lo alto de la cabeza", many=True, auto="la del ángulo"),
    Param("forma", "opcion", "«haz», desde fuera, o «fibra»: un punto dentro del tejido que brilla hacia todas partes",
          default="haz", options=("haz", "fibra")),
    Param("diametro", "cantidad", "el del haz", "mm", default=5.0, low=0.01, high=500.0),
    Param("apertura", "cantidad", "ángulo entero en el que se abre: 0 en un láser, unos 120 grados en un LED",
          "grados", default=0.0, low=0.0, high=180.0),
    Param("perfil", "opcion", "reparto de la luz en el haz; en el gaussiano, «diametro» es el ancho a 1/e²",
          default="uniforme", options=("uniforme", "gaussiano")),
    Param("distancia", "cantidad", "hueco entre la lámpara y la piel", "mm", low=0.0, high=2000.0, auto="apoyada"),
], example="lampara { punto: [1655, 30, 165] mm, angulo: 90 grados, diametro: 5 mm }",
    notes="Va dentro de «luz_3d».")
def _build_lamp(args: Args, ctx, name):
    if args["forma"] == "fibra" and args["punto"] is None:
        raise _param_error("hay que decir dónde está la punta de la fibra", "punto")
    return SceneObject("lampara", args)


@component("fotodetector", "Equipo", "Detector sobre la piel que recoge la luz que sale por ella.", [
    Param("separacion", "cantidad", "distancia en línea recta a la lámpara, por la piel y a lo largo del cuerpo; "
          "positiva, hacia la cabeza", "mm", low=-500.0, high=500.0, auto="la que salga de «punto» y «angulo»"),
    Param("punto", "punto_3d", "punto al que mira", "mm", auto="el de la lámpara"),
    Param("angulo", "cantidad", "por qué lado se apoya, como en «lampara»; 180 más que ella es justo enfrente",
          "grados", low=-360.0, high=360.0, auto="el mismo que la lámpara"),
    Param("direccion", "cantidad", "hacia dónde mira, como vector; sustituye a «angulo»", many=True,
          auto="la del ángulo"),
    Param("diametro", "cantidad", "el de la superficie que recoge", "mm", default=4.0, low=0.1, high=100.0),
], example="fotodetector { separacion: 30 mm }", notes="Va dentro de «luz_3d».")
def _build_photodetector(args: Args, ctx, name):
    if args["separacion"] is not None and any(args[k] is not None for k in ("punto", "angulo", "direccion")):
        raise _param_error("con «separacion» ya se sabe dónde va: sobran «punto», «angulo» y «direccion»", "separacion")
    return SceneObject("fotodetector", args)


class Light3D(Simulation3D):
    main = "fluencia reparto"

    def device(self) -> str:
        return ""

    def prepare(self) -> None:
        a, body = self.args, self.body
        lamps = a.of_type("lampara")
        if not lamps:
            raise SceneError("«luz_3d» necesita una lámpara", hint="Añade dentro: lampara { }")
        self.lamp, self.receivers = lamps[0], a.of_type("fotodetector")
        self.whole = isinstance(body, Body3D)
        self.dx = (a["resolucion"] or 1.0) * MM if self.whole else body.dx
        if not self.whole and a["resolucion"]:
            raise _param_error("en un «segmento_3d» manda la resolución del segmento", "resolucion")
        # Los contornos con los que se busca la piel antes de tener la malla
        grid, solid = (body.native, body.organs != ORGAN_INDEX["outside"]) if self.whole else (
            body.volume.grid, ~body.volume.mask("air"))
        lamp, solids = self.lamp.args, getattr(body, "solids", [])
        self.way = _direction(lamp)
        self.aim = MM * np.array(lamp["punto"]) if lamp["punto"] is not None else np.array(
            solids[0].center if solids and body.fracture is None else body.center, float)
        self.fibre = lamp["forma"] == "fibra"
        self.entry = self.aim if self.fibre else self._skin(grid, solid, self.aim, self.way, self.lamp)
        self.views = [self._looks(d, grid, solid) for d in self.receivers]
        ends = [self._skin(grid, solid, *view, d) for view, d in zip(self.views, self.receivers)]
        margin = a["margen"] * MM + (0.0 if self.fibre else 0.5 * lamp["diametro"] * MM)
        points = np.array([self.entry, *ends])
        self.grid = self._box(grid, solid, points.min(axis=0) - margin, points.max(axis=0) + margin)

    @staticmethod
    def _skin(grid: Grid3D, solid: np.ndarray, point: np.ndarray, way: np.ndarray, who: SceneObject) -> np.ndarray:
        at = skin_point(grid, solid, point, way)
        if at is None:
            raise SceneError(f"la recta de «{who.type}» no pasa por el cuerpo", who.span,
                             "Cambia «punto» o «angulo» para que apunte a él.")
        return at

    def _looks(self, receiver: SceneObject, grid: Grid3D, solid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Punto al que mira un detector y con qué dirección."""
        a = receiver.args
        if a["separacion"] is None:
            return self.aim if a["punto"] is None else MM * np.array(a["punto"]), _direction(a, self.way)
        if self.fibre:
            raise SceneError("«separacion» se mide desde una lámpara apoyada en la piel, y esta es una fibra",
                             receiver.span, "Coloca el fotodetector con «punto» y «angulo».")
        far, along = abs(a["separacion"]) * MM, np.array([np.sign(a["separacion"]), 0.0, 0.0])
        for step in np.arange(0.0, far + grid.dx, 0.25 * grid.dx):
            at = skin_point(grid, solid, self.aim + step * along, self.way)
            if at is None:
                break
            if np.linalg.norm(at - self.entry) >= far:
                return self.aim + step * along, self.way
        raise SceneError(f"a {a['separacion']:g} mm de la lámpara ya no hay piel que mire hacia ella", receiver.span,
                         "Acércalo, o colócalo con «punto» y «angulo».")

    def _box(self, grid: Grid3D, solid: np.ndarray, low: np.ndarray, high: np.ndarray) -> Grid3D:
        """La malla: lo que pide ``margen`` sin salirse del cuerpo más que unas celdas."""
        used = [np.nonzero(solid.any(axis=axes))[0] for axes in ((0, 1), (0, 2), (1, 2))]
        edges = [(axis[n[0]], axis[n[-1]]) for n, axis in zip(used, (grid.x, grid.y, grid.z))]
        low = np.maximum(low, [e[0] - _AIR * self.dx for e in edges])
        high = np.minimum(high, [e[1] + _AIR * self.dx for e in edges])
        if not self.whole:  # un segmento ya tiene sus celdas: sólo se recorta
            low, high = (np.rint((v - [grid.x0, grid.y0, grid.z0]) / self.dx) for v in (low, high))
            low, high = np.maximum(low, 0), np.minimum(high, [grid.nx - 1, grid.ny - 1, grid.nz - 1])
            low, high = (np.array([grid.x0, grid.y0, grid.z0]) + v * self.dx for v in (low, high))
        n = np.maximum(np.rint((high - low) / self.dx).astype(int) + 1, 4)
        return Grid3D(*(int(v) for v in n), self.dx, *(float(v) for v in low))

    def estimate(self) -> Estimate:
        nm, n = self.args["longitud_onda"], self.args["fotones"]
        scatterings = np.mean([optical.mu_s_reduced(k, nm) / (1 - optical.OPTICAL[k].anisotropy) / optical.mu_a(k, nm)
                               for k in ("skin", "fat", "muscle")])
        rate = _threads() ** 0.9 if HAS_NUMBA else 1.0 / PYTHON_SLOWDOWN
        cells = self.grid.size
        return Estimate(n * (2e-5 + 7e-8 * min(scatterings, 600.0)), rate, cells * 8 * (4 + 2 * _threads()) / 1e6,
                        f"{nm:.0f} nm, {n:.2g} fotones, {cells / 1e6:.2g} millones de celdas de "
                        f"{self.dx / MM:.2g} mm")

    # --- montaje ------------------------------------------------------------
    def _gear(self) -> tuple[Beamlines, ...]:
        """La lámpara, con el borde de su haz, y los detectores (mm)."""
        def ring(center: np.ndarray, way: np.ndarray, radius: float) -> np.ndarray:
            side = np.cross(way, np.eye(3)[np.argmin(np.abs(way))])
            side /= np.linalg.norm(side)
            turn = np.linspace(0, 2 * np.pi, 33)[:, None]
            return center + radius * (np.cos(turn) * side + np.sin(turn) * np.cross(way, side))

        def in_mm(lines: list[np.ndarray]) -> list[list[tuple[float, ...]]]:
            return [[tuple(round(float(1e3 * v), 2) for v in p) for p in line] for line in lines]

        a = self.lamp.args
        name = f"{self.args['longitud_onda']:.0f} nm"
        if self.fibre:
            out = [Beamlines(f"fibra, {name}", in_mm([self.aim[None]]))]
        else:
            radius, back = 0.5 * a["diametro"] * MM, max(a["distancia"] or 0.0, 15.0) * MM
            near = ring(self.entry, self.way, radius)
            far = near - back * self.way
            out = [Beamlines(f"lámpara, {name}", in_mm([near, far] + [np.array([near[k], far[k]]) for k in (0, 16)]))]
        grid, solid = self.body.volume.grid, ~self.body.volume.mask("air")
        spots = [ring(self._skin(grid, solid, *view, d), view[1], 0.5 * d.args["diametro"] * MM)
                 for view, d in zip(self.views, self.receivers)]
        return (*out, Beamlines("fotodetectores", in_mm(spots))) if spots else tuple(out)

    def setup_view(self) -> VolumeView:
        (view, *_) = self.body.views()
        if not self.whole:
            return view
        return replace(view, title=self.titled("montaje"), at=tuple(float(v) for v in self.entry), beams=self._gear())

    # --- cálculo ------------------------------------------------------------
    def _phantom(self) -> Phantom3D:
        if self.whole:
            return self.body.on_grid(self.grid)[0]
        whole, g = self.body.volume, self.grid
        k, j, i = whole.grid.index_of(g.x0, g.y0, g.z0)
        window = (slice(k, k + g.nz), slice(j, j + g.ny), slice(i, i + g.nx))
        return Phantom3D(g, whole.labels[window].copy(), {name: m[window].copy() for name, m in whole.masks.items()})

    def _source(self, solid: np.ndarray, entry: np.ndarray) -> LightSource:
        a = self.lamp.args
        if self.fibre:
            return LightSource(tuple(self.aim))
        radius, back = 0.5 * a["diametro"] * MM, a["distancia"]
        if back is None:  # apoyada: lo más cerca que cabe el disco entero sin meterse en la piel
            spread = np.linspace(-radius, radius, 9)
            side = np.cross(self.way, np.eye(3)[np.argmin(np.abs(self.way))])
            side /= np.linalg.norm(side)
            disc = np.array([s * side + t * np.cross(self.way, side) for s in spread for t in spread
                             if s * s + t * t <= radius**2 * 1.001])
            g = self.grid

            def touches(step: float) -> bool:
                at = np.rint((entry - step * self.way + disc - [g.x0, g.y0, g.z0]) / g.dx).astype(int)
                at = at[np.all((at >= 0) & (at < [g.nx, g.ny, g.nz]), axis=1)]
                return bool(solid[at[:, 2], at[:, 1], at[:, 0]].any())

            back = next((s for s in np.arange(0.5, 4 * radius / g.dx + 2, 0.5) if not touches(s * g.dx)), 0.5)
            back *= g.dx / MM
        return LightSource(tuple(entry - back * MM * self.way), tuple(self.way), 2 * radius,
                           np.deg2rad(0.5 * a["apertura"]), a["perfil"] == "gaussiano")

    def compute(self, progress) -> dict:
        a, ph = self.args, self._phantom()
        solid = ~ph.mask("air")
        entry = self.entry if self.fibre else self._skin(self.grid, solid, self.aim, self.way, self.lamp)
        places = [self._skin(self.grid, solid, *view, d) for view, d in zip(self.views, self.receivers)]
        discs = tuple(LightDetector(tuple(p), d.args["diametro"] * MM) for p, d in zip(places, self.receivers))
        if any(d.diameter < 3 * self.dx for d in discs):
            self.warn(f"un fotodetector mide menos de tres celdas de {self.dx / MM:.2g} mm: su superficie sale "
                      "aproximada. Baja «resolucion»")
        medium = medium_3d(ph, a["longitud_onda"])
        try:
            r = simulate_light(medium, self._source(solid, entry), a["fotones"], discs, a["semilla_ruido"],
                               progress=progress)
        except ValueError as e:  # la fibra fuera del tejido
            raise SceneError(str(e), self.lamp.span) from None
        for n, d in enumerate(r.detectors, 1):
            if d.sem > 0.2 * d.fraction or not d.fraction:
                self.warn(f"al fotodetector {n} llegan muy pocos fotones y su medida no vale: sube «fotones», acércalo "
                          "o hazlo más grande")
        fluence = a["potencia"] * r.fluence
        absorbed = r.fluence * medium.mua[ph.labels] * self.dx**3
        return {"grid": self.grid, "labels": ph.labels, "masks": shown_masks(ph), "entry": entry,
                "fluence": fluence.astype(np.float32), "heat": (fluence * medium.mua[ph.labels]).astype(np.float32),
                "tissues": np.bincount(ph.labels.ravel(), absorbed.ravel(), minlength=medium.mua.size),
                "parts": {k: (getattr(r, k), r.sem[k]) for k in ("absorbed", "escaped", "reflected", "missed")},
                "detectors": [{"fraction": d.fraction, "sem": d.sem, "path": d.path, "time": d.time,
                               "far": float(np.linalg.norm(p - entry))} for d, p in zip(r.detectors, places)]}

    # --- resultados ---------------------------------------------------------
    def _volume(self, data: np.ndarray, label: str, name: str, dim, low: float, top: float) -> Volume:
        d = self.data
        at = d["entry"] + (0.0 if self.fibre else 3 * MM) * self.way
        return Volume(data, d["grid"], label, dim, self.titled(name), "calor", low, max(top, low + 1e-30), d["labels"],
                      d["masks"], tuple(float(v) for v in at), self.whole, self._gear())

    def prop_fluencia(self) -> Volume:
        phi = 0.1 * self.data["fluence"]  # mW/cm²
        top = 10 * np.log10(max(float(phi.max()), 1e-30))
        db = 10 * np.log10(np.maximum(phi, 1e-30))
        return self._volume(db, "fluencia [dB, 0 = 1 mW/cm²]", "fluencia de luz", NONE, top - _SHOWN_DB, top)

    def prop_absorcion(self) -> Volume:
        q = self.data["heat"]
        return self._volume(q, "potencia absorbida", "potencia absorbida", _HEAT, 0.0, float(q.max()))

    def prop_profundidad(self) -> Curve:
        """Media en un cilindro de tres celdas de ancho: una sola tendría mucho ruido."""
        d, g = self.data, self.data["grid"]
        x, y, z = g.x - d["entry"][0], g.y[:, None] - d["entry"][1], g.z[:, None, None] - d["entry"][2]
        along = x * self.way[0] + y * self.way[1] + z * self.way[2]
        near = (x * x + y * y + z * z - along**2 <= (1.5 * g.dx) ** 2) & (along > -0.5 * g.dx) & (
            d["labels"] != TISSUE_INDEX["air"])
        where = np.floor(along[near] / g.dx + 0.5).astype(int)
        count = np.bincount(where)
        mean = 0.1 * np.bincount(where, weights=d["fluence"][near]) / np.maximum(count, 1)
        lit = mean > 0
        return Curve(np.flatnonzero(lit) * g.dx, 10 * np.log10(mean[lit]), LENGTH, NONE, "profundidad desde la piel",
                     "fluencia [dB, 0 = 1 mW/cm²]", self.titled("fluencia en el eje de la lámpara"))

    def prop_reparto(self) -> SceneObject:
        d = self.data
        names = {"absorbed": "se absorbe", "escaped": "entra y vuelve a salir", "reflected": "rebota en la piel",
                 "missed": "no toca el cuerpo"}
        rows = [(names[k], 100 * v, 100 * e) for k, (v, e) in d["parts"].items() if k != "missed" or v > 0]
        tissues = d["tissues"]
        for t in np.argsort(tissues)[::-1]:
            if tissues[t] > 1e-4:
                rows.append((f"absorbe: {_tissue(t)}", 100 * float(tissues[t]), ""))
        return self._table(("", "% de la luz", "error"), rows, "adónde va la luz")

    def prop_detectores(self) -> SceneObject:
        if not self.receivers:
            raise SceneError("no hay fotodetectores", hint="Añade dentro: fotodetector { separacion: 30 mm }")
        rows = []
        for n, d in enumerate(self.data["detectors"], 1):
            path = {_tissue(t): v for t, v in d["path"].items() if t != TISSUE_INDEX["air"]}
            total = sum(path.values())
            most = sorted(path, key=path.get, reverse=True)[:3] if total else []
            rows.append((n, make(d["far"], LENGTH), make(d["fraction"] * self.args["potencia"], POWER),
                         100 * d["sem"] / d["fraction"] if d["fraction"] else "", make(total, LENGTH),
                         make(d["time"], TIME), ", ".join(f"{t} {100 * path[t] / total:.0f} %" for t in most)))
        return self._table(("detector", "distancia a la lámpara", "luz que recoge", "error [%]", "camino medio",
                            "tiempo de vuelo", "dónde hace el camino"), rows, "lo que llega a cada detector")

    def _table(self, columns: tuple[str, ...], rows: list[tuple], name: str) -> SceneObject:
        from .analysis import Table

        return Table("tabla", Args({"columnas": columns, "fila": tuple(rows), "titulo": self.titled(name)}, {}, []))


@component("luz_3d", "Simulaciones", "Luz visible o infrarroja en el cuerpo, fotón a fotón: láser, LED o fibra, con "
           "detectores en la piel.", [
    BODY_3D, Param("longitud_onda", "cantidad", "longitud de onda", "nm", default=800.0, low=450.0, high=1100.0),
    Param("potencia", "cantidad", "la que da la lámpara", "W", default=1.0, low=0.0, high=1e4),
    Param("fotones", "entero", "cuántos se siguen; con el cuádruple, la mitad de ruido", default=1_000_000, low=100,
          high=10**10),
    Param("margen", "cantidad", "lo que se simula alrededor de la lámpara y de los detectores", "mm", default=40.0,
          low=2.0, high=500.0),
    replace(_RESOLUTION, high=20.0, auto="1 mm; en un «segmento_3d», la suya"), _NOISE_SEED,
], example="""luz_3d frente {
  cuerpo: cabeza
  longitud_onda: 800 nm
  lampara { punto: [1650, 30, 165] mm, diametro: 3 mm }
  fotodetector { separacion: 20 mm }
}""", properties={
    "fluencia": "la luz que hay en cada punto, en dB sobre 1 mW/cm²", "reparto": "cuánta se absorbe y dónde, cuánta "
    "vuelve a salir y cuánta rebota", "detectores": "lo que recoge cada uno, con el camino que ha hecho esa luz",
    "profundidad": "fluencia en el eje de la lámpara, desde la piel",
    "absorcion": "potencia que se queda en los tejidos (W/m³); es lo que usa «calentamiento»"},
    children=(Child("lampara", "de dónde sale la luz", many=False, starter=True),
              Child("fotodetector", "dónde se mide")),
    notes="El aire y el agua se atraviesan sin perder luz, y la que llega al borde de lo simulado se da por salida. "
          "El índice de refracción es el mismo, 1.4, en todos los tejidos.")
def _build_light_3d(args: Args, ctx, name):
    return Light3D("luz_3d", args, ctx, name)
