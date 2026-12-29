"""Microondas y ondas de radio en el cuerpo en tres dimensiones: una onda que llega de fuera o una antena cercana."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from ..core.grid3d import Grid3D
from ..em.maxwell3d import (C0, GAP, MU0, NPML, Chassis, Dipole, ExposureField, Loop, MaxwellSolver3D, Patch, Slot,
                            PlaneWave, spiral_wire)
from ..em.sar import LIMB_LIMIT, TRUNK_LIMIT, WHOLE_BODY_LIMIT, averaged_sar
from ..materials import dielectric
from ..materials.tissues import tissue_keys
from ..phantoms.body3d import REGIONS, limb_cells
from ..phantoms.limb3d import Phantom3D
from ..phantoms.organs import ORGAN_INDEX
from ..phantoms.phantom import TISSUE_INDEX
from .bodies import MM
from .context import Estimate
from .errors import SceneError
from .light3d import facing, tissue_name
from .registry import Child, Param, component
from .simulations import _HEAT, _RESOLUTION, BODY_3D, Simulation3D, _param_error, _threads
from .units import NONE, POWER, make
from .values import Args, SceneObject, Volume
from .views import Beamlines, VolumeView
from .volumes import Body3D, lines_in_mm, shown_masks, skin_point

_SHAPES = {"caja": "box", "redondeada": "rounded", "cilindro": "cylinder"}
_ETA = 376.730  # impedancia del vacío (ohm)
_CELLS_PER_WAVE = 8.5  # de la onda más corta: la del tejido con más agua
_COARSEST, _FINEST = 8.0, 0.5  # mm, de la malla automática
_AXES = {"largo": 0, "ancho": 1, "fondo": 2}  # «y» es una palabra del lenguaje: no vale como opción
_HALF_WAVE = 0.475  # un dipolo resuena un poco antes de medir media onda
_SHOWN_DB = 40.0


def _box_lines(half: np.ndarray) -> list[np.ndarray]:
    """Las doce aristas de una caja centrada en el origen; con un lado de cero, el contorno de la chapa."""
    lines = []
    for axis in range(3):
        if half[axis] == 0:
            continue
        u, v = (m for m in range(3) if m != axis)
        for su in (-1, 1):
            for sv in (-1, 1):
                end = su * half[u] * np.eye(3)[u] + sv * half[v] * np.eye(3)[v]
                lines.append(np.array([end - half[axis] * np.eye(3)[axis], end + half[axis] * np.eye(3)[axis]]))
    return lines


def _patch_axes(source: Patch) -> tuple[int, int]:
    """Los dos ejes del parche: primero por el que resuena y luego el otro."""
    along = source.along if source.along is not None else next(m for m in range(3) if m != source.axis)
    return along, next(m for m in range(3) if m not in (source.axis, along))


def _patch_sides(wave: float, tall: float, length: float | None, wide: float | None,
                 eps: float = 1.0) -> tuple[float, float]:
    """Los lados del parche. El que resuena es media onda en el sustrato menos lo que se alarga por los bordes.

    Las dos cuentas son las de Balanis (cap. 14): la permitividad efectiva, que mezcla el sustrato con el aire de
    fuera, y el alargamiento de los bordes. Con los dos lados automáticos sale un parche cuadrado, y basta con repetir
    la cuenta un par de veces porque el alargamiento depende poco del lado de través.
    """
    side = length or 0.5 * wave
    for _ in range(0 if length else 3):
        ratio = (wide or side) / tall
        eff = 0.5 * (eps + 1) + 0.5 * (eps - 1) / np.sqrt(1 + 12 / ratio)
        delta = 0.412 * tall * (eff + 0.3) * (ratio + 0.264) / ((eff - 0.258) * (ratio + 0.8))
        side = 0.5 * wave / np.sqrt(eff) - 2 * delta
    return side, wide or side


def _reach(source: Dipole | Loop | Patch) -> np.ndarray:
    """Lo que ocupa la antena a cada lado de su centro, por eje (m)."""
    if isinstance(source, Patch):
        along, across = _patch_axes(source)
        reach = np.zeros(3)
        reach[along] = 0.5 * source.size[0] + source.margin
        reach[across] = 0.5 * source.size[1] + source.margin
        reach[source.axis] = abs(source.height)
        return reach
    if isinstance(source, Loop):
        return source.radius * (1.0 - np.eye(3)[source.axis])
    return 0.5 * source.length * np.eye(3)[source.axis]


@component("ranura", "Equipo", "Una ranura o ventana cortada en el chasis de la antena: una rejilla, el hueco de "
           "un botón o el corte que separa los tramos del marco de un móvil.", [
    Param("tamano", "punto_3d", "lo que se corta, en los mismos tres sentidos que «chasis»: a lo largo, a lo ancho y "
          "de fondo; un cero lo atraviesa de lado a lado", "mm", required=True),
    Param("centro", "punto_3d", "dónde, contado desde el centro del chasis y en sus mismos ejes: si el chasis gira, "
          "la ranura gira con él", "mm", default=(0.0, 0.0, 0.0)),
], example="ranura { tamano: [60, 5, 0] mm, centro: [0, 20, 0] mm }",
    notes="Va dentro de «antena», junto a «chasis», y puede haber varias. Se ajusta a las celdas, con una como poco "
          "en cada sentido.")
def _build_slot(args: Args, ctx, name):
    size = args["tamano"]
    if min(size) < 0 or max(size) <= 0:
        raise _param_error("una ranura son tres lados que no sean negativos, y alguno mayor que cero", "tamano")
    return SceneObject("ranura", args)


@component("pieza", "Equipo", "Otra pieza del aparato, que va con el chasis: la placa de circuito, la batería, la "
           "pantalla o el marco.", [
    Param("tamano", "punto_3d", "sus lados, en los mismos tres sentidos que «chasis»; un cero deja una chapa plana, "
          "que sólo vale de metal", "mm", required=True),
    Param("centro", "punto_3d", "dónde, contado desde el centro del chasis y en sus mismos ejes: si el chasis gira, "
          "la pieza gira con él", "mm", default=(0.0, 0.0, 0.0)),
    Param("permitividad", "cantidad", "la de su material: con ella, o con «conductividad», la pieza deja de ser metal",
          default=1.0, low=1.0, high=100.0),
    Param("conductividad", "cantidad", "lo que conduce su material; con pérdidas, la tabla «exposicion» dice cuánta "
          "potencia se queda en ella", "S/m", default=0.0, low=0.0, high=1e4),
], example="pieza bateria { tamano: [60, 40, 5] mm, permitividad: 12, conductividad: 1.5 S/m }",
    notes="Va dentro de «antena», junto a «chasis», y puede haber varias. Cada lado se ajusta a un número par de "
          "celdas. Donde dos se pisan, o pisan al chasis, manda la última, y el metal que ya hubiera se queda.")
def _build_piece(args: Args, ctx, name):
    size = args["tamano"]
    if min(size) < 0 or max(size) <= 0:
        raise _param_error("una pieza son tres lados que no sean negativos, y alguno mayor que cero", "tamano")
    return SceneObject("pieza", args)


@component("antena", "Equipo", "Antena cerca del cuerpo: un hilo de media onda con la fuente en el centro, una "
           "espira cuadrada de una o varias vueltas, que es como son las bobinas de resonancia y los lectores sin "
           "contacto, o un parche sobre un plano de masa, que es la antena del WiFi y la de dentro de los móviles.", [
    Param("punto", "punto_3d", "punto del cuerpo frente al que se pone", "mm",
          auto="el centro del cuerpo, de la fractura o de la primera lesión"),
    Param("angulo", "cantidad", "por qué lado: 0 es por delante, 90 por la izquierda del paciente, 180 por detrás",
          "grados", low=-360.0, high=360.0, auto="0"),
    Param("direccion", "cantidad", "hacia dónde mira, como vector [x, y, z]; sustituye a «angulo»", many=True,
          auto="la del ángulo"),
    Param("distancia", "cantidad", "del hilo a la piel, frente al punto", "mm", low=1.0, high=1000.0,
          auto="15 mm, o la menor con la que el hilo no toca el cuerpo"),
    Param("tipo", "opcion", "hilo recto partido por el medio, espira cuadrada o parche sobre un plano de masa",
          default="dipolo", options=("dipolo", "espira", "parche")),
    Param("eje", "opcion", "hacia dónde va el hilo; en una espira, por dónde sale su campo magnético: a lo largo del "
          "cuerpo (x), a lo ancho (y) o de delante atrás (z)", default="largo", options=tuple(_AXES)),
    Param("longitud", "cantidad", "la del hilo; en una espira, el lado del cuadrado", "mm", low=2.0, high=5000.0,
          auto="media longitud de onda en el dipolo, y una décima parte en la espira"),
    Param("vueltas", "entero", "en una espira, cuántas vueltas da el hilo hacia dentro, como en una bobina impresa",
          default=1, low=1, high=20, advanced=True),
    Param("paso", "cantidad", "separación entre vueltas", "mm", low=0.5, high=200.0, auto="dos celdas",
          advanced=True),
    Param("ancho", "cantidad", "en un parche, el lado que no resuena", "mm", low=2.0, high=5000.0,
          auto="igual que la longitud", advanced=True),
    Param("altura", "cantidad", "en un parche, lo que lo separa del plano de masa", "mm", low=0.5, high=500.0,
          auto="una cincuentava parte de la longitud de onda", advanced=True),
    Param("sonda", "cantidad", "en un parche, a cuánto del centro se pincha: cuanto más al borde, más impedancia",
          "mm", low=0.0, high=2500.0, auto="tres décimas de la longitud", advanced=True),
    Param("masa", "cantidad", "en un parche, cuánto sobresale el plano de masa por cada lado", "mm", low=0.0,
          high=1000.0, auto="tres veces la altura", advanced=True),
    Param("sustrato", "cantidad", "en un parche, la permitividad de lo que hay entre la chapa y la masa: 1 es aire, "
          "4.4 el FR-4 de las placas de circuito", default=1.0, low=1.0, high=100.0, advanced=True),
    Param("perdidas", "cantidad", "en un parche con sustrato, su tangente de pérdidas, lo que se come el dieléctrico: "
          "en el FR-4 ronda 0.02", default=0.0, low=0.0, high=1.0, advanced=True),
    Param("chasis", "punto_3d", "chapa o caja de metal detrás de la antena, como la placa de masa de un móvil: sus "
          "lados a lo largo, a lo ancho y de fondo, y un cero deja una chapa plana", "mm", auto="sin chasis",
          advanced=True),
    Param("detras", "cantidad", "a cuánto de la antena queda la cara de delante del chasis", "mm", low=0.0,
          high=1000.0, auto="dos celdas", advanced=True),
    Param("pared", "cantidad", "en el chasis, el grosor de sus paredes: deja hueco lo de dentro, que es lo que "
          "importa si lleva material o si algo va metido ahí", "mm", low=0.01, high=1000.0, auto="macizo",
          advanced=True),
    Param("forma", "opcion", "qué forma tiene el chasis dentro de la caja que dan sus lados: «caja» es la caja "
          "recta, «redondeada» le redondea los cantos de la cara mayor, como un móvil, y «cilindro» le da sección "
          "de elipse, como un tubo o una lata", options=tuple(_SHAPES), default="caja", advanced=True),
    Param("cantos", "cantidad", "en un chasis redondeado, el radio con el que se redondean sus cantos", "mm",
          low=0.01, high=500.0, auto="la décima parte del lado menor de la cara", advanced=True),
    Param("giro", "cantidad", "lo que gira el chasis alrededor de su centro: la antena se queda como estaba. Con tres "
          "ángulos, [x, y, z], gira alrededor de x, luego de y y luego de z", "grados", default=0.0, low=-360.0,
          high=360.0, many=True, advanced=True),
    Param("eje_giro", "opcion", "alrededor de qué eje gira el chasis: a lo largo del cuerpo (x), a lo ancho (y) o de "
          "delante atrás (z)", options=tuple(_AXES), auto="el de hacia donde radia la antena, que lo gira en su plano",
          advanced=True),
    Param("permitividad", "cantidad", "en el chasis, la permitividad de su material: con ella, o con "
          "«conductividad», el chasis deja de ser metal y pasa a ser una carcasa de ese material", default=1.0,
          low=1.0, high=100.0, advanced=True),
    Param("conductividad", "cantidad", "en el chasis, lo que conduce su material: un plástico cargado ronda 0.1 y el "
          "metal de verdad no se modela así, porque su piel es mucho más fina que una celda", "S/m", default=0.0,
          low=0.0, high=1e4, advanced=True),
    Param("potencia", "cantidad", "la que entrega la antena: lo que radia y lo que absorbe el cuerpo", "W",
          default=1.0, low=0.0, high=1e5),
], example="antena { punto: [1600, 0, 165] mm, angulo: 90 grados, distancia: 20 mm, potencia: 0.25 W }",
    children=(Child("ranura", "una ranura o ventana cortada en el chasis"),
              Child("pieza", "otra pieza del aparato, como la batería o la placa")),
    notes="Va dentro de «microondas_3d».")
def _build_antenna(args: Args, ctx, name):
    return SceneObject("antena", args)


def _material(args: Args) -> bool:
    """Si un chasis o una pieza es de un material, y no de metal."""
    return float(args["permitividad"]) > 1.0 or float(args["conductividad"]) > 0.0


class Microwaves3D(Simulation3D):
    main = "sar exposicion"

    def device(self) -> str:
        return ""

    def prepare(self) -> None:
        a, body = self.args, self.body
        self.f0 = a["frecuencia"] * 1e9
        antennas = a.of_type("antena")
        self.antenna = antennas[0] if antennas else None
        self.whole = isinstance(body, Body3D)
        if not self.whole and a["resolucion"]:
            raise _param_error("en un «segmento_3d» manda la resolución del segmento", "resolucion")
        grid, solid = (body.native, body.organs != ORGAN_INDEX["outside"]) if self.whole else (
            body.volume.grid, ~body.volume.mask("air"))
        keys = [k for k in (body.tissue_keys() if self.whole else body.volume.present_tissues()) if k != "air"]
        index = max(abs(np.sqrt(complex(dielectric.complex_permittivity(k, self.f0)))) for k in keys)
        fitting = C0 / (self.f0 * index) / _CELLS_PER_WAVE / MM
        self.dx = body.dx if not self.whole else MM * (
            a["resolucion"] or 0.5 * np.floor(2 * np.clip(fitting, _FINEST, _COARSEST)))
        if self.dx > 1.3 * fitting * MM:
            self.warn(f"la onda más corta mide {fitting * _CELLS_PER_WAVE:.2g} mm dentro del cuerpo y las celdas, "
                      f"{self.dx / MM:.2g}: el resultado saldrá aproximado. Baja «resolucion»")
        self.source, self.way = self._antenna(grid, solid) if self.antenna else self._wave()
        self.chassis = self._chassis() if self.antenna else None
        self.boxes = () if self.chassis is None else (self.chassis, *self._pieces())  # el chasis y lo que va con él
        self.grid = self._box(grid, solid)

    # --- fuentes --------------------------------------------------------------
    def _wave(self) -> tuple[PlaneWave, np.ndarray]:
        way = facing(self.args)
        along = np.eye(3)[_AXES[self.args["polarizacion"]]]
        if np.linalg.norm(np.cross(way, along)) < 0.05:
            raise _param_error("el campo eléctrico va de través a la dirección de la onda, no a lo largo",
                               "polarizacion", "Elige otro eje.")
        return PlaneWave(tuple(way), tuple(along)), way

    def _antenna(self, grid: Grid3D, solid: np.ndarray) -> tuple[Dipole | Loop | Patch, np.ndarray]:
        a, body = self.antenna.args, self.body
        for name in ("angulo", "direccion", "polarizacion", "intensidad"):
            if self.args.given(name):
                raise _param_error("eso es de una onda que llega de lejos, y aquí la onda sale de la antena", name,
                                   "Quítalo, o quita la antena.")
        way, axis = facing(a), _AXES[a["eje"]]
        solids = getattr(body, "solids", [])
        aim = MM * np.array(a["punto"]) if a["punto"] is not None else np.array(
            solids[0].center if solids and body.fracture is None else body.center, float)
        skin = skin_point(grid, solid, aim, way)
        if skin is None:
            raise SceneError("la antena no apunta al cuerpo", self.antenna.span,
                             "Cambia «punto» o «angulo» para que apunte a él.")
        loop, patch = a["tipo"] == "espira", a["tipo"] == "parche"
        for kind, names in (("espira", ("vueltas", "paso")),
                            ("parche", ("ancho", "altura", "sonda", "masa", "sustrato", "perdidas"))):
            if a["tipo"] != kind:
                for name in names:
                    if self.antenna.args.given(name):
                        raise _param_error(f"eso es de una {kind}" if kind == "espira" else f"eso es de un {kind}",
                                           name, f"Quítalo, o pon «tipo: {kind}».")
        if a["perdidas"] and a["sustrato"] == 1.0:
            raise _param_error("las pérdidas son del sustrato, y entre el parche y la masa hay aire", "perdidas",
                               "Pon «sustrato», por ejemplo 4.4, que es el FR-4.")
        wave = C0 / self.f0
        normal = int(np.argmax(np.abs(way)))
        if patch and axis == normal:
            raise _param_error("el parche resuena de través a la dirección en la que radia", "eje",
                               "Elige otro eje, o cambia «angulo».")
        tall = (a["altura"] * MM if a["altura"] else 0.02 * wave) * (-1.0 if way[normal] > 0 else 1.0)
        length, across = _patch_sides(wave, abs(tall), a["longitud"] * MM if a["longitud"] else None,
                                      a["ancho"] * MM if a["ancho"] else None, a["sustrato"])
        if not patch:
            length = a["longitud"] * MM if a["longitud"] else (0.1 if loop else _HALF_WAVE) * wave

        def shape(center) -> Dipole | Loop | Patch:
            middle = tuple(float(v) for v in center)
            if patch:
                return Patch(middle, (length, across), tall, normal,
                             a["sonda"] * MM if a["sonda"] is not None else 0.3 * length,
                             a["masa"] * MM if a["masa"] is not None else 3 * abs(tall), axis, a["sustrato"],
                             a["perdidas"])
            if not loop:
                return Dipole(middle, length, axis)
            return Loop(middle, 0.5 * length, axis, a["vueltas"], a["paso"] * MM if a["paso"] else None)

        def touches(distance: float, gap: float) -> bool:
            """Si hay cuerpo a menos de ``gap`` (m) del hilo puesto a esa distancia (mm)."""
            reach = gap + _reach(shape((0.0, 0.0, 0.0)))
            middle = skin - distance * MM * way - [grid.x0, grid.y0, grid.z0]
            (x0, y0, z0), (x1, y1, z1) = (np.maximum(np.rint((middle + s * reach) / grid.dx).astype(int) + (s > 0), 0)
                                          for s in (-1, 1))
            return bool(solid[z0:z1, y0:y1, x0:x1].any())

        free = next((float(d) for d in range(15, 301) if not touches(d, 2 * self.dx)), None)
        self.distance = a["distancia"] or free or 15.0
        if touches(self.distance, 0.0):
            raise SceneError("la antena se mete en el cuerpo", self.antenna.span,
                             f"Con «distancia: {free:.0f} mm» queda fuera." if free else "Cambia «eje» o «angulo».")
        if patch and abs(tall) < 2 * self.dx:
            self.warn(f"entre el parche y su plano de masa caben menos de dos celdas de {self.dx / MM:.2g} mm, y su "
                      "impedancia saldrá aproximada. Baja «resolucion» o sube «altura»")
        if self.distance * MM < 2 * self.dx:
            self.warn(f"entre la antena y la piel caben menos de dos celdas de {self.dx / MM:.2g} mm, y lo que absorbe "
                      "la piel saldrá aproximado. Baja «resolucion»")
        return shape(skin - self.distance * MM * way), way

    def _chassis(self) -> Chassis | None:
        """La chapa, la caja o la carcasa de detrás, alineada con los ejes y centrada tras la antena."""
        a = self.antenna.args
        slots, pieces = a.of_type("ranura"), a.of_type("pieza")
        if a["chasis"] is None:
            for name in ("detras", "pared", "permitividad", "conductividad", "forma", "cantos", "giro", "eje_giro"):
                if self.antenna.args.given(name):
                    raise _param_error("eso es del chasis, y aquí no hay", name, "Quítalo, o pon «chasis».")
            if slots:
                raise SceneError("las ranuras se cortan en un chasis, y aquí no hay", slots[0].span,
                                 "Quita «ranura», o pon «chasis».")
            if pieces:
                raise SceneError("las piezas van con un chasis, y aquí no hay", pieces[0].span,
                                 "Quita «pieza», o pon «chasis»: la placa principal puede serlo.")
            return None
        size = tuple(float(s) * MM for s in a["chasis"])
        if min(size) < 0 or max(size) <= 0:
            raise _param_error("el chasis necesita lados que no sean negativos, y alguno mayor que cero", "chasis")
        normal = int(np.argmax(np.abs(self.way)))
        back = -np.sign(self.way[normal]) * np.eye(3)[normal]  # del cuerpo hacia fuera
        gap = a["detras"] * MM if a["detras"] is not None else 2 * self.dx
        if a.given("eje_giro") and not a["giro"]:
            raise _param_error("«eje_giro» dice alrededor de qué gira el chasis: falta cuánto", "eje_giro",
                               "Pon «giro», por ejemplo «giro: 30 grados».")
        if _material(a) and self._flat(size):
            raise _param_error(f"una carcasa de material necesita al menos una celda de {self.dx / MM:.2g} mm de "
                               "grueso por cada lado, y una chapa sin grosor sólo puede ser de metal", "chasis",
                               "Engorda el chasis, baja «resolucion», o quita «permitividad» y «conductividad».")
        shape = _SHAPES[a["forma"]]
        if a.given("cantos") and shape != "rounded":
            raise _param_error("los cantos son del chasis redondeado", "cantos", "Pon «forma: redondeada», o quita "
                               "«cantos».")
        corner = 0.0
        if shape == "rounded":
            face = sorted(size)[1]  # el lado menor de la cara que se redondea
            corner = a["cantos"] * MM if a["cantos"] is not None else 0.1 * face
            if corner > 0.5 * face:
                raise _param_error(f"los cantos no caben: con {face / MM:.3g} mm de lado, el radio llega hasta "
                                   f"{0.5 * face / MM:.3g} mm", "cantos")
            if corner < self.dx:
                self.warn(f"el radio de los cantos mide menos de una celda de {self.dx / MM:.2g} mm, así que el "
                          "chasis saldrá casi recto. Baja «resolucion» o sube «cantos»")
        if shape != "box" and min(size) < self.dx:
            raise _param_error(f"un chasis con forma necesita al menos una celda de {self.dx / MM:.2g} mm en cada "
                               "lado", "chasis", "Engorda el chasis, baja «resolucion», o pon «forma: caja».")
        wall = a["pared"] * MM if a["pared"] is not None else None
        if wall is not None and wall < self.dx:
            self.warn(f"la pared del chasis mide menos de una celda de {self.dx / MM:.2g} mm, así que saldrá de una "
                      "celda de grueso. Baja «resolucion» o sube «pared»")
        sigma = float(a["conductividad"])
        self._check_skin(sigma, "el chasis")
        turn = a["giro"] if isinstance(a["giro"], tuple) else (a["giro"],)
        if len(turn) not in (1, 3):
            raise _param_error("«giro» es un ángulo, o tres: uno alrededor de cada eje, [x, y, z]", "giro")
        if len(turn) == 3 and a.given("eje_giro"):
            raise _param_error("con tres ángulos ya se sabe alrededor de qué ejes gira", "eje_giro",
                               "Quita «eje_giro».")
        box = Chassis((0.0, 0.0, 0.0), size, wall=wall, permittivity=float(a["permitividad"]), conductivity=sigma,
                      shape=shape, corner=corner, turn=turn if len(turn) == 3 else turn[0],
                      turn_axis=_AXES[a["eje_giro"]] if a["eje_giro"] else normal,
                      slots=tuple(Slot(tuple(MM * v for v in s.args["tamano"]),
                                       tuple(MM * v for v in s.args["centro"])) for s in slots))
        if self._tips_over(box):
            raise _param_error(f"un chasis de menos de dos celdas de {self.dx / MM:.2g} mm de grueso sólo puede girar "
                               "en su plano", "giro", "Gíralo alrededor de su lado menor («eje_giro»), o engórdalo.")
        # «detras» es la distancia a lo que más se le acerca, así que cuenta lo que abulta ya girado
        at = np.array(self.source.center) + (_reach(self.source)[normal] + gap + box.half_extent[normal]) * back
        return replace(box, center=tuple(float(v) for v in at))

    def _flat(self, size: tuple[float, ...]) -> list[int]:
        """Los lados que en la malla se quedan en una chapa: cada lado se ajusta a un número par de celdas."""
        return [axis for axis in range(3) if round(0.5 * size[axis] / self.dx) == 0]

    def _tips_over(self, box: Chassis) -> bool:
        """Si el giro saca de su plano una chapa que se queda sin grosor en la malla."""
        flat = self._flat(box.size)
        return bool(flat) and not any(abs(box.rotation[axis, axis]) > 1.0 - 1e-9 for axis in flat)

    def _check_skin(self, sigma: float, what: str) -> None:
        if sigma <= 0.0:
            return
        skin = float(np.sqrt(2.0 / (2 * np.pi * self.f0 * MU0 * sigma)))
        if skin < 0.5 * self.dx:
            self.warn(f"con {sigma:.3g} S/m la corriente entra {skin * 1e3:.2g} mm en {what}, menos de media celda de "
                      f"{self.dx / MM:.2g} mm: eso no se resuelve, y para un metal sale mejor dejar «conductividad» en "
                      "cero, que es metal perfecto")

    def _pieces(self) -> list[Chassis]:
        """Las otras piezas, colocadas desde el centro del chasis y giradas con él."""
        out = []
        for number, piece in enumerate(self.antenna.args.of_type("pieza"), 1):
            a = piece.args
            label = f"la pieza «{piece.name}»" if piece.name else f"la pieza {number}"
            size = tuple(float(s) * MM for s in a["tamano"])
            if _material(a) and self._flat(size):
                raise SceneError(f"{label} es de material y necesita más de una celda de {self.dx / MM:.2g} mm de "
                                 "grueso por cada lado: una chapa sin grosor sólo puede ser de metal", piece.span,
                                 "Engórdala, baja «resolucion», o quita «permitividad» y «conductividad».")
            self._check_skin(float(a["conductividad"]), label)
            at = np.array(self.chassis.center) + self.chassis.rotation @ (MM * np.array(a["centro"]))
            box = Chassis(tuple(float(v) for v in at), size, permittivity=float(a["permitividad"]),
                          conductivity=float(a["conductividad"]), turn=self.chassis.turn,
                          turn_axis=self.chassis.turn_axis, label=label)
            if self._tips_over(box):
                raise SceneError(f"{label} es una chapa y el giro la saca de su plano", piece.span,
                                 "Dale dos celdas de grueso, o gira el chasis alrededor del lado menor de la pieza.")
            out.append(box)
        return out

    def _box(self, grid: Grid3D, solid: np.ndarray) -> Grid3D:
        """La malla: el cuerpo entero y la antena, con dos celdas de aire."""
        if not self.whole:
            low = np.array([grid.x0, grid.y0, grid.z0])
            high = low + (np.array([grid.nx, grid.ny, grid.nz]) - 1) * self.dx
        else:
            used = [np.nonzero(solid.any(axis=axes))[0] for axes in ((0, 1), (0, 2), (1, 2))]
            ends = np.array([(axis[n[0]], axis[n[-1]]) for n, axis in zip(used, (grid.x, grid.y, grid.z))])
            low, high = ends[:, 0], ends[:, 1]
        if self.antenna:
            arm = _reach(self.source) + 2 * self.dx
            first, last = np.array(self.source.center) - arm, np.array(self.source.center) + arm
            for box in self.boxes:
                room = box.half_extent + 2 * self.dx
                first = np.minimum(first, np.array(box.center) - room)
                last = np.maximum(last, np.array(box.center) + room)
            # un número entero de celdas, para que las de un segmento sigan en su sitio
            low = low - self.dx * np.maximum(np.ceil((low - first) / self.dx), 0)
            high = np.maximum(high, last)
        n = np.ceil((high - low) / self.dx - 1e-6).astype(int) + 1
        return Grid3D(*(int(v) for v in n), self.dx, *(float(v) for v in low))

    def estimate(self) -> Estimate:
        cells = float(np.prod([n + 2 * (NPML + GAP) + 1 for n in self.grid.shape]))
        steps = C0 * np.sqrt(3.0) / (self.f0 * self.dx)
        periods = 8 + self.f0 / C0 * self.dx * np.linalg.norm(self.grid.shape) + 5
        # medido con cuatro hilos: 1.1e8 celdas por segundo
        return Estimate(cells * steps * periods, 1.1e8 * (_threads() / 4) ** 0.7, cells * 75 / 1e6,
                        f"{self.f0 / 1e9:.3g} GHz, {cells / 1e6:.2g} millones de celdas de {self.dx / MM:.2g} mm, "
                        f"unos {steps * periods:.0f} pasos")

    # --- montaje --------------------------------------------------------------
    def _shaped_lines(self, half: np.ndarray) -> list[np.ndarray]:
        """La silueta de un chasis con forma: su contorno en las dos caras y las cuatro aristas que las unen."""
        box = self.chassis
        order = sorted(range(3), key=lambda axis: half[axis])
        axis = order[0] if box.shape == "rounded" else order[2]  # por donde se repite el contorno
        u, v = (m for m in range(3) if m != axis)
        if box.shape == "cylinder":
            turn = np.linspace(0.0, 2.0 * np.pi, 49)
            across = [half[u] * np.cos(turn), half[v] * np.sin(turn)]
        else:
            across = [[], []]
            for su, sv, phase in ((1, 1, 0.0), (-1, 1, 0.5), (-1, -1, 1.0), (1, -1, 1.5)):
                arc = np.linspace(phase * np.pi, (phase + 0.5) * np.pi, 13)
                across[0].append(su * (half[u] - box.corner) + box.corner * np.cos(arc))
                across[1].append(sv * (half[v] - box.corner) + box.corner * np.sin(arc))
            across = [np.concatenate(side + [side[0][:1]]) for side in across]
        ring = np.outer(across[0], np.eye(3)[u]) + np.outer(across[1], np.eye(3)[v])
        lines = [ring + side * half[axis] * np.eye(3)[axis] for side in (-1, 1)]
        for n in range(0, len(ring) - 1, (len(ring) - 1) // 4):  # las aristas que unen las dos caras
            lines.append(np.array([ring[n] - half[axis] * np.eye(3)[axis], ring[n] + half[axis] * np.eye(3)[axis]]))
        return lines

    def _chassis_lines(self) -> list[np.ndarray]:
        """Las aristas de la caja del chasis o la silueta de la forma que lleve, y las de sus ranuras, ya giradas."""
        box = self.chassis
        half = 0.5 * np.array(box.size)
        lines = self._shaped_lines(half) if box.shape != "box" else _box_lines(half)
        for slot in box.slots:
            side = np.where(np.array(slot.size) > 0, 0.5 * np.array(slot.size), half)  # el cero, de lado a lado
            lines += [np.array(slot.center) + line for line in _box_lines(side)]
        return [np.array(box.center) + line @ box.rotation.T for line in lines]

    def _gear(self) -> tuple[Beamlines, ...]:
        if self.antenna:
            at, arm = np.array(self.source.center), _reach(self.source)
            if isinstance(self.source, Patch):
                along, across = _patch_axes(self.source)
                ground = at - self.source.height * np.eye(3)[self.source.axis]
                plates = []
                for middle, grow in ((at, 0.0), (ground, self.source.margin)):
                    u = (0.5 * self.source.size[0] + grow) * np.eye(3)[along]
                    v = (0.5 * self.source.size[1] + grow) * np.eye(3)[across]
                    plates.append(np.array([middle + u + v, middle - u + v, middle - u - v, middle + u - v,
                                            middle + u + v]))
                probe = self.source.feed * np.eye(3)[along]
                plates.append(np.array([ground + probe, at + probe]))  # la sonda que lo alimenta
                shown = plates
            elif isinstance(self.source, Loop):
                step = self.source.pitch if self.source.pitch else 2 * self.dx
                shown = [np.array(spiral_wire(at, self.source.axis, self.source.radius, self.source.turns,
                                              step, step))]
            else:
                shown = [np.array([at - arm, at + arm])]
            gear = (Beamlines("antena", lines_in_mm(shown)),)
            if self.chassis is not None:
                gear += (Beamlines("chasis", lines_in_mm(self._chassis_lines())),)
            if len(self.boxes) > 1:
                pieces = [np.array(box.center) + line @ box.rotation.T
                          for box in self.boxes[1:] for line in _box_lines(0.5 * np.array(box.size))]
                gear += (Beamlines("piezas", lines_in_mm(pieces)),)
            return gear
        # Una flecha que llega al cuerpo, y el campo eléctrico en su cola
        g = self.grid
        middle = np.array([g.x.mean(), g.y.mean(), g.z.mean()])
        reach = 0.5 * float(np.abs(self.way) @ (np.array(g.shape[::-1]) * g.dx))
        tip, size = middle - (reach + 10 * MM) * self.way, 0.15 * max(g.shape) * g.dx
        tail, field = tip - size * self.way, 0.25 * size * np.array(self.source.polarization)
        side = np.cross(self.way, np.eye(3)[np.argmin(np.abs(self.way))])
        barbs = [np.array([tip, tip - 0.25 * size * self.way + s * 0.12 * size * side]) for s in (1, -1)]
        return (Beamlines("hacia dónde va la onda", lines_in_mm([np.array([tail, tip]), *barbs])),
                Beamlines("campo eléctrico", lines_in_mm([np.array([tail - field, tail + field])])))

    def _look(self) -> tuple[float, ...]:
        if self.antenna:
            at = np.array(self.source.center) + (self.distance + 5.0) * MM * self.way
        else:
            at = np.array(self.body.center)
        return tuple(float(v) for v in at)

    def setup_view(self) -> VolumeView:
        (view, *_) = self.body.views()
        if not self.whole:
            return view
        return replace(view, title=self.titled("montaje"), at=self._look(), beams=self._gear())

    # --- cálculo --------------------------------------------------------------
    def _phantom(self) -> Phantom3D:
        if self.whole:
            return self.body.on_grid(self.grid)[0]
        # Un segmento va con sus celdas dentro de una malla que puede ser mayor, por la antena
        g, own = self.grid, self.body.volume
        labels = np.full(g.shape, TISSUE_INDEX["air"], own.labels.dtype)
        k, j, i = g.index_of(own.grid.x0, own.grid.y0, own.grid.z0)
        window = (slice(k, k + own.grid.nz), slice(j, j + own.grid.ny), slice(i, i + own.grid.nx))
        labels[window] = own.labels
        masks = {}
        for name, m in own.masks.items():
            masks[name] = np.zeros(g.shape, bool)
            masks[name][window] = m
        return Phantom3D(g, labels, masks, dict(own.meta))

    def compute(self, progress) -> dict:
        ph = self._phantom()
        try:
            r = MaxwellSolver3D(ph, self.f0).run(self.source, progress=progress, chassis=self.boxes or None)
        except (ValueError, RuntimeError) as e:
            raise SceneError(str(e), self.antenna.span if self.antenna else None,
                             "Sepárala con «distancia» o cambia «eje»." if "toca" in str(e) else None) from None
        if r.settled > 0.01:
            self.warn(f"el campo aún cambiaba un {100 * r.settled:.1g} % por periodo al parar")
        # De 1 V/m, o 1 V en la fuente, a la potencia que se pide
        power = (self.antenna.args["potencia"] / r.input_power if self.antenna else
                 2 * _ETA * self.args["intensidad"])
        solid = ~ph.mask("air")
        heat = power * r.heat
        sar = np.where(solid, heat / r.density, 0.0)
        out = {"grid": self.grid, "labels": ph.labels, "masks": shown_masks(ph), "heat": heat.astype(np.float32),
               "field": (np.sqrt(0.5 * power) * r.amplitude).astype(np.float32), "wave": self._instant(r, power),
               "sar": sar.astype(np.float32), "sar_10g": averaged_sar(heat, r.density, solid, self.dx),
               "absorbed": power * r.absorbed_power, "mass": float(r.density[solid].sum() * self.dx**3),
               "impedance": r.impedance}
        # Lo que se queda en el aparato, que no lo recibe el cuerpo
        names = ("la carcasa", *(box.label for box in self.boxes[1:]))
        out["device"] = [(name, power * watts) for name, box, watts in zip(names, self.boxes, r.part_power)
                         if box.conductivity > 0.0]
        if r.substrate_power:
            out["device"].append(("el sustrato", power * r.substrate_power))
        n = len(tissue_keys())
        weight = np.bincount(ph.labels.ravel(), r.density.ravel(), n) * self.dx**3
        out["tissues"] = (np.bincount(ph.labels.ravel(), heat.ravel(), n) * self.dx**3, weight)
        # Una extremidad suelta, o un segmento, son todo brazo o pierna
        trunk = self.whole and not REGIONS[self.body.region].paired
        out["limbs"] = limb_cells(self.grid, solid, **self.body.limb_marks()) if trunk else solid
        return out

    def _instant(self, r: ExposureField, power: float) -> np.ndarray:
        """La componente del campo a lo largo de la antena o de la polarización, en un instante."""
        if isinstance(self.source, Patch):  # el campo del parche va a lo largo del lado que resuena
            along = np.eye(3)[_patch_axes(self.source)[0]]
        elif isinstance(self.source, Loop):  # la espira no tiene una dirección de campo: su plano tiene dos
            along = np.eye(3)[(self.source.axis + 1) % 3]
        else:
            along = np.eye(3)[self.source.axis] if self.antenna else np.array(self.source.polarization)
        return (np.sqrt(power) * np.tensordot(along, r.center.real, axes=1)).astype(np.float32)

    # --- resultados -----------------------------------------------------------
    def _volume(self, data: np.ndarray, label: str, name: str, dim=NONE, cmap: str = "calor", low: float | None = 0.0,
                top: float | None = None) -> Volume:
        d = self.data
        top = max(float(data.max()) if top is None else top, 1e-30)
        return Volume(data, d["grid"], label, dim, self.titled(name), cmap, -top if low is None else low, top,
                      d["labels"], d["masks"], self._look(), self.whole, self._gear())

    def prop_campo(self) -> Volume:
        db = 20 * np.log10(np.maximum(self.data["field"], 1e-12))
        top = float(np.percentile(db, 99.9))  # junto al hilo de la antena diverge
        return self._volume(db, "campo eléctrico eficaz [dB, 0 = 1 V/m]", "campo eléctrico", low=top - _SHOWN_DB,
                            top=top)

    def prop_onda(self) -> Volume:
        wave = self.data["wave"]
        return self._volume(wave, "campo eléctrico [V/m]", "campo en un instante", cmap="campo", low=None,
                            top=float(np.percentile(np.abs(wave), 99.5)))

    def prop_sar(self) -> Volume:
        sar = self.data["sar"]
        return self._volume(sar, "SAR [W/kg]", "potencia absorbida por kilo",
                            top=float(np.percentile(sar[sar > 0], 99.9)) if sar.any() else 1.0)

    def prop_sar_10g(self) -> Volume:
        return self._volume(self.data["sar_10g"], "SAR en 10 g [W/kg]", "SAR media en 10 gramos")

    def prop_absorcion(self) -> Volume:
        return self._volume(self.data["heat"], "potencia absorbida", "potencia absorbida", _HEAT)

    def prop_exposicion(self) -> SceneObject:
        d, g = self.data, self.data["grid"]
        everything = self.whole and self.body.region == "cuerpo"
        mean = d["absorbed"] / d["mass"]
        rows = [("potencia que absorbe", make(d["absorbed"], POWER), "", "")]
        if self.antenna:
            z = d["impedance"]
            rows.append(("de la que entrega la antena [%]", 100 * d["absorbed"] / self.antenna.args["potencia"]
                         if self.antenna.args["potencia"] else 0.0, "", ""))
            rows.append(("impedancia de la antena [ohm]", f"{z.real:.0f} {'+' if z.imag >= 0 else '−'} "
                         f"{abs(z.imag):.0f}j", "", ""))
        for name, watts in d["device"]:
            rows.append((f"potencia que se queda en {name}", make(watts, POWER), "", ""))
            if self.antenna and self.antenna.args["potencia"]:
                rows.append(("   de la que entrega la antena [%]", 100 * watts / self.antenna.args["potencia"], "", ""))
        rows.append(("SAR media del cuerpo [W/kg]", mean, WHOLE_BODY_LIMIT, 100 * mean / WHOLE_BODY_LIMIT)
                    if everything else ("SAR media de la parte simulada [W/kg]", mean, "", ""))
        for name, where, limit in (("cabeza y tronco", ~d["limbs"], TRUNK_LIMIT), ("brazos y piernas", d["limbs"],
                                                                                  LIMB_LIMIT)):
            sar = np.where(where, d["sar_10g"], 0.0)
            top = float(sar.max())
            if top > 0:
                k, j, i = np.unravel_index(int(np.argmax(sar)), sar.shape)
                rows.append((f"SAR máxima en 10 g, {name} [W/kg]", top, limit, 100 * top / limit))
                rows.append(("   en el punto [mm]", f"[{1e3 * g.x[i]:.0f}, {1e3 * g.y[j]:.0f}, {1e3 * g.z[k]:.0f}]",
                             "", ""))
        return self._table(("", "valor", "límite para el público", "% del límite"), rows, "exposición")

    def prop_tejidos(self) -> SceneObject:
        d = self.data
        power, mass = d["tissues"]
        rows = [(tissue_name(t), 100 * power[t] / max(power.sum(), 1e-300), power[t] / mass[t],
                 float(d["sar"][d["labels"] == t].max()))
                for t in np.argsort(power)[::-1] if power[t] > 1e-4 * power.sum()]
        return self._table(("tejido", "% de lo absorbido", "SAR media [W/kg]", "SAR máxima en una celda [W/kg]"), rows,
                           "qué tejidos absorben")

    def _table(self, columns: tuple[str, ...], rows: list[tuple], name: str) -> SceneObject:
        from .analysis import Table

        return Table("tabla", Args({"columnas": columns, "fila": tuple(rows), "titulo": self.titled(name)}, {}, []))


@component("microondas_3d", "Simulaciones", "Microondas y ondas de radio en el cuerpo (Maxwell completo): una onda que "
           "llega de lejos o una antena cercana, y cuánta potencia absorbe cada tejido.", [
    BODY_3D, Param("frecuencia", "cantidad", "frecuencia", "GHz", default=0.9, low=0.03, high=10.0),
    Param("intensidad", "cantidad", "densidad de potencia de la onda que llega de lejos", "W/m2", default=10.0, low=0.0,
          high=1e7),
    Param("angulo", "cantidad", "desde dónde llega: 0 es por delante, 90 por la izquierda del paciente, 180 por detrás",
          "grados", low=-360.0, high=360.0, auto="0"),
    Param("direccion", "cantidad", "hacia dónde va, como vector [x, y, z]; sustituye a «angulo»", many=True,
          auto="la del ángulo"),
    Param("polarizacion", "opcion", "hacia dónde apunta el campo eléctrico: a lo largo del cuerpo (x), a lo ancho (y) "
          "o de delante atrás (z)", default="largo", options=tuple(_AXES)),
    replace(_RESOLUTION, high=20.0, auto="un octavo de la onda más corta dentro del cuerpo, entre 0.5 y 8 mm; en un "
            "«segmento_3d», la suya"),
], example="""microondas_3d movil {
  cuerpo: cabeza
  frecuencia: 900 MHz
  antena { punto: [1600, 0, 165] mm, angulo: 90 grados, distancia: 20 mm, potencia: 0.25 W }
}""", properties={
    "sar": "potencia absorbida por kilo en cada punto", "sar_10g": "la misma, media en cubos de 10 gramos: la que "
    "limitan las normas", "exposicion": "potencia absorbida, SAR media y máxima, y qué parte del límite de la ICNIRP "
    "es", "tejidos": "qué absorbe cada tejido", "campo": "valor eficaz del campo eléctrico, en dB sobre 1 V/m",
    "onda": "el campo en un instante, con su signo",
    "absorcion": "potencia que se queda en los tejidos (W/m³); es lo que usa «calentamiento»"},
    children=(Child("antena", "de dónde sale la onda; sin ella llega de lejos", many=False),),
    notes="Los límites son los de la ICNIRP (2020) para el público, hasta 6 GHz. Una parte del cuerpo se calcula sola "
          "en el aire, como si estuviera cortada: para la SAR media usa «region: cuerpo». Un cubo de 10 g mide 21 mm: "
          "con celdas de más de 10 mm su SAR sólo es orientativa. Necesita Numba.")
def _build_microwaves_3d(args: Args, ctx, name):
    return Microwaves3D("microondas_3d", args, ctx, name)
