"""Dosis de radiación en el cuerpo: haces de radioterapia, radiofármacos y semillas."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from .. import particles as pt
from ..particles._transport import HAS_NUMBA
from ..particles.sources import LINAC_FILTRATION, region_mask
from ..phantoms.couch import add_couch
from ..phantoms.limb3d import Phantom3D
from .bodies import MM, TISSUE_NAMES
from .context import Estimate
from .errors import SceneError
from .registry import Child, Param, component
from .simulations import (_NOISE_SEED, BODY_3D, DEVICE, PYTHON_SLOWDOWN, Simulation3D, _param_error, _spectrum,
                          _threads, backend)
from .units import DOSE, LENGTH, NONE, Quantity, make
from .values import Args, Curve, Curves, Image, SceneObject, Volume
from .views import Beamlines, Outline, VolumeView
from .volumes import _FILLING, ORGAN_LABELS, ORGAN_NAMES, Body3D, shown_masks, skin_point

_PARTICLES = {"fotones": "foton", "electrones": "electron", "protones": "proton", "positrones": "positron"}
#: Metales de la cuña, con el nombre que tienen en el lenguaje.
_FILTERS = {"cobre": "copper", "wolframio": "tungsten", "aluminio": "aluminum"}
#: Cómo se escribe cada radionúclido en una escena: «F-18» sería una resta.
_NUCLIDES = {name.replace("-", ""): name for name in pt.NUCLIDES}
_TISSUE_LABELS = {key: name for name, key in TISSUE_NAMES.items()}
#: Segundos de un hilo por partícula, medidos en el abdomen con celdas de 3 mm: base y lo que se añade por MeV.
_COST = {"foton": (3e-6, 2.5e-7), "electron": (6e-6, 1.4e-6), "positron": (9e-6, 1.4e-6), "proton": (1e-5, 2.2e-7)}
_DECAY_COST = 4e-6


# --------------------------------------------------------------------------
# Fuentes
# --------------------------------------------------------------------------
@component("haz", "Equipo", "Haz de radioterapia: fotones, electrones o protones que entran en el cuerpo.", [
    Param("particula", "opcion", "de qué es el haz", default="fotones", options=tuple(_PARTICLES)),
    Param("energia", "cantidad", "energía de las partículas; en un acelerador de fotones o un tubo, la máxima", "MeV",
          default=6.0, low=0.01, high=250.0),
    Param("espectro", "opcion", "«acelerador» y «tubo» dan fotones de todas las energías hasta la máxima; «unico», "
          "todos iguales, como los de una fuente de cobalto", options=("acelerador", "tubo", "unico"),
          auto=f"acelerador en fotones de {', '.join(map(str, LINAC_FILTRATION))} MeV; si no, único"),
    Param("angulo", "cantidad", "giro del brazo: 0 entra por delante, 90 por la izquierda del paciente, 180 por detrás",
          "grados", default=0.0, low=-360.0, high=360.0),
    Param("direccion", "cantidad", "hacia dónde va, como vector [x, y, z]; sustituye a «angulo»", many=True,
          auto="la del ángulo", advanced=True),
    Param("centro", "punto_3d", "punto del cuerpo por el que pasa el eje del haz (el isocentro)", "mm",
          auto="el centro del cuerpo, de la fractura o de la primera lesión"),
    Param("en_la_piel", "logico", "lleva el centro del campo a la piel por la que entra el haz, como se hace con "
          "electrones", auto="verdadero con electrones y falso con lo demás", advanced=True),
    Param("campo", "cantidad", "lados del campo en el centro, [a lo largo del cuerpo, de través]; con un solo número, "
          "diámetro", "mm", default=(100.0, 100.0), many=True, low=0.0, high=2000.0),
    Param("distancia", "cantidad", "de la fuente al centro; 0 es un haz paralelo", "mm", low=0.0, high=1e4,
          auto="1000 mm; 2300 mm con protones"),
    Param("meseta", "cantidad", "sólo con protones: varias energías para que la dosis sea pareja en los últimos "
          "milímetros del alcance", "mm", low=1.0, high=400.0, auto="una sola energía"),
    Param("dispersion", "cantidad", "desviación típica de la energía", "%", default=0.0, low=0.0, high=20.0,
          advanced=True),
    Param("mancha", "cantidad", "desviación típica del punto del que sale cada partícula", "mm", default=0.0, low=0.0,
          high=50.0, advanced=True),
    Param("cuna", "cantidad", "cuña del cabezal: el metal que pone en un borde del campo, que de ahí baja a nada en "
          "el de enfrente, así que la dosis queda inclinada; en negativo, engorda hacia el otro lado", "mm",
          default=0.0, low=-200.0, high=200.0),
    Param("cuna_eje", "opcion", "por qué eje del campo engorda la cuña", options=("largo", "traves"),
          default="largo", advanced=True),
    Param("cuna_material", "opcion", "de qué es la cuña", options=tuple(_FILTERS), default="cobre", advanced=True),
    Param("laminas", "cantidad", "ancho de las láminas del colimador, que recortan el campo a la forma que tiene el "
          "blanco visto desde la fuente; sin ellas, el campo es el rectángulo entero", "mm", default=0.0, low=0.0,
          high=50.0),
    Param("conformar", "organo", "órgano o lesión al que se ajustan las láminas",
          auto="la lesión, o la fractura si la hay"),
    Param("margen", "cantidad", "lo que las láminas abren de más alrededor del blanco", "mm", default=5.0, low=0.0,
          high=100.0),
    Param("transmision", "cantidad", "lo que pasa por las láminas cerradas, en parte de lo que pasa por la abertura; "
          "en un colimador real, del 1.5 al 2 %", "%", default=2.0, low=0.0, high=10.0, advanced=True),
    Param("proteger", "organo", "órgano o lesión al que se le quita haz: las láminas lo reparten en segmentos, uno "
          "con todo el campo y otros a cada lado de su sombra (planificación directa, paso a paso)",
          auto="ninguno: un solo segmento"),
    Param("deja_pasar", "cantidad", "parte de la fluencia que llega a la sombra de lo protegido; fuera de ella llega "
          "toda", "%", default=30.0, low=0.0, high=100.0),
    Param("fuga", "cantidad", "radiación que se cuela por el colimador, en parte de la que hay dentro del campo; la "
          "norma deja hasta 0.2 % en un acelerador clínico", "%", default=0.0, low=0.0, high=10.0, advanced=True),
    Param("campo_maximo", "cantidad", "el campo mayor que abre el cabezal, por donde se reparte la fuga", "mm",
          default=400.0, low=10.0, high=2000.0, advanced=True),
    Param("peso", "cantidad", "parte de las partículas que lleva, respecto a los otros haces", default=1.0, low=0.0,
          high=1e6),
], example="haz { energia: 6 MeV, angulo: 90 grados, campo: [60, 40] mm }",
    notes="Va dentro de «dosis». Con protones: «haz { particula: protones, energia: 150 MeV, meseta: 40 mm }». Los "
          "fotones del acelerador salen del frenado en wolframio, filtrados como en uno "
          "real. Con «laminas» y «proteger», el haz da varios segmentos y la fluencia de cada punto es la suma de los "
          "que lo ven; los pesos de los segmentos salen de «deja_pasar», no de un optimizador.")
def _build_beam(args: Args, ctx, name):
    if len(args["campo"]) > 2:
        raise _param_error("«campo» son uno o dos números", "campo")
    if args["direccion"] is not None and len(args["direccion"]) != 3:
        raise _param_error("«direccion» son tres números: [x, y, z]", "direccion")
    kind, energy, spectrum = args["particula"], args["energia"], args["espectro"]
    if spectrum in ("acelerador", "tubo") and kind != "fotones":
        raise _param_error(f"un {spectrum} da fotones, no {kind}", "espectro")
    if spectrum == "acelerador" and energy not in LINAC_FILTRATION:
        raise _param_error(f"no hay acelerador de {energy:g} MeV", "energia",
                           f"Hay de {', '.join(map(str, LINAC_FILTRATION))} MeV.")
    if spectrum == "tubo" and energy > 0.15:
        raise _param_error("un tubo de rayos X llega a 0.15 MeV", "energia", "Escribe, por ejemplo, «120 keV».")
    if args["meseta"] is not None and kind != "protones":
        raise _param_error("la meseta es para los protones", "meseta")
    if args["cuna"] and kind != "fotones":
        raise _param_error(f"la cuña filtra fotones; a {kind} los pararía", "cuna")
    if args["cuna"] and min(args["campo"]) <= 0:
        raise _param_error("la cuña necesita un campo, para engordar a lo ancho de él", "cuna")
    if args["laminas"] and len(args["campo"]) != 2:
        raise _param_error("las láminas van dentro de un campo rectangular", "laminas",
                           "Escribe «campo» con dos números, el largo y el ancho.")
    if not args["laminas"]:
        for other in ("conformar", "margen", "transmision", "proteger", "deja_pasar"):
            if args.given(other):
                raise _param_error(f"«{other}» es de las láminas del colimador", other,
                                   "Escribe «laminas» con lo que mide cada una, por ejemplo «laminas: 10 mm».")
    if args.given("deja_pasar") and args["proteger"] is None:
        raise _param_error("«deja_pasar» dice cuánto llega a lo protegido", "deja_pasar",
                           "Escribe «proteger» con el órgano o la lesión a la que se le quita haz.")
    return SceneObject("haz", args)


@component("fuente", "Equipo", "Radionúclido dentro del cuerpo: un radiofármaco en un órgano, o semillas.", [
    Param("nucleido", "opcion", "cuál", required=True, options=tuple(_NUCLIDES)),
    Param("organos", "organo", "órganos o lesiones que lo captan, por igual en todo su volumen", many=True,
          auto="el cuerpo entero"),
    Param("posiciones", "punto_3d", "dónde está cada semilla, en lugar de los órganos", "mm", many=True,
          auto="ninguna semilla"),
    Param("actividad", "cantidad", "actividad al empezar", "MBq", low=0.0, high=1e9,
          auto="dosis por cada MBq que se administra"),
    Param("captacion", "cantidad", "parte de la actividad que va a esos órganos", "%", default=100.0, low=0.0,
          high=100.0),
    Param("eliminacion", "cantidad", "tiempo en el que el cuerpo expulsa la mitad", "h", low=1e-3,
          auto="sólo desaparece por desintegración"),
    Param("tiempo", "cantidad", "cuánto está puesta", "h", low=1e-6, auto="hasta que se desintegra toda"),
], example="fuente { nucleido: I131, organos: tiroides, actividad: 400 MBq, captacion: 30 %, eliminacion: 1500 h }",
    notes="Va dentro de «dosis». Los nombres van sin guion: F18, Tc99m, Lu177. Las fuentes encapsuladas (Co60, Cs137, "
          "Ir192, I125) sólo dan sus fotones: las paredes paran los electrones.")
def _build_source(args: Args, ctx, name):
    if args["organos"] and args["posiciones"]:
        raise SceneError("una fuente lleva «organos» o «posiciones», no las dos cosas", param="posiciones")
    return SceneObject("fuente", args)


def _skin(phantom: Phantom3D, point: np.ndarray, direction: np.ndarray) -> np.ndarray:
    """Punto en el que entra en el cuerpo la recta que pasa por ``point`` con esa dirección."""
    at = skin_point(phantom.grid, ~phantom.mask("air"), point, direction)
    if at is None:
        raise SceneError("el eje del haz no pasa por el cuerpo", param="centro")
    return at


def _outline(beam: pt.Beam, phantom: Phantom3D) -> list[list[tuple[float, float, float]]]:
    """Borde del haz (mm): su contorno a la altura del centro, lo que abren las láminas y los rayos de las esquinas."""
    g = phantom.grid
    low = np.array([g.x0, g.y0, g.z0]) - 0.02
    high = np.array([g.x[-1], g.y[-1], g.z[-1]]) + 0.02
    points, going = beam.border()
    every = 1 if len(points) == 4 else len(points) // 4
    out = [[*points, points[0]]]
    out += [[*hole, hole[0]] for hole in beam.aperture()]  # lo que abren las láminas, dentro del campo
    for p, w in zip(points[::every], going[::every]):
        with np.errstate(divide="ignore", invalid="ignore"):
            t = np.stack([(low - p) / w, (high - p) / w])
        start, end = np.nanmax(t.min(axis=0)), np.nanmin(t.max(axis=0))
        if start < end:
            out.append([p + start * w, p + end * w])
    return [[tuple(round(float(1e3 * v), 2) for v in p) for p in line] for line in out]


# --------------------------------------------------------------------------
# Simulación
# --------------------------------------------------------------------------
class Dose(Simulation3D):
    main = "volumen histograma organos"

    @property
    def volume(self) -> Phantom3D:
        """El cuerpo, con la mesa debajo si se ha pedido."""
        body = self.body.volume
        if not self.args["mesa"]:
            return body
        if self._with_couch is None or self._with_couch.grid.dx != body.grid.dx:
            self._with_couch = add_couch(body)
        return self._with_couch

    def prepare(self) -> None:
        a = self.args
        self.beams, sources = a.of_type("haz"), a.of_type("fuente")
        if bool(self.beams) == bool(sources):
            raise SceneError("una «dosis» lleva haces o una fuente dentro, y sólo una de las dos cosas",
                             hint="Por ejemplo: «haz { energia: 6 MeV }».")
        self.inner = sources[0] if sources else None
        self.backend = backend(a)
        self._with_couch = None
        if self.inner is not None and a["prescrita"] is not None:
            raise _param_error("la dosis prescrita es para los haces; en una fuente manda su «actividad»", "prescrita")
        if a["prescrita"] is not None and a["particulas_reales"] is not None:
            raise _param_error("o la dosis prescrita o el número de partículas", "particulas_reales")
        if a["punto"] is not None and a["prescrita"] is None:
            raise _param_error("«punto» es donde se da la dosis prescrita", "punto", "Añade «prescrita: 2 Gy».")
        for name in (self.inner.args["organos"] or ()) if self.inner else ():
            self._key(name, None)
        for name in a["mostrar_organos"] or ():
            self._key(name, "mostrar_organos")
        self.beam_list = [self._beam_data(b) for b in self.beams]
        self.absolute = self.inner is not None or a["prescrita"] is not None or a["particulas_reales"] is not None

    # --- nombres ------------------------------------------------------------
    def _key(self, name: str, param: str | None) -> str:
        """Clave del órgano, la lesión o, en un ``segmento_3d``, el tejido que se llama ``name``."""
        if isinstance(self.body, Body3D):
            return self.body.region_key(name, param)
        if name not in TISSUE_NAMES:
            raise SceneError(f"«{name}» no es ningún tejido del segmento", param=param)
        return TISSUE_NAMES[name]

    def _name(self, key: str) -> str:
        labels = ORGAN_LABELS if isinstance(self.body, Body3D) else _TISSUE_LABELS
        return {"fracture": "fractura"}.get(key) or labels.get(key, key)

    # --- fuentes ------------------------------------------------------------
    def _beam_data(self, beam: SceneObject) -> dict:
        a = beam.args
        solids = getattr(self.body, "solids", [])
        center = MM * np.array(a["centro"]) if a["centro"] is not None else np.array(
            solids[0].center if solids and self.body.fracture is None else self.body.center)
        w = np.array(a["direccion"] if a["direccion"] is not None else pt.gantry(a["angulo"]), float)
        if not w.any():
            raise SceneError("la dirección del haz no puede ser nula", beam.span)
        kind = _PARTICLES[a["particula"]]
        on_skin = a["en_la_piel"] if a["en_la_piel"] is not None else kind == "electron"
        return {"center": center, "direction": w / np.linalg.norm(w), "kind": kind, "on_skin": on_skin, "args": a,
                "span": beam.span}

    def _beam(self, b: dict, phantom: Phantom3D) -> tuple[pt.Beam, float]:
        """El haz y la parte de sus partículas que le toca respecto al mismo sin segmentar."""
        a, kind, energy = b["args"], b["kind"], b["args"]["energia"]
        spectrum = a["espectro"] or ("acelerador" if kind == "foton" and energy in LINAC_FILTRATION else "unico")
        if spectrum == "acelerador":
            energy = pt.linac_spectrum(int(energy))
        elif spectrum == "tubo":
            energy = pt.from_tube(_spectrum(None, 1e3 * energy, 2.5))
        elif a["meseta"] is not None:
            energy = pt.spread_out_peak(energy, a["meseta"] * MM)
        center = _skin(phantom, b["center"], b["direction"]) if b["on_skin"] else b["center"]
        distance = a["distancia"] if a["distancia"] is not None else 2300.0 if kind == "proton" else 1000.0
        field = tuple(MM * v for v in a["campo"])
        most = a["campo_maximo"] * MM
        beam = pt.Beam(energy, tuple(center), tuple(b["direction"]), kind, field if len(field) == 2 else field[0],
                       distance * MM or None, a["dispersion"] / 100.0, a["mancha"] * MM, a["fuga"] / 100.0,
                       (most, most) if len(field) == 2 else most, MM * a["cuna"],
                       0 if a["cuna_eje"] == "largo" else 1, _FILTERS[a["cuna_material"]])
        if not a["laminas"]:
            return beam, 1.0
        beam = pt.conform(beam, self._target(a, phantom, b["span"]), MM * a["laminas"], MM * a["margen"],
                          a["transmision"] / 100.0)
        if a["proteger"] is None:
            return beam, 1.0
        key = self._key(a["proteger"], "proteger")
        organ = self._points(key, phantom, b["span"], "así que no hay nada que proteger")
        try:  # media celda de más: los centros de las celdas se quedan dentro de su contorno
            shielded = pt.shield(beam, organ, a["deja_pasar"] / 100.0, 0.5 * phantom.grid.dx)
        except ValueError as e:
            raise SceneError(f"haz a {a['angulo']:g} grados: {e}", b["span"],
                             "Sube «deja_pasar» o quita «proteger» de este haz.") from None
        if shielded is beam and a["deja_pasar"] < 100.0:
            self.warn(f"«{self._name(key)}» no cae en la abertura de un haz a {a['angulo']:g} grados: ese haz se queda "
                      "con un solo segmento")
        elif shielded is not beam and [s.leaves for s in shielded.segments] == [beam.leaves]:
            self.warn(f"«{self._name(key)}» tapa toda la abertura de un haz a {a['angulo']:g} grados: el haz entero se "
                      f"queda en el {a['deja_pasar']:.0f} %")
        return shielded, shielded.flux() / beam.flux()

    def _points(self, key: str, phantom: Phantom3D, span, so: str) -> np.ndarray:
        """Centros de las celdas de un órgano o una lesión (m)."""
        cells = np.argwhere(region_mask(phantom, (key,)))
        if not len(cells):
            raise SceneError(f"«{self._name(key)}» no ocupa ninguna celda, {so}", span,
                             "Sube «resolucion» o elige algo mayor.")
        g = phantom.grid
        return np.stack([g.x[cells[:, 2]], g.y[cells[:, 1]], g.z[cells[:, 0]]], axis=1)

    def _target(self, a: Args, phantom: Phantom3D, span) -> np.ndarray:
        """Centros de las celdas del blanco al que se ajustan las láminas (m)."""
        if a["conformar"] is not None:
            key = self._key(a["conformar"], "conformar")
        elif getattr(self.body, "solids", None):
            key = self.body.solids[0].name
        elif getattr(self.body, "fracture", None) is not None:
            key = "fracture"
        else:
            raise SceneError("las láminas se ajustan a un blanco, y aquí no hay ninguna lesión ni fractura", span,
                             "Escribe «conformar» con el órgano o la lesión a la que se ajustan.")
        return self._points(key, phantom, span, "así que no hay nada que conformar")

    def _source(self, phantom: Phantom3D) -> pt.MultiBeam | pt.OrganSource | pt.PointSource:
        if self.inner is None:
            beams, shares = zip(*(self._beam(b, phantom) for b in self.beam_list))
            return pt.MultiBeam(beams, tuple(b["args"]["peso"] * s for b, s in zip(self.beam_list, shares)))
        a = self.inner.args
        nuclide = _NUCLIDES[a["nucleido"]]
        if a["posiciones"]:
            return pt.PointSource(nuclide, tuple(tuple(MM * v for v in p) for p in a["posiciones"]))
        if a["organos"]:
            return pt.OrganSource(nuclide, tuple(self._key(name, None) for name in a["organos"]))
        return pt.OrganSource(nuclide, activity=(~phantom.mask("air")).astype(np.uint8))

    def setup_view(self) -> VolumeView:
        """El cuerpo con el contorno de cada haz, o con las semillas."""
        ph = self.volume
        (view,) = self.body.views()
        if self.inner is not None:
            seeds = self.inner.args["posiciones"] or ()
            lines = [Beamlines("semillas", [[tuple(p)] for p in seeds])] if seeds else []
            at = tuple(MM * v for v in seeds[0]) if seeds else view.at
        else:
            beams = [self._beam(b, ph)[0] for b in self.beam_list]
            lines = [Beamlines(f"{b['args']['particula']}, {b['args']['energia']:g} MeV", _outline(beam, ph))
                     for b, beam in zip(self.beam_list, beams)]
            at = tuple(float(v) for v in beams[0].target)
        return replace(view, title=self.titled("montaje"), at=at, beams=tuple(lines))

    # --- cálculo ------------------------------------------------------------
    def estimate(self) -> Estimate:
        n = self.args["particulas"]
        if self.inner is None:
            each = np.mean([_COST[b["kind"]][0] + _COST[b["kind"]][1] * b["args"]["energia"] for b in self.beam_list])
            what = f"{len(self.beams)} {'haz' if len(self.beams) == 1 else 'haces'}"
        else:
            each, what = _DECAY_COST, self.inner.args["nucleido"]
        rate = _threads() ** 0.9 if HAS_NUMBA else 1.0 / PYTHON_SLOWDOWN
        cells = self.body.cells
        return Estimate(n * each + cells * 16 * 4e-9, rate, cells * 8 * (6 + 2 * _threads()) / 1e6,
                        f"{n:.2g} partículas, {what}, {cells / 1e6:.1f} millones de celdas{self.device()}")

    def _decays(self) -> float:
        a = self.inner.args
        activity = 1e6 * (1.0 if a["actividad"] is None else a["actividad"])
        hours = {k: None if a[k] is None else 3600.0 * a[k] for k in ("eliminacion", "tiempo")}
        return pt.decays(_NUCLIDES[a["nucleido"]], activity, a["captacion"] / 100.0, hours["eliminacion"],
                         hours["tiempo"])

    def compute(self, progress) -> dict:
        a, phantom = self.args, self.volume
        source = self._source(phantom)
        result = pt.simulate_dose(phantom, source, a["particulas"], seed=a["semilla_ruido"], backend=self.backend,
                                  progress=progress)
        if not result.dose.any():
            raise ValueError("ninguna partícula ha dejado energía en el cuerpo: el haz no pasa por él")
        # la incertidumbre se avisa donde hay dosis: fuera siempre hay celdas que ha tocado una sola partícula
        noise = result.uncertainty()
        if noise > 0.1:
            self.warn(f"el ruido es del {100 * noise:.0f} % por celda en la zona de más dosis: sube «particulas» o usa "
                      "celdas más grandes. Las medias de los órganos son mucho más precisas que una celda")
        at = self.body.center if self.inner is not None else source.beams[0].target
        if self.inner is not None:
            number = self._decays()
        elif a["prescrita"] is not None:
            point = at if a["punto"] is None else tuple(MM * v for v in a["punto"])
            reference, noise_there = result.dose_at(point, max(5e-3, phantom.grid.dx))
            number = a["prescrita"] / reference
            if noise_there > 0.03:  # ese error pasa entero a todas las dosis
                self.warn(f"la dosis del punto prescrito tiene un error del {100 * noise_there:.0f} %, y todas las "
                          "demás van en proporción: sube «particulas»")
        elif a["particulas_reales"] is not None:
            number = a["particulas_reales"]
        else:  # en tanto por ciento de la máxima, sin contar celdas con demasiado ruido
            sure = np.where(result.error < 0.1, result.in_tissue(), 0.0)
            number = 100.0 / (sure.max() or result.in_tissue().max())
        dose = (number * result.in_tissue()).astype(np.float32)
        regions = {k: (number * d, e) for k, (d, e) in result.regions.items()
                   if d > 0 and k not in ("air", "airway", "outside", "hematoma")}
        if self.inner is not None:  # se enseña por donde más dosis hay
            k, j, i = np.unravel_index(np.argmax(dose), dose.shape)
            g = phantom.grid
            at = (g.x[i], g.y[j], g.z[k])
        return {"dose": dose, "error": result.error.astype(np.float32), "regions": regions, "noise": noise,
                "at": tuple(float(v) for v in at), "depth": self._depth(source, phantom, dose),
                "spread": self._spread(phantom, dose, regions), "deposited": result.deposited}

    def _depth(self, source, phantom: Phantom3D, dose: np.ndarray) -> dict | None:
        """Dosis en el eje del primer haz, desde la piel."""
        if self.inner is not None:
            return None
        beam, g = source.beams[0], phantom.grid
        w = np.array(beam.direction)
        try:
            entry = _skin(phantom, np.array(beam.target), w)
        except SceneError:  # el eje cruza sólo aire: un campo que entra de refilón
            return None
        field = min(beam.field) if np.ndim(beam.field) else beam.field
        radius = max(0.75 * g.dx, min(0.1 * field, 5e-3))
        x, y, z = g.x - entry[0], g.y[:, None] - entry[1], g.z[:, None, None] - entry[2]
        along = x * w[0] + y * w[1] + z * w[2]
        near = (x * x + y * y + z * z - along * along <= radius ** 2) & (along > -g.dx) & ~phantom.mask("air")
        where = np.floor(along[near] / g.dx + 0.5).astype(int)
        where = np.maximum(where, 0)
        count = np.bincount(where)
        total = np.bincount(where, weights=dose[near])
        used = count > 0
        return {"z": np.flatnonzero(used) * g.dx, "dose": total[used] / count[used]}

    def _spread(self, phantom: Phantom3D, dose: np.ndarray, regions: dict) -> dict[str, dict]:
        """Por órgano: volumen, dosis que cubre el 95 % y el 2 %, y el histograma acumulado."""
        lesions = [k for k in shown_masks(phantom) if k in regions]
        ranked = sorted((k for k in regions if k not in lesions), key=lambda k: regions[k][0], reverse=True)
        out = {}
        for key in lesions + ranked:
            values = np.sort(dose[region_mask(phantom, (key,))])
            level = np.linspace(0.0, float(values[-1]) * 1.001, 200)
            out[key] = {"volume": values.size * phantom.grid.dx ** 3, "d95": float(np.quantile(values, 0.05)),
                        "d2": float(np.quantile(values, 0.98)), "level": level,
                        "covered": 1.0 - np.searchsorted(values, level) / values.size}
        return out

    # --- resultados ---------------------------------------------------------
    @property
    def dim(self):
        return DOSE if self.absolute else NONE

    @property
    def quantity(self) -> str:
        if self.inner is not None and self.inner.args["actividad"] is None:
            return "dosis por MBq"
        return "dosis" if self.absolute else "dosis [% de la máxima]"

    def _picture_max(self) -> float:
        """Tope de la escala: sin dejarse llevar por una celda suelta con mucho ruido."""
        dose = self.data["dose"]
        sure = dose[(dose > 0) & (self.data["error"] < 0.25)]
        return float(sure.max() if sure.size else dose.max())

    def get(self, name: str):
        """``tratamiento.higado`` es la dosis media de ese órgano."""
        lesions = [s.name for s in getattr(self.body, "solids", [])]
        known = ORGAN_NAMES if isinstance(self.body, Body3D) else TISSUE_NAMES
        if name not in lesions and name not in known:
            return super().get(name)
        key = self._key(name, None)
        if not self.ready:
            return super().get("media")
        return make(self.data["regions"].get(key, (0.0, 0.0))[0], self.dim)

    def prop_media(self):
        """Dosis media en todo el cuerpo."""
        d, phantom = self.data, self.volume
        solid = ~phantom.mask("air")
        return make(float(d["dose"][solid].mean()), self.dim)

    def prop_maxima(self):
        return make(self._picture_max(), self.dim)

    def prop_volumen(self) -> Volume:
        ph = self.volume
        return Volume(self.data["dose"], ph.grid, self.quantity, self.dim, self.titled("dosis"), "calor", 0.0,
                      self._picture_max(), ph.labels, shown_masks(ph), self.data["at"], isinstance(self.body, Body3D))

    def prop_error(self) -> Volume:
        ph = self.volume
        error = np.where(self.data["dose"] > 0.1 * self._picture_max(), 100.0 * self.data["error"], 0.0)
        return Volume(error, ph.grid, "error estadístico [%]", name=self.titled("error por celda"), cmap="calor",
                      vmin=0.0, tissues=ph.labels, masks=shown_masks(ph), at=self.data["at"],
                      patient=isinstance(self.body, Body3D))

    def _cut(self, plane: str) -> Image:
        ph = self.volume
        g, d = ph.grid, self.data
        k, j, i = g.index_of(*d["at"])
        index, x, z, axes = {
            "transversal": (np.s_[:, :, i], g.y, g.z, ("lateral y", "profundidad z")),
            "sagital": (np.s_[:, j], g.x, g.z, ("x", "profundidad z")),
            "coronal": (np.s_[k], g.x, g.y, ("x", "lateral y")),
        }[plane]
        h = 0.5 * g.dx
        extent = tuple(1e3 * v for v in (x[0] - h, x[-1] + h, z[0] - h, z[-1] + h))
        drawn = [Outline("piel", ~ph.mask("air")[index], extent, "#ffffff")]
        drawn += [Outline(self._name(n), m[index], extent) for n, m in shown_masks(ph).items() if m[index].any()]
        return Image(d["dose"][index], x, z, self.quantity, self.dim, self.titled(f"dosis, corte {plane}"), "calor",
                     0.0, self._picture_max(), tuple(drawn), axes=axes)

    def prop_transversal(self) -> Image:
        return self._cut("transversal")

    def prop_sagital(self) -> Image:
        return self._cut("sagital")

    def prop_coronal(self) -> Image:
        return self._cut("coronal")

    def prop_profundidad(self) -> Curve:
        d = self.data["depth"]
        if d is None:
            raise SceneError("la dosis en profundidad es la del eje de un haz, y aquí no lo hay")
        return Curve(d["z"], d["dose"], LENGTH, self.dim, "profundidad desde la piel", self.quantity,
                     self.titled("dosis en el eje"))

    def _chosen(self) -> list[str]:
        """Órganos del histograma: los pedidos, o las lesiones y los que más dosis reciben."""
        spread = self.data["spread"]
        if self.args["mostrar_organos"]:
            return [k for k in (self._key(n, None) for n in self.args["mostrar_organos"]) if k in spread]
        useful = [k for k in spread if k not in _FILLING] or list(spread)
        return useful[:8]

    def prop_histograma(self) -> Curves:
        spread = self.data["spread"]
        return Curves([Curve(spread[k]["level"], 100.0 * spread[k]["covered"], self.dim, NONE, self.quantity,
                             "volumen que recibe al menos esa dosis [%]", self._name(k)) for k in self._chosen()],
                      self.titled("histograma dosis-volumen"))

    def prop_organos(self) -> SceneObject:
        from .analysis import Table

        d = self.data
        unit = "" if self.absolute else " [%]"
        keys = self._chosen() if self.args["mostrar_organos"] else list(d["spread"])
        rows = []
        for k in keys:
            mean, error = d["regions"][k]
            s = d["spread"][k]
            rows.append((self._name(k), Quantity(s["volume"], tuple(3 * v for v in LENGTH)), make(mean, self.dim),
                         make(s["d95"], self.dim), make(s["d2"], self.dim), 100.0 * error))
        head = ("órgano", "volumen", f"media{unit}", f"95 % recibe{unit}", f"2 % recibe{unit}", "error de la media [%]")
        return Table("tabla", Args({"columnas": head, "fila": tuple(rows),
                                    "titulo": self.titled("dosis en los órganos")}, {}, []))


@component("dosis", "Simulaciones", "Dosis de radiación en el cuerpo, siguiendo una a una las partículas.", [
    BODY_3D,
    Param("particulas", "cantidad", "cuántas se siguen; con cuatro veces más, la mitad de ruido", default=1e6, low=1e2,
          high=1e11),
    Param("prescrita", "cantidad", "dosis que tiene que recibir el punto elegido; las demás van en proporción", "Gy",
          low=0.0, auto="dosis en % de la máxima; con una fuente, la de su actividad"),
    Param("punto", "punto_3d", "dónde se da la dosis prescrita", "mm", auto="el centro del primer haz"),
    Param("particulas_reales", "cantidad", "partículas que salen de los haces, en lugar de la dosis prescrita", low=1.0,
          auto="se usa la dosis prescrita", advanced=True),
    Param("mostrar_organos", "organo", "órganos y lesiones del histograma y de la tabla", many=True,
          auto="las lesiones y los que más dosis reciben"),
    Param("mesa", "logico", "pone debajo del paciente la mesa del aparato, dos láminas de fibra de carbono con "
          "espuma en medio, que quitan parte de lo que entra por detrás", default=False),
    _NOISE_SEED, DEVICE,
], example="""dosis tratamiento {
  cuerpo: vientre
  prescrita: 2 Gy
  haz { energia: 6 MeV, angulo: 0 grados, campo: 50 mm }
  haz { energia: 6 MeV, angulo: 120 grados, campo: 50 mm }
  haz { energia: 6 MeV, angulo: 240 grados, campo: 50 mm }
}""", properties={
    "volumen": "la dosis sobre la anatomía", "histograma": "qué parte de cada órgano recibe al menos cada dosis",
    "organos": "tabla con la dosis de cada órgano", "profundidad": "dosis en el eje del primer haz, desde la piel",
    "transversal": "corte por el centro", "sagital": "corte por el centro", "coronal": "corte por el centro",
    "media": "dosis media del cuerpo", "maxima": "la más alta", "error": "error estadístico de cada celda",
    "higado": "dosis media de un órgano o de una lesión, con su nombre"},
    children=(Child("haz", "un haz; con varios, se suman", starter=True),
              Child("fuente", "un radiofármaco o unas semillas", many=False)),
    notes="Monte Carlo de fotones, electrones, positrones y protones, contrastado con Geant4. Con protones no se "
          "siguen los neutrones. La dosis es la física: no cuenta la eficacia biológica de cada partícula. Es una "
          "herramienta para aprender e investigar, no para planificar un tratamiento.")
def _build_dose(args: Args, ctx, name):
    return Dose("dosis", args, ctx, name)
