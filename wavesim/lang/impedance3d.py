"""Corrientes eléctricas en el cuerpo en tres dimensiones: tomografía de impedancia, estimulación, ECG y EEG."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from ..core.grid3d import Grid3D
from ..core.morphology import flood
from ..em.eit import reconstruct_greit
from ..em.quasistatic import NON_TISSUE, reconstruct_difference
from ..em.quasistatic3d import (MOIST_SKIN, ElectrodeFields, Pad, QuasiStaticSolver3D, adjacent_patterns,
                                dipole_potential, dipole_voltages, measured_voltages, sensitivity_3d, solve_electrodes,
                                tissue_admittivities)
from ..particles.sources import gantry
from ..phantoms.body3d import limb_cells
from ..phantoms.limb3d import Phantom3D
from ..phantoms.organs import ORGAN_INDEX
from ..phantoms.phantom import TISSUE_INDEX
from .bodies import MM
from .context import Estimate
from .errors import SceneError
from .light3d import facing, tissue_name
from .registry import Child, Param, component
from .simulations import _HEAT, _RESOLUTION, BODY_3D, Simulation3D, _param_error, _threads
from .units import CURRENT, LENGTH, NONE, RESISTANCE, VOLTAGE, make
from .values import Args, Curve, SceneObject, Volume
from .views import Beamlines, VolumeView
from .volumes import Body3D, circle, lines_in_mm, shown_masks, skin_point

_AUTO_CELLS = 8e6  # con la resolución automática, celdas de la malla por el número de campos que hay que calcular
_BLOCKS = 22  # bloques de la imagen a lo ancho del cuerpo: la tomografía no distingue nada más fino

_CONTACT = Param("contacto", "cantidad", "impedancia de contacto; 0 es un metal pegado a la piel", "ohm·m2",
                 default=0.01, low=0.0, high=10.0, advanced=True)


@component("electrodo", "Equipo", "Un electrodo redondo sobre la piel.", [
    Param("punto", "punto_3d", "punto del cuerpo sobre el que se pone", "mm",
          auto="el centro del cuerpo, de la fractura o de la primera lesión"),
    Param("angulo", "cantidad", "por qué lado se apoya: 0 es por delante, 90 por la izquierda del paciente, 180 por "
          "detrás", "grados", low=-360.0, high=360.0, auto="0"),
    Param("direccion", "cantidad", "hacia dónde aprieta, como vector [x, y, z]; sustituye a «angulo». [-1, 0, 0] es "
          "desde lo alto de la cabeza", many=True, auto="la del ángulo"),
    Param("diametro", "cantidad", "el del metal", "mm", default=20.0, low=1.0, high=200.0),
    Param("corriente", "cantidad", "la que entra por él; negativa, la que sale. Entre todos tienen que sumar cero",
          "mA", low=-1e5, high=1e5, auto="entra por el primero y sale por el segundo; los demás sólo miden"),
    _CONTACT,
], example="electrodo { punto: [1700, 60, 160] mm, angulo: 90 grados, diametro: 35 mm }",
    notes="Va dentro de «impedancia_3d».")
def _build_electrode(args: Args, ctx, name):
    return SceneObject("electrodo", args)


@component("cinturon", "Equipo", "Electrodos repartidos alrededor de una extremidad o del tronco.", [
    Param("punto", "punto_3d", "punto del cuerpo a cuya altura va", "mm",
          auto="el centro del cuerpo, de la fractura o de la primera lesión"),
    Param("numero", "entero", "electrodos de cada anillo", default=16, low=4, high=64),
    Param("anillos", "entero", "cuántos anillos; con dos o más se sabe también a qué altura está cada cosa", default=1,
          low=1, high=4),
    Param("separacion", "cantidad", "distancia entre anillos", "mm", default=40.0, low=2.0, high=300.0),
    Param("diametro", "cantidad", "el de cada electrodo", "mm", default=10.0, low=1.0, high=100.0), _CONTACT,
], example="cinturon { numero: 16, anillos: 2 }", notes="Va dentro de «impedancia_3d».")
def _build_belt(args: Args, ctx, name):
    return SceneObject("cinturon", args)


@component("dipolo", "Equipo", "Corriente que nace dentro del cuerpo: el corazón al latir o una zona de la corteza.", [
    Param("punto", "punto_3d", "dónde está", "mm", required=True),
    Param("momento", "cantidad", "corriente por distancia, como vector [x, y, z]: hacia la cabeza, hacia la izquierda "
          "y hacia atrás", "mA·mm", many=True, required=True),
], example="dipolo { punto: [1260, 30, 100] mm, momento: [-5, 4, 0] mA·mm }",
    notes="Va dentro de «impedancia_3d». En este cuerpo, una derivación II de 1 mV corresponde a unos 6 mA·mm en el "
          "corazón. En la corteza, 0.01 mA·mm (10 nA·m) dejan alrededor de 1 µV en la piel.")
def _build_dipole(args: Args, ctx, name):
    if len(args["momento"]) != 3:
        raise _param_error("«momento» son tres números: [x, y, z]", "momento")
    return SceneObject("dipolo", args)


class Impedance3D(Simulation3D):
    main = "corriente tensiones"

    def device(self) -> str:
        return ""

    def prepare(self) -> None:
        a, body = self.args, self.body
        belts, loose = a.of_type("cinturon"), a.of_type("electrodo")
        if belts and loose:
            raise SceneError("«cinturon» y «electrodo» no se mezclan", loose[0].span, "Deja uno de los dos.")
        if not belts and len(loose) < 2:
            raise SceneError("hacen falta al menos dos electrodos",
                             hint="Añade dentro un «cinturon { }» o varios «electrodo { … }».")
        self.belt, self.loose, self.dipoles = belts[0] if belts else None, loose, a.of_type("dipolo")
        ref = a["referencia"]
        if ref is not None:
            if self.belt is None:
                raise _param_error("para reconstruir una imagen hace falta un «cinturon» de electrodos", "referencia")
            if type(ref) is not type(body) or ref.volume.grid != body.volume.grid:
                raise _param_error("la referencia tiene que ser la misma parte del cuerpo, con la misma resolución",
                                   "referencia")
        self.whole = isinstance(body, Body3D)
        self.head = self.whole and body.region == "cabeza" and a["frecuencia"] < 1.0
        if not self.whole and a["resolucion"]:
            raise _param_error("en un «segmento_3d» manda la resolución del segmento", "resolucion")
        grid, solid = (body.native, body.organs != ORGAN_INDEX["outside"]) if self.whole else (
            body.volume.grid, ~(body.volume.mask("air") | body.volume.mask("water")))
        solids = getattr(body, "solids", [])
        self.middle = np.array(solids[0].center if solids and body.fracture is None else body.center, float)
        self.pads = self._around(grid, solid) if self.belt else [self._one(e, grid, solid) for e in loose]
        self.currents = self._currents()
        self.grid, self.coarsen = self._box(grid, solid)
        small = min(p.diameter for p in self.pads)
        if small < 1.5 * self.dx:
            self.warn(f"los electrodos de {small / MM:.3g} mm son pequeños para celdas de {self.dx / MM:.2g} mm: la "
                      "tensión de los que llevan corriente saldrá aproximada. Baja «resolucion»")

    @property
    def dx(self) -> float:
        return self.coarsen * self.grid.dx

    # --- electrodos -----------------------------------------------------------
    def _one(self, e: SceneObject, grid: Grid3D, solid: np.ndarray) -> Pad:
        a = e.args
        way = facing(a)
        at = skin_point(grid, solid, self.middle if a["punto"] is None else MM * np.array(a["punto"]), way)
        if at is None:
            raise SceneError("el electrodo no llega al cuerpo", e.span,
                             "Cambia «punto» o «angulo» para que apunte a él.")
        return Pad(tuple(at), tuple(way), a["diametro"] * MM, a["contacto"])

    def _around(self, grid: Grid3D, solid: np.ndarray) -> list[Pad]:
        """Los del cinturón: en ángulos iguales alrededor del centro del corte, empezando por delante."""
        a = self.belt.args
        middle = self.middle if a["punto"] is None else MM * np.array(a["punto"])
        pads, self.trunk = [], False
        for ring in range(a["anillos"]):
            x = middle[0] + (ring - 0.5 * (a["anillos"] - 1)) * a["separacion"] * MM
            if not grid.x[0] <= x <= grid.x[-1]:
                raise SceneError("el cinturón se sale de lo que hay de cuerpo", self.belt.span,
                                 "Cambia «punto», o baja «separacion» o «anillos».")
            i = int(np.argmin(np.abs(grid.x - x)))
            cut = solid[:, :, i:i + 1]
            if not cut.any():
                raise SceneError("a la altura del cinturón no hay cuerpo", self.belt.span)
            # Sólo la parte más cercana al punto: ni la otra pierna ni los brazos
            y, z = np.meshgrid(grid.y - middle[1], grid.z - middle[2])
            seed = np.unravel_index(np.argmin(np.where(cut[..., 0], np.hypot(y, z), np.inf)), y.shape) + (0,)
            flat = Grid3D(1, grid.ny, grid.nz, grid.dx, float(grid.x[i]), grid.y0, grid.z0)
            if self.whole:
                limbs = limb_cells(flat, cut, **self.body.limb_marks())
                cut = cut & (limbs == limbs[seed])
                self.trunk |= not limbs[seed]
            start = np.zeros_like(cut)
            start[seed] = True
            part = flood(cut, start)
            center = np.array([grid.x[i], middle[1] + y[part[..., 0]].mean(), middle[2] + z[part[..., 0]].mean()])
            for turn in np.arange(a["numero"]) * 360.0 / a["numero"]:
                way = np.array(gantry(turn))
                pads.append(Pad(tuple(skin_point(flat, part, center, way)), tuple(way), a["diametro"] * MM,
                                a["contacto"]))
        return pads

    def _currents(self) -> np.ndarray:
        """Corriente (A) de cada electrodo en lo que se enseña."""
        out, total = np.zeros(len(self.pads)), self.args["corriente"] * 1e-3
        if self.dipoles:  # los electrodos sólo miden
            if self.args.given("corriente") or any(e.args["corriente"] is not None for e in self.loose):
                raise _param_error("con un «dipolo» los electrodos sólo miden", "corriente", "Quita la corriente.")
            if self.args["referencia"] is not None:
                raise _param_error("con un «dipolo» no se reconstruye ninguna imagen", "referencia")
            return out
        k = self.args["inyeccion"] - 1
        if self.belt:
            n = self.belt.args["numero"]
            if k >= len(self.pads):
                raise _param_error(f"hay {len(self.pads)} electrodos", "inyeccion")
            out[k], out[k - k % n + (k + 1) % n] = total, -total
            return out
        given = [e.args["corriente"] for e in self.loose]
        if all(c is None for c in given):
            out[:2] = total, -total
            return out
        if self.args.given("corriente"):
            raise _param_error("la corriente ya la dicen los electrodos: quítala de un sitio o del otro", "corriente")
        out[:] = [1e-3 * (c or 0.0) for c in given]
        if abs(out.sum()) > 1e-6 * np.abs(out).sum() or not out.any():
            raise SceneError("la corriente que entra y la que sale tienen que sumar cero, y suman "
                             f"{1e3 * out.sum():.3g} mA", self.loose[0].span)
        return out

    # --- malla ----------------------------------------------------------------
    def _box(self, grid: Grid3D, solid: np.ndarray) -> tuple[Grid3D, int]:
        """Todo el ancho del cuerpo, y a lo largo, los electrodos y un margen."""
        used = [np.nonzero(solid.any(axis=axes))[0] for axes in ((0, 1), (0, 2), (1, 2))]
        ends = [(axis[n[0]], axis[n[-1]]) for n, axis in zip(used, (grid.x, grid.y, grid.z))]
        places = np.array([p.center for p in self.pads])
        spread = np.ptp(places, axis=0)
        margin = self.args["margen"]
        margin = max(float(spread.max()), 50 * MM) if margin is None else margin * MM
        inside = [d.args["punto"][0] * MM for d in self.dipoles]
        low = np.array([max(min(places[:, 0].min(), *inside, np.inf) - margin, ends[0][0]), ends[1][0], ends[2][0]])
        high = np.array([min(max(places[:, 0].max(), *inside, -np.inf) + margin, ends[0][1]), ends[1][1], ends[2][1]])
        if not self.whole:  # un segmento ya tiene sus celdas: sólo se recorta, y si son muchas se juntan de dos en dos
            low, high = (np.rint((v - [grid.x0, grid.y0, grid.z0]) / grid.dx).astype(int) for v in (low, high))
            n = high - low + 1
            corner = np.array([grid.x0, grid.y0, grid.z0]) + low * grid.dx
            return Grid3D(*(int(v) for v in n), grid.dx, *(float(v) for v in corner)), 2 if n.prod() > 2e6 else 1
        cells = min(_AUTO_CELLS / (len(self.pads) - 1), 1.5e6)
        auto = float(np.clip(np.cbrt(np.prod(high - low) / cells), 2 * MM, 10 * MM))
        fine = 0.5 * (self.args["resolucion"] * MM if self.args["resolucion"] else auto)
        n = np.rint((high - low) / fine).astype(int) + 3
        return Grid3D(*(int(v) for v in n), fine, *(float(v) for v in low - fine)), 2

    def estimate(self) -> Estimate:
        cells, bodies = self.grid.size / self.coarsen**3, 1 if self.args["referencia"] is None else 2
        n = len(self.pads)
        # medido con cuatro hilos: 0.9 s por campo y millón de celdas, más lo que cuesta preparar el cuerpo
        solves = (n - 1) * bodies + (1 if self.dipoles else 0)
        return Estimate(cells * (0.9 * solves + 1.5) + 2e6, 1e6 * (_threads() / 4) ** 0.8,
                        (cells * (8 * n + 400) + 2 * self.grid.size) / 1e6,
                        f"{self.args['frecuencia']:.3g} kHz, {n} electrodos, {cells / 1e6:.2g} millones de celdas de "
                        f"{self.dx / MM:.2g} mm")

    # --- montaje --------------------------------------------------------------
    def _gear(self) -> tuple[Beamlines, ...]:
        groups = {"entra corriente": self.currents > 0, "sale corriente": self.currents < 0,
                  "electrodos de medida": self.currents == 0}
        out = [Beamlines(label, lines_in_mm([circle(np.array(p.center), np.array(p.inward), 0.5 * p.diameter)
                                             for p, used in zip(self.pads, group) if used]))
               for label, group in groups.items() if group.any()]
        for d in self.dipoles:
            at, arrow = MM * np.array(d.args["punto"]), np.array(d.args["momento"], float)
            tip = at + 25 * MM * arrow / (np.linalg.norm(arrow) or 1.0)
            out.append(Beamlines("dipolo", lines_in_mm([np.array([at, tip])])))
        return tuple(out)

    def _look(self) -> np.ndarray:
        """Punto por el que se corta al enseñar un volumen."""
        if self.dipoles:
            return MM * np.array(self.dipoles[0].args["punto"])
        if self.belt:
            x = np.mean([p.center for p in self.pads], axis=0)
            return np.array([x[0], *self.middle[1:]]) if self.belt.args["punto"] is None else x
        first = self.pads[int(np.argmax(self.currents))]
        return np.array(first.center) + 5 * MM * np.array(first.inward)

    def setup_view(self) -> VolumeView:
        (view, *_) = self.body.views()
        if not self.whole:
            return view
        return replace(view, title=self.titled("montaje"), at=tuple(float(v) for v in self._look()), beams=self._gear())

    # --- cálculo --------------------------------------------------------------
    def _phantom(self, body) -> tuple[Phantom3D, np.ndarray | None]:
        """El cuerpo en la malla fina y dónde van las fibras del músculo a lo largo de x."""
        if self.whole:
            ph = body.on_grid(self.grid)[0]
            limbs = limb_cells(self.grid, ~ph.mask("air"), **body.limb_marks())
            if self.belt and self.trunk:  # con un cinturón en el tronco los brazos se apartan
                ph.labels[limbs] = TISSUE_INDEX["air"]
                for m in ph.masks.values():
                    m &= ~limbs
            return ph, limbs if self.args["fibras"] else None
        g = self.grid
        k, j, i = body.volume.grid.index_of(g.x0, g.y0, g.z0)
        window = (slice(k, k + g.nz), slice(j, j + g.ny), slice(i, i + g.nx))
        masks = {n: m[window].copy() for n, m in body.volume.masks.items()}
        ph = Phantom3D(g, body.volume.labels[window].copy(), masks)
        return ph, np.ones(g.shape, bool) if self.args["fibras"] else None

    def _solve(self, body, progress) -> tuple[Phantom3D, ElectrodeFields]:
        ph, fibres = self._phantom(body)
        f = self.args["frecuencia"] * 1e3
        y = tissue_admittivities(f, MOIST_SKIN if self.args["piel"] == "hidratada" else None, self.head)
        try:
            solver = QuasiStaticSolver3D(ph, f, self.pads, self.coarsen, y, fibres)
        except (ValueError, RuntimeError) as e:
            raise SceneError(str(e), hint="Si se tocan, usa menos electrodos o más pequeños." if "tocan" in str(e)
                             else None) from None
        return ph, solve_electrodes(solver, progress=progress)

    def compute(self, progress) -> dict:
        a, share = self.args, 1.0 if self.args["referencia"] is None else 0.5
        ph, fields = self._solve(self.body, lambda done: progress(share * done))
        solver, m = fields.solver, self.coarsen
        if self.dipoles:
            source = sum(self._source(solver, d) for d in self.dipoles)
            u, phi = dipole_voltages(fields, source), dipole_potential(fields, source)
        else:
            u, phi = fields.voltages(self.currents), fields.potential(self.currents)
        e = fields.electric_field(phi)
        y = (solver.y_along, solver.y, solver.y)
        thin = tuple(slice(m // 2, None, m) for _ in range(3))
        inside = solver.tissue

        def size(parts) -> np.ndarray:
            return np.where(inside, np.sqrt(sum(np.abs(p) ** 2 for p in parts)), 0.0).astype(np.float32)

        out = {"grid": solver.grid, "labels": self._sampled(ph.labels, thin, solver.grid),
               "masks": {k: self._sampled(v, thin, solver.grid) for k, v in shown_masks(ph).items()},
               "u": u, "phi": np.where(inside, phi.real, 0.0).astype(np.float32),
               "e": size(e), "j": size([s * c for s, c in zip(y, e)])}
        out["heat"] = fields.absorbed_power(phi, u).astype(np.float32)
        if self.belt:
            inject, measure = adjacent_patterns(len(self.pads), self.belt.args["anillos"])
            inject = inject * a["corriente"] * 1e-3
            out["v"] = measured_voltages(fields, inject, measure)
        if a["referencia"] is not None:
            del fields
            _, ref = self._solve(a["referencia"], lambda done: progress(0.5 + 0.45 * done))
            out["v_ref"] = measured_voltages(ref, inject, measure)
            out["change"] = self._image(ref, inject, measure, out["v"] - out["v_ref"])
        return out

    @staticmethod
    def _source(solver: QuasiStaticSolver3D, dipole: SceneObject) -> np.ndarray:
        a = dipole.args
        try:
            return solver.dipole_source(tuple(MM * np.array(a["punto"])), tuple(1e-6 * np.array(a["momento"])))
        except ValueError as e:
            raise SceneError(str(e), dipole.span) from None

    @staticmethod
    def _sampled(a: np.ndarray, thin: tuple[slice, ...], grid: Grid3D) -> np.ndarray:
        """``a`` en el centro de cada celda gruesa."""
        out = a[thin]
        return np.pad(out, [(0, n - m) for n, m in zip(grid.shape, out.shape)], mode="edge")

    def _image(self, ref: ElectrodeFields, inject: np.ndarray, measure: np.ndarray, dv: np.ndarray) -> np.ndarray:
        """Cambio relativo de la admitancia, en la malla del cálculo."""
        a, g, places = self.args, ref.solver.grid, np.array([p.center for p in self.pads])
        factor = max(int(round(float(np.ptp(places[:, 1:], axis=0).max()) / _BLOCKS / g.dx)), 1)
        reach = 0.3 * float(np.ptp(places[:, 1:], axis=0).max())
        sens = sensitivity_3d(ref, inject, measure, factor, (places[:, 0].min() - reach, places[:, 0].max() + reach))
        if a["metodo"] == "greit":
            try:
                values = reconstruct_greit(sens, dv, noise_figure=a["cifra_ruido"])
            except ValueError as e:
                raise _param_error(str(e), "cifra_ruido") from None
        else:
            values = reconstruct_difference(sens, dv, a["suavizado"])
        big = sens.to_image(values, 0.0)
        for axis, n in enumerate(g.shape):
            big = np.repeat(big, factor, axis=axis).take(np.arange(n), axis=axis)
        return np.where(ref.solver.tissue, big, 0.0).astype(np.float32)

    # --- resultados -------------------------------------------------------------
    def _volume(self, data: np.ndarray, label: str, name: str, dim, low: float, top: float, cmap: str = "calor"):
        d = self.data
        return Volume(data, d["grid"], label, dim, self.titled(name), cmap, low, max(top, low + 1e-30), d["labels"],
                      d["masks"], tuple(float(v) for v in self._look()), self.whole, self._gear())

    def _strength(self, key: str, label: str, name: str, dim=NONE) -> Volume:
        data = self.data[key]
        # junto al borde de los electrodos crece sin límite: la escala no llega hasta ahí
        return self._volume(data, label, name, dim, 0.0, float(np.percentile(data[data > 0], 99.0)))

    def prop_corriente(self) -> Volume:
        return self._strength("j", "densidad de corriente [A/m²]", "densidad de corriente")

    def prop_campo(self) -> Volume:
        return self._strength("e", "campo eléctrico [V/m]", "campo eléctrico")

    def prop_cerebro(self) -> Volume:
        d = self.data
        brain = np.isin(d["labels"], [TISSUE_INDEX[k] for k in ("gray_matter", "white_matter")])
        field = np.where(brain, d["e"], 0.0)
        if not field.any():
            raise SceneError("en lo que se simula no hay cerebro")
        return self._volume(field, "campo eléctrico [V/m]", "campo eléctrico en el cerebro", NONE, 0.0,
                            float(np.percentile(field[field > 0], 99.0)))

    def prop_calor(self) -> Volume:
        return self._strength("heat", "potencia absorbida", "potencia absorbida", _HEAT)

    def prop_potencial(self) -> Volume:
        phi = self.data["phi"]
        # el de un dipolo crece sin límite a su lado
        top = float(np.percentile(np.abs(phi[phi != 0]), 99.5) if self.dipoles else np.abs(self.data["u"]).max())
        return self._volume(phi, "potencial", "potencial eléctrico", VOLTAGE, -top, top, "campo")

    def prop_tensiones(self) -> Curve | SceneObject:
        d = self.data
        if self.dipoles:
            rows = [(k, *(make(round(float(c), 4) + 0.0, LENGTH) for c in p.center), make(float(v.real), VOLTAGE))
                    for k, (p, v) in enumerate(zip(self.pads, d["u"]), 1)]
            return self._table(("electrodo", "x", "y", "z", "tensión"), rows, "lo que capta cada electrodo")
        if self.belt:
            v = np.abs(d["v"])
            return Curve(np.arange(1.0, v.size + 1), v, NONE, VOLTAGE, "medida", "tensión entre electrodos",
                         self.titled("tensiones"))
        u = d["u"]
        rows = [(k, make(float(i), CURRENT), make(float(v.real), VOLTAGE), make(float(v.imag), VOLTAGE))
                for k, (i, v) in enumerate(zip(self.currents, u), 1)]
        return self._table(("electrodo", "corriente", "tensión en fase", "tensión en cuadratura"), rows,
                           "tensión de cada electrodo")

    def prop_tejidos(self) -> SceneObject:
        d = self.data
        rows = []
        # una celda del borde puede tener corriente y el aire en su centro
        for t in np.setdiff1d(d["labels"][d["j"] > 0], [TISSUE_INDEX[k] for k in NON_TISSUE]):
            inside = (d["labels"] == t) & (d["j"] > 0)
            e, j = d["e"][inside], d["j"][inside]
            rows.append((tissue_name(t), float(e.mean()), float(np.percentile(e, 99)), float(j.mean())))
        rows.sort(key=lambda r: -r[2])
        return self._table(("", "campo medio [V/m]", "campo en el 1 % más alto [V/m]", "corriente media [A/m²]"), rows,
                           "lo que recibe cada tejido")

    def prop_impedancia(self) -> SceneObject:
        used = np.flatnonzero(self.currents)
        if self.belt or used.size != 2:
            raise SceneError("la impedancia se mide con corriente en dos electrodos sueltos")
        a, b = used[np.argsort(-self.currents[used])]
        u, rows = self.data["u"], []
        pairs = [("entre los de la corriente", a, b)]
        free = np.flatnonzero(self.currents == 0)
        pairs += [(f"entre el {p + 1} y el {q + 1}, sin corriente", p, q) for p, q in zip(free[::2], free[1::2])]
        for name, p, q in pairs:
            z = (u[p] - u[q]) / self.currents[a]
            rows.append((name, *(make(float(v), RESISTANCE) for v in (z.real, z.imag, abs(z))),
                         float(np.degrees(np.angle(z)))))
        return self._table(("", "resistencia", "reactancia", "módulo", "fase [grados]"), rows, "impedancia")

    def _reference(self) -> dict:
        if "change" not in self.data:
            raise SceneError("esto necesita un cuerpo con el que comparar",
                             hint="Añade «referencia: …» con el cuerpo sano.")
        return self.data

    def prop_cambio(self) -> Curve:
        d = self._reference()
        rel = (np.abs(d["v"]) - np.abs(d["v_ref"])) / np.abs(d["v_ref"])
        return Curve(np.arange(1.0, rel.size + 1), rel, NONE, NONE, "medida", "cambio de la tensión",
                     self.titled("cambio respecto a la referencia"), y_unit="%")

    def prop_reconstruccion(self) -> Volume:
        change = self._reference()["change"]
        top = float(np.abs(change).max())
        return self._volume(change, "cambio relativo de la admitancia", "tomografía de impedancia", NONE, -top, top,
                            "campo")

    def views(self) -> list:
        names = ["corriente", "tensiones"]
        if self.args["referencia"] is not None:
            names = ["reconstruccion", "cambio"]
        elif self.dipoles:
            names = ["potencial", "tensiones"]
        elif not self.belt:
            names = ["cerebro", "campo", "tejidos"] if self.head else ["corriente", "tensiones"]
        return [v for n in names for v in self.get(n).views()]

    def _table(self, columns: tuple[str, ...], rows: list[tuple], name: str) -> SceneObject:
        from .analysis import Table

        return Table("tabla", Args({"columnas": columns, "fila": tuple(rows), "titulo": self.titled(name)}, {}, []))


@component("impedancia_3d", "Simulaciones", "Corrientes de baja frecuencia entre electrodos: tomografía de impedancia, "
           "estimulación eléctrica, ECG y EEG.", [
    BODY_3D, Param("frecuencia", "cantidad", "frecuencia de la corriente", "kHz", default=50.0, low=0.01, high=1000.0),
    Param("corriente", "cantidad", "la que entra por un electrodo y sale por otro (amplitud)", "mA", default=1.0,
          low=0.0, high=1e5),
    Param("referencia", "objeto", "cuerpo sano con el que comparar: se reconstruye dónde cambia la impedancia",
          types=("cuerpo_3d", "segmento_3d"), auto="sin comparar"),
    Param("piel", "opcion", "«hidratada», con gel bajo los electrodos, o «seca», que deja pasar mucha menos corriente",
          default="hidratada", options=("hidratada", "seca"), advanced=True),
    Param("fibras", "logico", "el músculo de brazos y piernas conduce mejor a lo largo", default=True, advanced=True),
    Param("margen", "cantidad", "lo que se simula a lo largo del cuerpo más allá de los electrodos", "mm", low=0.0,
          high=2000.0, auto="lo que se separan entre ellos, y 50 mm como poco"),
    Param("inyeccion", "entero", "en un cinturón, electrodo desde el que se enseña la corriente", default=1, low=1,
          high=256, advanced=True),
    Param("metodo", "opcion", "cómo se reconstruye la tomografía, como en «impedancia»", default="greit",
          options=("greit", "noser"), advanced=True),
    Param("suavizado", "cantidad", "regularización de «noser»: más alto, más borroso y más estable",
          default=0.01, low=1e-8, high=100.0, advanced=True),
    Param("cifra_ruido", "cantidad", "cuánto ruido deja pasar «greit»: más alta, más nitidez y más ruido",
          low=1e-3, high=100.0, auto="1, o el doble del mínimo que admita el cuerpo", advanced=True),
    replace(_RESOLUTION, high=20.0, auto="entre 2 y 10 mm, según el tamaño y el número de electrodos; en un "
            "«segmento_3d», la suya"),
], example="""impedancia_3d corriente_continua {
  cuerpo: cabeza
  frecuencia: 0.01 kHz
  corriente: 2 mA
  electrodo { punto: [1700, 45, 165] mm, angulo: 90 grados, diametro: 35 mm }
  electrodo { punto: [1680, -30, 165] mm, angulo: 0 grados, diametro: 35 mm }
}""", properties={
    "corriente": "densidad de corriente (amplitud)", "campo": "campo eléctrico (amplitud)",
    "cerebro": "el campo sólo en el cerebro, que es lo que cuenta para la estimulación",
    "potencial": "potencial eléctrico",
    "calor": "potencia media que se queda en los tejidos (W/m³); es lo que usa «calentamiento»",
    "tejidos": "campo y corriente en cada tejido",
    "tensiones": "la de cada electrodo, respecto a la media de todos; en un cinturón, la de cada par de vecinos",
    "impedancia": "la que hay entre los electrodos de la corriente, y entre cada dos de los que sólo miden",
    "cambio": "cambio de las tensiones respecto a la referencia",
    "reconstruccion": "imagen del cambio de admitancia (necesita «referencia» y un «cinturon»)"},
    children=(Child("electrodo", "electrodos sueltos"),
              Child("cinturon", "electrodos alrededor del cuerpo, para la tomografía", many=False, starter=True),
              Child("dipolo", "corriente que nace dentro: ECG y EEG")),
    notes="En un cinturón la corriente entra y sale por electrodos vecinos y se mide entre los demás pares de vecinos. "
          "Con un cinturón alrededor del tronco los brazos se apartan. En la cabeza y por debajo de 1 kHz se usan las "
          "conductividades de McCann et al. (2019). Necesita Numba.")
def _build_impedance_3d(args: Args, ctx, name):
    return Impedance3D("impedancia_3d", args, ctx, name)
