"""Resultados (gráficas, tablas y comparaciones) y funciones del lenguaje."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

from .. import analysis as metrics
from ..core import signals
from ..em import spectrum
from ..materials import dielectric
from ..materials.acoustic import ACOUSTIC
from .bodies import MM, Material
from .errors import SceneError
from .registry import Param, component, function
from .simulations import Simulation
from .units import (ANGLE, DECIBEL, FREQUENCY, LENGTH, NONE, compare, describe_dim, format_number, is_number, make,
                    parse_unit, split, to_unit)
from .values import Args, Curve, Image, SceneObject, Volume, describe
from .views import TableView, plot_of


# --------------------------------------------------------------------------
# Comprobación de argumentos
# --------------------------------------------------------------------------
def _number(v, what: str, unit: str = "") -> float:
    if not is_number(v):
        raise SceneError(f"{what} tiene que ser un número, y esto es {describe(v)}")
    return to_unit(v, unit)


def _numbers(v) -> tuple[np.ndarray, tuple]:
    """Lista de números de la misma dimensión → (valores SI, dimensión)."""
    if not isinstance(v, list) or not v:
        what = "una lista vacía" if v == [] else describe(v)
        raise SceneError(f"hacía falta una lista con números, y esto es {what}")
    for x in v:
        if not is_number(x):
            raise SceneError(f"la lista tiene que ser de números, y contiene {describe(x)}")
    pairs = [split(x) for x in v]
    dim = next((d for value, d in pairs if d != NONE or value != 0), NONE)
    for value, d in pairs:
        if d != dim and value != 0:
            raise SceneError(f"la lista mezcla {describe_dim(dim)} con {describe_dim(d)}")
    return np.array([value for value, _ in pairs]), dim


def _curve(v, what: str = "el argumento") -> Curve:
    if not isinstance(v, Curve):
        raise SceneError(f"{what} tiene que ser una curva, y esto es {describe(v)}")
    return v


def _image(v, what: str = "el argumento") -> Image:
    if isinstance(v, Simulation) and hasattr(v, "prop_imagen"):
        return v.prop_imagen()
    if not isinstance(v, Image):
        raise SceneError(f"{what} tiene que ser una imagen, y esto es {describe(v)}")
    return v


def _material(v) -> str:
    if not isinstance(v, Material):
        raise SceneError(f"hacía falta un material, y esto es {describe(v)}")
    return v.key


def _wave(kind) -> bool:
    """``True`` si es ultrasonido."""
    if kind not in ("ultrasonido", "electromagnetica"):
        raise SceneError("la onda es \"ultrasonido\" o \"electromagnetica\"")
    return kind == "ultrasonido"


def _volume(v) -> Volume | None:
    """El volumen que hay en ``v``, o en su propiedad «volumen», si es de tres dimensiones."""
    if isinstance(v, Simulation) and hasattr(v, "prop_volumen"):
        v = v.prop_volumen()
    if isinstance(v, Volume) and v.data is None:
        raise SceneError("un cuerpo no tiene valores que medir", hint="Mide el resultado de una simulación.")
    return v if isinstance(v, Volume) else None


def _point_3d(v) -> tuple[float, float, float]:
    if not (isinstance(v, list) and len(v) == 3 and all(is_number(c) and split(c)[1] == LENGTH for c in v)):
        raise SceneError("en un volumen los puntos son [x, y, z], como «[1080, -60, 120] mm»")
    return tuple(split(c)[0] for c in v)


def _point(v) -> tuple[float, float]:
    if not isinstance(v, list) or len(v) != 2:
        raise SceneError("un punto son dos números entre corchetes", hint="Por ejemplo, [0, 12] mm.")
    return _number(v[0], "la coordenada x", "m"), _number(v[1], "la coordenada z", "m")


# --------------------------------------------------------------------------
# Componentes de resultados
# --------------------------------------------------------------------------
class Plot(SceneObject):
    def views(self) -> list:
        a = self.args
        curves = []
        for group in a["curva"]:
            for c in group:
                curves.append(_curve(c, "«curva»"))
        names = list(a["nombres"]) if a["nombres"] else None
        if names and len(names) != len(curves):
            raise SceneError(f"hay {len(curves)} curvas y {len(names)} nombres")
        marks = []
        for m in a["marca"] or ():
            if not isinstance(m, list) or len(m) != 2 or not is_number(m[0]) or not isinstance(m[1], str):
                raise SceneError("una marca es [posición, \"texto\"]")
            marks.append((m[0], m[1]))
        style = "puntos" if a["puntos"] else "linea"
        title = a["titulo"] or (curves[0].y_label if len(curves) > 1 else curves[0].name) or self.label
        return [plot_of(curves, title, names, a["eje_x"] or "", a["eje_y"] or "", a["escala_x"] == "logaritmica",
                        a["escala_y"] == "logaritmica", [style] * len(curves), marks)]


_SCALES = ("lineal", "logaritmica")


@component("grafica", "Resultados", "Varias curvas en los mismos ejes.", [
    Param("curva", "valor", "curva, o lista de curvas; se puede repetir", required=True, many=True, repeat=True),
    Param("nombres", "texto", "nombre de cada curva en la leyenda", many=True, auto="los de las curvas"),
    Param("titulo", "texto", "título", auto="el de la magnitud"),
    Param("eje_x", "texto", "rótulo del eje horizontal", auto="la magnitud"),
    Param("eje_y", "texto", "rótulo del eje vertical", auto="la magnitud"),
    Param("escala_x", "opcion", "escala horizontal", default="lineal", options=_SCALES),
    Param("escala_y", "opcion", "escala vertical", default="lineal", options=_SCALES),
    Param("puntos", "logico", "dibuja puntos en lugar de líneas", default=False),
    Param("marca", "valor", "línea vertical con rótulo: [posición, \"texto\"]; se puede repetir", repeat=True),
], example="""grafica {
  curva: curva([1, 2, 3] MHz, [2, 3.9, 6.1] dB, "medido")
  titulo: "Pérdida en la pierna"
}""")
def _build_plot(args: Args, ctx, name):
    plot = Plot("grafica", args)
    plot.name = name
    plot.views()  # los errores de las curvas salen aquí, donde se define la gráfica
    return plot


class Table(SceneObject):
    def views(self) -> list:
        rows = [list(r) for r in self.args["fila"]]
        return [TableView(self.args["titulo"] or self.label, list(self.args["columnas"]), rows)]


@component("tabla", "Resultados", "Tabla que se rellena fila a fila, normalmente dentro de un «para».", [
    Param("columnas", "texto", "cabecera de cada columna", required=True, many=True),
    Param("fila", "valor", "valores de una fila; se repite una vez por fila", required=True, many=True, repeat=True),
    Param("titulo", "texto", "título", auto="el nombre de la tabla"),
], example="""tabla velocidades {
  columnas: ["tejido", "velocidad"]
  para m en [grasa, musculo, hueso_cortical] { fila: ["{m}", m.velocidad] }
}""")
def _build_table(args: Args, ctx, name):
    width = len(args["columnas"])
    for row in args["fila"]:
        if len(row) != width:
            raise SceneError(f"hay {width} columnas y una fila tiene {len(row)} valores", param="fila")
    return Table("tabla", args)


#: Qué se compara de cada simulación: datos lineales, no la imagen en dB.
_COMPARABLE = {
    "ecografia": lambda d: (d["envelope"], d["x"], d["z"]), "microondas": lambda d: (abs(d["phasor"]), d["x"], d["z"]),
    "impedancia": lambda d: (np.nan_to_num(d["j"]), d["x"], d["z"]), "luz": lambda d: (d["fluence"], d["x"], d["z"]),
    "tac": lambda d: (d["hu"], d["x"], d["z"]), "resonancia": lambda d: (d["image"], d["x"], d["z"]),
}


def _change(healthy, broken, margin: float) -> tuple[Image, np.ndarray]:
    """Imagen de la diferencia y máscara de la zona de la lesión (con ``margin`` metros alrededor)."""
    for s in (healthy, broken):
        if not isinstance(s, Simulation) or s.type not in _COMPARABLE:
            raise SceneError(f"se comparan dos simulaciones con imagen, y esto es {describe(s)}")
    if healthy.type != broken.type:
        raise SceneError("las dos simulaciones tienen que ser del mismo tipo")
    a, x, z = _COMPARABLE[healthy.type](healthy.data)
    b, xb, zb = _COMPARABLE[broken.type](broken.data)
    if a.shape != b.shape or not (np.allclose(x, xb) and np.allclose(z, zb)):
        raise SceneError("las dos simulaciones tienen que usar el mismo cuerpo, la misma sonda y la misma resolución",
                         hint="Define el cuerpo sano con «con { fractura: ninguna }» o con «.intacto».")
    marks = broken.data["outlines"]
    if not marks:
        raise SceneError("la segunda simulación no tiene ninguna lesión que localizar",
                         hint="Primero va la sana y después la fracturada.")
    roi = metrics.dilate(np.any([o.on(x, z) for o in marks], axis=0), int(round(margin / (x[1] - x[0]))))
    name = f"{broken.label} menos {healthy.label}"
    return Image(b - a, x, z, "diferencia", name=name, cmap="campo", outlines=marks), roi


def _visibility(healthy, broken, margin: float) -> float:
    diff, roi = _change(healthy, broken, margin)
    base = _COMPARABLE[healthy.type](healthy.data)[0]
    ratio = metrics.fracture_visibility(base, base + diff.data, roi)["change_ratio"]
    return 10 * math.log10(ratio) if ratio > 0 else -math.inf


class Comparison(SceneObject):
    @property
    def ready(self) -> bool:
        return self.args["sana"].ready and self.args["rota"].ready

    def prop_diferencia(self) -> Image:
        return _change(self.args["sana"], self.args["rota"], self.args["margen"] * MM)[0]

    def prop_visibilidad(self):
        return make(_visibility(self.args["sana"], self.args["rota"], self.args["margen"] * MM), DECIBEL)

    def views(self) -> list:
        a, b = self.args["sana"], self.args["rota"]
        rows = [["cambio en la zona de la lesión", self.prop_visibilidad()]]
        table = TableView(self.label, ["medida", "valor"], rows)
        return [*a.views()[:1], *b.views()[:1], *self.prop_diferencia().views(), table]


@component("comparacion", "Resultados", "Dos simulaciones iguales, sin y con lesión, y lo que cambia entre ellas.", [
    Param("sana", "objeto", "simulación del cuerpo sano", types=tuple(_COMPARABLE), required=True),
    Param("rota", "objeto", "la misma simulación con la lesión", types=tuple(_COMPARABLE), required=True),
    Param("margen", "cantidad", "cuánto se amplía la zona de la lesión", "mm", default=1.0, low=0.0),
], example="comparacion c { sana: eco_sana, rota: eco_rota }", properties={
    "visibilidad": "energía de lo que cambia respecto a la de la imagen sana, en la zona de la lesión (dB)",
    "diferencia": "imagen de la diferencia"},
    notes="Es la comparación ideal con la misma persona sana, que en la clínica no se tiene: mide cuánta señal deja la "
          "lesión, no si un médico la vería. Una visibilidad de 0 dB significa que cambia tanto como lo que ya había.")
def _build_comparison(args: Args, ctx, name):
    c = Comparison("comparacion", args)
    if not ctx.dry:
        _change(args["sana"], args["rota"], args["margen"] * MM)
    return c


# --------------------------------------------------------------------------
# Funciones: medidas
# --------------------------------------------------------------------------
def _reduce(name: str, on_array, args: tuple):
    v = list(args) if len(args) != 1 else args[0]
    if isinstance(v, Curve):
        return make(float(on_array(v.y)), v.y_dim)
    if isinstance(v, (Image, Volume)) and v.data is not None:
        return make(float(on_array(v.data)), v.dim)
    if is_number(v):
        return v
    values, dim = _numbers(v)
    return make(float(on_array(values)), dim)


for _name, _on, _what in (("maximo", np.nanmax, "Valor más alto"), ("minimo", np.nanmin, "Valor más bajo"),
                          ("media", np.nanmean, "Valor medio"), ("suma", np.nansum, "Suma"),
                          ("desviacion", np.nanstd, "Desviación típica")):
    function(_name, "Análisis", f"{_name}(lista, curva, imagen o volumen)", f"{_what} de lo que se le dé.",
             f"{_name}([3, 1, 2] mm)")(lambda *args, _n=_name, _f=_on: _reduce(_n, _f, args))


@function("posicion_maximo", "Análisis", "posicion_maximo(curva, imagen o volumen)",
          "Dónde está el máximo: x en una curva, [x, z] en una imagen, [x, y, z] en un volumen.",
          "posicion_maximo(curva([1, 2, 3] mm, [0, 5, 1]))")
def _argmax(v):
    if isinstance(v, Curve):
        return make(float(v.x[np.nanargmax(v.y)]), v.x_dim)
    if (vol := _volume(v)) is not None:
        k, j, i = np.unravel_index(np.nanargmax(vol.data), vol.data.shape)
        return [make(float(c), LENGTH) for c in (vol.grid.x[i], vol.grid.y[j], vol.grid.z[k])]
    im = _image(v)
    j, i = np.unravel_index(np.nanargmax(im.data), im.data.shape)
    return [make(float(im.x[i]), LENGTH), make(float(im.z[j]), LENGTH)]


@function("valor", "Análisis", "valor(imagen, [x, z]), valor(volumen, [x, y, z]) o valor(curva, x)",
          "Valor en un punto.",
          "valor(curva([1, 2, 3] mm, [0, 5, 1]), 1.5 mm)")
def _value_at(v, where):
    if isinstance(v, Curve):
        x, dim = split(where)
        if dim != v.x_dim:
            raise SceneError(f"la posición tiene que ser {describe_dim(v.x_dim)}, y es {describe(where)}")
        if not v.x.min() <= x <= v.x.max():
            raise SceneError("la posición queda fuera de la curva")
        order = np.argsort(v.x)
        return make(float(np.interp(x, v.x[order], v.y[order])), v.y_dim)
    if (vol := _volume(v)) is not None:
        return make(float(vol.data[vol.nearest(*_point_3d(where))]), vol.dim)
    im = _image(v)
    return make(float(im.data[im.nearest(*_point(where))]), im.dim)


@function("media_en", "Análisis", "media_en(imagen o volumen, centro, radio)",
          "Media dentro de un círculo, o de una esfera si es un volumen.",
          "media_en(corte.imagen, [0, -28] mm, 2 mm)")
def _mean_in(v, center, radius):
    return _disc(v, center, radius, np.nanmean)


@function("desviacion_en", "Análisis", "desviacion_en(imagen o volumen, centro, radio)",
          "Desviación típica dentro de un círculo o una esfera: el ruido, si la zona es uniforme.",
          "desviacion_en(corte.imagen, [0, 20] mm, 5 mm)")
def _std_in(v, center, radius):
    return _disc(v, center, radius, np.nanstd)


def _disc(v, center, radius, on_array):
    r = _number(radius, "el radio", "m")
    if (vol := _volume(v)) is not None:
        x, y, z = _point_3d(center)
        vol.nearest(x, y, z)
        g = vol.grid
        inside = (g.x - x) ** 2 + (g.y[:, None] - y) ** 2 + (g.z[:, None, None] - z) ** 2 <= r * r
        if not inside.any():
            raise SceneError("la esfera es más pequeña que una celda")
        return make(float(on_array(vol.data[inside])), vol.dim)
    im = _image(v)
    x, z = _point(center)
    im.nearest(x, z)
    inside = np.hypot(im.x[None, :] - x, im.z[:, None] - z) <= r
    if not inside.any():
        raise SceneError("el círculo es más pequeño que un píxel")
    return make(float(on_array(im.data[inside])), im.dim)


@function("perfil", "Análisis", "perfil(imagen, desde, hasta, puntos = 300)",
          "Curva con los valores de una imagen a lo largo de un segmento.",
          "perfil(corte.imagen, [-20, -28] mm, [20, -28] mm)")
def _profile(v, start, end, puntos=300.0):
    im = _image(v)
    (x0, z0), (x1, z1) = _point(start), _point(end)
    im.nearest(x0, z0), im.nearest(x1, z1)
    s = np.linspace(0, 1, int(_number(puntos, "el número de puntos")))
    i = np.interp(x0 + s * (x1 - x0), im.x, np.arange(im.x.size))
    j = np.interp(z0 + s * (z1 - z0), im.z, np.arange(im.z.size))
    i0, j0 = np.minimum(i.astype(int), max(im.x.size - 2, 0)), np.minimum(j.astype(int), max(im.z.size - 2, 0))
    a, b = i - i0, j - j0
    d = im.data
    y = (d[j0, i0] * (1 - a) * (1 - b) + d[j0, i0 + 1] * a * (1 - b) + d[j0 + 1, i0] * (1 - a) * b
         + d[j0 + 1, i0 + 1] * a * b)
    return Curve(s * math.hypot(x1 - x0, z1 - z0), y, LENGTH, im.dim, "distancia", im.label, f"perfil de {im.name}")


@function("recortar", "Análisis", "recortar(curva, desde, hasta)", "Parte de una curva entre dos posiciones.",
          "recortar(curva([1, 2, 3] mm, [0, 5, 1]), 1.5 mm, 3 mm)")
def _cut(v, start, end):
    c = _curve(v)
    for w in (start, end):
        if not is_number(w) or split(w)[1] != c.x_dim:
            raise SceneError(f"los límites tienen que ser {describe_dim(c.x_dim)}, y esto es {describe(w)}")
    keep = (c.x >= split(start)[0]) & (c.x <= split(end)[0])
    if keep.sum() < 2:
        raise SceneError("en ese intervalo no quedan puntos de la curva")
    return replace(c, x=c.x[keep], y=c.y[keep])


@function("anchura", "Análisis", "anchura(curva, nivel = 0.5)",
          "Anchura del pico más alto a una fracción de su altura (0.5 = a media altura).",
          "anchura(curva([0, 1, 2, 3, 4] mm, [0, 1, 4, 1, 0]))")
def _fwhm(v, nivel=0.5):
    c = _curve(v)
    k = int(np.nanargmax(c.y))
    level = c.y[k] * _number(nivel, "el nivel")

    def edge(step: int) -> float:
        i = k
        while 0 <= i + step < c.y.size and c.y[i + step] > level:
            i += step
        if not 0 <= i + step < c.y.size:
            raise SceneError("el pico llega al borde de la curva: no se puede medir su anchura")
        a, b = c.y[i], c.y[i + step]
        return c.x[i] + (c.x[i + step] - c.x[i]) * (a - level) / (a - b)

    return make(float(abs(edge(1) - edge(-1))), c.x_dim)


@function("envolvente", "Análisis", "envolvente(curva)", "Amplitud instantánea de una señal que oscila.",
          "envolvente(eco.senales[1])")
def _envelope(v):
    c = _curve(v)
    return replace(c, y=signals.envelope(c.y), name=f"envolvente de {c.name}")


@function("espectro", "Análisis", "espectro(curva)", "Amplitud de cada frecuencia de una señal en el tiempo.",
          "espectro(eco.senales[1])")
def _spectrum(v):
    c = _curve(v)
    step = c.x[1] - c.x[0]
    if not np.allclose(np.diff(c.x), step, rtol=1e-3):
        raise SceneError("para calcular el espectro los puntos tienen que estar igual de separados")
    amplitude = 2.0 / c.y.size * np.abs(np.fft.rfft(c.y))
    return Curve(np.fft.rfftfreq(c.y.size, step), amplitude, tuple(-d for d in c.x_dim), c.y_dim, "frecuencia",
                 f"amplitud de {c.y_label}", f"espectro de {c.name}")


def _same_axis(a: Curve, b: Curve) -> None:
    if a.x.size != b.x.size or not np.allclose(a.x, b.x):
        raise SceneError("las dos curvas tienen que estar medidas en los mismos puntos")


@function("retardo", "Análisis", "retardo(referencia, otra)",
          "Cuánto llega más tarde la segunda señal que la primera (correlación cruzada).",
          "retardo(onda_sana.senales[1], onda_rota.senales[1])")
def _delay(reference, other):
    a, b = _curve(reference), _curve(other)
    _same_axis(a, b)
    return make(metrics.xcorr_delay(a.y, b.y, float(a.x[1] - a.x[0])), a.x_dim)


@function("cambio", "Análisis", "cambio(referencia, otra)",
          "Energía de la diferencia entre dos curvas respecto a la de la primera, en dB.",
          "cambio(onda_sana.senales[1], onda_rota.senales[1])")
def _residual(reference, other):
    a, b = _curve(reference), _curve(other)
    _same_axis(a, b)
    return make(metrics.residual_db(a.y, b.y), DECIBEL)


@function("visibilidad", "Análisis", "visibilidad(sana, rota, margen = 1 mm)",
          "Cuánto cambia la imagen en la zona de la lesión, en dB (ver el componente «comparacion»).",
          "visibilidad(eco_sana, eco_rota)")
def _visibility_function(sana, rota, margen=make(1e-3, LENGTH)):
    return make(_visibility(sana, rota, _number(margen, "el margen", "m")), DECIBEL)


@function("curva", "Análisis", "curva(x, y, nombre = \"\")", "Curva a partir de dos listas de números.",
          "curva([1, 2, 3] MHz, [0.5, 1.1, 1.6] dB, \"grasa\")")
def _make_curve(x, y, nombre=""):
    (vx, dx), (vy, dy) = _numbers(x), _numbers(y)
    if vx.size != vy.size:
        raise SceneError(f"hay {vx.size} valores de x y {vy.size} de y")
    return Curve(vx, vy, dx, dy, "x", nombre or "y", nombre)


# --------------------------------------------------------------------------
# Funciones: física
# --------------------------------------------------------------------------
@function("longitud_de_onda", "Física", "longitud_de_onda(material, frecuencia, onda = \"ultrasonido\")",
          "Longitud de onda en un material.", "longitud_de_onda(musculo, 5 MHz)")
def _wavelength(material, frecuencia, onda="ultrasonido"):
    key, f = _material(material), _number(frecuencia, "la frecuencia", "Hz")
    if _wave(onda):
        return make(ACOUSTIC[key].c_p / f, LENGTH)
    beta, _ = dielectric.wave_numbers(key, f)
    return make(2 * math.pi / float(beta), LENGTH)


@function("profundidad_de_penetracion", "Física",
          "profundidad_de_penetracion(material, frecuencia, onda = \"ultrasonido\")",
          "Profundidad a la que la intensidad cae al 37 %.",
          "profundidad_de_penetracion(musculo, 2.45 GHz, \"electromagnetica\")")
def _penetration(material, frecuencia, onda="ultrasonido"):
    key, f = _material(material), _number(frecuencia, "la frecuencia", "Hz")
    depth = spectrum.ultrasound_penetration_depth(key, f) if _wave(onda) else spectrum.penetration_depth(key, f)
    if not np.isfinite(depth):
        raise SceneError("no hay datos de ese material a esa frecuencia, o no lo atenúa")
    return make(float(depth), LENGTH)


@function("reflexion", "Física", "reflexion(material_1, material_2, onda = \"ultrasonido\", frecuencia = 1 GHz)",
          "Fracción de la energía que se refleja al pasar de un material a otro, de frente.",
          "reflexion(musculo, hueso_cortical)")
def _reflection(material_1, material_2, onda="ultrasonido", frecuencia=make(1e9, FREQUENCY)):
    a, b = _material(material_1), _material(material_2)
    if _wave(onda):
        za, zb = ACOUSTIC[a].impedance, ACOUSTIC[b].impedance
    else:
        f = _number(frecuencia, "la frecuencia", "Hz")
        za, zb = (complex(dielectric.intrinsic_impedance(k, f)) for k in (a, b))
    return float(abs((zb - za) / (zb + za)) ** 2)


@function("atenuacion", "Física", "atenuacion(material, frecuencia, onda = \"ultrasonido\")",
          "Pérdida por centímetro recorrido.", "atenuacion(hueso_cortical, 3 MHz)")
def _attenuation(material, frecuencia, onda="ultrasonido"):
    key, f = _material(material), _number(frecuencia, "la frecuencia", "Hz")
    mu = 2 * float(ACOUSTIC[key].alpha_np_per_m(f)) if _wave(onda) else spectrum.attenuation(key, f)["mu"]
    if not np.isfinite(mu):
        raise SceneError("no hay datos de ese material a esa frecuencia")
    factor, dim = parse_unit("dB/m")
    return make(10 * math.log10(math.e) * mu * factor, dim)


# --------------------------------------------------------------------------
# Funciones: listas
# --------------------------------------------------------------------------
def _list(v) -> list:
    if not isinstance(v, list):
        raise SceneError(f"hacía falta una lista, y esto es {describe(v)}")
    return v


@function("longitud", "Listas", "longitud(lista)", "Número de elementos de una lista.", "longitud([4, 5, 6])")
def _length(v):
    return float(len(_list(v)))


@function("repartir", "Listas", "repartir(desde, hasta, cuantos)", "Números igual de separados, extremos incluidos.",
          "repartir(1 MHz, 5 MHz, 9)")
def _linspace(desde, hasta, cuantos):
    return _spread(desde, hasta, cuantos, np.linspace)


@function("repartir_log", "Listas", "repartir_log(desde, hasta, cuantos)",
          "Números cuya proporción entre vecinos es constante.", "repartir_log(1 kHz, 1 GHz, 7)")
def _geomspace(desde, hasta, cuantos):
    if is_number(desde) and is_number(hasta) and not split(desde)[0] * split(hasta)[0] > 0:
        raise SceneError("los extremos tienen que ser del mismo signo y distintos de cero")
    return _spread(desde, hasta, cuantos, np.geomspace)


def _spread(desde, hasta, cuantos, spacing) -> list:
    (a, b), dim = _numbers([desde, hasta])
    count = int(_number(cuantos, "cuántos"))
    if not 2 <= count <= 100_000:
        raise SceneError("«cuantos» va de 2 a 100000")
    return [make(float(v), dim) for v in spacing(a, b, count)]


@function("ordenar", "Listas", "ordenar(lista)", "Los números de menor a mayor.", "ordenar([3, 1, 2])")
def _sorted(v):
    values, dim = _numbers(v)
    return [make(float(x), dim) for x in np.sort(values)]


@function("invertir", "Listas", "invertir(lista)", "La lista del revés.", "invertir([1, 2, 3])")
def _reversed(v):
    return _list(v)[::-1]


@function("aleatorios", "Listas", "aleatorios(desde, hasta, cuantos, semilla = 0)",
          "Números al azar entre dos límites; la misma semilla da los mismos números.",
          "aleatorios(-5 mm, 5 mm, 10)")
def _random(desde, hasta, cuantos, semilla=0.0):
    (a, b), dim = _numbers([desde, hasta])
    rng = np.random.default_rng(int(_number(semilla, "la semilla")))
    return [make(float(v), dim) for v in rng.uniform(a, b, int(_number(cuantos, "cuántos")))]


# --------------------------------------------------------------------------
# Funciones: matemáticas
# --------------------------------------------------------------------------
@function("abs", "Matemáticas", "abs(x)", "Valor absoluto.", "abs(-3 mm)")
def _abs(x):
    if isinstance(x, Curve):
        return replace(x, y=np.abs(x.y))
    if isinstance(x, Image):
        return replace(x, data=np.abs(x.data), cmap="calor")
    _number_any(x)
    value, dim = split(x)
    return make(abs(value), dim)


def _number_any(x) -> None:
    if not is_number(x):
        raise SceneError(f"hacía falta un número, y esto es {describe(x)}")


@function("raiz", "Matemáticas", "raiz(x)", "Raíz cuadrada.", "raiz(9 mm2)")
def _sqrt(x):
    _number_any(x)
    value, dim = split(x)
    if value < 0:
        raise SceneError("no hay raíz cuadrada real de un número negativo")
    return make(math.sqrt(value), tuple(d / 2 for d in dim))


def _plain(name: str, f, summary: str, example: str) -> None:
    def call(x):
        try:
            return float(f(_number(x, f"el argumento de «{name}»")))
        except (ValueError, OverflowError):
            raise SceneError(f"«{name}» no está definida para {format_number(split(x)[0])}") from None

    function(name, "Matemáticas", f"{name}(x)", summary, example)(call)


_plain("exp", math.exp, "Exponencial.", "exp(1)")
_plain("ln", math.log, "Logaritmo natural.", "ln(2.718)")
_plain("log10", math.log10, "Logaritmo en base 10.", "log10(1000)")


def _trig(name: str, f, summary: str) -> None:
    def call(x):
        value, dim = split(x) if is_number(x) else (0.0, None)
        if dim not in (NONE, ANGLE):
            raise SceneError(f"«{name}» necesita un ángulo, y esto es {describe(x)}")
        return float(f(value))

    function(name, "Matemáticas", f"{name}(angulo)", summary, f"{name}(30 grados)")(call)


_trig("sen", math.sin, "Seno.")
_trig("cos", math.cos, "Coseno.")
_trig("tan", math.tan, "Tangente.")


@function("atan2", "Matemáticas", "atan2(y, x)", "Ángulo del vector [x, y].", "atan2(3 mm, 4 mm)")
def _atan2(y, x):
    (a, b), _ = _numbers([y, x])
    return make(math.atan2(a, b), ANGLE)


@function("db", "Matemáticas", "db(cociente)",
          "Cociente de amplitudes en decibelios: 20·log10. También de una curva o una imagen, punto a punto.",
          "db(0.5)")
def _db(x):
    if isinstance(x, (Curve, Image)):
        curve = isinstance(x, Curve)
        values, dim = (x.y, x.y_dim) if curve else (x.data, x.dim)
        if dim != NONE:
            raise SceneError(f"los decibelios son de un cociente, y esto es {describe(x)}",
                             hint="Divídelo antes entre un valor de referencia, por ejemplo entre su máximo.")
        top = float(np.max(values))
        if not top > 0:
            raise SceneError("los decibelios son de un cociente positivo")
        level = 20 * np.log10(np.maximum(values, 1e-6 * top))  # suelo de -120 dB: los ceros no tienen logaritmo
        return replace(x, y=level, y_dim=DECIBEL, y_unit="") if curve else replace(x, data=level, dim=DECIBEL)
    value = _number(x, "el cociente")
    if value <= 0:
        raise SceneError("los decibelios son de un cociente positivo")
    return make(20 * math.log10(value), DECIBEL)


@function("redondear", "Matemáticas", "redondear(x, unidad = 1)", "Redondea al múltiplo más cercano de la unidad.",
          "redondear(12.37 mm, 0.5 mm)")
def _round(x, unidad=1.0):
    for v in (x, unidad):
        _number_any(v)
    if split(x)[1] != split(unidad)[1]:
        raise SceneError("para redondear una magnitud hay que decir a qué", hint="Por ejemplo: redondear(x, 0.1 mm).")
    if compare(unidad, make(0.0, split(unidad)[1])) <= 0:
        raise SceneError("la unidad de redondeo tiene que ser positiva")
    step, dim = split(unidad)
    return make(round(split(x)[0] / step) * step, dim)
