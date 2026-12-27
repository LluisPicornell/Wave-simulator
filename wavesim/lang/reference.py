"""Ayuda y referencia del lenguaje, sacadas del registro de instrucciones.

``python -m wavesim.lang.reference`` vuelve a escribir ``docs/referencia.md``.
"""

from __future__ import annotations

from pathlib import Path

from . import analysis, bodies, simulations  # noqa: F401  (registran las instrucciones)
from .bodies import TISSUE_NAMES
from .errors import suggest
from .registry import (COMPONENT_GROUPS, COMPONENTS, FUNCTION_GROUPS, FUNCTIONS, Component, Function, Param,
                       default_text, unit_help)
from .units import strip_accents

LIBRARY = Path(__file__).parent / "biblioteca"
GALLERY = Path(__file__).parent / "ejemplos"

#: Sentencias del lenguaje: forma, qué hace y ejemplo.
STATEMENTS = (
    ("tipo nombre { … }", "Define un componente.", "cuerpo pierna { anatomia: tibia, ancho: 30 mm }"),
    ("tipo nombre = otro con { … }", "Copia un componente cambiando algunos parámetros.",
     "cuerpo rota = pierna con { fractura { tipo: fisura } }"),
    ("tipo nombre[clave] { … }", "Define uno de una familia; luego se usa como nombre[clave].",
     "cuerpo caso[3 semanas] { fractura { semanas: 3 semanas } }"),
    ("sea nombre = valor", "Guarda un valor con nombre. Para cambiarlo después: nombre = valor.",
     "sea f = 5 MHz"),
    ("mostrar a, b como \"título\"", "Enseña componentes y resultados. Una expresión suelta también se enseña.",
     "mostrar pierna como \"La pierna sana\""),
    ("guardar valor en \"archivo\"", "Guarda en .png, .svg, .pdf, .gif (películas), .csv (gráficas y tablas) o .npz "
     "(datos).", "guardar pierna en \"pierna.png\""),
    ("escribir a, \"texto {b}\"", "Escribe textos y valores. Entre llaves va cualquier expresión.",
     "escribir \"λ = {longitud_de_onda(musculo, f)}\""),
    ("para x en lista { … }", "Repite para cada elemento de una lista o una familia.",
     "para f en [1, 2, 5] MHz { escribir f }"),
    ("si condición { … } sino { … }", "Elige según una condición. Se combinan con y, o, no.",
     "si f > 3 MHz y f < 10 MHz { escribir \"frecuencia alta\" }"),
    ("funcion f(a, b = 2) { devolver … }", "Define una función.", "funcion doble(x) { devolver 2 * x }"),
    ("comprobar condición, \"mensaje\"", "Para la escena con un error si no se cumple.",
     "comprobar f < 10 MHz, \"demasiada frecuencia\""),
    ("usar \"biblioteca\"", "Carga una biblioteca incluida u otro archivo .onda de la carpeta de trabajo.",
     "usar \"implantes\""),
)


def libraries() -> dict[str, list[str]]:
    """Materiales que define cada biblioteca incluida."""
    out = {}
    for path in sorted(LIBRARY.glob("*.onda")):
        text = path.read_text(encoding="utf-8")
        out[path.stem] = [line.split()[1] for line in text.splitlines() if line.startswith("material ")]
    return out


def gallery() -> list[dict[str, str]]:
    """Ejemplos incluidos: título y descripción (sus dos primeras líneas) y el código."""
    out = []
    for path in sorted(GALLERY.glob("*.onda")):
        text = path.read_text(encoding="utf-8")
        title, summary = (line.lstrip("# ") for line in text.splitlines()[:2])
        out.append({"id": path.stem, "title": title, "summary": summary, "code": text})
    return out


def _params_text(c: Component) -> list[str]:
    if not c.params:
        return []
    width = max(len(p.name) for p in c.params)
    out = ["", "Parámetros:"]
    for p in c.params:
        out.append(f"  {p.name.ljust(width)}  {unit_help(p)}. {p.doc[0].upper()}{p.doc[1:]}. "
                   + ("Obligatorio." if p.required else f"Por defecto: {default_text(p)}."))
    return out


def help_text(name: str | None = None) -> str:
    """Ayuda de una instrucción, o el índice si no se da ninguna."""
    if not name:
        out = ["Componentes:"]
        for g in COMPONENT_GROUPS:
            out.append(f"  {g}: {', '.join(c.name for c in COMPONENTS.values() if c.group == g)}")
        out.append("Funciones:")
        for g in FUNCTION_GROUPS:
            out.append(f"  {g}: {', '.join(f.name for f in FUNCTIONS.values() if f.group == g)}")
        out += ["Sentencias:", *(f"  {form}" for form, _, _ in STATEMENTS), "",
                "Escribe «ayuda» y un nombre para ver los detalles: ayuda ecografia"]
        return "\n".join(out)
    if name in COMPONENTS:
        c = COMPONENTS[name]
        out = [f"{c.name}: {c.summary}", *_params_text(c)]
        if c.children:
            out += ["", "Dentro lleva:"] + [f"  {k.type}  {k.doc}" + (" (uno o varios)" if k.many else "")
                                            for k in c.children]
        if c.properties:
            out += ["", "Resultados y propiedades:"] + [f"  .{k}  {v}" for k, v in c.properties.items()]
        if c.notes:
            out += ["", c.notes]
        return "\n".join([*out, "", "Ejemplo:", *("  " + line for line in c.example.splitlines())])
    if name in FUNCTIONS:
        f = FUNCTIONS[name]
        return f"{f.signature}\n{f.summary}\n\nEjemplo:\n  {f.example}"
    word = [s for s in STATEMENTS if s[0].split()[0] == name]
    if word:
        return "\n\n".join(f"{form}\n{doc}\n\nEjemplo:\n  {example}" for form, doc, example in word)
    users = [(c, p) for c in COMPONENTS.values() for p in c.params if p.key == strip_accents(name)]
    if users:
        return f"«{name}» es un parámetro de:\n" + "\n".join(f"  {c.name}: {p.doc} ({unit_help(p)})" for c, p in users)
    return f"No hay ninguna instrucción «{name}». " + (suggest(name, [*COMPONENTS, *FUNCTIONS]) or
                                                      "Escribe «ayuda» para ver la lista.")


# --------------------------------------------------------------------------
# Para el asistente
# --------------------------------------------------------------------------
_RULES = """\
- Un componente es `tipo nombre { parámetro: valor }`. Los parámetros se separan con saltos de línea o comas.
- Toda magnitud lleva unidad: `30 mm`, `5 MHz`, `0.3 dB/cm/MHz`, `12 semanas`, `15 grados`, `60 %`. La unidad tras \
una lista o un intervalo vale para todos: `[0, 12] mm`, `-10..10 paso 5 grados`. Los decimales van con punto.
- Los puntos son `[x, z]`: x lateral con el cero en el centro, z profundidad hacia abajo. En corte longitudinal z = \
0 es la superficie donde se apoya la sonda; en transversal (`anatomia: pierna` o `corte: transversal`) el origen es \
el centro de la extremidad y la superficie de arriba tiene z negativa.
- En `cuerpo_3d` los puntos son `[x, y, z]`: x va de los pies (0) a la cabeza (1720 mm), y hacia la izquierda del \
paciente con el cero en el centro, z de delante hacia atrás. El centro de un órgano es `cabeza.cerebelo`; la lista, \
`cabeza.organos`. Una `seccion` da el corte plano que piden las simulaciones en dos dimensiones.
- Lo que se usa tiene que estar definido antes. `b = a con { … }` copia `a` cambiando lo que se diga, también dentro \
de sus componentes: `rota con { fractura { semanas: 6 semanas } }`, `rota con { fractura: ninguna }`.
- `rota.intacto` es el mismo cuerpo sin la fractura. Los resultados se leen con punto: `eco.imagen`.
- `tipo nombre[clave] { … }` define una familia, normalmente en un bucle; se usa como `nombre[clave]`.
- Listas: `[1, 2, 3] MHz`, `lista[1]` es el primero, `[f(x) para x en lista si condición]`. Textos: `"vale \
{expresión}"`.
- Operadores: + - * / ^ == != < <= > >= y o no. No hay `while`, ni importar, ni índices desde 0.
- Comentarios con `#`. Una expresión suelta en una línea se enseña, como con `mostrar`."""


def _component_line(c: Component) -> str:
    params = []
    for p in c.params:
        limits = "".join(f", {word} {v:g}" for word, v in (("mín", p.low), ("máx", p.high))
                         if v is not None and p.kind in ("cantidad", "entero"))
        default = "obligatorio" if p.required else default_text(p)
        params.append(f"  - {p.name} ({unit_help(p)}{limits}; {default}): {p.doc}")
    out = [f"{c.name}: {c.summary}", *params]
    if c.children:
        out.append("  Dentro lleva: " + ", ".join(k.type + (" (varios)" if k.many else "") for k in c.children))
    if c.properties:
        out.append("  Resultados: " + "; ".join(f".{k} {v}" for k, v in c.properties.items()))
    if c.notes:
        out.append(f"  {c.notes}")
    return "\n".join(out)


def prompt_text(examples: tuple[str, ...] = ("01", "03", "04", "12")) -> str:
    """El lenguaje entero contado para un modelo de lenguaje, con unos ejemplos de la galería."""
    parts = ["# Reglas", _RULES, "# Sentencias", *(f"{form}: {doc}" for form, doc, _ in STATEMENTS), "# Componentes"]
    parts += [_component_line(c) for g in COMPONENT_GROUPS for c in COMPONENTS.values() if c.group == g]
    parts += ["# Funciones", *(f"{f.signature}: {f.summary}" for f in FUNCTIONS.values()),
              "# Materiales", "Tejidos: " + ", ".join(sorted(set(TISSUE_NAMES)))]
    parts += [f'Con `usar "{name}"`: {", ".join(materials)}' for name, materials in libraries().items()]
    parts.append("# Ejemplos")
    parts += [f"```onda\n{g['code'].strip()}\n```" for g in gallery() if g["id"].startswith(examples)]
    return "\n".join(parts)


# --------------------------------------------------------------------------
# docs/referencia.md
# --------------------------------------------------------------------------
def _cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def _component_md(c: Component) -> list[str]:
    out = [f"### `{c.name}`", "", c.summary, "", "```onda", c.example, "```", ""]
    if c.params:
        out += ["| Parámetro | Qué se escribe | Por defecto | Qué es |", "|---|---|---|---|"]

        def row(p: Param) -> str:
            limits = [f"{word} {v:g}" for word, v in (("mínimo", p.low), ("máximo", p.high)) if v is not None]
            limit = ", ".join(limits) if p.kind in ("cantidad", "entero") else ""
            repeat = " Se puede repetir." if p.repeat else ""
            return (f"| `{p.name}` | {_cell(unit_help(p))} | {_cell(default_text(p))} | "
                    f"{_cell(p.doc[0].upper() + p.doc[1:])}{f' ({limit})' if limit else ''}.{repeat} |")

        out += [row(p) for p in c.params] + [""]
    if c.children:
        out += ["Dentro lleva: " + "; ".join(f"`{k.type}`, {k.doc}{' (uno o varios)' if k.many else ''}"
                                             for k in c.children) + ".", ""]
    if c.properties:
        out += ["| Propiedad | Qué da |", "|---|---|"]
        out += [f"| `.{k}` | {_cell(v[0].upper() + v[1:])} |" for k, v in c.properties.items()] + [""]
    if c.notes:
        out += [c.notes, ""]
    return out


def _function_md(f: Function) -> str:
    return f"| `{_cell(f.signature)}` | {_cell(f.summary)} | `{_cell(f.example)}` |"


def markdown() -> str:
    """Contenido de ``docs/referencia.md``."""
    out = ["# Referencia del lenguaje de escenas", "",
           "<!-- Generado con «python -m wavesim.lang.reference». No lo edites a mano: cambia el registro. -->", "",
           "Todas las instrucciones, con sus parámetros, unidades y valores por defecto. Para aprender el lenguaje "
           "empieza por la [guía](lenguaje.md). Desde la consola, `ayuda nombre` enseña lo mismo.", "",
           "- [Sentencias](#sentencias)"]
    out += [f"- [{g}](#{g.lower()}): " + ", ".join(f"[`{c.name}`](#{c.name})" for c in COMPONENTS.values()
                                                   if c.group == g) for g in COMPONENT_GROUPS]
    out += ["- [Funciones](#funciones)", "- [Materiales](#materiales)", "", "## Sentencias", "",
            "| Forma | Qué hace | Ejemplo |", "|---|---|---|"]
    out += [f"| `{_cell(form)}` | {_cell(doc)} | `{_cell(example)}` |" for form, doc, example in STATEMENTS]
    for g in COMPONENT_GROUPS:
        out += ["", f"## {g}", ""]
        for c in COMPONENTS.values():
            if c.group == g:
                out += _component_md(c)
    out += ["## Funciones", ""]
    for g in FUNCTION_GROUPS:
        out += [f"### {g}", "", "| Función | Qué da | Ejemplo |", "|---|---|---|"]
        out += [_function_md(f) for f in FUNCTIONS.values() if f.group == g] + [""]
    out += ["## Materiales", "", "Siempre disponibles: " + ", ".join(f"`{name}`" for name in TISSUE_NAMES) + ".", ""]
    for name, materials in libraries().items():
        out += [f"Con `usar \"{name}\"`: " + ", ".join(f"`{m}`" for m in materials) + ".", ""]
    return "\n".join(out).rstrip() + "\n"


if __name__ == "__main__":
    target = Path(__file__).resolve().parents[2] / "docs" / "referencia.md"
    target.write_text(markdown(), encoding="utf-8")
    print(f"Escrito {target}")
