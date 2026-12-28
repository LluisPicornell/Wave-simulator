"""Intérprete: recorre el árbol sintáctico y construye componentes, simulaciones y resultados."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from . import nodes as n
from . import units as u
from .context import Context
from .errors import SceneError, Span, suggest
from .parser import parse
from .registry import COMPONENTS, FUNCTIONS, Component, Param
from .values import DATA, Args, Curve, Curves, Family, Image, Pending, SceneObject, describe, display, pending

LIBRARY = Path(__file__).parent / "biblioteca"
#: Topes para que ninguna escena se quede calculando sin fin.
MAX_RANGE, MAX_STEPS, MAX_CALLS = 100_000, 2_000_000, 60


class Scope:
    """Nombres definidos. Sólo las funciones y los componentes abren uno nuevo; los bucles no."""

    def __init__(self, parent: "Scope | None" = None):
        self.names: dict[str, object] = {}
        self.parent = parent

    def find(self, name: str) -> "Scope | None":
        scope: Scope | None = self
        while scope is not None:
            if name in scope.names:
                return scope
            scope = scope.parent
        return None

    def all_names(self) -> list[str]:
        return list(self.names) + (self.parent.all_names() if self.parent else [])


class _Return(Exception):
    def __init__(self, value):
        self.value = value


class UserFunction:
    """Función definida en la escena."""

    def __init__(self, node: n.Function, scope: Scope):
        self.node, self.scope = node, scope


class _Collector:
    """Parámetros y componentes que se van encontrando en el cuerpo de un componente."""

    def __init__(self, spec: Component, base: SceneObject | None):
        self.spec = spec
        self.given = base.args.explicit if base else {}
        self.inherited = list(base.args.children) if base else []
        self.children = list(self.inherited)
        self.spans: dict[str, Span] = {}
        self.written: set[str] = set()

    def attach(self, child: SceneObject, span: Span) -> None:
        child.span = span
        slot = self.spec.child(child.type)
        if slot is not None:
            if not slot.many:
                self._once(child.type, span)
                self.children = [c for c in self.children if c.type != child.type]
            elif child.name:
                self.children = [c for c in self.children if c.name != child.name]
            self.children.append(child)
            return
        p = next((p for p in self.spec.params if child.type in p.types), None)
        if p is None:
            allowed = [c.type for c in self.spec.children] + [t for q in self.spec.params for t in q.types]
            raise SceneError(f"«{child.type}» no puede ir dentro de «{self.spec.name}»", span,
                             f"Dentro caben: {', '.join(dict.fromkeys(allowed))}." if allowed else None)
        if not p.many:
            self._once(p.key, span, child.type)
        self.given[p.key] = self.given.get(p.key, ()) + (child,) if p.many else child
        self.spans[p.key] = span

    def _once(self, key: str, span: Span, type_: str | None = None) -> None:
        if key in self.written:
            raise SceneError(f"«{type_ or key}» está repetido: en «{self.spec.name}» sólo cabe uno", span)
        self.written.add(key)


class Interpreter:
    def __init__(self, ctx: Context, scope: Scope):
        self.ctx, self.globals, self.scope = ctx, scope, scope
        self.collector: _Collector | None = None
        self.steps, self.calls = 0, 0
        self.used: set[str] = set()

    # --- sentencias ---------------------------------------------------------
    def run(self, body: list[n.Node]):
        """Ejecuta las sentencias y devuelve el valor de la última expresión suelta (o ``None``)."""
        last = None
        for node in body:
            last = self.execute(node)
        return last

    def execute(self, node: n.Node):
        self.steps += 1
        if self.steps > MAX_STEPS:
            raise SceneError("la escena hace demasiados pasos", node.span)
        self.ctx.span = node.span
        try:
            return getattr(self, f"_x_{type(node).__name__.lower()}")(node)
        except SceneError as e:
            raise e.at(node.span)

    def _x_let(self, node: n.Let) -> None:
        self._define(node.name, self.eval(node.value), node.span)

    def _define(self, name: str, value, span: Span) -> None:
        # Una variable puede llamarse como una función («sea media = media(x)»): las llamadas no se confunden
        if name in COMPONENTS or (name in FUNCTIONS and isinstance(value, UserFunction)):
            raise SceneError(f"«{name}» ya es una instrucción del lenguaje; usa otro nombre", span)
        if isinstance(value, SceneObject) and value.name is None:
            value.name = name
        self.scope.names[name] = value

    def _x_assign(self, node: n.Assign) -> None:
        owner = self.scope.find(node.name)
        if owner is None or owner.parent is None:  # el ámbito raíz son los nombres del lenguaje, que no se cambian
            raise SceneError(f"«{node.name}» no existe todavía", node.span,
                             f"Para crearlo escribe «sea {node.name} = …».")
        owner.names[node.name] = self.eval(node.value)

    def _x_define(self, node: n.Define) -> None:
        key = None if node.key is None else self.eval(node.key)
        name = node.name if node.key is None else f"{node.name}[{display(key)}]"
        # El nombre se da ya al construirlo: las simulaciones se calculan entonces y lo usan en sus avisos
        if isinstance(node.value, n.Component):
            value = self._component(node.value, name)
        else:
            value = self._e_extend(node.value, name) if isinstance(node.value, n.Extend) else self.eval(node.value)
        if isinstance(value, SceneObject):
            if value.type != node.type:
                self._spec(node.type, node.type_span)
                raise SceneError(f"«{node.name}» se declara como «{node.type}» y es un «{value.type}»", node.type_span)
        elif not isinstance(value, Pending):
            raise SceneError(f"«{node.name}» tenía que ser un componente «{node.type}», y es {describe(value)}",
                             node.value.span)
        if isinstance(value, SceneObject) and not isinstance(node.value, n.Component):
            value.name = name
        if node.key is None:
            self._define(node.name, value, node.name_span)
        else:
            owner = self.scope.find(node.name)
            family = owner.names[node.name] if owner else None
            if not isinstance(family, Family):
                family = Family(node.name)
                self._define(node.name, family, node.name_span)
            if not isinstance(key, Pending):
                family.set(key, value)
        if self.collector is not None and isinstance(value, SceneObject):
            self.collector.attach(value, node.span)

    def _x_param(self, node: n.Param) -> None:
        c = self.collector
        assert c is not None  # el analizador sintáctico sólo admite parámetros dentro de un componente
        p = c.spec.param(node.name)
        if p is None:
            nested = c.spec.child(node.name)
            hint = suggest(node.name, [q.name for q in c.spec.params])
            if nested:
                hint = f"Se escribe con llaves: «{node.name} {{ … }}»."
            elif hint is None:
                hint = f"Parámetros: {', '.join(q.name for q in c.spec.params)}."
            raise SceneError(f"«{c.spec.name}» no tiene el parámetro «{node.name}»", node.name_span, hint)
        if p.key in c.written and not p.repeat:
            raise SceneError(f"«{p.name}» está repetido", node.name_span)
        c.spans[p.key] = node.value.span
        first = p.key not in c.written
        c.written.add(p.key)
        if isinstance(node.value, n.Name) and node.value.id == "auto" and not p.required:
            c.given.pop(p.key, None)
            return
        if p.kind == "objeto" and isinstance(node.value, n.Name) and node.value.id in ("ninguno", "ninguna"):
            c.given[p.key] = None
            return
        try:
            value = p.convert(self._param_value(p, node.value))
        except SceneError as e:
            raise e.at(node.value.span)
        if p.repeat:
            value = (() if first else c.given[p.key]) + (value,)
        c.given[p.key] = value

    def _param_value(self, p: Param, node: n.Node):
        """Valor de un parámetro. Una palabra suelta puede ser una de sus opciones o un material."""
        if p.many and isinstance(node, n.ListExpr) and not any(isinstance(i, n.RangeExpr) for i in node.items):
            return [self._param_value(p, item) for item in node.items]
        if isinstance(node, n.Name):
            if p.kind == "opcion":
                option = next((o for o in p.options if u.strip_accents(o).lower() == node.id.lower()), None)
                if option is not None:
                    return option
                if self.scope.find(node.id) is None:
                    p.convert(node.id)  # lanza el error con las opciones
            if p.kind == "material" and node.id in MATERIALS:
                found = self.scope.find(node.id)
                if found is None or not isinstance(found.names[node.id], SceneObject):
                    return MATERIALS[node.id]
            if p.kind == "organo":  # «higado» es también un material, y puede ser el nombre de un corte del usuario
                found = self.scope.find(node.id)
                if found is None or not isinstance(found.names[node.id], (str, Pending)):
                    return node.id
            if p.kind == "objeto" and self.scope.find(node.id) is None:
                raise SceneError(f"no hay ningún componente llamado «{node.id}»", node.span,
                                 suggest(node.id, self.scope.all_names()) or
                                 f"Aquí va el nombre de un «{p.types[0]}» definido antes.")
        return self.eval(node)

    def _x_for(self, node: n.For) -> None:
        source = self.eval(node.source)
        if isinstance(source, Pending):
            items: list = [Pending("elemento")]
        elif isinstance(source, list):
            items = source
        elif isinstance(source, Family):
            items = source.keys()
        else:
            raise SceneError(f"«para» recorre una lista, y esto es {describe(source)}", node.source.span)
        for item in items:
            self.scope.names[node.var] = item
            self.run(node.body)

    def _x_if(self, node: n.If) -> None:
        condition = self.eval(node.condition)
        if isinstance(condition, Pending):  # sin simular no se sabe: se revisan las dos ramas
            self.run(node.body)
            self.run(node.orelse)
        else:
            self.run(node.body if self._truth(condition, node.condition.span) else node.orelse)

    @staticmethod
    def _truth(value, span: Span) -> bool:
        if not isinstance(value, bool):
            raise SceneError(f"hacía falta una condición (verdadero o falso), y esto es {describe(value)}", span)
        return value

    def _x_function(self, node: n.Function) -> None:
        self._define(node.name, UserFunction(node, self.globals), node.span)

    def _x_return(self, node: n.Return) -> None:
        if self.calls == 0:
            raise SceneError("«devolver» sólo tiene sentido dentro de una función", node.span)
        raise _Return(None if node.value is None else self.eval(node.value))

    def _x_show(self, node: n.Show) -> None:
        title = None if node.title is None else self._as_text(node.title)
        for value_node in node.values:
            self._show(self.eval(value_node), value_node.span, node.span.line, title, len(node.values) == 1)

    def _show(self, value, span: Span, line: int, title: str | None = None, single: bool = True) -> None:
        views = self._views(value, span)
        for view in views:
            if title:
                view.title = title if single and len(views) == 1 else f"{title}: {view.title}"
            self.ctx.emit("vista", {"view": view, "line": line})

    def _views(self, value, span: Span) -> list:
        if isinstance(value, Pending):
            return []
        if isinstance(value, Family):
            return [v for item in value.values() for v in self._views(item, span)]
        many = isinstance(value, list) and not isinstance(value, Curves)
        if many and value and all(isinstance(v, (SceneObject, *DATA)) for v in value):
            return [v for item in value for v in self._views(item, span)]
        if isinstance(value, (SceneObject, *DATA)):
            return [] if self.ctx.dry else value.views()
        if not self.ctx.dry:
            self.ctx.emit("texto", {"text": display(value), "line": span.line})
        return []

    def _x_save(self, node: n.Save) -> None:
        from .views import FORMATS, save_views

        value = self.eval(node.value)
        name = self._as_text(node.path)
        if name is None:
            return
        path = self.ctx.resolve_output(name)
        if path.suffix.lower() not in FORMATS:
            raise SceneError(f"no sé guardar en «{path.suffix or path.name}»", node.path.span,
                             f"Extensiones: {', '.join(FORMATS)}.")
        if isinstance(value, Pending) or self.ctx.dry:
            return
        views = self._views(value, node.span)
        if not views:
            raise SceneError(f"{describe(value)} no se puede guardar en un archivo", node.value.span)
        if not self.ctx.save:
            self.ctx.warn(f"no se ha guardado «{name}»: aquí no se escriben archivos")
            return
        save_views(views, path)
        self.ctx.emit("archivo", {"path": str(path), "name": name, "line": node.span.line})

    def _as_text(self, node: n.Node) -> str | None:
        value = self.eval(node)
        if isinstance(value, Pending):
            return None
        if not isinstance(value, str):
            raise SceneError(f"hacía falta un texto entre comillas, y esto es {describe(value)}", node.span)
        return value

    def _x_print(self, node: n.Print) -> None:
        values = [self.eval(v) for v in node.values]
        if not self.ctx.dry:
            self.ctx.emit("texto", {"text": " ".join(map(display, values)), "line": node.span.line})

    def _x_check(self, node: n.Check) -> None:
        condition = self.eval(node.condition)
        message = None if node.message is None else self._as_text(node.message)
        if not isinstance(condition, Pending) and not self._truth(condition, node.condition.span):
            raise SceneError(message or "la comprobación no se cumple", node.span)

    def _x_use(self, node: n.Use) -> None:
        name = node.name.removesuffix(".onda")
        path = LIBRARY / f"{name}.onda"
        if not (path.is_file() and path.parent == LIBRARY):
            path = self.ctx.resolve_output(f"{name}.onda")
            if not path.is_file():
                known = sorted(p.stem for p in LIBRARY.glob("*.onda"))
                raise SceneError(f"no encuentro «{name}»", node.span, suggest(name, known) or
                                 f"Bibliotecas incluidas: {', '.join(known)}. También vale un archivo .onda de la "
                                 "carpeta de trabajo.")
        if str(path) in self.used:
            return
        self.used.add(str(path))
        self.run(parse(path.read_text(encoding="utf-8"), name))

    def _x_exprstatement(self, node: n.ExprStatement):
        value = self.eval(node.value)
        if self.collector is None:  # una expresión suelta se enseña, igual que con «mostrar»
            if value is not None:
                self._show(value, node.value.span, node.span.line)
            return value
        items = value if isinstance(value, list) else [value]
        for item in items:
            if isinstance(item, SceneObject):
                self.collector.attach(item, node.span)
            elif not isinstance(item, Pending):
                raise SceneError(f"aquí va «parámetro: valor» o un componente, y esto es {describe(item)}", node.span)
        return None

    # --- componentes --------------------------------------------------------
    def _spec(self, type_: str, span: Span) -> Component:
        spec = COMPONENTS.get(type_)
        if spec is None:
            raise SceneError(f"no existe el componente «{type_}»", span, suggest(type_, COMPONENTS) or
                             "Escribe «ayuda» para ver los que hay.")
        return spec

    def _component(self, node: n.Component, name: str | None = None) -> SceneObject | Pending:
        base = None if self.collector is None else self._inherited(node.type, name)
        return self._build(self._spec(node.type, node.type_span), node.body, base, node.type_span, name)

    def _inherited(self, type_: str, name: str | None) -> SceneObject | None:
        """Lo que modifica «fractura { … }» dentro de «cuerpo con { … }»: la fractura que ya había."""
        outer = self.collector
        child = outer.spec.child(type_)
        if child is not None:  # de los que puede haber varios, el que se llama igual
            return next((c for c in outer.inherited if c.type == type_ and (not child.many or name and c.name == name)),
                        None)
        slot = next((p for p in outer.spec.params if type_ in p.types and not p.many), None)
        inherited = outer.given.get(slot.key) if slot else None
        return inherited if isinstance(inherited, SceneObject) and inherited.type == type_ else None

    def _build(self, spec: Component, body: list[n.Node], base: SceneObject | None, span: Span,
               name: str | None) -> SceneObject | Pending:
        collector, outer, scope = _Collector(spec, base), self.collector, self.scope
        self.collector, self.scope = collector, Scope(scope)
        try:
            self.run(body)
        finally:
            self.collector, self.scope = outer, scope
        missing = [p.name for p in spec.params if p.required and p.key not in collector.given]
        if missing:
            raise SceneError(f"a «{spec.name}» le falta «{missing[0]}»", span,
                             f"Ejemplo:\n{spec.example}" if len(missing) > 1 else None)
        defaults = {p.key: p.default for p in spec.params}
        args = Args(collector.given, defaults, collector.children)
        self.ctx.span = span
        if args.pending():  # algún parámetro depende de un resultado que al comprobar no existe
            if spec.group == "Simulaciones":
                self.ctx.plan_unknown(spec.name, name)
            return Pending(f"«{spec.name}»")
        try:
            obj = spec.build(args, self.ctx, name)
        except SceneError as e:
            where = collector.spans.get(e.param or "", span)
            raise e.at(where)
        obj.name = name
        return obj

    # --- expresiones --------------------------------------------------------
    def eval(self, node: n.Node):
        try:
            return getattr(self, f"_e_{type(node).__name__.lower()}")(node)
        except SceneError as e:
            raise e.at(node.span)

    def _e_literal(self, node: n.Literal):
        return node.value

    def _e_text(self, node: n.Text):
        parts = [p if isinstance(p, str) else self.eval(p) for p in node.parts]
        if any(isinstance(p, Pending) for p in parts):
            return "".join(p if isinstance(p, str) else "…" for p in parts)
        return "".join(map(display, parts))

    def _e_name(self, node: n.Name):
        scope = self.scope.find(node.id)
        if scope is None:
            if node.id in COMPONENTS:
                raise SceneError(f"«{node.id}» es un componente", node.span, f"Se usa así: {node.id} {{ … }}")
            if node.id in FUNCTIONS:
                raise SceneError(f"«{node.id}» es una función", node.span,
                                 f"Se usa así: {FUNCTIONS[node.id].signature}")
            known = [x for x in self.scope.all_names()] + list(COMPONENTS) + list(FUNCTIONS)
            raise SceneError(f"no conozco «{node.id}»", node.span, suggest(node.id, known))
        return scope.names[node.id]

    def _e_listexpr(self, node: n.ListExpr) -> list:
        out = []
        for item in node.items:
            value = self.eval(item)
            # Un intervalo dentro de una lista aporta sus elementos: [0, 10..50 paso 10]
            out.extend(value) if isinstance(item, n.RangeExpr) and isinstance(value, list) else out.append(value)
        return out

    def _e_comprehension(self, node: n.Comprehension):
        source = self.eval(node.source)
        if isinstance(source, Pending):
            return source
        if isinstance(source, Family):
            source = source.keys()
        if not isinstance(source, list):
            raise SceneError(f"hacía falta una lista, y esto es {describe(source)}", node.source.span)
        outer, self.scope = self.scope, Scope(self.scope)
        out = []
        try:
            for item in source:
                self.scope.names[node.var] = item
                keep = True if node.condition is None else self.eval(node.condition)
                if isinstance(keep, Pending):
                    return keep
                if self._truth(keep, (node.condition or node).span):
                    out.append(self.eval(node.item))
        finally:
            self.scope = outer
        return out

    def _e_rangeexpr(self, node: n.RangeExpr):
        first, last = self.eval(node.first), self.eval(node.last)
        step = 1.0 if node.step is None else self.eval(node.step)
        if any(isinstance(v, Pending) for v in (first, last, step)):
            return Pending("un intervalo")
        if node.step is None and any(isinstance(v, u.Quantity) for v in (first, last)):
            raise SceneError("en un intervalo con unidades hay que decir el paso", node.span,
                             "Por ejemplo: 0 mm .. 10 mm paso 2 mm, o (1 .. 5) mm.")
        return make_range(first, last, step)

    def _e_withunit(self, node: n.WithUnit):
        def apply(v):
            if isinstance(v, Pending):
                return v
            if isinstance(v, list):
                return [apply(x) for x in v]
            if not u.is_number(v) or isinstance(v, u.Quantity):
                raise SceneError(f"la unidad se aplica a números sin unidades, y aquí hay {describe(v)}")
            return u.multiply(v, u.make(node.factor, node.dim))

        return apply(self.eval(node.value))

    def _e_unary(self, node: n.Unary):
        v = self.eval(node.value)
        if isinstance(v, Pending):
            return v
        if node.op == "no":
            return not self._truth(v, node.value.span)
        return arithmetic("*", -1.0, v)

    def _e_binary(self, node: n.Binary):
        left = self.eval(node.left)
        if node.op in ("y", "o"):
            if not isinstance(left, Pending) and self._truth(left, node.left.span) == (node.op == "o"):
                return left
            right = self.eval(node.right)
            if isinstance(left, Pending) or isinstance(right, Pending):
                return Pending("una condición")
            return self._truth(right, node.right.span)
        right = self.eval(node.right)
        if isinstance(left, Pending) or isinstance(right, Pending):
            return Pending("un cálculo")
        if node.op in ("==", "!="):
            return equal(left, right) == (node.op == "==")
        if node.op in ("<", ">", "<=", ">="):
            if not (u.is_number(left) and u.is_number(right)):
                raise SceneError(f"no se puede ordenar {describe(left)} y {describe(right)}")
            c = u.compare(left, right)
            return {"<": c < 0, ">": c > 0, "<=": c <= 0, ">=": c >= 0}[node.op]
        return arithmetic(node.op, left, right)

    def _e_attribute(self, node: n.Attribute):
        v = self.eval(node.value)
        if isinstance(v, Pending):
            return v
        if isinstance(v, SceneObject):
            return v.get(node.name)
        if isinstance(v, Family) and node.name in ("claves", "valores"):
            return v.keys() if node.name == "claves" else v.values()
        hint = "Tiene «claves» y «valores», o usa corchetes: nombre[clave]." if isinstance(v, Family) else None
        raise SceneError(f"{describe(v)} no tiene la propiedad «{node.name}»", hint=hint)

    def _e_index(self, node: n.Index):
        v, key = self.eval(node.value), self.eval(node.key)
        if isinstance(v, Pending) or isinstance(key, Pending):
            return Pending("un elemento")
        if isinstance(v, Family):
            return v.get(key)
        if not isinstance(v, (list, str)):
            raise SceneError(f"{describe(v)} no se puede indexar con corchetes")
        if not isinstance(key, float) or key != int(key):
            raise SceneError(f"la posición tiene que ser un número entero, y esto es {describe(key)}", node.key.span)
        k = int(key)
        if k == 0 or abs(k) > len(v):
            raise SceneError(f"la posición {k} no existe: hay {len(v)} elementos", node.key.span,
                             "Se cuenta desde 1; con -1 se coge el último.")
        return v[k - 1 if k > 0 else k]

    def _e_component(self, node: n.Component) -> SceneObject:
        return self._component(node)

    def _e_extend(self, node: n.Extend, name: str | None = None):
        base = self.eval(node.base)
        if isinstance(base, Pending):
            return base
        if not isinstance(base, SceneObject) or base.type not in COMPONENTS or base in MATERIALS.values():
            raise SceneError(f"«con» cambia un componente, y esto es {describe(base)}", node.base.span)
        return self._build(COMPONENTS[base.type], node.body, base, node.span, name)

    def _e_call(self, node: n.Call):
        found = self.scope.find(node.func)
        user = found.names[node.func] if found else None
        args = [self.eval(a) for a in node.args]
        named = {k: self.eval(v) for k, v in node.named.items()}
        if isinstance(user, UserFunction):
            return self._call_user(user, args, named, node)
        builtin = FUNCTIONS.get(node.func)
        if builtin is None:
            if node.func in COMPONENTS:
                raise SceneError(f"«{node.func}» es un componente y va con llaves", node.span,
                                 f"Se usa así: {node.func} {{ … }}")
            functions = list(FUNCTIONS) + [k for k in self.scope.all_names()
                                           if isinstance(self.scope.find(k).names[k], UserFunction)]
            raise SceneError(f"no existe la función «{node.func}»", node.span, suggest(node.func, functions))
        if pending([*args, *named.values()], results=True):
            return Pending(f"el resultado de «{node.func}»")
        try:
            return builtin.call(*args, **named)
        except TypeError as e:
            # Número o nombre de argumentos equivocado (los tipos los comprueba cada función)
            if "argument" in str(e):
                raise SceneError(f"argumentos equivocados en «{node.func}»", node.span,
                                 f"Se usa así: {builtin.signature}") from None
            raise

    def _call_user(self, f: UserFunction, args: list, named: dict, node: n.Call):
        params = [p for p, _ in f.node.params]
        if len(args) > len(params):
            raise SceneError(f"«{f.node.name}» admite {len(params)} argumentos y le llegan {len(args)}", node.span)
        values = dict(zip(params, args))
        for k, v in named.items():
            if k not in params or k in values:
                raise SceneError(f"«{f.node.name}» no tiene el parámetro «{k}» o está repetido", node.span,
                                 suggest(k, params))
            values[k] = v
        if self.calls >= MAX_CALLS:
            raise SceneError(f"«{f.node.name}» se llama a sí misma demasiadas veces", node.span)
        saved = self.scope, self.collector
        self.scope, self.collector = Scope(f.scope), None
        self.calls += 1
        try:
            for name, default in f.node.params:
                if name not in values:
                    if default is None:
                        raise SceneError(f"a «{f.node.name}» le falta el argumento «{name}»", node.span)
                    values[name] = self.eval(default)
            self.scope.names.update(values)
            self.run(f.node.body)
            return None
        except _Return as r:
            return r.value
        finally:
            self.calls -= 1
            self.scope, self.collector = saved


# --------------------------------------------------------------------------
# Operaciones entre valores
# --------------------------------------------------------------------------
def equal(a, b) -> bool:
    if u.is_number(a) and u.is_number(b):
        return u.compare(a, b) == 0
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(equal(x, y) for x, y in zip(a, b))
    return type(a) is type(b) and a == b


def arithmetic(op: str, a, b):
    """Cuentas entre números, textos, listas, curvas e imágenes."""
    if u.is_number(a) and u.is_number(b):
        return {"+": u.add, "-": u.subtract, "*": u.multiply, "/": u.divide, "^": u.power}[op](a, b)
    if op == "+" and isinstance(a, str) and isinstance(b, str):
        return a + b
    if op == "+" and isinstance(a, list) and isinstance(b, list):
        return a + b
    if op == "*" and u.is_number(a) and isinstance(b, list):
        return [arithmetic(op, a, x) for x in b]
    if op in "*/" and isinstance(a, list) and u.is_number(b):
        return [arithmetic(op, x, b) for x in a]
    if op != "^" and (isinstance(a, (Curve, Image)) or isinstance(b, (Curve, Image))):
        return _field_arithmetic(op, a, b)
    text = isinstance(a, str) or isinstance(b, str)
    hint = "Para meter números en un texto usa llaves: \"hay {x}\"." if text else None
    raise SceneError(f"no se puede hacer «{op}» entre {describe(a)} y {describe(b)}", hint=hint)


def _field_arithmetic(op: str, a, b):
    """Curva u imagen con un número o con otra de la misma malla."""
    from dataclasses import replace

    ref = a if isinstance(a, (Curve, Image)) else b
    curve = isinstance(ref, Curve)

    def parts(v):
        if isinstance(v, type(ref)):
            values, dim = (v.y, v.y_dim) if curve else (v.data, v.dim)
            same = (values.shape == (ref.y if curve else ref.data).shape and np.allclose(v.x, ref.x)
                    and (curve or np.allclose(v.z, ref.z)))
            if not same:
                raise SceneError("las dos tienen que estar medidas en los mismos puntos",
                                 hint="Usa el mismo cuerpo, la misma resolución y los mismos parámetros.")
            return values, dim
        if u.is_number(v):
            return u.split(v)
        raise SceneError(f"no se puede hacer «{op}» entre {describe(a)} y {describe(b)}")

    (va, da), (vb, db) = parts(a), parts(b)
    if op in "+-":
        if da != db:
            u._unify(u.Quantity(1.0, da), u.Quantity(1.0, db), "sumar" if op == "+" else "restar")
        out, dim = (va + vb if op == "+" else va - vb), da
    else:
        with np.errstate(divide="ignore", invalid="ignore"):
            out = va * vb if op == "*" else np.asarray(va) / vb
        sign = 1 if op == "*" else -1
        dim = tuple(x + sign * y for x, y in zip(da, db))
    name = f"{getattr(a, 'name', '') or display(a)} {op} {getattr(b, 'name', '') or display(b)}"
    if curve:
        keep = dim == ref.y_dim
        return replace(ref, y=out, y_dim=dim, name=name, y_unit=ref.y_unit if keep else "")
    signed = op == "-"
    return replace(ref, data=out, dim=dim, name=name, vmin=None, vmax=None, cmap="campo" if signed else ref.cmap)


def make_range(first, last, step) -> list:
    """Números de ``first`` a ``last`` (incluido) de ``step`` en ``step``."""
    if not all(map(u.is_number, (first, last, step))):
        raise SceneError("un intervalo va entre dos números")
    span = u.subtract(last, first)
    vs, ds = u.split(step)
    if vs == 0:
        raise SceneError("el paso no puede ser cero")
    d = u.split(span)[1]
    if d != u.NONE and ds != d:
        raise SceneError(f"el paso tiene que ser {u.describe_dim(d)}, y es {u.describe_dim(ds)}")
    count = u.split(span)[0] / vs
    if count > MAX_RANGE:
        raise SceneError(f"el intervalo tiene demasiados elementos ({count:.0f})")
    return [u.add(first, u.multiply(k, step)) if k else first for k in range(int(np.floor(count + 1e-9)) + 1)]


#: Materiales de la tabla de tejidos, que se escriben como una palabra. Lo rellena ``bodies``.
MATERIALS: dict[str, SceneObject] = {}
