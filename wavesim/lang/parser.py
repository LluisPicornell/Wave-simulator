"""Análisis sintáctico (descenso recursivo) del lenguaje de escenas. La gramática está en ``docs/lenguaje.md``."""

from __future__ import annotations

from . import nodes as n
from .errors import SceneError, Span, suggest
from .lexer import KEYWORDS, Token, tokenize
from .units import make, multiply

_COMPARISONS = ("==", "!=", "<=", ">=", "<", ">")
_CLOSING = {"(": ")", "[": "]", "{": "}"}
_READABLE = {"linea": "el final de la línea", "fin": "el final del texto"}
#: Anidamiento máximo: evita que un texto absurdo agote la pila de Python.
_MAX_DEPTH = 60


def parse(text: str, source: str = "escena") -> list[n.Node]:
    """Sentencias de una escena. Lanza ``SceneError`` en el primer error de sintaxis."""
    return _Parser(tokenize(text, source)).program()


def parse_expression(text: str, span: Span) -> n.Node:
    """Una expresión suelta (la de ``{…}`` dentro de un texto), con las posiciones referidas a la escena."""
    try:
        parser = _Parser(tokenize(text, span.source))
        node = parser.expression()
        parser.skip_lines()
        parser.expect("fin", "la llave de cierre")
        return node
    except SceneError as e:
        raise SceneError(e.message, span, e.hint) from None


class _Parser:
    def __init__(self, tokens: list[Token]):
        self.tokens, self.pos, self.depth = tokens, 0, 0
        #: En la cabecera de ``para`` y ``si``, ``nombre {`` no es un componente: la llave abre el bloque
        self.header = False

    # --- utilidades ---------------------------------------------------------
    @property
    def token(self) -> Token:
        return self.tokens[self.pos]

    def peek(self, k: int = 1) -> Token:
        return self.tokens[min(self.pos + k, len(self.tokens) - 1)]

    def advance(self) -> Token:
        t = self.token
        if t.kind != "fin":
            self.pos += 1
        return t

    def at(self, *kinds: str) -> bool:
        return self.token.kind in kinds

    def at_word(self, *words: str) -> bool:
        return self.token.kind == "palabra" and self.token.value in words

    def accept(self, kind: str) -> Token | None:
        return self.advance() if self.token.kind == kind else None

    def accept_word(self, word: str) -> Token | None:
        return self.advance() if self.at_word(word) else None

    def expect(self, kind: str, what: str | None = None) -> Token:
        if self.token.kind != kind:
            raise self.unexpected(what or f"«{kind}»")
        return self.advance()

    def unexpected(self, wanted: str) -> SceneError:
        t = self.token
        found = _READABLE.get(t.kind) or f"«{t.text}»"
        hint = None
        if t.kind == "palabra" and ("nombre" in wanted or "valor" in wanted):
            hint = f"«{t.text}» es una palabra reservada del lenguaje; si era un nombre, usa otro."
        return SceneError(f"esperaba {wanted} y hay {found}", t.span, hint)

    def skip_lines(self) -> None:
        while self.at("linea", ";"):
            self.advance()

    def name(self, what: str) -> Token:
        return self.expect("nombre", what)

    def previous_span(self) -> Span:
        return self.tokens[max(self.pos - 1, 0)].span

    # --- sentencias ---------------------------------------------------------
    def program(self) -> list[n.Node]:
        out = []
        self.skip_lines()
        while not self.at("fin"):
            out.append(self.statement(inside=False))
            self.end_of_statement()
        return out

    def end_of_statement(self) -> None:
        if not self.at("linea", ";", "fin", "}"):
            raise self.unexpected("el final de la línea")
        if self.at("}"):
            raise SceneError("sobra esta llave de cierre", self.token.span)
        self.skip_lines()

    def block(self, inside: bool) -> list[n.Node]:
        """``{ … }``. ``inside``: el bloque es el cuerpo de un componente y admite ``parámetro: valor``."""
        opening = self.expect("{", "una llave «{»")
        self.depth += 1
        if self.depth > _MAX_DEPTH:
            raise SceneError("demasiados bloques anidados", opening.span)
        header, self.header = self.header, False
        out = []
        self.skip_lines()
        while not self.at("}"):
            if self.at("fin"):
                raise SceneError("falta cerrar esta llave", opening.span)
            out.append(self.statement(inside))
            if not self.at("linea", ";", ",", "}"):
                raise self.unexpected("el final de la línea, una coma o «}»")
            while self.at("linea", ";", ","):
                self.advance()
        self.advance()
        self.header, self.depth = header, self.depth - 1
        return out

    def statement(self, inside: bool) -> n.Node:
        t = self.token
        if t.kind in ("nombre", "palabra") and self.peek().kind == ":":
            if not inside:
                raise SceneError(f"«{t.text}: …» sólo tiene sentido dentro de un componente", t.span,
                                 f"Para dar nombre a un valor escribe «sea {t.text} = …».")
            self.advance()
            self.advance()
            value = self.expression()
            return n.Param(t.span.to(value.span), str(t.value), t.span, value)
        if t.kind == "palabra":
            handler = getattr(self, f"_s_{t.value}", None)
            if handler is not None:
                self.advance()
                return handler(t, inside)
        if t.kind == "nombre":
            nxt = self.peek()
            if nxt.kind == "nombre" and nxt.span.line == t.span.line:
                return self._define()
            if nxt.kind == "palabra" and nxt.value != "con" and self.peek(2).kind in ("{", "="):
                raise SceneError(f"«{nxt.text}» es una palabra reservada y no puede ser un nombre", nxt.span)
            if nxt.kind == "=":
                self.advance()
                self.advance()
                value = self.expression()
                return n.Assign(t.span.to(value.span), str(t.value), value)
        value = self.expression()
        return n.ExprStatement(value.span, value)

    def _define(self) -> n.Define:
        kind = self.advance()
        name = self.advance()
        key = None
        if self.accept("["):
            key = self.expression()
            self.expect("]")
        if self.accept("="):
            value = self.expression()
        elif self.at("{"):
            body = self.block(inside=True)
            value = n.Component(kind.span.to(self.previous_span()), str(kind.value), body, kind.span)
        else:
            hint = suggest(kind.text, sorted(KEYWORDS))
            raise SceneError(f"esperaba «{{» o «=» después de «{kind.text} {name.text}»", self.token.span, hint)
        return n.Define(kind.span.to(value.span), str(kind.value), kind.span, str(name.value), name.span, key, value)

    def _s_sea(self, t: Token, _inside) -> n.Let:
        name = self.name("un nombre")
        self.expect("=", "«=»")
        value = self.expression()
        return n.Let(t.span.to(value.span), str(name.value), value)

    def _header(self) -> n.Node:
        header, self.header = self.header, True
        value = self.expression()
        self.header = header
        return value

    def _s_para(self, t: Token, inside: bool) -> n.For:
        var = self.name("el nombre de la variable del bucle")
        if not self.accept_word("en"):
            raise self.unexpected("«en»")
        source = self._header()
        body = self.block(inside)
        return n.For(t.span.to(self.previous_span()), str(var.value), source, body)

    def _s_si(self, t: Token, inside: bool) -> n.If:
        condition = self._header()
        body = self.block(inside)
        orelse: list[n.Node] = []
        # «sino» puede ir en la línea siguiente a la llave de cierre
        ahead = self.pos
        while self.tokens[ahead].kind == "linea":
            ahead += 1
        if self.tokens[ahead].kind == "palabra" and self.tokens[ahead].value == "sino":
            self.pos = ahead + 1
            nested = self.accept_word("si")
            orelse = [self._s_si(nested, inside)] if nested else self.block(inside)
        return n.If(t.span.to(self.previous_span()), condition, body, orelse)

    def _s_funcion(self, t: Token, inside: bool) -> n.Function:
        if inside:
            raise SceneError("una función no se puede definir dentro de un componente", t.span)
        name = self.name("el nombre de la función")
        self.expect("(")
        params: list[tuple[str, n.Node | None]] = []
        while not self.at(")"):
            p = self.name("el nombre de un parámetro")
            params.append((str(p.value), self.expression() if self.accept("=") else None))
            if not self.accept(","):
                break
        self.expect(")")
        body = self.block(inside=False)
        return n.Function(t.span.to(self.previous_span()), str(name.value), params, body)

    def _s_devolver(self, t: Token, _inside) -> n.Return:
        value = None if self.at("linea", ";", "}", "fin") else self.expression()
        return n.Return(t.span if value is None else t.span.to(value.span), value)

    def _values(self) -> list[n.Node]:
        out = [self.expression()]
        while self.accept(","):
            out.append(self.expression())
        return out

    def _s_mostrar(self, t: Token, _inside) -> n.Show:
        values = self._values()
        title = self.expression() if self.accept_word("como") else None
        return n.Show(t.span.to(self.previous_span()), values, title)

    def _s_guardar(self, t: Token, _inside) -> n.Save:
        value = self.expression()
        if not self.accept_word("en"):
            raise self.unexpected("«en» y el nombre del archivo")
        path = self.expression()
        return n.Save(t.span.to(path.span), value, path)

    def _s_escribir(self, t: Token, _inside) -> n.Print:
        values = self._values()
        return n.Print(t.span.to(values[-1].span), values)

    def _s_comprobar(self, t: Token, _inside) -> n.Check:
        condition = self.expression()
        message = self.expression() if self.accept(",") else None
        return n.Check(t.span.to(self.previous_span()), condition, message)

    def _s_usar(self, t: Token, _inside) -> n.Use:
        name = self.expect("texto", "el nombre de una biblioteca o de un archivo entre comillas")
        if any(not isinstance(p, str) for p in name.value):
            raise SceneError("el nombre no puede llevar expresiones", name.span)
        return n.Use(t.span.to(name.span), "".join(name.value))

    # --- expresiones, de menor a mayor prioridad ----------------------------
    def expression(self) -> n.Node:
        self.depth += 1
        if self.depth > _MAX_DEPTH:
            raise SceneError("expresión demasiado anidada", self.token.span)
        left = self._or()
        if self.accept(".."):
            last = self._or()
            step = self._or() if self.accept_word("paso") else None
            left = self._range(left, last, step)
        self.depth -= 1
        return left

    def _range(self, first: n.Node, last: n.Node, step: n.Node | None) -> n.RangeExpr:
        """Intervalo. En ``-10..10 paso 5 grados`` o ``1..5 mm`` la unidad del final vale para todos los números."""
        end = self.tokens[self.pos - 1]
        span = first.span.to((step or last).span)
        if end.kind == "unidad":
            def plain(node: n.Node) -> bool:
                inner = node.value if isinstance(node, n.Unary) else node
                return isinstance(inner, n.Literal) and type(inner.value) is float

            first, last = (n.WithUnit(v.span, v, *end.value) if plain(v) else v for v in (first, last))
            step = step or n.Literal(end.span, make(*end.value))
        return n.RangeExpr(span, first, last, step)

    def _or(self) -> n.Node:
        left = self._and()
        while self.accept_word("o"):
            right = self._and()
            left = n.Binary(left.span.to(right.span), "o", left, right)
        return left

    def _and(self) -> n.Node:
        left = self._not()
        while self.accept_word("y"):
            right = self._not()
            left = n.Binary(left.span.to(right.span), "y", left, right)
        return left

    def _not(self) -> n.Node:
        if t := self.accept_word("no"):
            value = self._not()
            return n.Unary(t.span.to(value.span), "no", value)
        return self._comparison()

    def _comparison(self) -> n.Node:
        left = self._sum()
        if self.at(*_COMPARISONS):
            op = self.advance()
            right = self._sum()
            left = n.Binary(left.span.to(right.span), op.kind, left, right)
            if self.at(*_COMPARISONS):
                raise SceneError("las comparaciones no se encadenan", self.token.span, "Escribe «a < b y b < c».")
        elif self.at("="):
            raise SceneError("para comparar se usan dos iguales", self.token.span, "Escribe «==».")
        return left

    def _sum(self) -> n.Node:
        left = self._product()
        while self.at("+", "-"):
            op = self.advance()
            right = self._product()
            left = n.Binary(left.span.to(right.span), op.kind, left, right)
        return left

    def _product(self) -> n.Node:
        left = self._unary()
        while self.at("*", "/"):
            op = self.advance()
            right = self._unary()
            left = n.Binary(left.span.to(right.span), op.kind, left, right)
        return left

    def _unary(self) -> n.Node:
        if t := self.accept("-"):
            value = self._unary()
            return n.Unary(t.span.to(value.span), "-", value)
        return self._power()

    def _power(self) -> n.Node:
        base = self._postfix()
        if self.accept("^"):
            exponent = self._unary()
            return n.Binary(base.span.to(exponent.span), "^", base, exponent)
        return base

    def _postfix(self) -> n.Node:
        value = self._primary()
        while True:
            if self.at("."):
                self.advance()
                name = self.advance()
                if name.kind not in ("nombre", "palabra"):
                    raise SceneError("esperaba el nombre de una propiedad después del punto", name.span)
                value = n.Attribute(value.span.to(name.span), value, str(name.value))
            elif self.at("[") and self.token.span.start == self.previous_span().end:
                self.advance()
                key = self._enclosed(self.expression)
                end = self.expect("]")
                value = n.Index(value.span.to(end.span), value, key)
            elif self.at("unidad"):
                t = self.advance()
                factor, dim = t.value
                value = n.WithUnit(value.span.to(t.span), value, factor, dim)
            elif self.at_word("con") and not self.header:
                self.advance()
                body = self.block(inside=True)
                value = n.Extend(value.span.to(self.previous_span()), value, body)
            else:
                return value

    def _enclosed(self, rule):
        """Dentro de paréntesis o corchetes vuelven a valer los componentes aunque sea una cabecera."""
        header, self.header = self.header, False
        out = rule()
        self.header = header
        return out

    def _primary(self) -> n.Node:
        t = self.token
        if t.kind == "numero":
            self.advance()
            if self.at("unidad"):
                u = self.advance()
                return n.Literal(t.span.to(u.span), multiply(t.value, make(*u.value)))
            return n.Literal(t.span, t.value)
        if t.kind == "texto":
            self.advance()
            return n.Text(t.span, [p if isinstance(p, str) else parse_expression(*p) for p in t.value])
        if t.kind == "palabra" and t.value in ("verdadero", "falso"):
            self.advance()
            return n.Literal(t.span, t.value == "verdadero")
        if t.kind == "(":
            self.advance()
            value = self._enclosed(self.expression)
            end = self.expect(")")
            value.span = t.span.to(end.span)
            return value
        if t.kind == "[":
            self.advance()
            return self._enclosed(lambda: self._list(t))
        if t.kind == "nombre":
            self.advance()
            if self.at("(") and self.token.span.start == t.span.end:
                return self._enclosed(lambda: self._call(t))
            if self.at("{") and not self.header:
                body = self.block(inside=True)
                return n.Component(t.span.to(self.previous_span()), str(t.value), body, t.span)
            return n.Name(t.span, str(t.value))
        raise self.unexpected("un valor")

    def _list(self, opening: Token) -> n.Node:
        if end := self.accept("]"):
            return n.ListExpr(opening.span.to(end.span), [])
        first = self.expression()
        if self.accept_word("para"):
            var = self.name("el nombre de la variable")
            if not self.accept_word("en"):
                raise self.unexpected("«en»")
            source = self.expression()
            condition = self.expression() if self.accept_word("si") else None
            end = self.expect("]")
            return n.Comprehension(opening.span.to(end.span), first, str(var.value), source, condition)
        items = [first]
        while self.accept(",") and not self.at("]"):
            items.append(self.expression())
        end = self.expect("]", "«]» o una coma")
        return n.ListExpr(opening.span.to(end.span), items)

    def _call(self, name: Token) -> n.Call:
        self.advance()
        args: list[n.Node] = []
        named: dict[str, n.Node] = {}
        while not self.at(")"):
            t = self.token
            if t.kind in ("nombre", "palabra") and self.peek().kind in ("=", ":"):
                self.advance()
                self.advance()
                if t.value in named:
                    raise SceneError(f"«{t.text}» está repetido", t.span)
                named[str(t.value)] = self.expression()
            elif named:
                raise SceneError("los argumentos con nombre van al final", t.span)
            else:
                args.append(self.expression())
            if not self.accept(","):
                break
        end = self.expect(")", "«)» o una coma")
        return n.Call(name.span.to(end.span), str(name.value), args, named)
