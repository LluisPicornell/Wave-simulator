// El lenguaje de escenas en el navegador: colores, autocompletado y ayuda de la palabra en la que está el cursor.
// Qué instrucciones hay lo dice el servidor (`info`); aquí sólo se reconoce la forma del código.

const PIECES = /(#[^\n]*)|("(?:\\.|[^"\\\n])*"?)|(\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)([ \t]*)([a-zA-ZµΩ%°][\wµΩ°áéíóú/·^²³-]*)?|([\p{L}_][\p{L}\d_]*)|([\s\S])/gu;

export const plain = (word) => word.normalize("NFD").replace(/[\u0301\u0308]/g, "").toLowerCase();

export class Language {
  constructor(info) {
    this.info = info;
    this.keywords = new Set(info.keywords);
    this.units = new Set(info.units);
    this.materials = new Set([...info.materials, ...Object.values(info.libraries).flat()]);
    this.components = new Map(info.components.map((c) => [c.name, c]));
    this.functions = new Map(info.functions.map((f) => [f.name, f]));
    this.statements = new Map();
    for (const [form, doc, example] of info.statements) {
      const word = form.split(" ")[0];
      if (word !== "tipo" && !this.statements.has(word)) this.statements.set(word, { form, doc, example });
    }
  }

  isUnit(text) {
    return text.split(/[/·]/).every((part) => this.units.has(part.replace(/\^?-?\d+$|[²³]$/, "")) || this.units.has(part));
  }

  // Trozos del código con su clase, en orden y sin huecos: [{ kind, text, start }]
  tokens(code) {
    const out = [];
    for (const m of code.matchAll(PIECES)) {
      const [text, comment, string, number, gap, unit, word] = m;
      const push = (kind, piece, start) => out.push({ kind, text: piece, start });
      if (comment) push("comment", text, m.index);
      else if (string) push("text", text, m.index);
      else if (number) {
        push("number", number, m.index);
        if (unit === undefined) {
          if (gap) push("", gap, m.index + number.length);
          continue;
        }
        if (gap) push("", gap, m.index + number.length);
        const at = m.index + number.length + gap.length;
        push(this.isUnit(unit) ? "number" : this.wordKind(plain(unit), code, at + unit.length), unit, at);
      } else if (word) push(this.wordKind(plain(word), code, m.index + word.length), word, m.index);
      else push("", text, m.index);
    }
    return out;
  }

  wordKind(word, code, end) {
    const next = code.slice(end).match(/^[ \t]*(.?)(.?)/);
    if (next[1] === ":") return "param";
    if (this.keywords.has(word)) return "word";
    if (next[1] === "(" && this.functions.has(word)) return "function";
    if (this.components.has(word)) return "type";
    if (this.materials.has(word)) return "material";
    if (word === "auto" || word === "ninguna" || word === "ninguno") return "word";
    return "";
  }

  // Tipo de cada nombre definido hasta `end`.
  names(code) {
    const out = new Map();
    for (const m of code.matchAll(/^[ \t]*([\p{L}_]+)[ \t]+([\p{L}_][\p{L}\d_]*)[ \t]*(?:\[[^\]\n]*\])?[ \t]*[={]/gmu)) {
      const type = plain(m[1]);
      if (this.components.has(type)) out.set(plain(m[2]), type);
      else if (type === "sea") out.set(plain(m[2]), "valor");
    }
    for (const m of code.matchAll(/\bpara[ \t]+([\p{L}_][\p{L}\d_]*)/gu)) out.set(plain(m[1]), "valor");
    return out;
  }

  // Dónde está el cursor: dentro de qué componente y, si va detrás de «:», de qué parámetro.
  context(code, position) {
    const before = this.tokens(code.slice(0, position)).filter((t) => t.kind !== "comment");
    const names = this.names(code);
    const stack = [];
    let head = [];  // palabras de la sentencia actual
    let param = null;
    for (const t of before) {
      if (t.text === "{") {
        const words = head.map(plain);
        const type = param ?? words.find((w) => this.components.has(w))
          ?? (words.at(-1) === "con" ? names.get(words.at(-2)) : undefined);
        stack.push({ type: type && this.components.has(type) ? type : stack.at(-1)?.type ?? null, head: [], param });
        head = []; param = null;
      } else if (t.text === "}") { stack.pop(); head = []; param = null;
      } else if (t.text === "\n" || t.text === "," || t.text === ";") {
        if (!(t.text === "," && param && this.open(before, t))) { head = []; param = null; }
      } else if (t.kind === "param") { param = plain(t.text);
      } else if (t.text.trim() && /[\p{L}_]/u.test(t.text)) head.push(t.text);
    }
    return { type: stack.at(-1)?.type ?? null, param, names };
  }

  // ¿Está el trozo `t` dentro de unos corchetes o paréntesis sin cerrar? (una coma ahí no separa parámetros)
  open(tokens, t) {
    let depth = 0;
    for (const other of tokens) {
      if (other === t) return depth > 0;
      if ("([".includes(other.text)) depth += 1;
      else if (")]".includes(other.text)) depth -= 1;
      else if (other.text === "{" || other.text === "\n") depth = 0;
    }
    return false;
  }

  // Sugerencias para la palabra que se está escribiendo.
  complete(code, position, forced = false) {
    const word = code.slice(0, position).match(/[\p{L}_][\p{L}\d_]*$/u)?.[0] ?? "";
    const start = position - word.length;
    const lastLine = code.slice(code.lastIndexOf("\n", position - 1) + 1, position);
    if (/#/.test(lastLine) || (lastLine.match(/"/g) ?? []).length % 2 || /\d[ \t]*$/.test(code.slice(0, start))) return null;
    if (!word && !forced) return null;
    const { type, param, names } = this.context(code, start);
    const spec = this.components.get(type);
    const items = [];
    // `choices`: al aceptarla hay una lista corta de valores que enseñar
    const add = (label, insert, doc, kind, choices = false) => items.push({ label, insert, doc, kind, choices });
    const definedAs = (types) => [...names].filter(([, t]) => types.includes(t)).forEach(([n, t]) => add(n, n, t, "nombre"));
    const p = param && spec?.params.find((q) => q.key === param);
    if (p) {
      for (const option of p.options) add(option, option, p.doc, "opción");
      if (p.kind === "logico") ["verdadero", "falso"].forEach((v) => add(v, v, p.doc, "valor"));
      if (p.kind === "material") [...this.materials].forEach((m) => add(m, m, "material", "material"));
      definedAs(p.types.length ? p.types : p.kind === "material" ? ["material"] : ["valor"]);
      if (!p.required) add("auto", "auto", `por defecto: ${p.default}`, "valor");
    } else if (param === null && /(^|[{,;\n])[ \t]*$/.test(code.slice(0, start))) {
      if (spec) {
        for (const q of spec.params) {
          add(q.name, `${q.name}: `, `${q.doc} (${q.help})`, "parámetro",
            ["opcion", "logico", "material", "objeto"].includes(q.kind));
        }
        for (const c of [...spec.children, ...spec.params.flatMap((q) => q.types.map((t) => ({ type: t, doc: q.doc })))]) {
          add(c.type, `${c.type} { `, c.doc, "componente");
        }
      } else {
        for (const c of this.components.values()) add(c.name, `${c.name} `, c.summary, "componente");
      }
      for (const [w, s] of this.statements) if (w !== "funcion" || !spec) add(w, `${w} `, s.doc, "sentencia");
    }
    if (!p?.options.length && (!spec || param)) {
      for (const f of this.functions.values()) add(f.name, `${f.name}(`, `${f.signature}: ${f.summary}`, "función");
    }
    if (!p) for (const [n, t] of names) add(n, n, t, "nombre");
    const wanted = plain(word);
    const seen = new Set();
    const begins = (i) => plain(i.label).startsWith(wanted);
    // Con una o dos letras sólo valen las que empiezan así: si no, saldría media lista
    const fits = (i) => begins(i) || ((forced || wanted.length > 2) && plain(i.label).includes(wanted));
    const matches = items.filter((i) => fits(i) && !seen.has(i.label) && seen.add(i.label));
    // Un nombre o un valor ya escrito entero no necesita ayuda, e Intro tiene que saltar de línea
    if (!matches.length || (!forced && matches.some((i) => i.label === word && i.insert === word))) return null;
    const rank = (i) => (i.label === word ? 0 : begins(i) ? 1 : 3) - (i.kind === "nombre" ? 0.5 : 0);
    matches.sort((a, b) => rank(a) - rank(b));
    return { start, items: matches.slice(0, 40) };
  }

  // Una línea de ayuda sobre la palabra en la que está el cursor: { name, text }
  hint(code, position) {
    const left = code.slice(0, position).match(/[\p{L}\d_]*$/u)[0];
    const right = code.slice(position).match(/^[\p{L}\d_]*/u)[0];
    const word = plain(left + right);
    if (!word || /^\d/.test(word)) return null;
    const { type, names } = this.context(code, position - left.length);
    const p = this.components.get(type)?.params.find((q) => q.key === word);
    if (p && /^[ \t]*:/.test(code.slice(position + right.length))) {
      const other = p.required ? "Obligatorio" : `Por defecto: ${p.default}`;
      return { name: p.name, text: `${p.doc}. Se escribe: ${p.help}. ${other}.` };
    }
    if (this.components.has(word)) return { name: word, text: this.components.get(word).summary };
    if (this.functions.has(word)) {
      const f = this.functions.get(word);
      return { name: f.signature, text: f.summary };
    }
    if (this.statements.has(word)) return { name: this.statements.get(word).form, text: this.statements.get(word).doc };
    if (names.has(word)) return { name: word, text: names.get(word) === "valor" ? "valor de esta escena" : `${names.get(word)} de esta escena` };
    return null;
  }
}
