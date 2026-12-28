// Panel «Escena»: el árbol de componentes y el formulario del que está elegido.
// El código manda: aquí se lee lo que dice y cada cambio se traduce en un cambio del texto.

import { guard, h, menu, post } from "./api.js";
import { plain } from "./lang.js";

const LESIONS = ["esfera", "cilindro"];  // lo que se dibuja en un cuerpo_3d y puede llevar nombre

export class ScenePanel {
  // `apply(texto, cursor)` cambia el código; `select(componente)` lleva el cursor hasta él.
  constructor(root, info, { text, apply, select }) {
    this.root = root;
    this.info = info;
    this.specs = new Map(info.components.map((c) => [c.name, c]));
    Object.assign(this, { text, apply, select });
    this.outline = [];
    this.selected = null;
    this.errors = [];
    this.draw();
  }

  update(outline, errors) {
    this.errors = errors;
    if (outline === null) {  // con un error de escritura se conserva el último árbol, sin poder editarlo
      this.stale = true;
    } else {
      this.stale = false;
      this.outline = outline;
      const path = this.path;
      this.selected = this.find((c) => c.start === this.selected?.start && c.type === this.selected?.type)
        ?? (path && this.follow(path)) ?? null;
    }
    this.draw();
  }

  *walk(nodes = this.outline, path = []) {
    for (const [k, c] of nodes.entries()) {
      yield [c, [...path, k]];
      yield* this.walk(c.children, [...path, k]);
    }
  }

  find(test) { for (const [c] of this.walk()) if (test(c)) return c; return null; }
  follow(path) { return path.reduce((c, k) => (c?.children ?? c)?.[k], this.outline); }

  choose(component) {
    this.selected = component;
    this.path = component ? [...this.walk()].find(([c]) => c === component)?.[1] : null;
    this.draw();
  }

  // Elige el componente más interior en el que está el cursor. Devuelve si ha cambiado.
  chooseAt(position) {
    if (this.stale) return false;
    let found = null;
    for (const [c] of this.walk()) if (position >= c.start && position <= c.end) found = c;
    if (!found || found.start === this.selected?.start) return false;
    this.choose(found);
    return true;
  }

  get root_component() {
    return this.selected && this.outline.find((c) => c.start <= this.selected.start && c.end >= this.selected.end);
  }

  edit(change) {
    return guard(async () => {
      const result = await post("edit", { text: this.text(), ...change });
      // Se espera a que el árbol esté al día. Al cambiar un campo, el cursor se queda en su componente
      await this.apply(result.text, change.action === "param" ? change.start : null);
      return result;
    })();
  }

  async add(type, parent = null) {
    const result = await this.edit({ action: "add", type, parent });
    if (result) this.select(result.start);
  }

  draw() {
    // Repintar mientras se escribe en un campo le quitaría el foco: se recuerda cuál era
    const active = this.root.contains(document.activeElement) ? document.activeElement.id : null;
    const top = this.root.scrollTop;
    this.root.replaceChildren(...[
      h("div", { class: "row-line" }, h("h2", { class: "grow" }, "Escena"),
        menu("+ Añadir", (close) => this.addMenu(close), { class: "primary" })),
      this.outline.length ? this.tree(this.outline) : this.welcome(),
      this.stale ? h("p", { class: "small muted" }, "El código tiene un error de escritura: arréglalo para seguir con los formularios.") : null,
      this.selected && !this.stale ? this.form(this.selected) : null,
    ].filter(Boolean));
    this.root.scrollTop = top;
    if (active) document.getElementById(active)?.focus({ preventScroll: true });
  }

  welcome() {
    return h("div", { class: "card stack" }, h("p", {}, "La escena está vacía. Empieza por un cuerpo y añade después una simulación."),
      h("button", { class: "primary", onclick: () => this.add("cuerpo") }, "+ Cuerpo"));
  }

  addMenu(close) {
    const alone = this.info.components.filter((c) => !c.nested);
    return this.info.componentGroups.filter((g) => alone.some((c) => c.group === g)).flatMap((group) => [
      h("h4", {}, group), ...alone.filter((c) => c.group === group).map((c) => h("button", {
        onclick: () => { close(); this.add(c.name); },
      }, c.name, h("small", {}, c.summary)))]);
  }

  tree(nodes) {
    return h("ul", { class: "tree" }, nodes.map((c) => {
      const spec = this.specs.get(c.type);
      const wrong = this.errors.some((e) => e.span && e.span.start >= c.start && e.span.end <= c.end);
      return h("li", {}, h("button", {
        "aria-current": String(this.selected?.start === c.start), class: wrong ? "bad" : "", title: spec?.summary,
        onclick: () => { this.choose(c); this.select(c.start, false); },
      }, h("span", { class: `dot g${this.info.componentGroups.indexOf(spec?.group)}` }), c.name || c.type,
      c.name ? h("span", { class: "type" }, c.type) : null), c.children.length ? this.tree(c.children) : null);
    }));
  }

  form(c) {
    const spec = this.specs.get(c.type);
    if (!spec) return null;
    const given = new Map(Object.entries(c.params).map(([k, v]) => [plain(k), v]));
    const nested = spec.params.filter((p) => p.types.some((t) => t === "fractura"));
    const params = spec.params.filter((p) => !nested.includes(p) || given.has(p.key));
    const field = (p) => this.field(c, p, given.get(p.key));
    const free = (type, many) => many || !c.children.some((k) => k.type === type);
    const inside = [...spec.children.filter((k) => free(k.type, k.many)).map((k) => k.type),
      ...nested.map((p) => p.types[0]).filter((t) => free(t, false))];
    const advanced = params.filter((p) => p.advanced && !given.has(p.key));
    return h("div", { class: "form stack" },
      h("div", { class: "row-line" }, h("h3", { class: "grow" }, c.name ? `${c.name} (${c.type})` : c.type),
        h("button", { onclick: () => this.edit({ action: "remove", start: c.start }) }, "Quitar")),
      h("p", { class: "small muted" }, c.base ? `Copia de «${c.base}» con cambios. ${spec.summary}` : spec.summary),
      inside.length ? menu("+ Añadir dentro", (close) => inside.map((t) => h("button", {
        onclick: () => { close(); this.add(t, c.start); },
      }, t, h("small", {}, this.specs.get(t).summary))), { left: true }) : null,
      params.filter((p) => !advanced.includes(p)).map(field),
      advanced.length ? h("details", { open: this.showAdvanced, ontoggle: (e) => { this.showAdvanced = e.target.open; } },
        h("summary", {}, "Más opciones"), h("div", { class: "stack" }, advanced.map(field))) : null);
  }

  field(c, p, value) {
    const id = `f-${p.name}`;
    const set = (text) => {
      if ((value ?? "") !== text) this.edit({ action: "param", start: c.start, name: p.name, value: text || null });
    };
    const error = this.errors.find((e) => this.isAbout(e, c, p, value));
    const inherited = c.base && value === undefined ? `el de «${c.base}»` : null;
    const fallback = inherited ?? (p.required ? "obligatorio" : p.default);
    const control = this.control(id, p, value, fallback, set);
    return h("div", { class: `field ${error ? "wrong" : ""}` },
      h("label", { for: id }, p.name, p.required ? " *" : ""),
      h("div", { class: "with-reset" }, control, value !== undefined && !p.required
        ? h("button", { class: "quiet", title: "Volver al valor por defecto", "aria-label": `Quitar ${p.name}`, onclick: () => set("") }, "×") : null),
      error ? h("div", { class: "error" }, error.message) : null,
      h("small", {}, p.doc[0].toUpperCase() + p.doc.slice(1)));
  }

  isAbout(error, c, p, value) {
    if (!error.span || value === undefined || error.span.start < c.start || error.span.end > c.end) return false;
    const line = this.text().slice(0, error.span.start);
    return new RegExp(`${p.name}\\s*:[^\\n,{]*$`).test(line);
  }

  control(id, p, value, fallback, set) {
    const pick = (options) => h("select", { id, onchange: (e) => set(e.target.value), value: value ?? "" },
      h("option", { value: "" }, `Por defecto: ${fallback}`),
      options.map((o) => h("option", { value: o, selected: o === value }, o)),
      value !== undefined && !options.includes(value) ? h("option", { value, selected: true }, value) : null);
    if (p.many === false && p.kind === "opcion") return pick(p.options);
    if (p.many === false && p.kind === "logico") return pick(["verdadero", "falso"]);
    if (p.kind === "objeto" && !p.many) {
      const names = [...new Set(this.outline.filter((o) => p.types.includes(o.type) && o.name).map((o) => o.name))];
      return pick(p.required ? names : [...names, "ninguno"]);
    }
    if (p.kind === "material") {
      const own = this.outline.filter((o) => o.type === "material").map((o) => o.name);
      return pick([...own, ...this.info.materials, ...Object.values(this.info.libraries).flat()]);
    }
    const write = h("input", {
      id, value: value ?? "", placeholder: fallback, autocomplete: "off", spellcheck: "false",
      onchange: (e) => set(this.complete(p, e.target.value.trim())),
      onkeydown: (e) => { if (e.key.startsWith("Arrow")) this.nudge(e, p); },
    });
    if (p.kind !== "organo") return write;
    // Son muchos y pueden ir varios: se escriben, o se van añadiendo de la lista
    const now = (value ?? "").replace(/^\[|\]$/g, "").split(",").map((x) => x.trim()).filter(Boolean);
    const lesions = [...new Set(this.outline.flatMap((o) => o.children ?? []).filter((c) => c.name && LESIONS.includes(c.type))
      .map((c) => c.name))];
    return h("div", { class: "grow" }, write, h("select", { "aria-label": `Añadir a ${p.name}`,
      onchange: (e) => set(now.length ? `[${[...now, e.target.value].join(", ")}]` : e.target.value) },
    h("option", { value: "" }, "Añadir…"),
    [...lesions, ...this.info.organs].filter((o) => !now.includes(o)).map((o) => h("option", { value: o }, o))));
  }

  // Escribir «30» en un campo de milímetros quiere decir «30 mm», y «0, 12» en un punto, «[0, 12] mm».
  complete(p, text) {
    const numeric = /^-?\d+(\.\d+)?$/;
    if (numeric.test(text) && p.unit) return p.many ? `[${text}] ${p.unit}` : `${text} ${p.unit}`;
    const parts = text.split(/\s*[,;]\s*/);
    if (parts.length > 1 && parts.every((x) => numeric.test(x))) return `[${parts.join(", ")}] ${p.unit}`.trim();
    if (p.kind === "texto" && text && !text.startsWith("\"") && !text.startsWith("[")) return `"${text}"`;
    return text;
  }

  // Las flechas arriba y abajo cambian el número del campo.
  nudge(e, p) {
    const direction = { ArrowUp: 1, ArrowDown: -1 }[e.key];
    const m = (e.target.value || e.target.placeholder).match(/^(-?\d+(?:\.\d+)?)(\s*\S*)$/);
    if (!direction || !m || p.many || p.kind.startsWith("punto")) return;
    e.preventDefault();
    const now = Number(m[1]);
    const step = p.kind === "entero" ? 1 : 10 ** Math.floor(Math.log10(Math.abs(now) || 1) - 0.5);
    let next = Number((now + direction * step * (e.shiftKey ? 10 : 1)).toPrecision(8));
    if (p.low !== null) next = Math.max(next, p.low);
    if (p.high !== null) next = Math.min(next, p.high);
    e.target.value = `${next}${m[2]}`;
    clearTimeout(this.timer);
    this.timer = setTimeout(() => e.target.dispatchEvent(new Event("change")), 400);
  }
}
