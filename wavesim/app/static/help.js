// Paneles de ejemplos, archivos y ayuda.

import { get, guard, h } from "./api.js";
import { plain } from "./lang.js";

export function drawExamples(root, info, open) {
  root.append(h("div", { class: "stack" }, h("h2", {}, "Ejemplos"),
    h("p", { class: "small muted" }, "Elige uno, ejecútalo y cambia lo que quieras."),
    info.gallery.map((g) => h("button", { class: "card", onclick: () => open(g) }, h("h3", {}, g.title), h("span", { class: "small muted" }, g.summary)))));
}

export async function drawFiles(root, info, open) {
  const { files } = await get("files");
  const scenes = files.filter((f) => f.scene), results = files.filter((f) => !f.scene);
  const when = (f) => new Date(f.modified * 1000).toLocaleString("es", { dateStyle: "short", timeStyle: "short" });
  root.replaceChildren(h("div", { class: "stack" }, h("h2", {}, "Archivos"),
    h("p", { class: "small muted" }, `Carpeta de trabajo: ${info.workdir}`),
    h("h3", {}, "Escenas"),
    scenes.length ? scenes.map((f) => h("button", { class: "card", onclick: guard(() => open(f.name)) }, h("b", {}, f.name), h("div", { class: "small muted" }, when(f))))
      : h("p", { class: "small muted" }, "Aún no has guardado ninguna."),
    h("h3", {}, "Resultados guardados"),
    results.length ? results.map((f) => h("div", {}, h("a", { href: `/api/download?${new URLSearchParams({ name: f.name })}`, download: f.name.split("/").at(-1) }, f.name),
      h("div", { class: "small muted" }, `${when(f)}, ${(f.size / 1024).toFixed(0)} KB`)))
      : h("p", { class: "small muted" }, "Los crea la instrucción guardar: guardar eco en \"eco.png\"")));
}

const SHORTCUTS = [["Ctrl+Intro", "ejecutar la escena"], ["Ctrl+S", "guardar"], ["Ctrl+Espacio", "sugerencias"],
  ["Ctrl+/", "comentar las líneas elegidas"], ["Esc", "salir del editor (Tab sangra)"], ["Arrastrar en una imagen", "ampliar una zona; doble clic, verla entera"]];

export class HelpPanel {
  constructor(root, info, insert) {
    Object.assign(this, { info, insert });
    this.search = h("input", { type: "search", placeholder: "Buscar: fractura, foco, maximo…", "aria-label": "Buscar en la ayuda", oninput: () => this.list() });
    this.body = h("div", { class: "help stack" });
    root.append(h("div", { class: "stack" }, h("h2", {}, "Ayuda"), this.search, this.body));
    this.list();
  }

  button(name, title) { return h("button", { title, onclick: () => this.show(name) }, name); }

  list() {
    const { info } = this, wanted = plain(this.search.value.trim());
    const matches = (...texts) => !wanted || texts.some((t) => plain(t).includes(wanted));
    const group = (title, items) => (items.length ? [h("h3", {}, title), h("div", { class: "help-list" }, items.map((i) => this.button(i.name, i.summary)))] : null);
    const statements = info.statements.filter(([form, doc]) => matches(form, doc)).map(([form, summary]) => ({ name: form, summary }));
    this.body.replaceChildren(...[
      wanted ? null : h("p", { class: "small" }, "Una escena define componentes (cuerpos, equipo, simulaciones) y dice qué enseñar. Se puede montar con los formularios de «Escena», escribiendo el código o pidiéndoselo al asistente: las tres formas cambian el mismo texto."),
      ...info.componentGroups.map((g) => group(g, info.components.filter((c) => c.group === g && matches(c.name, c.summary, ...c.params.flatMap((p) => [p.name, p.doc]))))),
      group("Sentencias", statements),
      ...info.functionGroups.map((g) => group(`Funciones: ${g.toLowerCase()}`, info.functions.filter((f) => f.group === g && matches(f.name, f.summary)))),
      wanted ? null : [h("h3", {}, "Atajos"), h("dl", {}, SHORTCUTS.flatMap(([k, d]) => [h("dt", {}, k), h("dd", {}, d)]))],
    ].flat(Infinity).filter(Boolean));
  }

  show(name) {
    const c = this.info.components.find((x) => x.name === name), f = this.info.functions.find((x) => x.name === name);
    const s = this.info.statements.find(([form]) => form === name);
    const example = c?.example ?? f?.example ?? s[2];
    const rows = (items) => h("dl", {}, items.flatMap(([k, d]) => [h("dt", {}, k), h("dd", {}, d)]));
    this.body.replaceChildren(h("button", { class: "quiet", onclick: () => this.list() }, "← Volver"),
      h("h3", {}, f?.signature ?? name), h("p", {}, c?.summary ?? f?.summary ?? s[1]),
      h("pre", {}, example), h("button", { onclick: () => this.insert(example) }, "Copiar el ejemplo al editor"),
      ...(c ? [
        c.params.length ? h("h4", {}, "Parámetros") : "",
        rows(c.params.map((p) => [`${p.name}: ${p.help}`, `${p.doc[0].toUpperCase()}${p.doc.slice(1)}. ${p.required ? "Obligatorio." : `Por defecto: ${p.default}.`}`])),
        c.children.length ? h("h4", {}, "Dentro lleva") : "", rows(c.children.map((k) => [k.type, k.doc])),
        Object.keys(c.properties).length ? h("h4", {}, "Resultados") : "", rows(Object.entries(c.properties).map(([k, v]) => [`.${k}`, v])),
        c.notes ? h("p", { class: "small muted" }, c.notes) : "",
      ] : []));
    this.body.parentElement.parentElement.scrollTop = 0;
  }
}
