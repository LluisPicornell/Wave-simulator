// Consola: órdenes del lenguaje de escenas o de Python, con historial y autocompletado.

import { guard, h, post } from "./api.js";

const PROMPTS = { onda: "onda>", python: "py>" };

export class Terminal {
  constructor(root, language, { onView }) {
    this.language = language;
    this.onView = onView;
    this.mode = "onda";
    this.history = JSON.parse(localStorage.getItem("wavesim.history") ?? "[]");
    this.at = this.history.length;
    this.log = h("div", { class: "term-log", tabindex: "0", role: "log", "aria-label": "Salida de la consola",
      onclick: () => { if (!String(getSelection())) this.input.focus(); } });
    this.prompt = h("span", { "aria-hidden": "true" }, PROMPTS.onda);
    this.input = h("textarea", { rows: 1, spellcheck: "false", autocapitalize: "off", "aria-label": "Orden",
      placeholder: "Escribe una orden, por ejemplo: ayuda", onkeydown: (e) => this.key(e), oninput: () => this.grow() });
    this.buttons = Object.fromEntries(Object.entries({ onda: "Escenas", python: "Python" }).map(([mode, name]) => [mode,
      h("button", { "aria-pressed": String(mode === "onda"), onclick: () => { this.setMode(mode); this.input.focus(); } }, name)]));
    root.append(h("div", { class: "term-head" }, h("b", { class: "grow" }, "Consola"), Object.values(this.buttons),
      h("button", { class: "quiet", onclick: () => this.log.replaceChildren() }, "Limpiar")),
    this.log, h("label", { class: "term-in" }, this.prompt, this.input));
  }

  setMode(mode) {
    this.mode = mode;
    this.prompt.textContent = PROMPTS[mode];
    for (const [m, b] of Object.entries(this.buttons)) b.setAttribute("aria-pressed", String(m === mode));
  }

  write(kind, ...content) {
    const bottom = this.log.scrollHeight - this.log.scrollTop - this.log.clientHeight < 40;
    this.log.append(h("div", { class: kind }, ...content));
    while (this.log.childElementCount > 2000) this.log.firstElementChild.remove();
    if (bottom) this.log.scrollTop = this.log.scrollHeight;
  }

  view(event) {
    this.write("note", "▸ ", h("button", { class: "link", onclick: () => this.onView(event.seq) }, event.data.title));
  }

  grow() {
    this.input.style.height = "auto";
    this.input.style.height = `${this.input.scrollHeight}px`;
  }

  key(e) {
    const { value, selectionStart: a } = this.input;
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      if (this.incomplete(value)) {
        this.input.setRangeText("\n", a, a, "end");
        this.grow();
      } else this.send();
    } else if (e.key === "ArrowUp" && !value.slice(0, a).includes("\n")) this.recall(e, -1);
    else if (e.key === "ArrowDown" && !value.slice(a).includes("\n")) this.recall(e, 1);
    else if (e.key === "Tab" && !e.shiftKey && value.trim()) {
      e.preventDefault();
      this.complete(value, a);
    } else if (e.key === "c" && e.ctrlKey && a === this.input.selectionEnd) {
      this.input.value = "";
      this.grow();
      guard(post)("stop");
    }
  }

  // Con una llave sin cerrar, Intro sigue en otra línea. En Python, un bloque acaba con una línea vacía.
  incomplete(text) {
    const count = (c) => text.split(c).length - 1;
    if (["{}", "[]", "()"].some(([open, close]) => count(open) > count(close))) return true;
    if (this.mode !== "python") return false;
    const lines = text.split("\n");
    return /:\s*(#.*)?$/.test(lines.at(-1)) || (lines.length > 1 && /^\s/.test(lines.at(-1)) && lines.at(-1).trim() !== "");
  }

  recall(e, step) {
    const next = this.at + step;
    if (next < 0 || next > this.history.length) return;
    e.preventDefault();
    this.at = next;
    this.input.value = this.history[next] ?? "";
    this.grow();
  }

  complete(text, position) {
    if (this.mode === "python") { this.input.setRangeText("    ", position, position, "end"); return; }
    const found = this.language.complete(text, position, true);
    if (!found) return;
    const labels = found.items.map((i) => i.label);
    if (labels.length === 1) this.input.setRangeText(found.items[0].insert, found.start, position, "end");
    else {
      const word = text.slice(found.start, position);
      const starting = labels.filter((l) => l.startsWith(word));
      let common = starting[0] ?? word;
      for (const l of starting) while (!l.startsWith(common)) common = common.slice(0, -1);
      if (common.length > word.length) this.input.setRangeText(common, found.start, position, "end");
      else this.write("note", labels.join("  "));
    }
  }

  async send() {
    const text = this.input.value.trim();
    if (!text) return;
    this.input.value = "";
    this.grow();
    this.history = [...this.history.filter((x) => x !== text), text].slice(-200);
    this.at = this.history.length;
    localStorage.setItem("wavesim.history", JSON.stringify(this.history));
    if (text === "limpiar") { this.log.replaceChildren(); return; }
    await guard(post)("line", { text, mode: this.mode });
  }
}
