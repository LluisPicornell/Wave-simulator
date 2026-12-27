// Editor de código: un área de texto normal, transparente, sobre el mismo texto coloreado.
// Así se conservan la selección, el deshacer, el teclado y el lector de pantalla del navegador.

import { h } from "./api.js";

const LINE = 20, PAD_X = 12, PAD_Y = 8;

export class Editor {
  constructor(root, language, handlers) {
    this.language = language;
    this.handlers = handlers;  // { change, cursor }
    this.problems = { errors: [], warnings: [] };
    this.gutter = h("div", { class: "gutter", "aria-hidden": "true" });
    this.paint = h("pre", { "aria-hidden": "true" });
    this.area = h("textarea", {
      spellcheck: "false", autocapitalize: "off", autocomplete: "off", "aria-label": "Código de la escena", wrap: "off",
    });
    this.scroller = h("div", { class: "scroller" }, this.gutter, h("div", { class: "code" }, this.paint, this.area));
    this.popup = h("div", { class: "popup", role: "listbox", hidden: true });
    root.append(this.scroller, this.popup);
    this.area.addEventListener("input", () => { this.changed(); this.suggest(); });
    this.area.addEventListener("keydown", (e) => this.key(e));
    this.area.addEventListener("blur", () => { setTimeout(() => this.closePopup(), 150); });
    this.area.addEventListener("pointerdown", () => this.closePopup());
    document.addEventListener("selectionchange", () => {
      if (document.activeElement === this.area) this.moved();
    });
    this.scroller.addEventListener("scroll", () => this.closePopup());
    this.measure = document.createElement("canvas").getContext("2d");
  }

  get text() { return this.area.value; }

  // Sustituye todo el código. `undoable`: como si lo hubiera escrito el usuario, para que se pueda deshacer.
  setText(text, undoable = true) {
    if (text === this.text) return;
    if (undoable) {
      // Sólo se cambia lo que es distinto: el cursor y la vista se quedan donde estaban
      const old = this.text;
      let a = 0, b = 0;
      while (a < old.length && a < text.length && old[a] === text[a]) a += 1;
      while (b < old.length - a && b < text.length - a && old.at(-1 - b) === text.at(-1 - b)) b += 1;
      this.replace(a, old.length - b, text.slice(a, text.length - b));
    } else {
      this.area.value = text;
      this.changed();
      this.area.setSelectionRange(0, 0);
      this.scroller.scrollTo(0, 0);
    }
  }

  replace(start, end, text) {
    const active = document.activeElement;
    this.area.focus({ preventScroll: true });
    this.area.setSelectionRange(start, end);
    // execCommand es la única forma de cambiar el texto conservando el historial de deshacer
    const done = text ? document.execCommand("insertText", false, text) : document.execCommand("delete");
    if (!done && start !== end + text.length) {
      this.area.setRangeText(text, start, end, "end");
      this.changed();
    }
    if (active && active !== this.area && active !== document.body) active.focus({ preventScroll: true });
  }

  changed() {
    this.draw();
    this.reveal(this.area.selectionEnd);
    this.handlers.change(this.text);
  }

  moved() {
    this.drawGutter();
    this.reveal(this.area.selectionDirection === "backward" ? this.area.selectionStart : this.area.selectionEnd);
    this.handlers.cursor(this.area.selectionStart);
  }

  setProblems(errors, warnings) {
    this.problems = { errors, warnings };
    this.draw();
  }

  draw() {
    const code = this.text;
    const marks = this.problems.errors.filter((e) => e.span && e.span.source === "escena")
      .map((e) => [e.span.start, Math.max(e.span.end, e.span.start + 1)]);
    const nodes = [];
    for (const t of this.language.tokens(code)) {
      // Un error puede empezar o acabar a mitad de un trozo
      const cuts = [t.start, t.start + t.text.length];
      for (const [a, b] of marks) for (const x of [a, b]) if (x > cuts[0] && x < cuts.at(-1)) cuts.push(x);
      cuts.sort((a, b) => a - b);
      for (let k = 0; k + 1 < cuts.length; k += 1) {
        const text = code.slice(cuts[k], cuts[k + 1]);
        const span = t.kind ? h("span", { class: `k-${t.kind}` }, text) : text;
        const wrong = text.trim() && marks.some(([a, b]) => cuts[k] >= a && cuts[k] < b);
        nodes.push(wrong ? h("mark", { class: "err" }, span) : span);
      }
    }
    this.paint.replaceChildren(...nodes, "\n");
    this.drawGutter();
  }

  drawGutter() {
    const lines = this.text.split("\n").length;
    const current = this.lineAt(this.area.selectionStart);
    const errors = new Set(this.problems.errors.map((e) => e.span?.line));
    const warnings = new Set(this.problems.warnings.map((w) => w.line));
    const key = [lines, current, ...errors, "|", ...warnings].join();
    if (key === this.gutterKey) return;
    this.gutterKey = key;
    this.gutter.replaceChildren(...Array.from({ length: lines }, (_, k) => {
      const kind = errors.has(k + 1) ? "err" : warnings.has(k + 1) ? "warn" : k + 1 === current ? "now" : "";
      return h("div", { class: kind }, String(k + 1));
    }));
  }

  lineAt(position) { return this.text.slice(0, position).split("\n").length; }

  // Lleva el cursor a una posición y la deja a la vista.
  goTo(start, end = start, focus = true) {
    if (focus) this.area.focus({ preventScroll: true });
    this.area.setSelectionRange(start, end);
    this.reveal(start);
  }

  // Dónde cae una posición del texto, en píxeles desde el principio del código.
  place(position) {
    const before = this.text.slice(0, position);
    this.measure.font = getComputedStyle(this.area).font;
    const column = before.length - before.lastIndexOf("\n") - 1;
    return [PAD_X + column * this.measure.measureText("m").width, PAD_Y + (before.split("\n").length - 1) * LINE];
  }

  // El texto no se desplaza solo, porque el que lo hace es el marco que comparte con los números de línea.
  reveal(position) {
    const [x, y] = this.place(position), view = this.scroller;
    const width = view.clientWidth - this.gutter.offsetWidth;
    if (x < view.scrollLeft + PAD_X) view.scrollLeft = x < width ? 0 : x - PAD_X;
    else if (x > view.scrollLeft + width - PAD_X) view.scrollLeft = x - width + 4 * PAD_X;
    if (y < view.scrollTop || y > view.scrollTop + view.clientHeight - 2 * LINE) {
      const near = Math.abs(y - view.scrollTop) < view.clientHeight + 2 * LINE;
      if (!near) view.scrollTop = y - view.clientHeight / 3;  // un salto: con algo de contexto alrededor
      else view.scrollTop = y < view.scrollTop ? y - PAD_Y : y - view.clientHeight + 2 * LINE;
    }
  }

  goToLine(line) {
    const lines = this.text.split("\n");
    this.goTo(lines.slice(0, line - 1).reduce((n, l) => n + l.length + 1, 0));
  }

  // --- teclado ------------------------------------------------------------
  key(e) {
    if (!this.popup.hidden && this.popupKey(e)) return;
    const { selectionStart: a, selectionEnd: b } = this.area;
    const command = e.ctrlKey || e.metaKey;
    if (e.key === " " && e.ctrlKey) {
      e.preventDefault();
      this.suggest(true);
    } else if (e.key === "Tab" && !command && !e.altKey) {
      e.preventDefault();
      this.indent(a, b, e.shiftKey);
    } else if (e.key === "Escape") {
      this.area.blur();  // para salir del editor con el teclado, que se queda con el tabulador
    } else if (e.key === "Enter" && !command) {
      e.preventDefault();
      const line = this.text.slice(this.text.lastIndexOf("\n", a - 1) + 1, a);
      const indent = line.match(/^ */)[0] + (/[{[(]\s*$/.test(line) ? "  " : "");
      const closing = /[{[(]\s*$/.test(line) && /^[ \t]*[}\])]/.test(this.text.slice(b));
      this.replace(a, b, `\n${indent}${closing ? `\n${indent.slice(2)}` : ""}`);
      if (closing) this.area.setSelectionRange(a + 1 + indent.length, a + 1 + indent.length);
    } else if ("{[(\"".includes(e.key) && e.key.length === 1 && !command) {
      const pair = { "{": "}", "[": "]", "(": ")", "\"": "\"" }[e.key];
      const next = this.text[b] ?? "\n";
      if (e.key === "\"" && next === "\"" && a === b) {
        e.preventDefault();
        this.area.setSelectionRange(a + 1, a + 1);
      } else if (a !== b || /[\s,)\]}]/.test(next)) {
        e.preventDefault();
        this.replace(a, b, e.key + this.text.slice(a, b) + pair);
        this.area.setSelectionRange(a + 1, b + 1);
      }
    } else if ("}])".includes(e.key) && e.key.length === 1 && a === b && this.text[a] === e.key) {
      e.preventDefault();
      this.area.setSelectionRange(a + 1, a + 1);
    } else if (e.key === "Backspace" && a === b && a && ["{}", "[]", "()", "\"\""].includes(this.text.slice(a - 1, a + 1))) {
      e.preventDefault();
      this.replace(a - 1, a + 1, "");
    } else if (command && e.key === "/") {
      e.preventDefault();
      this.comment(a, b);
    }
  }

  // Líneas que toca la selección: [comienzo, final)
  lines(a, b) {
    const start = this.text.lastIndexOf("\n", a - 1) + 1;
    const end = this.text.indexOf("\n", Math.max(b - (b > a ? 1 : 0), a));
    return [start, end < 0 ? this.text.length : end];
  }

  indent(a, b, back) {
    if (a === b && !back) return this.replace(a, b, "  ");
    const [start, end] = this.lines(a, b);
    const old = this.text.slice(start, end);
    const text = back ? old.replace(/^ {1,2}/gm, "") : old.replace(/^(?=.)/gm, "  ");
    if (text === old) return undefined;
    this.replace(start, end, text);
    return this.area.setSelectionRange(start, start + text.length);
  }

  comment(a, b) {
    const [start, end] = this.lines(a, b);
    const old = this.text.slice(start, end);
    const all = old.split("\n").every((l) => !l.trim() || /^\s*#/.test(l));
    const text = all ? old.replace(/^(\s*)# ?/gm, "$1") : old.replace(/^(?=.*\S)/gm, "# ");
    this.replace(start, end, text);
    this.area.setSelectionRange(start, start + text.length);
  }

  // --- autocompletado -------------------------------------------------------
  suggest(forced = false) {
    const position = this.area.selectionStart;
    const found = position === this.area.selectionEnd ? this.language.complete(this.text, position, forced) : null;
    if (!found) return this.closePopup();
    this.suggestion = { ...found, end: position, index: 0 };
    this.popup.replaceChildren(...found.items.map((item, k) => h("div", {
      role: "option", "aria-selected": String(k === 0),
      onpointerdown: (e) => { e.preventDefault(); this.suggestion.index = k; this.accept(); },
    }, h("b", {}, item.label), h("small", {}, item.doc))));
    const [x, y] = this.place(found.start);
    const left = this.gutter.offsetWidth + x - this.scroller.scrollLeft;
    const top = y + LINE - this.scroller.scrollTop;
    this.popup.hidden = false;
    this.popup.scrollTop = 0;
    const room = this.scroller.clientHeight - top;
    const height = this.popup.offsetHeight;
    this.popup.style.left = `${Math.max(Math.min(left, this.scroller.clientWidth - this.popup.offsetWidth - 8), 4)}px`;
    this.popup.style.top = `${room < height && top > height + LINE ? top - LINE - height - 2 : top + 2}px`;
    return undefined;
  }

  closePopup() { this.popup.hidden = true; }

  popupKey(e) {
    const step = { ArrowDown: 1, ArrowUp: -1 }[e.key];
    if (step) {
      const s = this.suggestion;
      s.index = (s.index + step + s.items.length) % s.items.length;
      [...this.popup.children].forEach((c, k) => c.setAttribute("aria-selected", String(k === s.index)));
      this.popup.children[s.index].scrollIntoView({ block: "nearest" });
    } else if (e.key === "Enter" || e.key === "Tab") {
      if (e.ctrlKey || e.metaKey) return false;
      this.accept();
    } else if (e.key === "Escape") {
      this.closePopup();
    } else return false;
    e.preventDefault();
    return true;
  }

  accept() {
    const { start, end, items, index } = this.suggestion;
    this.closePopup();
    const { insert, choices } = items[index];
    const spaced = /\s$/.test(insert) && this.text[end] === " " ? insert.trimEnd() : insert;
    this.replace(start, end, spaced);
    this.closePopup();
    if (choices) this.suggest(true);
  }
}
