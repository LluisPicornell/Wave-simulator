// Une las piezas de la aplicación: editor, formularios, consola, resultados, asistente y archivos.

import { duration, get, guard, h, post, toast } from "./api.js";
import { AssistantPanel } from "./assistant.js";
import { Editor } from "./editor.js";
import { ScenePanel } from "./forms.js";
import { drawExamples, drawFiles, HelpPanel } from "./help.js";
import { Language } from "./lang.js";
import { Terminal } from "./terminal.js";
import { render, ViewCard } from "./views.js";

const $ = (id) => document.getElementById(id);
const CHECK_DELAY = 250;  // ms sin escribir antes de comprobar la escena

const info = await get("info");
const language = new Language(info);
const store = `wavesim.scene.${info.workdir}`;
const state = { file: null, modified: null, saved: "", checked: null, version: 0, running: null };

// --- tema ---------------------------------------------------------------------
const system = matchMedia("(prefers-color-scheme: dark)");
function applyTheme() {
  document.documentElement.dataset.theme = localStorage.getItem("wavesim.theme") ?? (system.matches ? "dark" : "light");
}
applyTheme();
system.addEventListener("change", () => { applyTheme(); redraw(); });
$("theme").onclick = () => {
  localStorage.setItem("wavesim.theme", document.documentElement.dataset.theme === "dark" ? "light" : "dark");
  applyTheme();
  redraw();
};

// --- pestañas y tamaños -------------------------------------------------------
function tabs(selector, attribute, prefix, onShow = () => {}) {
  const buttons = [...document.querySelectorAll(selector)];
  const show = (name) => {
    for (const b of buttons) {
      const on = b.dataset[attribute] === name;
      b.setAttribute("aria-selected", String(on));
      b.tabIndex = on ? 0 : -1;
      $(`${prefix}-${b.dataset[attribute]}`).hidden = !on;
    }
    onShow(name);
  };
  buttons.forEach((b, k) => {
    b.onclick = () => show(b.dataset[attribute]);
    b.onkeydown = (e) => {
      const step = { ArrowDown: 1, ArrowRight: 1, ArrowUp: -1, ArrowLeft: -1 }[e.key];
      if (step) buttons.at((k + step) % buttons.length).focus();
    };
  });
  return show;
}
const showPanel = tabs(".rail [data-panel]", "panel", "panel", (name) => {
  if (name === "files") guard(drawFiles)($("panel-files"), info, openFile);
});
const showResults = tabs(".tabs [data-view]", "view", "view", () => requestAnimationFrame(redraw));

const SPLITS = { side: ["--side", "x", 1, 220, 560], results: ["--results", "x", -1, 260, 1400], terminal: ["--terminal", "y", -1, 90, 700] };
for (const node of document.querySelectorAll(".split")) {
  const [property, axis, sign, low, high] = SPLITS[node.dataset.split];
  const set = (px) => {
    const value = `${Math.round(Math.min(Math.max(px, low), high))}px`;
    document.documentElement.style.setProperty(property, value);
    localStorage.setItem(`wavesim${property}`, value);
  };
  const size = () => ({ side: document.querySelector(".panel").offsetWidth, results: document.querySelector(".results").offsetWidth, terminal: $("terminal").offsetHeight }[node.dataset.split]);
  const saved = localStorage.getItem(`wavesim${property}`);
  if (saved) set(parseInt(saved, 10));
  node.onpointerdown = (e) => {
    const from = axis === "x" ? e.clientX : e.clientY, start = size();
    node.setPointerCapture(e.pointerId);
    node.onpointermove = (m) => set(start + sign * ((axis === "x" ? m.clientX : m.clientY) - from));
    node.onpointerup = () => { node.onpointermove = null; redraw(); };
  };
  node.onkeydown = (e) => {
    const step = { ArrowLeft: -20, ArrowRight: 20, ArrowUp: -20, ArrowDown: 20 }[e.key];
    if (step) { e.preventDefault(); set(size() + sign * step); redraw(); }
  };
}

// --- piezas -------------------------------------------------------------------
const editor = new Editor($("editor"), language, {
  change: (text) => {
    localStorage.setItem(store, JSON.stringify({ text, file: state.file, modified: state.modified, saved: state.saved }));
    drawFile();
    clearTimeout(state.timer);
    state.timer = setTimeout(check, CHECK_DELAY);
  },
  cursor: (position) => {
    drawHint(position);
    if (panel.chooseAt(position)) preview();
  },
});
const panel = new ScenePanel($("panel-scene"), info, {
  text: () => editor.text,
  apply: (text, cursor) => {
    editor.setText(text);
    if (cursor !== null) editor.goTo(cursor, cursor, false);
    clearTimeout(state.timer);
    return check();
  },
  select: (start, focus = true) => { editor.goTo(start, start, focus); panel.chooseAt(start); preview(); drawHint(start); },
});
const terminal = new Terminal($("terminal"), language, { onView: (seq) => { showResults("results"); cards.get(seq)?.node.scrollIntoView(); } });
const assistant = new AssistantPanel($("panel-assistant"), info, {
  scene: () => editor.text,
  use: (code, execute) => { editor.setText(code); if (execute) run(); else toast("La escena está en el editor. Ctrl+Z la deshace."); },
});
drawExamples($("panel-examples"), info, (g) => load(g.code, null, null));
new HelpPanel($("panel-help"), info, (example) => {
  editor.setText(`${editor.text.trimEnd()}\n\n${example}\n`.trimStart());
  editor.goTo(editor.text.trimEnd().length - example.length);
});

// --- comprobación y vista previa ------------------------------------------------
async function check() {
  const version = state.version += 1, { text } = editor;
  let result;
  try {
    result = await post("check", { text });
  } catch (error) {
    drawProblems({ errors: [{ message: error.message, span: null }], warnings: [] });
    return;
  }
  if (version !== state.version) return;  // ya se ha escrito algo más
  state.checked = result;
  editor.setProblems(result.errors, result.warnings);
  panel.update(result.outline, result.errors);
  panel.chooseAt(editor.area.selectionStart);  // lo que se está escribiendo aparece en el formulario al entenderse
  drawProblems(result);
  const pending = result.planned.filter((p) => !p.cached);
  $("estimate").textContent = result.ok && pending.length ? `(${duration(result.seconds)})` : "";
  $("estimate").title = pending.map((p) => `${p.type} ${p.name ?? ""}: ${duration(p.seconds)}, ${p.detail}`).join("\n");
  if (result.outline) preview();
}

function drawProblems({ errors, warnings }) {
  const item = (kind, text, line, action) => h("button", { class: kind, onclick: action }, `${line ? `Línea ${line}: ` : ""}${text}`);
  $("problems").replaceChildren(
    ...errors.map((e) => item("err", `✕ ${e.message}${e.hint ? `. ${e.hint}` : ""}`, e.span?.line, () => e.span && editor.goTo(e.span.start, e.span.end))),
    ...warnings.map((w) => item("warn", `⚠ ${w.text}`, w.line, () => w.line && editor.goToLine(w.line))),
    state.hint = h("div", { class: "hint" }));
  drawHint(editor.area.selectionStart);
}

function drawHint(position) {
  if (!state.hint) return;
  const found = language.hint(editor.text, position);
  state.hint.replaceChildren(...(found ? [h("b", {}, found.name), `  ${found.text}`] : ["Pon el cursor sobre una palabra para saber qué hace. Ctrl+Espacio enseña lo que se puede escribir."]));
}

const preview = (() => {
  let timer, version = 0, data = null;
  const draw = () => {
    const root = $("view-preview");
    if (root.hidden) return;
    if (!data) {
      root.replaceChildren(h("div", { class: "empty" }, h("p", {}, "Aquí se ve el cuerpo con los aparatos en su sitio, antes de simular. Añade un cuerpo para empezar.")));
      return;
    }
    const inner = h("div");
    inner.style.position = "relative";
    root.replaceChildren(h("article", { class: "view" }, h("header", {}, h("h3", {}, data.title)),
      h("div", { class: "body" }, inner)));
    render(inner, data, Math.max(root.clientHeight - 170, 300));
  };
  const ask = async () => {
    const mine = version += 1;
    const result = await post("preview", { text: editor.text, name: panel.root_component?.name || null });
    // Con un error se queda el último dibujo: el mensaje ya sale en la lista de problemas
    if (mine !== version || result.error) return;
    data = result.view;
    draw();
  };
  const start = () => { clearTimeout(timer); timer = setTimeout(guard(ask), 120); };
  start.draw = draw;
  return start;
})();

// --- ejecución y resultados -----------------------------------------------------
const cards = new Map();

async function run() {
  clearTimeout(state.timer);
  await check();
  if (!state.checked?.ok) {
    const first = state.checked?.errors.find((e) => e.span);
    if (first) editor.goTo(first.span.start, first.span.end);
    toast("La escena tiene errores: corrígelos antes de ejecutarla.");
    return;
  }
  await guard(post)("run", { text: editor.text });
}
$("run").onclick = run;
$("stop").onclick = guard(() => post("stop"));

function clearResults() {
  cards.clear();
  $("view-results").replaceChildren();
  drawCount();
}

function drawCount() {
  $("result-count").textContent = cards.size ? `(${cards.size})` : "";
  if (cards.size) return;
  $("view-results").replaceChildren(h("div", { class: "empty" }, h("p", {}, state.running ? "Calculando…" : "Los resultados aparecen aquí al ejecutar la escena.")));
}

function status(text, fraction = null) {
  const bar = h("i");
  bar.style.width = `${100 * (fraction ?? 0)}%`;
  $("status").replaceChildren(h("span", {}, text), fraction === null ? "" : h("div", { class: "bar" }, bar));
}

const label = (d) => (d.name ? `${d.name} (${d.type})` : d.type);
const handlers = {
  empieza(d) {
    state.running = d;
    $("stop").hidden = false;
    if (d.kind === "escena") {
      clearResults();
      terminal.write("note", d.source === "asistente" ? "— el asistente ejecuta una escena —" : "— ejecutar la escena —");
    } else terminal.write("in", `${terminal.mode === "python" ? "py>" : "onda>"} ${d.text}`);
    status("Preparando…", 0);
  },
  texto(d) { terminal.write("", d.text); },
  aviso(d) { terminal.write("warn", `⚠ ${d.line ? `Línea ${d.line}: ` : ""}${d.text}`); },
  archivo(d) { terminal.write("note", `Guardado en ${d.path}`); },
  simulacion(d) {
    if (d.state === "empieza") {
      status(`Calculando ${label(d)}`, 0);
      terminal.write("note", `${label(d)}: ${d.detail}, ${duration(d.seconds)}`);
    } else if (d.state === "repetida") terminal.write("note", `${label(d)}: ya estaba calculada`);
  },
  progreso(d) {
    const left = d.fraction > 0.03 ? d.elapsed * (1 / d.fraction - 1) : null;
    status(`Calculando ${label(d)}: ${Math.round(100 * d.fraction)} %${left === null ? "" : `, quedan ${duration(left)}`}`, d.fraction);
  },
  vista(d, event) {
    if (!cards.size) $("view-results").replaceChildren();
    const card = new ViewCard(event);
    cards.set(event.seq, card);
    $("view-results").append(card.node);
    drawCount();
    showResults("results");
    terminal.view(event);
    card.load();
  },
  fin(d) {
    state.running = null;
    $("stop").hidden = true;
    if (d.mode) terminal.setMode(d.mode);
    if (d.state === "error") {
      terminal.write("err", d.error.span?.source === "escena" && d.source !== "orden" ? `Línea ${d.error.span.line}: ${d.error.message}` : d.error.message);
      if (d.error.hint) terminal.write("err", d.error.hint);
      status("Ha habido un error: mira la consola");
    } else status(d.state === "parado" ? "Parado" : d.source === "orden" ? "" : `Hecho en ${duration(d.seconds)}`);
    drawCount();
    check();  // lo que acaba de calcularse ya no cuenta en el tiempo previsto
  },
};

async function listen() {
  let since = 0;
  for (;;) {
    try {
      const { events } = await get("events", { since });
      for (const event of events) {
        since = event.seq;
        if (event.kind.startsWith("asistente") || event.kind === "propuesta") assistant.handle(event);
        else handlers[event.kind]?.(event.data, event);
      }
    } catch (error) {
      status(error.status === 403 ? "La sesión ha caducado: abre la dirección que sale en la terminal" : "Sin conexión con la aplicación. ¿Sigue abierta en la terminal?");
      await new Promise((done) => { setTimeout(done, 2000); });
    }
  }
}

function redraw() {
  editor.draw();
  preview.draw();
  if (!$("view-results").hidden) for (const card of cards.values()) card.draw();
}
let resizing;
window.addEventListener("resize", () => { clearTimeout(resizing); resizing = setTimeout(redraw, 150); });

// --- archivos -------------------------------------------------------------------
function drawFile() {
  $("file-name").textContent = state.file ?? "Sin título";
  $("file-dirty").hidden = editor.text === state.saved;
  document.title = `${editor.text === state.saved ? "" : "● "}${state.file ?? "Wavesim"}`;
}

const unsaved = () => editor.text !== state.saved && editor.text.trim() && !info.gallery.some((g) => g.code === editor.text);

function load(text, file, modified) {
  if (unsaved() && !confirm("La escena actual tiene cambios sin guardar. ¿Cambiarla de todas formas?")) return;
  Object.assign(state, { file, modified, saved: file ? text : "" });
  editor.setText(text, false);
  drawFile();
  panel.choose(null);
  showResults("preview");
}

async function openFile(name) {
  const found = await get("file", { name });
  load(found.text, found.name, found.modified);
}

async function save() {
  let name = state.file;
  if (!name) {
    name = prompt("Nombre del archivo, en la carpeta de trabajo:", "escena.onda");
    if (!name) return;
  }
  try {
    const result = await post("file", { name, text: editor.text, modified: state.file ? state.modified : null });
    Object.assign(state, { file: result.name, modified: result.modified, saved: editor.text });
    editor.handlers.change(editor.text);
    toast(`Guardado en ${result.name}`);
  } catch (error) {
    if (error.status !== 409) { toast(error.message); return; }
    toast(`${error.message}. Guárdala con otro nombre.`);
    state.file = null;
    drawFile();
  }
}
$("save").onclick = save;
$("new").onclick = () => load("", null, null);
document.addEventListener("keydown", (e) => {
  if (!(e.ctrlKey || e.metaKey)) return;
  if (e.key === "s") { e.preventDefault(); save(); }
  if (e.key === "Enter") { e.preventDefault(); run(); }
});

// --- arranque ---------------------------------------------------------------------
showPanel("scene");
showResults("preview");
const draft = JSON.parse(localStorage.getItem(store) ?? "null");
if (draft?.text) {
  Object.assign(state, { file: draft.file, modified: draft.modified, saved: draft.saved });
  editor.setText(draft.text, false);
} else editor.setText(info.gallery[0].code, false);
drawFile();
drawCount();
listen();
