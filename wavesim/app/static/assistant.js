// Panel del asistente: conversación, escenas propuestas y conexión con el modelo.

import { duration, guard, h, post } from "./api.js";

const IDEAS = ["Explícame esta escena y qué se ve en los resultados",
  "Monta una ecografía de una fisura de tibia y compárala con el hueso sano",
  "¿Qué frecuencia me conviene para ver una fractura a 3 cm de profundidad?"];

export class AssistantPanel {
  // `scene()` da el código del editor; `use(código, ejecutar)` lo sustituye.
  constructor(root, info, { scene, use }) {
    Object.assign(this, { root, scene, use, config: info.assistant });
    this.chat = h("div", { class: "chat", role: "log", "aria-label": "Conversación", tabindex: "0" });
    this.input = h("textarea", { rows: 3, placeholder: "Pide una simulación o pregunta por un resultado", "aria-label": "Mensaje",
      onkeydown: (e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); this.send(); } } });
    this.button = h("button", { class: "primary", onclick: () => (this.busy ? post("assistant/stop") : this.send()) });
    this.setBusy(info.assistant.busy);
    root.append(h("div", { class: "row-line" }, h("h2", { class: "grow" }, "Asistente"),
      h("button", { class: "quiet", onclick: guard(() => post("assistant/new")) }, "Nueva"),
      h("button", { class: "quiet", onclick: () => this.settings() }, "Conexión")), this.chat,
    h("div", { class: "ask" }, this.input, h("div", { class: "row-line" }, this.model = h("span", { class: "grow small muted" }), this.button)));
    this.clear();
  }

  setBusy(busy) {
    this.busy = busy;
    this.button.textContent = busy ? "Parar" : "Enviar";
    this.waiting?.remove();
    this.waiting = busy ? h("div", { class: "step" }, "Pensando…") : null;
    if (busy) this.push(this.waiting);
  }

  clear() {
    this.answer = null;
    this.model.textContent = this.config.ready ? this.config.model : "Sin conectar";
    this.chat.replaceChildren(this.config.ready
      ? h("div", { class: "stack" }, h("p", { class: "muted" }, "Describe lo que quieres simular con tus palabras. El asistente escribe la escena, la prueba y te la enseña; tú decides si pasa al editor."),
        h("div", { class: "chips" }, IDEAS.map((t) => h("button", { onclick: () => { this.input.value = t; this.input.focus(); } }, t))))
      : h("div", { class: "stack" }, h("p", {}, "El asistente necesita un modelo de lenguaje: uno de Anthropic, o cualquier servidor compatible con OpenAI, también local (Ollama, LM Studio)."),
        h("button", { class: "primary", onclick: () => this.settings() }, "Conectar")));
    this.empty = true;
  }

  // Hace un cambio en la conversación y, si se estaba viendo el final, lo sigue.
  follow(change) {
    const c = this.chat, bottom = c.scrollHeight - c.scrollTop - c.clientHeight < 60;
    change(c);
    if (bottom) c.scrollTop = c.scrollHeight;
  }

  push(node) {
    this.follow((c) => {
      if (this.empty && node !== this.waiting) { c.replaceChildren(); this.empty = false; }
      if (this.waiting?.isConnected && node !== this.waiting) this.waiting.before(node);
      else c.append(node);
    });
  }

  async send() {
    const text = this.input.value.trim();
    if (!text || this.busy) return;
    if (!this.config.ready) { this.settings(); return; }
    await guard(async () => {
      await post("assistant/send", { text, scene: this.scene() });
      this.input.value = "";
    })();
  }

  // Lo que va llegando del servidor.
  handle({ kind, data }) {
    if (kind === "asistente_nuevo") { this.clear(); this.setBusy(false); return; }
    if (kind === "asistente_texto") {
      if (!this.answer) this.push(this.answer = h("div", { class: "answer" }));
      this.answer.source = (this.answer.source ?? "") + data.text;
      this.follow(() => this.answer.replaceChildren(...markdown(this.answer.source)));
      return;
    }
    this.answer = null;
    if (kind === "asistente_usuario") { this.push(h("div", { class: "me" }, data.text)); this.setBusy(true);
    } else if (kind === "asistente_accion") this.push(h("div", { class: "step" }, `${data.text}.`));
    else if (kind === "propuesta") this.push(this.proposal(data));
    else if (kind === "asistente_fin") {
      this.setBusy(false);
      if (data.error) this.push(h("div", { class: "fail" }, data.error));
      if (data.stopped) this.push(h("div", { class: "step" }, "Parado."));
    }
  }

  proposal({ code, summary, seconds }) {
    return h("div", { class: "card proposal" }, h("p", {}, summary), h("pre", { tabindex: "0" }, code.trim()),
      h("div", { class: "row-line" }, h("button", { class: "primary", onclick: () => this.use(code, false) }, "Pasar al editor"),
        h("button", { onclick: () => this.use(code, true) }, `Pasar y ejecutar (${duration(seconds)})`)));
  }

  settings() {
    const c = this.config, dialog = document.getElementById("dialog");
    const field = (label, control, note) => h("div", { class: "field" }, h("label", { for: control.id }, label), control, note ? h("small", {}, note) : null);
    const url = h("input", { id: "a-url", value: c.url, type: "url", autocomplete: "off" });
    const model = h("input", { id: "a-model", value: c.model, list: "a-models", autocomplete: "off" });
    const models = h("datalist", { id: "a-models" }, c.suggested.map((m) => h("option", { value: m })));
    const key = h("input", { id: "a-key", type: "password", autocomplete: "off",
      placeholder: c.keyFrom ? `Se usa la de: ${c.keyFrom}` : "Un servidor local puede no pedirla" });
    const run = h("input", { id: "a-run", type: "checkbox", checked: c.canRun });
    const limit = h("input", { id: "a-limit", type: "number", min: 1, max: 3600, value: c.timeLimit });
    const places = { Anthropic: ["anthropic", c.providers.anthropic], ...Object.fromEntries(Object.entries(c.presets).map(([n, u]) => [n, ["openai", u]])),
      "Otro compatible con OpenAI": ["openai", null] };
    const current = Object.keys(places).find((n) => places[n][0] === c.provider && places[n][1] === c.url)
      ?? (c.provider === "anthropic" ? "Anthropic" : "Otro compatible con OpenAI");
    const provider = h("select", { id: "a-provider", onchange: () => {
      const [kind, address] = places[provider.value];
      url.value = address ?? "";
      model.value = kind === "anthropic" ? c.suggested[0] : "";
      models.replaceChildren(...(kind === "anthropic" ? c.suggested : []).map((m) => h("option", { value: m })));
    } }, Object.keys(places).map((n) => h("option", { selected: n === current }, n)));
    const message = h("p", { class: "small muted", role: "status" });
    const save = async () => {
      this.config = await post("assistant/config", { provider: places[provider.value][0], url: url.value, model: model.value,
        key: key.value, canRun: run.checked, timeLimit: Number(limit.value) || c.timeLimit });
      this.model.textContent = this.config.ready ? this.config.model : "Sin conectar";
      if (this.empty) this.clear();
    };
    const attempt = (action) => async () => {
      try { await action(); } catch (error) { message.textContent = error.message; }
    };
    dialog.className = "small-dialog";
    dialog.replaceChildren(h("div", { class: "stack" }, h("h2", {}, "Conexión del asistente"),
      field("Servicio", provider), field("Dirección", url), h("div", { class: "row-line" }, h("div", { class: "grow" }, field("Modelo", model), models),
        h("button", { onclick: attempt(async () => {
          await save();
          const found = (await post("assistant/models")).models;
          models.replaceChildren(...found.map((m) => h("option", { value: m })));
          message.textContent = `Hay ${found.length} modelos: elige uno en la lista.`;
          if (!model.value && found.length) model.value = found[0];
        }) }, "Buscar modelos")),
      field("Clave", key, "Sólo se guarda en memoria hasta que cierres la aplicación. Para no escribirla cada vez, define ANTHROPIC_API_KEY u OPENAI_API_KEY antes de abrirla."),
      h("label", { class: "row-line" }, run, "Puede ejecutar simulaciones por su cuenta"),
      field("Como mucho, de estos segundos", limit),
      h("p", { class: "small muted" }, "Lo que escribas, la escena y los resultados que consulte se envían al servicio elegido, y su uso puede tener coste."),
      message, h("div", { class: "row-line" }, h("span", { class: "grow" }), h("button", { onclick: () => dialog.close() }, "Cancelar"),
        h("button", { class: "primary", onclick: attempt(async () => {
          await save();
          if (this.config.ready) dialog.close();
          else message.textContent = "Falta la clave o el modelo.";
        }) }, "Guardar"))));
    dialog.showModal();
  }
}

// Lo básico de Markdown (párrafos, listas, código, negrita), construido con nodos: el texto nunca se trata como HTML.
function markdown(source) {
  const out = [];
  let list = null;
  const lines = source.split("\n");
  for (let k = 0; k < lines.length; k += 1) {
    const line = lines[k];
    if (line.startsWith("```")) {
      const code = [];
      while (k + 1 < lines.length && !lines[k + 1].startsWith("```")) code.push(lines[k += 1]);
      k += 1;
      out.push(h("pre", {}, code.join("\n")));
      list = null;
      continue;
    }
    const item = line.match(/^\s*([-*]|\d+\.)\s+(.*)/);
    if (item) {
      const tag = /\d/.test(item[1]) ? "ol" : "ul";
      if (list?.tagName.toLowerCase() !== tag) out.push(list = h(tag));
      list.append(h("li", {}, inline(item[2])));
    } else if (line.trim()) {
      list = null;
      const title = line.match(/^#+\s+(.*)/);
      out.push(title ? h("h4", {}, inline(title[1])) : h("p", {}, inline(line)));
    }
  }
  return out;
}

function inline(text) {
  return text.split(/(`[^`]+`|\*\*[^*]+\*\*)/).map((part) => {
    if (/^`.+`$/.test(part)) return h("code", {}, part.slice(1, -1));
    if (/^\*\*.+\*\*$/.test(part)) return h("b", {}, part.slice(2, -2));
    return part;
  });
}
