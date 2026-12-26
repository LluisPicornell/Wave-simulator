// Peticiones al servidor local y utilidades para construir la página.

export async function get(path, params = {}) {
  return read(await fetch(`/api/${path}?${new URLSearchParams(params)}`));
}

export async function post(path, data = {}) {
  return read(await fetch(`/api/${path}`, {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(data),
  }));
}

async function read(response) {
  const data = await response.json();
  if (!response.ok) {
    const error = new Error(data.error);
    error.hint = data.hint;
    error.status = response.status;
    throw error;
  }
  return data;
}

// Elemento con atributos, manejadores (onclick…) y contenido. El texto entra siempre como texto, nunca como HTML.
export function h(tag, attributes = {}, ...children) {
  const node = document.createElement(tag);
  for (const [name, value] of Object.entries(attributes)) {
    if (value === null || value === undefined || value === false) continue;
    if (name.startsWith("on")) node.addEventListener(name.slice(2), value);
    else if (name === "class") node.className = value;
    else if (name === "value") node.value = value;
    else node.setAttribute(name, value === true ? "" : value);
  }
  node.append(...children.flat(Infinity).filter((c) => c !== null && c !== undefined && c !== false));
  return node;
}

let toastTimer;
export function toast(message) {
  const node = document.getElementById("toast");
  node.textContent = message;
  node.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { node.hidden = true; }, 5000);
}

// Enseña el error de una acción en lugar de perderlo en la consola del navegador.
export function guard(action) {
  return async (...args) => {
    try {
      return await action(...args);
    } catch (error) {
      toast(error.hint ? `${error.message}. ${error.hint}` : error.message);
    }
  };
}

export function duration(seconds) {
  if (seconds < 1) return "menos de 1 s";
  if (seconds < 90) return `${Math.round(seconds)} s`;
  if (seconds < 5400) return `${Math.round(seconds / 60)} min`;
  return `${(seconds / 3600).toFixed(1)} h`;
}

// Botón que despliega una lista. `fill` construye el contenido cada vez que se abre.
export function menu(label, fill, options = {}) {
  const box = h("div", { class: `menu ${options.left ? "left" : ""}` });
  const close = () => { list.hidden = true; button.setAttribute("aria-expanded", "false"); };
  const button = h("button", {
    class: options.class, "aria-expanded": "false", title: options.title,
    onclick: () => {
      const opening = list.hidden;
      list.replaceChildren(...(opening ? fill(close) : []));
      list.hidden = !opening;
      button.setAttribute("aria-expanded", String(opening));
    },
  }, label);
  const list = h("div", { hidden: true });
  box.append(button, list);
  document.addEventListener("pointerdown", (e) => { if (!box.contains(e.target)) close(); });
  box.addEventListener("keydown", (e) => { if (e.key === "Escape") { close(); button.focus(); } });
  return box;
}
