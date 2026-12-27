// Lo común a los visores: lectura de los datos, escalas, lienzos, leyendas y la etiqueta que sigue al ratón.

import { h } from "./api.js";

export const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

const TYPES = { "<f4": Float32Array, u1: Uint8Array, i1: Int8Array, "<u2": Uint16Array };

export function decode(text, type) {
  const raw = atob(text), bytes = new Uint8Array(raw.length);
  for (let k = 0; k < raw.length; k += 1) bytes[k] = raw.charCodeAt(k);  // un volumen son millones: sin funciones por medio
  return new TYPES[type](bytes.buffer);
}

export function number(v) {
  if (v === null || v === undefined || Number.isNaN(v)) return "sin dato";
  if (v === 0) return "0";
  const size = Math.abs(v);
  if (size >= 1e5 || size < 1e-3) return v.toExponential(2).replace("e+", "e");
  return String(Number(v.toPrecision(4)));
}

// Marcas redondas para un eje entre `a` y `b`.
export function ticks(a, b, count) {
  const raw = Math.abs(b - a) / Math.max(count, 1);
  const base = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 5, 10].map((m) => m * base).find((s) => s >= raw);
  const out = [];
  for (let k = Math.ceil(Math.min(a, b) / step - 1e-9); k * step <= Math.max(a, b) + step * 1e-9; k += 1) {
    out.push(Number((k * step).toPrecision(12)));
  }
  return out;
}

export function canvas(width, height) {
  const node = h("canvas");
  const scale = window.devicePixelRatio || 1;
  node.width = Math.round(width * scale);
  node.height = Math.round(height * scale);
  node.style.width = `${width}px`;
  node.style.height = `${height}px`;
  const g = node.getContext("2d");
  g.scale(scale, scale);
  g.font = "12px system-ui, sans-serif";
  return [node, g];
}

// Lado de las celdas marcadas que da a celdas sin marcar, como trazo en coordenadas de la malla.
export function boundary([nz, nx], mask) {
  const path = new Path2D();
  const at = (j, i) => j >= 0 && i >= 0 && j < nz && i < nx && mask[j * nx + i] > 0;
  for (let j = 0; j <= nz; j += 1) {
    for (let i = 0; i <= nx; i += 1) {
      if (j < nz && at(j, i) !== at(j, i - 1) && i > 0 && i < nx) { path.moveTo(i, j); path.lineTo(i, j + 1); }
      if (i < nx && at(j, i) !== at(j - 1, i) && j > 0 && j < nz) { path.moveTo(i, j); path.lineTo(i + 1, j); }
    }
  }
  return path;
}

export function pixels(shape, color) {
  const [nz, nx] = shape;
  const node = document.createElement("canvas");
  node.width = nx;
  node.height = nz;
  const g = node.getContext("2d"), image = g.createImageData(nx, nz);
  for (let k = 0; k < nx * nz; k += 1) color(k, image.data, 4 * k);
  g.putImageData(image, 0, 0);
  return node;
}

export function legend(items) {
  if (!items.length) return null;
  return h("div", { class: "legend" }, items.map(({ name, color, kind = "" }) => {
    const mark = h("i", { class: kind });
    mark.style.background = color;
    if (kind === "ring") mark.style.borderColor = color;
    return h("span", {}, mark, name);
  }));
}

// Etiqueta que sigue al ratón.
export class Tip {
  constructor(host) { this.node = h("div", { class: "tip", hidden: true }); host.append(this.node); this.host = host; }

  show(event, ...content) {
    this.node.replaceChildren(...content);
    this.node.hidden = false;
    const box = this.host.getBoundingClientRect();
    const x = event.clientX - box.left, y = event.clientY - box.top;
    const left = x + 14 + this.node.offsetWidth > box.width ? x - this.node.offsetWidth - 14 : x + 14;
    this.node.style.left = `${Math.max(left, 0)}px`;
    this.node.style.top = `${Math.max(y - this.node.offsetHeight - 8, 0)}px`;
  }

  hide() { this.node.hidden = true; }
}

export function colorbar(g, x, y, height, table, low, high, label) {
  for (let k = 0; k < height; k += 1) {
    const c = 3 * Math.round(255 * (1 - k / height));
    g.fillStyle = `rgb(${table[c]} ${table[c + 1]} ${table[c + 2]})`;
    g.fillRect(x, y + k, 12, 1.5);
  }
  g.fillStyle = css("--muted");
  for (const t of ticks(low, high, height / 40)) g.fillText(number(t), x + 17, y + height * (1 - (t - low) / (high - low)) + 4);
  g.save();
  g.translate(x + 68, y + height / 2);
  g.rotate(-Math.PI / 2);
  g.textAlign = "center";
  g.fillText(label, 0, 0, height);
  g.restore();
}

export const ringLegend = (outlines) => legend(outlines.map((o) => ({ name: o.label, color: o.color, kind: "ring" })));
