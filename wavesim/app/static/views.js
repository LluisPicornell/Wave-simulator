// Visores: imágenes con escala de color, mapas de tejidos, películas, gráficas, tablas y figuras.
// Todo se dibuja en un lienzo con los números que manda el servidor, así que se pueden leer con el ratón.

import { get, h, menu } from "./api.js";

const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const dark = () => document.documentElement.dataset.theme === "dark";

const TYPES = { "<f4": Float32Array, u1: Uint8Array, i1: Int8Array };

function decode(text, type) {
  const bytes = Uint8Array.from(atob(text), (c) => c.charCodeAt(0));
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
function ticks(a, b, count) {
  const raw = Math.abs(b - a) / Math.max(count, 1);
  const base = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 5, 10].map((m) => m * base).find((s) => s >= raw);
  const out = [];
  for (let k = Math.ceil(Math.min(a, b) / step - 1e-9); k * step <= Math.max(a, b) + step * 1e-9; k += 1) {
    out.push(Number((k * step).toPrecision(12)));
  }
  return out;
}

function logTicks(a, b) {
  const out = [];
  for (let e = Math.floor(Math.log10(a)); e <= Math.ceil(Math.log10(b)); e += 1) {
    for (const m of [1, 2, 5]) if (m * 10 ** e >= a * 0.999 && m * 10 ** e <= b * 1.001) out.push(m * 10 ** e);
  }
  return out.length > 9 ? out.filter((v) => Math.abs(Math.log10(v) - Math.round(Math.log10(v))) < 1e-9) : out;
}

function canvas(width, height) {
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
function boundary({ shape, data }) {
  const [nz, nx] = shape, mask = decode(data, "u1"), path = new Path2D();
  const at = (j, i) => j >= 0 && i >= 0 && j < nz && i < nx && mask[j * nx + i] > 0;
  for (let j = 0; j <= nz; j += 1) {
    for (let i = 0; i <= nx; i += 1) {
      if (j < nz && at(j, i) !== at(j, i - 1) && i > 0 && i < nx) { path.moveTo(i, j); path.lineTo(i, j + 1); }
      if (i < nx && at(j, i) !== at(j - 1, i) && j > 0 && j < nz) { path.moveTo(i, j); path.lineTo(i + 1, j); }
    }
  }
  return path;
}

function pixels(shape, color) {
  const [nz, nx] = shape;
  const node = document.createElement("canvas");
  node.width = nx;
  node.height = nz;
  const g = node.getContext("2d"), image = g.createImageData(nx, nz);
  for (let k = 0; k < nx * nz; k += 1) color(k, image.data, 4 * k);
  g.putImageData(image, 0, 0);
  return node;
}

function legend(items) {
  if (!items.length) return null;
  return h("div", { class: "legend" }, items.map(({ name, color, kind = "" }) => {
    const mark = h("i", { class: kind });
    mark.style.background = color;
    if (kind === "ring") mark.style.borderColor = color;
    return h("span", {}, mark, name);
  }));
}

// Etiqueta que sigue al ratón.
class Tip {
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

// --- cortes en mm: imagen, cuerpo y película ---------------------------------
const LEFT = 46, TOP = 6, BOTTOM = 36;

class Section {
  constructor(host, data, width, height, right) {
    this.host = host;
    this.full = data.extent;
    this.area = [...data.extent];
    this.right = right;
    this.size = [width, height];
    this.outlines = (data.outlines ?? []).map((o) => ({ ...o, path: boundary(o) })).filter((o) => o.data);
    this.markers = data.markers ?? [];
    this.names = data.axes ?? ["x", "profundidad z"];
    this.holder = h("div");
    host.append(this.holder);
    this.tip = new Tip(host);
    this.layout();
  }

  layout() {
    const [x0, x1, z0, z1] = this.area;
    const room = [this.size[0] - LEFT - this.right, this.size[1] - TOP - BOTTOM];
    const scale = Math.min(room[0] / (x1 - x0), room[1] / (z1 - z0));
    this.box = [LEFT, TOP, (x1 - x0) * scale, (z1 - z0) * scale];
    this.scale = scale;
    [this.node, this.g] = canvas(LEFT + this.box[2] + this.right, TOP + this.box[3] + BOTTOM);
    this.holder.replaceChildren(this.node);
    this.events();
  }

  x(mm) { return this.box[0] + (mm - this.area[0]) * this.scale; }
  z(mm) { return this.box[1] + (mm - this.area[2]) * this.scale; }

  image(source, extent = this.full, alpha = 1, smooth = false) {
    const g = this.g;
    g.save();
    g.beginPath();
    g.rect(...this.box);
    g.clip();
    g.globalAlpha = alpha;
    g.imageSmoothingEnabled = smooth;
    g.drawImage(source, this.x(extent[0]), this.z(extent[2]), (extent[1] - extent[0]) * this.scale,
      (extent[3] - extent[2]) * this.scale);
    g.restore();
  }

  overlay() {
    const g = this.g;
    g.save();
    g.beginPath();
    g.rect(...this.box);
    g.clip();
    for (const o of this.outlines) {
      const [x0, x1, z0, z1] = o.extent, [nz, nx] = o.shape;
      g.save();
      g.translate(this.x(x0), this.z(z0));
      const sx = (x1 - x0) * this.scale / nx, sz = (z1 - z0) * this.scale / nz;
      g.scale(sx, sz);
      g.strokeStyle = o.color;
      g.lineWidth = 1.5 / Math.min(sx, sz);
      g.stroke(o.path);
      g.restore();
    }
    g.lineCap = "round";
    for (const m of this.markers) {
      for (const [color, w] of [["#191919", 6], [m.role === "receptor" ? "#7ee0ff" : "#ffffff", 3]]) {
        g.strokeStyle = color;
        g.lineWidth = w;
        g.beginPath();
        g.moveTo(this.x(m.points[0][0]), this.z(m.points[0][1]));
        for (const p of m.points) g.lineTo(this.x(p[0]) + 0.01, this.z(p[1]));
        g.stroke();
      }
      const [x, z] = m.points[0];
      g.fillStyle = "rgb(255 255 255 / 80%)";
      const w = g.measureText(m.label).width;
      const left = Math.min(this.x(x), this.box[0] + this.box[2] - w - 6), top = this.z(z) + 6;
      g.fillRect(left, top, w + 6, 16);
      g.fillStyle = "#191919";
      g.fillText(m.label, left + 3, top + 12);
    }
    g.restore();
    this.axes();
  }

  axes() {
    const g = this.g, [x0, x1, z0, z1] = this.area, [bx, bz, w, d] = this.box;
    g.strokeStyle = css("--line");
    g.strokeRect(bx, bz, w, d);
    g.fillStyle = css("--muted");
    g.textAlign = "center";
    for (const t of ticks(x0, x1, w / 60)) { g.fillRect(this.x(t), bz + d, 1, 4); g.fillText(number(t), this.x(t), bz + d + 16); }
    g.fillText(`${this.names[0]} (mm)`, bx + w / 2, bz + d + 31);
    g.textAlign = "right";
    for (const t of ticks(z0, z1, d / 40)) { g.fillRect(bx - 4, this.z(t), 4, 1); g.fillText(number(t), bx - 7, this.z(t) + 4); }
    g.save();
    g.translate(11, bz + d / 2);
    g.rotate(-Math.PI / 2);
    g.textAlign = "center";
    g.fillText(`${this.names[1]} (mm)`, 0, 0);
    g.restore();
    g.textAlign = "left";
  }

  // Lee el valor bajo el ratón; arrastrando se amplía una zona y con doble clic se vuelve a ver entera.
  events() {
    let from = null;
    const place = (e) => {
      const r = this.node.getBoundingClientRect();
      const clamp = (v, a, b) => Math.min(Math.max(v, a), b);
      return [clamp((e.clientX - r.left - this.box[0]) / this.scale + this.area[0], this.area[0], this.area[1]),
        clamp((e.clientY - r.top - this.box[1]) / this.scale + this.area[2], this.area[2], this.area[3])];
    };
    this.node.onpointerdown = (e) => { from = place(e); this.node.setPointerCapture(e.pointerId); };
    this.node.onpointermove = (e) => {
      const [x, z] = place(e);
      this.draw();
      if (from) {
        this.g.strokeStyle = css("--accent");
        this.g.lineWidth = 1.5;
        this.g.strokeRect(this.x(from[0]), this.z(from[1]), this.x(x) - this.x(from[0]), this.z(z) - this.z(from[1]));
        this.g.lineWidth = 1;
      }
      const [a, b] = this.names.map((n) => n.split(" ").pop());
      this.tip.show(e, h("div", {}, `${a} ${x.toFixed(1)} mm, ${b} ${z.toFixed(1)} mm`), h("div", {}, h("b", {}, this.value(x, z))));
    };
    this.node.onpointerleave = () => { this.tip.hide(); this.draw(); };
    this.node.onpointerup = (e) => {
      if (!from) return;
      const [x, z] = place(e), [a, b] = from;
      from = null;
      if (Math.abs(x - a) * this.scale > 8 && Math.abs(z - b) * this.scale > 8) {
        this.zoom([Math.min(a, x), Math.max(a, x), Math.min(b, z), Math.max(b, z)]);
      }
    };
    this.node.ondblclick = () => this.zoom([...this.full]);
  }

  zoom(area) { this.area = area; this.layout(); this.draw(); }

  cell(shape, extent, x, z) {
    const i = Math.min(Math.floor((x - extent[0]) / (extent[1] - extent[0]) * shape[1]), shape[1] - 1);
    const j = Math.min(Math.floor((z - extent[2]) / (extent[3] - extent[2]) * shape[0]), shape[0] - 1);
    return j * shape[1] + i;
  }
}

function colorbar(g, x, y, height, table, low, high, label) {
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

const ringLegend = (outlines) => legend(outlines.map((o) => ({ name: o.label, color: o.color, kind: "ring" })));

function drawImage(host, data, width, height) {
  const values = decode(data.data, "<f4"), table = decode(data.lut, "u1");
  const span = data.vmax - data.vmin;
  const picture = pixels(data.shape, (k, out, p) => {
    if (Number.isNaN(values[k])) return;  // sin dato: transparente
    const c = 3 * Math.round(255 * Math.min(Math.max((values[k] - data.vmin) / span, 0), 1));
    out[p] = table[c]; out[p + 1] = table[c + 1]; out[p + 2] = table[c + 2]; out[p + 3] = 255;
  });
  const s = new Section(host, data, width, height, 90);
  s.value = (x, z) => `${number(values[s.cell(data.shape, data.extent, x, z)])}  ${data.label}`;
  s.draw = () => {
    s.g.clearRect(0, 0, s.node.width, s.node.height);
    s.image(picture);
    s.overlay();
    colorbar(s.g, s.box[0] + s.box[2] + 10, TOP, s.box[3], table, data.vmin, data.vmax, data.label);
  };
  s.draw();
  host.append(ringLegend(data.outlines) ?? "");
}

function drawBody(host, data, width, height) {
  const index = decode(data.data, "u1");
  const colors = data.legend.map((t) => [1, 3, 5].map((k) => parseInt(t.color.slice(k, k + 2), 16)));
  const picture = pixels(data.shape, (k, out, p) => {
    [out[p], out[p + 1], out[p + 2]] = colors[index[k]];
    out[p + 3] = 255;
  });
  const s = new Section(host, data, width, height, 12);
  s.value = (x, z) => data.legend[index[s.cell(data.shape, data.extent, x, z)]].name;
  s.draw = () => { s.g.clearRect(0, 0, s.node.width, s.node.height); s.image(picture); s.overlay(); };
  s.draw();
  host.append(legend(data.legend) ?? "", ringLegend(data.outlines) ?? "");
}

function drawMovie(host, data, width, height) {
  const [count, nz, nx] = data.shape;
  const frames = decode(data.data, "i1"), table = decode(data.lut, "u1"), gray = decode(data.background.data, "u1");
  const back = pixels(data.background.shape, (k, out, p) => {
    const v = 90 + gray[k] * 0.5;
    out[p] = out[p + 1] = out[p + 2] = v;
    out[p + 3] = 255;
  });
  const s = new Section(host, data, width, height, 12);
  let now = 0, timer = null;
  const time = (k) => `${(data.times[k] * 1e6).toFixed(1)} µs`;
  s.value = (x, z) => {
    const v = frames[now * nz * nx + s.cell([nz, nx], data.extent, x, z)];
    return v === 0 ? "sin señal" : `${((Math.abs(v) / 127 - 1) * data.rangeDb).toFixed(0)} dB, ${v > 0 ? "positiva" : "negativa"}`;
  };
  const cache = new Map();
  const picture = (k) => {
    if (!cache.has(k)) {
      const offset = k * nz * nx;
      cache.set(k, pixels([nz, nx], (n, out, p) => {
        const v = frames[offset + n], c = 3 * (128 + v);
        out[p] = table[c]; out[p + 1] = table[c + 1]; out[p + 2] = table[c + 2];
        out[p + 3] = 255 * Math.sqrt(Math.abs(v) / 127);
      }));
    }
    return cache.get(k);
  };
  s.draw = () => {
    s.g.clearRect(0, 0, s.node.width, s.node.height);
    s.image(back);
    s.image(picture(now), data.extent, 1, true);
    s.overlay();
  };
  const slider = h("input", { type: "range", min: 0, max: count - 1, value: 0, "aria-label": "Instante",
    oninput: () => { pause(); go(Number(slider.value)); } });
  const label = h("output", {}, time(0));
  const go = (k) => { now = k; slider.value = k; label.textContent = time(k); s.draw(); };
  const pause = () => { clearInterval(timer); timer = null; button.textContent = "▶"; button.setAttribute("aria-label", "Reproducir"); };
  const play = () => {
    button.textContent = "❚❚";
    button.setAttribute("aria-label", "Pausa");
    timer = setInterval(() => {
      if (!s.node.isConnected) return pause();  // la vista ya no está en la página
      return go((now + 1) % count);
    }, 70);
  };
  const button = h("button", { "aria-label": "Reproducir", onclick: () => (timer ? pause() : play()) }, "▶");
  host.append(h("div", { class: "player" }, button, slider, label), ringLegend(data.outlines ?? []) ?? "");
  go(Math.floor(count / 3));
  if (!matchMedia("(prefers-reduced-motion: reduce)").matches) play();
}

// --- gráficas ----------------------------------------------------------------
const FEW_POINTS = 25;

function drawPlot(host, data, width, height) {
  const theme = dark() ? 1 : 0;
  const color = (k) => data.colors[k % data.colors.length][theme];
  const right = 14, left = 62, top = 10, bottom = 40;
  height = Math.min(height, 330);
  const flat = (key) => data.series.flatMap((s) => s[key]).filter((v) => v !== null && (!data[`${key}Log`] || v > 0));
  const range = (key) => {
    const values = flat(key);
    let lo = Infinity, hi = -Infinity;
    for (const v of values) { lo = Math.min(lo, v); hi = Math.max(hi, v); }
    if (!values.length) return [0, 1];
    if (lo === hi) return data[`${key}Log`] ? [lo / 2, hi * 2] : [lo - (Math.abs(lo) || 1) / 2, hi + (Math.abs(hi) || 1) / 2];
    const pad = key === "y" && !data.yLog ? (hi - lo) * 0.05 : 0;
    return [lo - pad, hi + pad];
  };
  const xs = range("x"), ys = range("y");
  const [node, g] = canvas(width, height);
  const scale = (v, [a, b], log, from, to) => {
    const f = log ? (Math.log(v) - Math.log(a)) / (Math.log(b) - Math.log(a)) : (v - a) / (b - a);
    return from + f * (to - from);
  };
  const px = (v) => scale(v, xs, data.xLog, left, width - right);
  const py = (v) => scale(v, ys, data.yLog, height - bottom, top);
  const draw = (cursor = null) => {
    g.clearRect(0, 0, width, height);
    g.lineWidth = 1;
    g.fillStyle = css("--muted");
    g.strokeStyle = css("--line");
    g.textAlign = "right";
    for (const t of data.yLog ? logTicks(...ys) : ticks(...ys, (height - bottom) / 45)) {
      g.beginPath(); g.moveTo(left, py(t)); g.lineTo(width - right, py(t)); g.stroke();
      g.fillText(number(t), left - 7, py(t) + 4);
    }
    g.textAlign = "center";
    for (const t of data.xLog ? logTicks(...xs) : ticks(...xs, (width - left) / 70)) g.fillText(number(t), px(t), height - bottom + 17);
    g.fillText(data.xLabel, (left + width - right) / 2, height - 6);
    g.save();
    g.translate(12, (top + height - bottom) / 2);
    g.rotate(-Math.PI / 2);
    g.fillText(data.yLabel, 0, 0, height - bottom);
    g.restore();
    for (const [x, text] of data.marks) {
      if (x < xs[0] || x > xs[1]) continue;
      g.setLineDash([3, 3]);
      g.beginPath(); g.moveTo(px(x), top); g.lineTo(px(x), height - bottom); g.stroke();
      g.setLineDash([]);
      g.textAlign = px(x) > width - 90 ? "right" : "left";
      g.fillText(text, px(x) + (g.textAlign === "left" ? 4 : -4), top + 10);
    }
    data.series.forEach((s, k) => {
      g.strokeStyle = g.fillStyle = color(k);
      g.lineWidth = 2;
      g.lineJoin = "round";
      g.setLineDash(k >= data.colors.length ? [6, 4] : []);
      g.beginPath();
      let pen = false;
      s.x.forEach((x, i) => {
        const y = s.y[i];
        if (x === null || y === null || (data.yLog && y <= 0) || (data.xLog && x <= 0)) { pen = false; return; }
        if (s.style === "puntos") { g.moveTo(px(x) + 4, py(y)); g.arc(px(x), py(y), 4, 0, 7); return; }
        if (pen) g.lineTo(px(x), py(y)); else g.moveTo(px(x), py(y));
        pen = true;
      });
      if (s.style === "puntos") g.fill(); else g.stroke();
      g.setLineDash([]);
      if (s.style !== "puntos" && s.x.length <= FEW_POINTS) {  // que se vea qué se ha calculado y qué une la línea
        s.x.forEach((x, i) => {
          if (x === null || s.y[i] === null || (data.yLog && s.y[i] <= 0) || (data.xLog && x <= 0)) return;
          g.beginPath(); g.arc(px(x), py(s.y[i]), 4, 0, 7); g.fill();
        });
      }
    });
    if (cursor === null) return;
    g.strokeStyle = css("--muted");
    g.lineWidth = 1;
    g.beginPath(); g.moveTo(px(cursor), top); g.lineTo(px(cursor), height - bottom); g.stroke();
  };
  const tip = new Tip(host);
  const nearest = (s, x) => {
    let best = -1, distance = Infinity;
    s.x.forEach((v, i) => { if (v !== null && Math.abs(v - x) < distance) { distance = Math.abs(v - x); best = i; } });
    return best;
  };
  node.onpointermove = (e) => {
    const f = (e.clientX - node.getBoundingClientRect().left - left) / (width - right - left);
    if (f < 0 || f > 1 || !data.series.length) { tip.hide(); draw(); return; }
    const x = data.xLog ? xs[0] * (xs[1] / xs[0]) ** f : xs[0] + f * (xs[1] - xs[0]);
    const at = data.series[0].x[nearest(data.series[0], x)];
    draw(at);
    tip.show(e, h("div", { class: "muted" }, `${number(at)}  ${data.xLabel}`), ...data.series.map((s, k) => {
      const mark = h("i"), i = nearest(s, at);
      mark.style.background = color(k);
      return h("div", {}, mark, h("b", {}, number(s.y[i])), s.name);
    }));
  };
  node.onpointerleave = () => { tip.hide(); draw(); };
  draw();
  host.append(node);
  if (data.series.length > 1) {
    host.append(legend(data.series.map((s, k) => ({ name: s.name, color: color(k), kind: "line" }))));
  }
}

// Los números de una gráfica en una tabla, para leerlos sin el dibujo.
function plotTable(data) {
  const rows = data.series.flatMap((s) => s.x.map((x, i) => [s.name, number(x), number(s.y[i])]));
  const shown = rows.slice(0, 1000);
  return h("div", {}, table(["serie", data.xLabel || "x", data.yLabel || "y"], shown, [false, true, true]),
    rows.length > shown.length ? h("p", { class: "note" }, `Se ven ${shown.length} de ${rows.length} filas; guárdala en .csv para tenerlas todas.`) : null);
}

function table(columns, rows, numeric) {
  const kind = (k) => ({ class: numeric[k] ? "num" : null });
  return h("div", { class: "table-wrap", tabindex: "0" }, h("table", {},
    h("thead", {}, h("tr", {}, columns.map((c, k) => h("th", { scope: "col", ...kind(k) }, c)))),
    h("tbody", {}, rows.map((r) => h("tr", {}, r.map((v, k) => h("td", kind(k), v)))))));
}

// Dibuja unos datos en `host`, al ancho disponible.
export function render(host, data, height = 460) {
  const width = Math.max(host.clientWidth, 240);
  const draw = { imagen: drawImage, cuerpo: drawBody, pelicula: drawMovie, grafica: drawPlot }[data.kind];
  if (draw) draw(host, data, width, height);
  else if (data.kind === "tabla") host.append(table(data.columns, data.rows, data.numeric));
  else if (data.kind === "figura") host.append(h("img", { src: `data:image/png;base64,${data.png}`, alt: data.title }));
  if (data.note) host.append(h("p", { class: "note" }, data.note));
}

const FORMAT_NAMES = { ".png": "Imagen (.png)", ".svg": "Dibujo vectorial (.svg)", ".pdf": "Documento (.pdf)",
  ".gif": "Película (.gif)", ".csv": "Números (.csv)", ".npz": "Datos para NumPy (.npz)" };

// Tarjeta de un resultado: título, guardar, ampliar y, en las gráficas, los números en una tabla.
export class ViewCard {
  constructor(event) {
    this.event = event;
    this.data = null;
    this.asTable = false;
    this.body = h("div", { class: "body" }, h("p", { class: "muted" }, "Cargando…"));
    const { title, formats, viewKind } = event.data;
    const save = menu("Guardar", (close) => formats.map((f) => h("button", { onclick: () => { this.save(f); close(); } }, FORMAT_NAMES[f])));
    this.node = h("article", { class: "view" }, h("header", {}, h("h3", { title }, title),
      viewKind === "grafica" ? h("button", { onclick: () => this.toggle() }, "Tabla") : null,
      viewKind !== "tabla" ? h("button", { onclick: () => this.expand(), title: "Verlo más grande" }, "Ampliar") : null,
      save), this.body);
  }

  async load() {
    try {
      this.data = await get("view", { id: this.event.seq });
      this.draw();
    } catch (error) {
      this.body.replaceChildren(h("p", { class: "muted" }, error.message));
    }
  }

  draw() {
    if (!this.data || !this.body.clientWidth) return;
    this.body.replaceChildren();
    if (this.asTable) this.body.append(plotTable(this.data));
    else {
      const inner = h("div");
      this.body.append(inner);
      inner.style.position = "relative";
      render(inner, this.data);
    }
  }

  toggle() { this.asTable = !this.asTable; this.draw(); }

  expand() {
    const dialog = document.getElementById("dialog"), inner = h("div", { class: "view" });
    dialog.className = "";
    dialog.replaceChildren(h("div", { class: "row-line" }, h("h2", { class: "grow" }, this.event.data.title),
      h("button", { onclick: () => dialog.close() }, "Cerrar")), inner);
    dialog.showModal();
    inner.style.position = "relative";
    inner.style.border = "0";
    render(inner, this.data, window.innerHeight * 0.74);
  }

  save(format) {
    const name = this.event.data.title.replace(/[\\/:*?"<>|]+/g, " ").trim() || "vista";
    const link = h("a", { href: `/api/export?${new URLSearchParams({ id: this.event.seq, format, name })}`, download: name + format });
    document.body.append(link);
    link.click();
    link.remove();
  }
}
