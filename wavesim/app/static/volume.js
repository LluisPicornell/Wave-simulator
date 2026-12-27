// Visor de volúmenes: tres cortes que se mueven juntos y el cuerpo en tres dimensiones.

import { h } from "./api.js";
import { boundary, canvas, colorbar, decode, legend, number, pixels, ringLegend, Tip } from "./draw.js";
import { LAYERS, rgb, sceneFor } from "./scene3d.js";

const AXES = ["x", "y", "z"];
const CROSS = ["#e5484d", "#2f9e5b", "#3b7bdb"];  // un color para cada eje, en la cruz y en el dibujo en 3D
// Eje fijo de cada corte y los de su horizontal y su vertical; `down`: la vertical crece hacia abajo.
const PLANES = [
  { name: "transversal", fixed: 0, across: 1, up: 2, down: true },
  { name: "coronal", fixed: 2, across: 1, up: 0, down: false },
  { name: "sagital", fixed: 1, across: 2, up: 0, down: false },
];
// Los de una sonda matricial: la profundidad va hacia abajo y el plano C se ve desde ella.
const PROBE_PLANES = [
  { name: "plano A", fixed: 1, across: 0, up: 2, down: true },
  { name: "plano B", fixed: 0, across: 1, up: 2, down: true },
  { name: "plano C", fixed: 2, across: 0, up: 1, down: true },
];
const AIR = [11, 13, 16];
const COVER = 0.65;  // opacidad del mapa de valores sobre los tejidos
const GAP = 8, SLIDER = 24, BAR = 92;
// Punto, giro y capa de cada volumen, para que no se pierdan al volver a dibujarlo (la vista previa lo hace a menudo)
const remembered = new Map();

const clamp = (v, a, b) => Math.min(Math.max(v, a), b);

function unpack(text, count) {
  const bits = decode(text, "u1"), out = new Uint8Array(count);
  for (let k = 0; k < count; k += 1) out[k] = (bits[k >> 3] >> (k & 7)) & 1;
  return out;
}

class Volume {
  constructor(data) {
    const count = data.shape.reduce((a, b) => a * b, 1);
    this.shape = data.shape;
    this.size = [data.shape[2], data.shape[1], data.shape[0]];  // en el orden x, y, z
    this.dx = data.dx;
    this.origin = data.origin;
    this.center = this.size.map((n, a) => data.origin[a] + 0.5 * n * data.dx);
    this.tissues = data.tissues && decode(data.tissues.data, "u1");
    this.legend = data.tissues?.legend;
    this.masks = data.masks.map((m) => ({ ...m, mask: unpack(m.bits, count) }));
    if (!data.values) return;
    const { vmin, vmax, floor, full, rest, label } = data.values;
    Object.assign(this, { values: decode(data.values.data, "<u2"), table: decode(data.values.lut, "u1"), vmin, vmax, floor, full, rest, label });
  }

  cell(axis, mm) { return clamp(Math.floor((mm - this.origin[axis]) / this.dx), 0, this.size[axis] - 1); }
  mm(axis, k) { return this.origin[axis] + (k + 0.5) * this.dx; }
  index([x, y, z]) { return x + this.size[0] * (y + this.size[1] * z); }

  read(place) {
    const k = this.index(place), out = [];
    if (this.values) out.push(`${number(this.vmin + this.values[k] / 65535 * (this.vmax - this.vmin))}  ${this.label}`);
    if (this.tissues) out.push(this.legend[this.tissues[k]].name);
    return out;
  }

  // Corte por la celda `at` del eje fijo: la imagen y el contorno de cada lesión.
  slice({ fixed, across, up, down }, at) {
    const nx = this.size[across], nz = this.size[up], place = [0, 0, 0], order = new Int32Array(nx * nz);
    place[fixed] = at;
    for (let j = 0; j < nz; j += 1) {
      place[up] = down ? j : nz - 1 - j;
      for (let i = 0; i < nx; i += 1) { place[across] = i; order[j * nx + i] = this.index(place); }
    }
    const colors = this.legend?.map((t) => (t.layer === "aire" ? AIR : rgb(t.color)));
    const image = pixels([nz, nx], (n, out, p) => {
      const k = order[n];
      let color = colors ? colors[this.tissues[k]] : [0, 0, 0];
      const v = this.values ? this.values[k] / 65535 : 0;
      const far = Math.abs(v - this.rest) / (1 - this.rest); // en los mapas con signo, lo que se aparta del cero
      if (this.values && (!colors || far > this.floor)) {
        const c = 3 * Math.round(255 * v), part = colors ? COVER * Math.min((far - this.floor) / (this.full - this.floor), 1) : 1;
        color = color.map((x, a) => x + part * (this.table[c + a] - x));
      }
      [out[p], out[p + 1], out[p + 2]] = color;
      out[p + 3] = 255;
    });
    const rings = this.masks.map((m) => {
      const flat = order.map((k) => m.mask[k]);
      return { color: m.color, path: flat.includes(1) ? boundary([nz, nx], flat) : null };
    });
    return { image, rings, shape: [nz, nx] };
  }
}

// Atiende al arrastre, a la rueda (sólo con el visor elegido, para no robar el desplazamiento de la página) y al teclado.
function gestures(node, { drag, step, reset }) {
  let from = null;
  node.tabIndex = 0;
  node.onpointerdown = (e) => { node.setPointerCapture(e.pointerId); node.focus({ preventScroll: true }); from = [e.clientX, e.clientY]; drag(e, 0, 0, true); };
  node.addEventListener("pointermove", (e) => {
    if (!from) return;
    drag(e, e.clientX - from[0], e.clientY - from[1], true);
    from = [e.clientX, e.clientY];
  });
  node.onpointerup = node.onpointercancel = (e) => { if (from) { from = null; drag(e, 0, 0, false); } };
  node.addEventListener("wheel", (e) => {
    if (document.activeElement !== node) return;
    e.preventDefault();
    step(-Math.sign(e.deltaY));
  }, { passive: false });
  node.onkeydown = (e) => {
    const way = { ArrowUp: 1, ArrowRight: 1, ArrowDown: -1, ArrowLeft: -1, PageUp: 10, PageDown: -10 }[e.key];
    if (!way) return;
    e.preventDefault();
    step(way);
  };
  if (reset) node.ondblclick = reset;
}

function lettering(g, text, x, y, align = "left") {
  g.textAlign = align;
  g.lineWidth = 3;
  g.strokeStyle = "rgb(0 0 0 / 65%)";
  g.lineJoin = "round";
  g.strokeText(text, x, y);
  g.fillStyle = "#ffffff";
  g.fillText(text, x, y);
  g.textAlign = "left";
}

function strokes(g, lines, color) {
  for (const [ink, width] of [["rgb(0 0 0 / 70%)", 3], [color, 1.5]]) {
    g.strokeStyle = g.fillStyle = ink;
    g.lineWidth = width;
    for (const line of lines) {
      g.beginPath();
      if (line.length === 1) { g.arc(...line[0], width + 1, 0, 7); g.fill(); continue; }
      line.forEach((p, k) => (k ? g.lineTo(...p) : g.moveTo(...p)));
      g.stroke();
    }
  }
}

class Slice {
  constructor(viewer, plane, width, height) {
    Object.assign(this, { viewer, plane, width, height });
    [this.node, this.g] = canvas(width, height);
    const v = viewer.volume, count = v.size[plane.fixed];
    this.slider = h("input", { type: "range", min: 0, max: count - 1, "aria-label": `Corte ${plane.name}: ${AXES[plane.fixed]}`,
      oninput: () => viewer.move(plane.fixed, Number(this.slider.value)) });
    this.box = h("div", { class: "pane" }, this.node, this.slider);
    const long = v.size[plane.across] * v.dx, tall = v.size[plane.up] * v.dx;
    this.scale = Math.min(width / long, height / tall);
    this.left = 0.5 * (width - long * this.scale);
    this.top = 0.5 * (height - tall * this.scale);
    this.node.setAttribute("aria-label", `Corte ${plane.name}. Con las flechas se pasa de un corte a otro.`);
    gestures(this.node, {
      drag: (e, _dx, _dy, held) => { if (held) viewer.aim(plane, this.place(e)); },
      step: (n) => viewer.move(plane.fixed, viewer.at[plane.fixed] + n),
    });
    this.node.addEventListener("pointermove", (e) => {
      const place = this.place(e);
      viewer.tip.show(e, ...v.read(place).map((text, k) => h("div", {}, k ? text : h("b", {}, text))),
        h("div", { class: "muted" }, `[${place.map((c, a) => Math.round(v.mm(a, c))).join(", ")}] mm`));
    });
    this.node.onpointerleave = () => viewer.tip.hide();
  }

  // Dónde cae un punto (mm) en el dibujo.
  screen(p) {
    const { across, up, down } = this.plane, v = this.viewer.volume;
    const b = (p[up] - v.origin[up]) * this.scale;
    return [this.left + (p[across] - v.origin[across]) * this.scale, down ? this.top + b : this.height - this.top - b];
  }

  // Celda que hay bajo el ratón.
  place(e) {
    const { across, up, down } = this.plane, v = this.viewer.volume, r = this.node.getBoundingClientRect(), out = [...this.viewer.at];
    const b = (e.clientY - r.top - this.top) / this.scale;
    out[across] = v.cell(across, v.origin[across] + (e.clientX - r.left - this.left) / this.scale);
    out[up] = v.cell(up, v.origin[up] + (down ? b : v.size[up] * v.dx - b));
    return out;
  }

  draw() {
    const { fixed, across, up, down, name } = this.plane, { volume: v, at, data } = this.viewer, g = this.g;
    if (this.shown !== at[fixed]) { this.cut = v.slice(this.plane, at[fixed]); this.shown = at[fixed]; }
    this.slider.value = at[fixed];
    g.fillStyle = `rgb(${AIR})`;
    g.fillRect(0, 0, this.width, this.height);
    g.imageSmoothingEnabled = false;
    const [nz, nx] = this.cut.shape, side = v.dx * this.scale;
    g.drawImage(this.cut.image, this.left, this.top, nx * side, nz * side);
    for (const { path, color } of this.cut.rings) {
      if (!path) continue;
      g.save();
      g.translate(this.left, this.top);
      g.scale(side, side);
      g.strokeStyle = color;
      g.lineWidth = 1.75 / side;
      g.stroke(path);
      g.restore();
    }
    for (const beam of data.beams) strokes(g, beam.lines.map((line) => line.map((p) => this.screen(p))), beam.color);
    const [cx, cy] = this.screen(at.map((c, a) => v.mm(a, c)));
    g.globalAlpha = 0.8;
    for (const [axis, box] of [[across, [cx - 0.5, 0, 1, this.height]], [up, [0, cy - 0.5, this.width, 1]]]) {
      g.fillStyle = CROSS[axis];
      g.fillRect(...box);
    }
    g.globalAlpha = 1;
    const sides = AXES.map((a) => data.sides?.[a] ?? [`−${a}`, `+${a}`]), middle = this.height / 2 - 8;
    const where = `${AXES[fixed]} = ${Math.round(v.mm(fixed, at[fixed]))} mm`, title = `${name}  ${where}`;
    const free = this.width - 24 - g.measureText(sides[up][down ? 0 : 1]).width;  // en un panel estrecho sobra el nombre
    lettering(g, g.measureText(title).width < free ? title : where, 7, 15);
    lettering(g, sides[across][0], 7, middle);
    lettering(g, sides[across][1], this.width - 7, middle, "right");
    lettering(g, sides[up][down ? 0 : 1], this.width - 7, 15, "right");
    lettering(g, sides[up][down ? 1 : 0], this.width - 7, this.height - 8, "right");
  }
}

class Solid {
  constructor(viewer, width, height) {
    Object.assign(this, { viewer, width, height, moving: false });
    [this.node, this.g] = canvas(width, height);
    this.node.style.cursor = "grab";
    this.node.setAttribute("aria-label", "El volumen en tres dimensiones. Se gira arrastrando.");
    const state = viewer.state;
    gestures(this.node, {
      drag: (_e, dx, dy, held) => {
        state.turn -= 0.01 * dx;
        state.tilt = clamp(state.tilt + 0.01 * dy, -1.5, 1.5);
        this.moving = held;
        this.later();
      },
      step: (n) => { state.zoom = clamp(state.zoom * 1.15 ** n, 0.5, 8); this.later(); },
      reset: () => { Object.assign(state, START); this.later(); },
    });
    const v = viewer.volume;
    const pick = (name) => h("option", { value: name, selected: name === state.layer }, name);
    this.box = h("div", { class: "pane" }, this.node, h("div", { class: "tools" },
      v.tissues ? h("select", { "aria-label": "Qué se ve en 3D", onchange: (e) => { state.layer = e.target.value; this.later(); } },
        Object.keys(LAYERS).map(pick)) : null,
      v.values ? h("label", { title: "Valor a partir del que se ve en 3D" }, "desde",
        h("input", { type: "range", min: 0.02, max: 0.98, step: 0.02, value: state.from,
          oninput: (e) => { state.from = Number(e.target.value); this.later(); } })) : null,
      h("label", { title: "Quita el trozo de delante hasta la cruz, para ver por dentro" },
        h("input", { type: "checkbox", checked: state.open, onchange: (e) => { state.open = e.target.checked; this.later(); } }), "abrir")));
  }

  // Un dibujo por fotograma como mucho.
  later() {
    if (this.waiting) return;
    this.waiting = requestAnimationFrame(() => { this.waiting = null; this.draw(); });
  }

  axes() {
    const { turn, tilt } = this.viewer.state, c = Math.cos(turn), s = Math.sin(turn), d = Math.cos(tilt), e = Math.sin(tilt);
    const out = { right: [0, c, s], up: [d, -s * e, c * e], forward: [-e, -s * d, c * d] };
    if (!this.viewer.data.probe) return out;
    // de pie: lo que en un cuerpo va de los pies a la cabeza va aquí del fondo a la sonda
    return Object.fromEntries(Object.entries(out).map(([k, [a, b, f]]) => [k, [b, -f, -a]]));
  }

  draw() {
    const { volume: v, state, at, data } = this.viewer, g = this.g, { width, height } = this;
    const scene = sceneFor(v);
    if (!scene) {
      g.fillStyle = `rgb(${AIR})`;
      g.fillRect(0, 0, width, height);
      lettering(g, "Sin WebGL2 sólo se ven los cortes", 10, 20);
      return;
    }
    const axes = this.axes(), dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    const half = v.size.map((n) => 0.5 * n * v.dx);
    // que quepa entero de frente, y al girarlo no cambie de tamaño
    const [tall, ...flank] = data.probe ? half.toReversed() : half;
    const scale = state.zoom * 0.94 * Math.min(0.5 * width / Math.hypot(...flank), 0.5 * height / tall);
    const density = window.devicePixelRatio || 1;
    const picture = scene.draw(v, {
      width: width * density, height: height * density, axes, reach: [0.5 * width / scale, 0.5 * height / scale],
      layer: state.layer, from: state.from, moving: this.moving,
      cut: state.open ? at.map((c, a) => v.mm(a, c) - v.center[a]) : null,
    });
    g.imageSmoothingEnabled = true;
    g.drawImage(picture, 0, 0, width, height);
    const flat = (p) => {
      const q = p.map((x, a) => x - v.center[a]);
      return [0.5 * width + dot(q, axes.right) * scale, 0.5 * height - dot(q, axes.up) * scale];
    };
    for (const beam of data.beams) strokes(g, beam.lines.map((line) => line.map(flat)), beam.color);
    AXES.forEach((name, a) => {
      const x = 26, y = height - 26, dx = 17 * axes.right[a], dy = -17 * axes.up[a];
      g.strokeStyle = CROSS[a];
      g.lineWidth = 2;
      g.beginPath(); g.moveTo(x, y); g.lineTo(x + dx, y + dy); g.stroke();
      lettering(g, name, x + 1.35 * dx, y + 1.35 * dy + 4, "center");
    });
  }
}

const START = { turn: 0.55, tilt: 0.2, zoom: 1 };

class Viewer {
  constructor(host, data, width) {
    this.data = data;
    this.volume = new Volume(data);
    const v = this.volume, key = [data.title, ...data.origin, ...data.shape].join("|"), first = data.at.map((mm, a) => v.cell(a, mm));
    const old = remembered.get(key);
    // si la escena apunta ahora a otro sitio, se va allí; si no, se queda donde estaba
    this.state = old ?? { ...START, layer: data.values ? "huesos" : "órganos", from: data.values && !data.tissues ? 0.9 : 0.3, open: false };
    if (!old || String(old.first) !== String(first)) Object.assign(this.state, { first, at: [...first] });
    remembered.set(key, this.state);
    const bar = v.values ? BAR : 0;
    const whole = Math.min(0.92 * (width - bar), 0.76 * window.innerHeight);
    const wide = Math.floor((width - bar - GAP) / 2), tall = Math.floor((whole - GAP) / 2) - SLIDER;
    const grid = h("div", { class: "volume" });
    host.append(h("div", { class: "volume-row" }, grid, bar ? this.scale(2 * (tall + SLIDER) + GAP) : null));
    this.tip = new Tip(host);
    this.slices = (data.probe ? PROBE_PLANES : PLANES).map((plane) => new Slice(this, plane, wide, tall));
    this.solid = new Solid(this, wide, tall);
    grid.append(this.slices[0].box, this.solid.box, this.slices[1].box, this.slices[2].box);
    this.draw();
  }

  get at() { return this.state.at; }

  scale(height) {
    const v = this.volume, [node, g] = canvas(BAR - 8, height);
    colorbar(g, 4, 8, height - 40, v.table, v.vmin, v.vmax, v.label);
    return node;
  }

  move(axis, k) {
    this.at[axis] = clamp(k, 0, this.volume.size[axis] - 1);
    this.draw();
  }

  aim({ across, up }, place) {
    this.at[across] = place[across];
    this.at[up] = place[up];
    this.draw();
  }

  draw() {
    this.slices.forEach((s) => s.draw());
    if (this.state.open || !this.solid.drawn) { this.solid.drawn = true; this.solid.later(); }
  }
}

export function drawVolume(host, data, width) {
  const { volume } = new Viewer(host, data, width);
  const rings = [...data.masks, ...data.beams.map((b) => ({ label: b.label, color: b.color }))];
  const seen = rings.filter((r, k) => rings.findIndex((o) => o.label === r.label) === k);
  host.append(ringLegend(seen) ?? "", volume.legend
    ? h("details", {}, h("summary", { class: "small muted" }, "Tejidos"), legend(volume.legend)) : "");
}
