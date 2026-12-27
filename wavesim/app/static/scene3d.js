// Dibujo de un volumen en tres dimensiones con la tarjeta gráfica (WebGL2): un rayo por píxel que atraviesa las celdas.
// Hay un solo lienzo para toda la página, porque los navegadores limitan cuántos puede haber; cada visor copia el suyo.

const VERTEX = `#version 300 es
in vec2 corner;
out vec2 screen;
void main() { screen = corner; gl_Position = vec4(corner, 0.0, 1.0); }`;

const FRAGMENT = `#version 300 es
precision highp float;
precision highp sampler3D;
uniform sampler3D scene;    // color por opacidad y opacidad de cada celda
uniform sampler3D values;   // mapa de valores, de 0 a 1
uniform sampler3D tissues;  // número de tejido, para la cara del corte
uniform sampler2D colors;   // fila 0: tejidos (opacidad 0 en el aire); fila 1: escala de los valores
uniform vec3 size, right, up, forward, cut;  // en mm y en el orden x, y, z; el origen es el centro
uniform vec2 reach;         // media ventana, en mm
uniform float cell, from, base, rest;  // rest: el cero de los mapas con signo
uniform bool hasTissues, hasValues, open;
in vec2 screen;
out vec4 color;

vec3 at(vec3 p) { return p / size + 0.5; }
float strength(float v) { return abs(v - rest) / (1.0 - rest); }
vec3 scale(float v) { return texture(colors, vec2((v * 255.0 + 0.5) / 256.0, 0.75)).rgb; }

// Hacia dónde crece la opacidad. Con ocho esquinas algo separadas no se notan los escalones de las celdas.
vec3 slope(vec3 p) {
  vec3 sum = vec3(0.0);
  for (int k = 0; k < 8; k += 1) {
    vec3 corner = vec3(k & 1, (k >> 1) & 1, k >> 2) * 2.0 - 1.0;
    sum += corner * texture(scene, at(p + 1.3 * cell * corner)).a;
  }
  return sum;
}

void main() {
  vec3 start = right * screen.x * reach.x + up * screen.y * reach.y;
  vec3 inverse = 1.0 / (forward + vec3(lessThan(abs(forward), vec3(1e-5))) * 1e-5);
  vec3 a = (-0.5 * size - start) * inverse, b = (0.5 * size - start) * inverse;
  vec3 near = min(a, b), far = max(a, b);
  float t = max(max(near.x, near.y), near.z), end = min(min(far.x, far.y), far.z);
  vec3 back = mix(vec3(0.075, 0.09, 0.11), vec3(0.03, 0.035, 0.045), 0.5 - 0.5 * screen.y);
  vec3 light = normalize(-forward + 0.5 * up - 0.35 * right);
  vec3 sum = vec3(0.0);
  float seen = 1.0, pace = 0.7 * cell;
  bool removed = false;
  t += pace * fract(sin(dot(gl_FragCoord.xy, vec2(12.9898, 78.233))) * 43758.5453);  // sin esto se ven capas
  for (int i = 0; i < 1600 && t < end && seen > 0.02; i += 1, t += pace) {
    vec3 p = start + forward * t;
    // el octante que mira hacia aquí se quita, para ver por dentro
    if (open && all(greaterThan((p - cut) * -sign(forward), vec3(0.0)))) { removed = true; continue; }
    if (removed) {
      removed = false;
      vec3 face = vec3(0.0);
      float solid = 1.0;
      if (hasTissues) {
        vec4 c = texelFetch(colors, ivec2(int(texture(tissues, at(p)).r * 255.0 + 0.5), 0), 0);
        face = c.rgb;
        solid = c.a;
      }
      if (hasValues) {
        float v = texture(values, at(p)).r;
        if (!hasTissues) { face = scale(v); solid = step(0.02, v); }
        else if (strength(v) > base) face = mix(face, scale(v), 0.65);
      }
      if (solid > 0.5) { sum += seen * face; seen = 0.0; break; }
    }
    vec4 s = texture(scene, at(p));
    if (s.a > 0.004) {
      vec3 n = slope(p);
      float steep = length(n);
      n = steep > 1e-4 ? -n / steep : -forward;
      float facing = abs(dot(n, forward));
      float alpha = s.a;
      if (alpha < 0.12) alpha *= 0.15 + 3.0 * pow(1.0 - facing, 3.0);  // lo casi transparente, sólo de canto
      alpha = 1.0 - pow(1.0 - min(alpha, 0.995), pace / cell);
      float glow = 0.38 + 0.62 * max(dot(n, light), 0.0);
      float shine = 0.18 * pow(max(dot(reflect(-light, n), -forward), 0.0), 24.0) * step(0.5, s.a);
      sum += seen * alpha * (s.rgb / s.a * glow + shine);
      seen *= 1.0 - alpha;
    }
    if (hasValues && hasTissues) {
      float v = texture(values, at(p)).r;
      float much = min(strength(v), 1.0);
      if (much > from) {
        float alpha = 1.0 - pow(1.0 - 0.05 - 0.3 * (much - from) / (1.001 - from), pace / cell);
        sum += seen * alpha * scale(v);
        seen *= 1.0 - alpha;
      }
    }
  }
  color = vec4(sum + seen * back, 1.0);
}`;

// Opacidad de cada capa de tejidos según lo que se quiera ver.
export const LAYERS = {
  piel: { piel: 1, blando: 1, organo: 1, hueso: 1 },
  "órganos": { piel: 0.03, blando: 0, organo: 0.32, hueso: 0.9 },
  huesos: { piel: 0.03, blando: 0, organo: 0, hueso: 0.95 },
};
const KEPT = 3;  // volúmenes que se quedan en la memoria de la tarjeta
const GOAL = { moving: 40, still: 900 };  // milisegundos por dibujo

const packed = ([r, g, b], a) => ((Math.round(255 * a) << 24) | (Math.round(b * a) << 16) | (Math.round(g * a) << 8) | Math.round(r * a)) >>> 0;
export const rgb = (hex) => [1, 3, 5].map((k) => parseInt(hex.slice(k, k + 2), 16));

class Scene {
  constructor(gl) {
    this.gl = gl;
    this.volumes = new Map();
    this.cost = 0;  // milisegundos por píxel
    const program = gl.createProgram();
    for (const [type, source] of [[gl.VERTEX_SHADER, VERTEX], [gl.FRAGMENT_SHADER, FRAGMENT]]) {
      const shader = gl.createShader(type);
      gl.shaderSource(shader, source);
      gl.compileShader(shader);
      gl.attachShader(program, shader);
    }
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(program));
    gl.useProgram(program);
    gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(gl.getAttribLocation(program, "corner"), 2, gl.FLOAT, false, 0, 0);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    this.uniform = (name) => gl.getUniformLocation(program, name);
    ["scene", "values", "tissues", "colors"].forEach((name, k) => gl.uniform1i(this.uniform(name), k));
  }

  texture(unit, target, linear) {
    const gl = this.gl, texture = gl.createTexture(), filter = linear ? gl.LINEAR : gl.NEAREST;
    gl.activeTexture(gl.TEXTURE0 + unit);
    gl.bindTexture(target, texture);
    gl.texParameteri(target, gl.TEXTURE_MIN_FILTER, filter);
    gl.texParameteri(target, gl.TEXTURE_MAG_FILTER, filter);
    for (const side of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T, gl.TEXTURE_WRAP_R]) gl.texParameteri(target, side, gl.CLAMP_TO_EDGE);
    return texture;
  }

  volume(unit, [nz, ny, nx], data, format, kind) {
    this.gl.texImage3D(this.gl.TEXTURE_3D, 0, format, nx, ny, nz, 0, kind, this.gl.UNSIGNED_BYTE, data);
  }

  // Color y opacidad de cada celda. Con tejidos, los de su capa; sin ellos, lo que pase de `from`.
  cells(v, layer, from) {
    const out = new Uint32Array(v.shape[0] * v.shape[1] * v.shape[2]), bytes = new Uint8Array(out.buffer);
    if (v.tissues) {
      const table = v.legend.map((t) => packed(rgb(t.color), LAYERS[layer][t.layer] ?? 0));
      for (let k = 0; k < out.length; k += 1) out[k] = table[v.tissues[k]];
    } else {
      const table = Array.from({ length: 256 }, (_, k) => packed([232, 224, 208], Math.min(Math.max((k / 255 - from) * 12, 0), 1)));
      for (let k = 0; k < out.length; k += 1) out[k] = table[v.values[k] >> 8];
    }
    for (const m of v.masks) {
      const color = packed(rgb(m.color), 0.75);
      for (let k = 0; k < out.length; k += 1) if (m.mask[k]) out[k] = color;
    }
    return bytes;
  }

  load(v, layer, from) {
    const gl = this.gl, look = v.tissues ? layer : from;
    let kept = this.volumes.get(v);
    if (!kept) {
      kept = { textures: [] };
      const blank = new Uint8Array(1), none = [1, 1, 1];
      kept.textures.push(this.texture(0, gl.TEXTURE_3D, true), this.texture(1, gl.TEXTURE_3D, true));
      const fine = v.values && Uint8Array.from(v.values, (x) => x >> 8);
      this.volume(1, fine ? v.shape : none, fine ?? blank, gl.R8, gl.RED);
      kept.textures.push(this.texture(2, gl.TEXTURE_3D, false));
      this.volume(2, v.tissues ? v.shape : none, v.tissues ?? blank, gl.R8, gl.RED);
      kept.textures.push(this.texture(3, gl.TEXTURE_2D, false));
      const colors = new Uint8Array(2 * 256 * 4).fill(255);
      (v.legend ?? []).forEach((t, k) => colors.set([...rgb(t.color), t.layer === "aire" ? 0 : 255], 4 * k));
      for (let k = 0; v.table && k < 256; k += 1) colors.set(v.table.subarray(3 * k, 3 * k + 3), 4 * (256 + k));
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, 256, 2, 0, gl.RGBA, gl.UNSIGNED_BYTE, colors);
    }
    kept.textures.forEach((texture, unit) => {
      gl.activeTexture(gl.TEXTURE0 + unit);
      gl.bindTexture(unit === 3 ? gl.TEXTURE_2D : gl.TEXTURE_3D, texture);
    });
    if (kept.look !== look) {
      gl.activeTexture(gl.TEXTURE0);
      this.volume(0, v.shape, this.cells(v, layer, from), gl.RGBA8, gl.RGBA);
      kept.look = look;
    }
    this.volumes.delete(v);
    this.volumes.set(v, kept);  // el último usado, al final
    for (const [old, { textures }] of [...this.volumes].slice(0, -KEPT)) {
      textures.forEach((t) => gl.deleteTexture(t));
      this.volumes.delete(old);
    }
  }

  // Dibuja y devuelve el lienzo. `moving`: con menos detalle, para que siga al ratón.
  draw(v, { width, height, axes, reach, layer, from, cut, moving }) {
    const gl = this.gl, node = gl.canvas, goal = moving ? GOAL.moving : GOAL.still;
    const detail = Math.min(1, Math.max(0.2, Math.sqrt(goal / (this.cost * width * height || 1e-9))));
    node.width = Math.max(Math.round(width * detail), 1);
    node.height = Math.max(Math.round(height * detail), 1);
    this.load(v, layer, from);
    gl.viewport(0, 0, node.width, node.height);
    const [nz, ny, nx] = v.shape;
    gl.uniform3f(this.uniform("size"), nx * v.dx, ny * v.dx, nz * v.dx);
    for (const name of ["right", "up", "forward"]) gl.uniform3f(this.uniform(name), ...axes[name]);
    gl.uniform3f(this.uniform("cut"), ...(cut ?? [0, 0, 0]));
    gl.uniform2f(this.uniform("reach"), ...reach);
    gl.uniform1f(this.uniform("cell"), v.dx);
    gl.uniform1f(this.uniform("from"), from);
    gl.uniform1f(this.uniform("base"), v.floor ?? 0);
    gl.uniform1f(this.uniform("rest"), v.rest ?? 0);
    gl.uniform1i(this.uniform("hasTissues"), v.tissues ? 1 : 0);
    gl.uniform1i(this.uniform("hasValues"), v.values ? 1 : 0);
    gl.uniform1i(this.uniform("open"), cut ? 1 : 0);
    const start = performance.now();
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array(4));  // espera a que acabe, para medirlo
    this.cost = (performance.now() - start) / (node.width * node.height);
    return node;
  }
}

let shared;

// La escena común, o null si el navegador no puede con este volumen.
export function sceneFor(v) {
  if (shared === undefined) {
    const gl = document.createElement("canvas").getContext("webgl2", { antialias: false });
    try { shared = gl ? new Scene(gl) : null; } catch { shared = null; }
    gl?.canvas.addEventListener("webglcontextlost", () => { shared = undefined; });
  }
  return shared && Math.max(...v.shape) <= shared.gl.getParameter(shared.gl.MAX_3D_TEXTURE_SIZE) ? shared : null;
}
