// wavesim · aplicación de navegador: visor 3D del cuerpo, sonda, estudio y resultados.
// Sin herramientas de compilación: módulos ES y three.js r160 vendorizado (importmap en index.html).
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/OrbitControls.js';
import { TransformControls } from 'three/addons/TransformControls.js';

const $ = (sel) => document.querySelector(sel);
const GROUP_LABELS = { piel: 'Piel', musculo: 'Músculo', hueso: 'Hueso', organo: 'Órganos', diente: 'Dientes', ojo: 'Ojos',
  nervio: 'Nervios', tendon: 'Tendones', vaso: 'Vasos', cerebro: 'Cerebro', corazon: 'Corazón', cartilago: 'Cartílago',
  pulmon: 'Pulmones', via_aerea: 'Vía aérea' };
const GROUP_DEFAULT = { piel: [true, 0.45], musculo: [false, 0.6], hueso: [true, 1.0], organo: [true, 0.85] };

const state = {
  body: null, regions: [], bones: [], modalities: [], fractureKinds: [],
  meshesByGroup: {}, meshByName: {}, skinMeshes: [], boneMeshes: [],
  mode: 'probe', probe: null, modality: null, params: {}, fractures: [], pendingBone: null,
  job: null, estimateSeq: 0, lastPlan: null,
};

// ---------------------------------------------------------------- escena
const view = $('#view');
const renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
renderer.setPixelRatio(window.devicePixelRatio);
view.appendChild(renderer.domElement);
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x0b1220);
const camera = new THREE.PerspectiveCamera(40, 1, 0.01, 20);
camera.up.set(0, 0, 1); // coordenadas del cuerpo: +z arriba
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
scene.add(new THREE.HemisphereLight(0xffffff, 0x334155, 1.4));
const sun = new THREE.DirectionalLight(0xffffff, 1.6);
sun.position.set(1, 2, 3);
scene.add(sun);
const grid = new THREE.GridHelper(2, 20, 0x334155, 0x1f2937);
grid.rotation.x = Math.PI / 2;
scene.add(grid);
// El marco del cuerpo (x = izquierda del sujeto, y = anterior, z = arriba) es levógiro y three.js es dextrógiro:
// dibujado tal cual, el cuerpo saldría en espejo (la izquierda del sujeto a la izquierda de la pantalla visto de
// frente). Todo lo que está en coordenadas del cuerpo cuelga de `world`, que invierte x al dibujar; la cámara y los
// controles trabajan en coordenadas de pantalla (`W` pasa de unas a otras, es su propia inversa).
const world = new THREE.Group();
world.scale.x = -1;
scene.add(world);
const W = (v) => new THREE.Vector3(-v.x, v.y, v.z);
const WQ = (q) => new THREE.Quaternion(q.x, -q.y, -q.z, q.w); // M R M con M = diag(-1, 1, 1)
const bodyGroup = new THREE.Group();
const previewGroup = new THREE.Group();
const resultGroup = new THREE.Group();
const fractureGroup = new THREE.Group();
world.add(bodyGroup, previewGroup, resultGroup, fractureGroup);

// El manipulador de giro trabaja sobre un apoderado en coordenadas de pantalla (con un padre en espejo se
// descompondría mal); se sincroniza con la sonda, que está en coordenadas del cuerpo.
const probeProxy = new THREE.Object3D();
scene.add(probeProxy);
const transform = new TransformControls(camera, renderer.domElement);
transform.setMode('rotate');
transform.setSpace('local');
transform.size = 0.8;
transform.addEventListener('dragging-changed', (e) => { controls.enabled = !e.value; });
scene.add(transform);

function resize() {
  const w = view.clientWidth, h = view.clientHeight;
  renderer.setSize(w, h, false);
  camera.aspect = w / Math.max(h, 1);
  camera.updateProjectionMatrix();
}
window.addEventListener('resize', resize);
function animate() {
  requestAnimationFrame(animate);
  controls.update();
  renderer.render(scene, camera);
}

// ---------------------------------------------------------------- utilidades
async function api(path, body) {
  const opt = body === undefined ? {} : { method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body) };
  const r = await fetch(path, opt);
  const data = await r.json().catch(() => ({}));
  if (!r.ok && r.status !== 413) throw new Error(data.error || `HTTP ${r.status}`);
  data._status = r.status;
  return data;
}
function b64ToArray(b64, Type) {
  const bin = atob(b64);
  const buf = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) buf[i] = bin.charCodeAt(i);
  return new Type(buf.buffer);
}
const v3 = (a) => new THREE.Vector3(a[0], a[1], a[2]);
const fmtTime = (s) => s < 60 ? `${s.toFixed(s < 10 ? 1 : 0)} s` : s < 3600 ? `${(s / 60).toFixed(1)} min` : `${(s / 3600).toFixed(1)} h`;
const fmtBytes = (b) => b < 1e6 ? `${(b / 1e3).toFixed(0)} kB` : b < 1e9 ? `${(b / 1e6).toFixed(0)} MB` : `${(b / 1e9).toFixed(2)} GB`;
function bindOutput(input, fmt = (v) => v) {
  const out = input.parentElement.querySelector('output');
  const upd = () => { if (out) out.textContent = fmt(input.value); };
  input.addEventListener('input', upd);
  upd();
  return upd;
}

// ---------------------------------------------------------------- cuerpo
function buildBody(data) {
  state.body = data;
  if (data.warning) { const w = $('#body-warning'); w.textContent = data.warning; w.hidden = false; }
  for (const m of data.meshes) {
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(b64ToArray(m.vertices, Float32Array), 3));
    geo.setIndex(new THREE.BufferAttribute(b64ToArray(m.faces, Uint32Array), 1));
    geo.computeVertexNormals();
    const [vis, op] = GROUP_DEFAULT[m.group] || [true, 1];
    const mat = new THREE.MeshStandardMaterial({ color: m.color, roughness: 0.7, metalness: 0.0,
      transparent: op < 1, opacity: op, side: THREE.DoubleSide, depthWrite: op >= 1 });
    const mesh = new THREE.Mesh(geo, mat);
    mesh.name = m.name;
    mesh.userData = { group: m.group, tissue: m.tissue, label: m.label };
    mesh.visible = vis;
    mesh.renderOrder = m.group === 'piel' ? 2 : m.group === 'musculo' ? 1 : 0;
    bodyGroup.add(mesh);
    (state.meshesByGroup[m.group] ||= []).push(mesh);
    state.meshByName[m.name] = mesh;
    if (m.group === 'piel') state.skinMeshes.push(mesh);
  }
  state.boneMeshes = state.bones.map((b) => state.meshByName[b.mesh]).filter(Boolean);
  const layers = $('#layers');
  for (const g of Object.keys(state.meshesByGroup)) {
    const [vis, op] = GROUP_DEFAULT[g] || [true, 1];
    const row = document.createElement('div');
    row.className = 'layer';
    row.innerHTML = `<label><input type="checkbox" ${vis ? 'checked' : ''} data-group="${g}"> ${GROUP_LABELS[g] || g}</label>
      <input type="range" min="0.05" max="1" step="0.05" value="${op}" data-group="${g}" aria-label="Opacidad ${g}">`;
    layers.appendChild(row);
    row.querySelector('input[type=checkbox]').addEventListener('change', (e) => setLayer(g, e.target.checked));
    row.querySelector('input[type=range]').addEventListener('input', (e) => setOpacity(g, +e.target.value));
  }
}
function setLayer(group, visible) { for (const m of state.meshesByGroup[group] || []) m.visible = visible; }
function setOpacity(group, op) {
  for (const m of state.meshesByGroup[group] || []) {
    m.material.opacity = op; m.material.transparent = op < 1; m.material.depthWrite = op >= 1;
    m.material.needsUpdate = true;
  }
}
function frameBox(lo, hi, dir = [0, 1, 0.25]) {
  const c = W(v3(lo).add(v3(hi)).multiplyScalar(0.5));
  const size = v3(hi).sub(v3(lo));
  const r = Math.max(size.x, size.y, size.z) * 0.5;
  const dist = r / Math.tan(THREE.MathUtils.degToRad(camera.fov / 2)) * 1.15 + r;
  controls.target.copy(c);
  camera.position.copy(c).add(W(new THREE.Vector3(...dir)).normalize().multiplyScalar(dist));
  camera.near = dist / 100; camera.far = dist * 20;
  camera.updateProjectionMatrix();
}
function setupRegions() {
  const sel = $('#region');
  for (const r of state.regions) sel.add(new Option(r.label, r.id));
  sel.value = 'cuerpo_entero';
  sel.addEventListener('change', () => {
    const r = state.regions.find((x) => x.id === sel.value);
    if (r) frameBox(r.min, r.max);
  });
}

// ---------------------------------------------------------------- sonda
const probe = new THREE.Group();
{
  const body = new THREE.Mesh(new THREE.BoxGeometry(0.03, 0.012, 0.04),
    new THREE.MeshStandardMaterial({ color: 0x38bdf8, roughness: 0.4 }));
  body.position.z = -0.02; // la cara de la sonda está en z = 0 y el haz va hacia +z
  const face = new THREE.Mesh(new THREE.BoxGeometry(0.03, 0.012, 0.002),
    new THREE.MeshStandardMaterial({ color: 0x0c4a6e }));
  face.position.z = -0.001;
  const arrow = new THREE.ArrowHelper(new THREE.Vector3(0, 0, 1), new THREE.Vector3(), 0.03, 0xfacc15, 0.008, 0.005);
  probe.add(body, face, arrow);
  probe.visible = false;
  world.add(probe);
}
const raycaster = new THREE.Raycaster();
function pick(event, meshes) {
  const r = renderer.domElement.getBoundingClientRect();
  const ndc = new THREE.Vector2(((event.clientX - r.left) / r.width) * 2 - 1, -((event.clientY - r.top) / r.height) * 2 + 1);
  raycaster.setFromCamera(ndc, camera);
  return raycaster.intersectObjects(meshes, false)[0] || null;
}
function nearestBoneDir(p) {
  let best = null, bd = Infinity;
  for (const b of state.bones) {
    const a = v3(b.start), e = v3(b.end), d = e.clone().sub(a);
    const t = THREE.MathUtils.clamp(p.clone().sub(a).dot(d) / d.lengthSq(), 0, 1);
    const dist = a.clone().addScaledVector(d, t).distanceTo(p);
    if (dist < bd) { bd = dist; best = d.normalize(); }
  }
  return bd < 0.12 ? best : null;
}
function placeProbe(point, normal) {
  const n = normal.clone().normalize();
  const beam = n.clone().negate();
  let ref = nearestBoneDir(point) || new THREE.Vector3(0, 0, 1);
  let x = ref.clone().addScaledVector(beam, -ref.dot(beam));
  if (x.lengthSq() < 1e-6) x = new THREE.Vector3(1, 0, 0).addScaledVector(beam, -beam.x);
  x.normalize();
  const y = beam.clone().cross(x);
  const base = new THREE.Matrix4().makeBasis(x, y, beam);
  state.probe = { point: point.clone(), normal: n, base: new THREE.Quaternion().setFromRotationMatrix(base) };
  probe.visible = true;
  updateProbe();
}
function updateProbe(fromTransform = false) {
  const st = state.probe;
  if (!st) return;
  const a = THREE.MathUtils.degToRad(+$('#tilt-a').value);
  const b = THREE.MathUtils.degToRad(+$('#tilt-b').value);
  const c = THREE.MathUtils.degToRad(+$('#roll').value);
  if (!fromTransform) {
    const rel = new THREE.Quaternion().setFromEuler(new THREE.Euler(a, b, c, 'ZXY'));
    probe.quaternion.copy(st.base).multiply(rel);
  }
  const beam = new THREE.Vector3(0, 0, 1).applyQuaternion(probe.quaternion);
  const d = +$('#distance').value / 1000;
  probe.position.copy(st.point).addScaledVector(beam, -d);
  probeProxy.position.copy(W(probe.position));
  probeProxy.quaternion.copy(WQ(probe.quaternion));
  const p = st.point;
  $('#probe-info').textContent = `Piel en (${p.x.toFixed(3)}, ${p.y.toFixed(3)}, ${p.z.toFixed(3)}) m · haz (${beam.x.toFixed(2)}, ${beam.y.toFixed(2)}, ${beam.z.toFixed(2)})`;
  $('#simulate').disabled = false;
  scheduleEstimate();
}
transform.addEventListener('objectChange', () => {
  probe.quaternion.copy(WQ(probeProxy.quaternion));
  // Giro con el manipulador: se expresa en el marco de la superficie y se llevan los ángulos a los deslizadores
  const rel = state.probe.base.clone().invert().multiply(probe.quaternion);
  const e = new THREE.Euler().setFromQuaternion(rel, 'ZXY');
  const deg = THREE.MathUtils.radToDeg;
  $('#tilt-a').value = deg(e.x).toFixed(0); $('#tilt-b').value = deg(e.y).toFixed(0); $('#roll').value = deg(e.z).toFixed(0);
  for (const id of ['#tilt-a', '#tilt-b', '#roll']) $(id).dispatchEvent(new Event('input'));
  updateProbe(true);
});
function poseJSON() {
  const st = state.probe;
  const q = probe.quaternion;
  const beam = new THREE.Vector3(0, 0, 1).applyQuaternion(q);
  const xa = new THREE.Vector3(1, 0, 0).applyQuaternion(q);
  const r = (v) => [v.x, v.y, v.z].map((t) => +t.toFixed(6));
  return { skin_point: r(st.point), beam: r(beam), x_axis: r(xa), distance: +$('#distance').value / 1000,
    position: r(probe.position) };
}

// ---------------------------------------------------------------- clics en la escena
let downAt = null;
renderer.domElement.addEventListener('pointerdown', (e) => { downAt = [e.clientX, e.clientY]; });
renderer.domElement.addEventListener('pointerup', (e) => {
  if (!downAt || Math.hypot(e.clientX - downAt[0], e.clientY - downAt[1]) > 4 || transform.dragging) return;
  if (state.mode === 'fracture') {
    const hit = pick(e, state.boneMeshes);
    if (hit) selectBone(state.bones.find((b) => b.mesh === hit.object.name), W(hit.point));
    return;
  }
  if (state.mode !== 'probe') return;
  const targets = state.skinMeshes.filter((m) => m.visible);
  const hit = pick(e, targets.length ? targets : bodyGroup.children.filter((m) => m.visible));
  if (!hit) return;
  const n = hit.face.normal.clone().transformDirection(hit.object.matrixWorld);
  if (n.dot(raycaster.ray.direction) > 0) n.negate(); // la normal hacia la cámara = hacia fuera
  placeProbe(W(hit.point), W(n)); // de pantalla a coordenadas del cuerpo
});
function setMode(m) {
  state.mode = m;
  for (const [id, k] of [['#mode-probe', 'probe'], ['#mode-fracture', 'fracture'], ['#mode-rotate', 'rotate']])
    $(id).classList.toggle('active', k === m);
  if (m === 'rotate' && state.probe) transform.attach(probeProxy); else transform.detach();
  $('#hint').textContent = { probe: 'Clic en la piel para colocar la sonda · arrastrar para girar · rueda para zoom',
    fracture: 'Clic en un hueso para colocar una fractura', rotate: 'Arrastra los anillos para girar la sonda' }[m];
}
$('#mode-probe').onclick = () => setMode('probe');
$('#mode-fracture').onclick = () => setMode('fracture');
$('#mode-rotate').onclick = () => setMode('rotate');

// ---------------------------------------------------------------- estudio
function setupModalities() {
  const sel = $('#modality');
  for (const m of state.modalities) sel.add(new Option(m.label, m.key));
  sel.addEventListener('change', () => selectModality(sel.value));
  selectModality(state.modalities[0].key);
}
function selectModality(key) {
  const m = state.modalities.find((x) => x.key === key);
  state.modality = m;
  $('#modality').value = key;
  $('#modality-desc').textContent = m.description;
  const form = $('#params');
  form.innerHTML = '';
  state.params = {};
  for (const p of m.params) {
    const lab = document.createElement('label');
    lab.title = p.help || '';
    if (p.type === 'select') {
      lab.innerHTML = `${p.label} <select name="${p.key}"></select>`;
      const s = lab.querySelector('select');
      for (const o of p.options) s.add(new Option(o.label, o.value));
      s.value = p.default;
      s.addEventListener('change', () => { state.params[p.key] = s.value; scheduleEstimate(); });
      state.params[p.key] = p.default;
    } else if (p.type === 'bool') {
      lab.innerHTML = `<input type="checkbox" name="${p.key}" ${p.default ? 'checked' : ''}> ${p.label}`;
      const c = lab.querySelector('input');
      c.addEventListener('change', () => { state.params[p.key] = c.checked; scheduleEstimate(); });
      state.params[p.key] = p.default;
    } else {
      // Deslizador (logarítmico si el rango abarca décadas) con el valor y la unidad
      const toVal = (u) => p.log ? p.min * Math.pow(p.max / p.min, u) : +u;
      const toPos = (v) => p.log ? Math.log(v / p.min) / Math.log(p.max / p.min) : v;
      const [mn, mx, st] = p.log ? [0, 1, 0.001] : [p.min, p.max, p.step || 'any'];
      lab.innerHTML = `${p.label} <input type="range" name="${p.key}" min="${mn}" max="${mx}" step="${st}"><output></output> ${p.unit}`;
      const inp = lab.querySelector('input');
      inp.value = toPos(p.default);
      const round = (v) => {
        if (p.integer) return Math.round(v);
        const s = p.step || 0.01;
        return +(Math.round(v / s) * s).toFixed(4);
      };
      inp.dataset.log = p.log ? '1' : '';
      inp._toVal = (u) => round(toVal(u));
      inp._toPos = toPos;
      bindOutput(inp, (u) => round(toVal(u)));
      inp.addEventListener('input', () => { state.params[p.key] = round(toVal(inp.value)); scheduleEstimate(); });
      state.params[p.key] = p.default;
    }
    form.appendChild(lab);
  }
  const d = m.distance;
  const dl = $('#distance-label'), di = $('#distance');
  dl.hidden = d.max <= d.min;
  $('#distance-name').textContent = d.label || 'Distancia a la piel';
  di.min = d.min; di.max = d.max; di.step = d.max > 200 ? 10 : 1; di.value = d.default;
  di.dispatchEvent(new Event('input'));
  updateProbe();
  scheduleEstimate();
}
function setParam(key, value) {
  const el = $(`#params [name="${key}"]`);
  if (!el) throw new Error(`Parámetro desconocido ${key}`);
  if (el.type === 'range') el.value = el._toPos(value);
  else if (el.type === 'checkbox') el.checked = !!value;
  else el.value = value;
  el.dispatchEvent(new Event(el.tagName === 'SELECT' || el.type === 'checkbox' ? 'change' : 'input'));
}

let estimateTimer = null;
function scheduleEstimate() {
  clearTimeout(estimateTimer);
  estimateTimer = setTimeout(estimate, 300);
}
function request() {
  return { modality: state.modality.key, params: state.params, pose: poseJSON(),
    fractures: state.fractures.map((f) => ({ bone: f.bone, kind: f.kind, position: f.position })) };
}
async function estimate() {
  if (!state.probe || !state.modality) return;
  const seq = ++state.estimateSeq;
  try {
    const plan = await api('/api/estimate', request());
    if (seq !== state.estimateSeq) return;
    state.lastPlan = plan;
    drawOverlays(previewGroup, plan.overlays, null);
    const lines = [`<b>Estimación:</b> ${fmtTime(plan.seconds)} · ${fmtBytes(plan.memory_bytes)} · ${plan.cells.toLocaleString('es')} celdas · dx = ${(plan.dx * 1e3).toFixed(3)} mm`];
    if (plan.warnings.length) lines.push(`<ul class="warning">${plan.warnings.map((w) => `<li>${w}</li>`).join('')}</ul>`);
    if (plan.suggestions.length) lines.push(`<ul>${plan.suggestions.map((w) => `<li>Sugerencia: ${w}</li>`).join('')}</ul>`);
    $('#estimate').innerHTML = lines.join('');
    $('#estimate').classList.toggle('error', !plan.fits);
    $('#simulate').disabled = !plan.fits || !!state.job;
  } catch (err) {
    if (seq === state.estimateSeq) $('#estimate').innerHTML = `<span class="error">${err.message}</span>`;
  }
}

// ---------------------------------------------------------------- capas 3D (previsualización y resultado)
function clearGroup(g) {
  for (const o of [...g.children]) {
    g.remove(o);
    o.traverse((c) => { c.geometry?.dispose(); if (c.material) { c.material.map?.dispose(); c.material.dispose(); } });
  }
}
function quad(corners) {
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(corners.flat(), 3));
  geo.setAttribute('uv', new THREE.Float32BufferAttribute([0, 1, 1, 1, 1, 0, 0, 0], 2)); // TL, TR, BR, BL
  geo.setIndex([0, 3, 2, 0, 2, 1]);
  geo.computeVertexNormals();
  return geo;
}
function drawOverlays(group, overlays, images) {
  clearGroup(group);
  const loader = new THREE.TextureLoader();
  for (const ov of overlays || []) {
    if (ov.hidden) continue;
    if (ov.type === 'plane') {
      const mat = new THREE.MeshBasicMaterial({ side: THREE.DoubleSide, transparent: true,
        opacity: ov.opacity ?? 0.3, depthWrite: false, depthTest: ov.image == null, color: ov.image == null ? ov.color || '#38bdf8' : '#ffffff' });
      if (ov.image != null && images) {
        mat.map = loader.load(images[ov.image].url, () => { mat.needsUpdate = true; });
        mat.map.colorSpace = THREE.SRGBColorSpace;
        mat.map.magFilter = THREE.NearestFilter;
      }
      const m = new THREE.Mesh(quad(ov.corners), mat);
      m.renderOrder = ov.image == null ? 5 : 10; // las imágenes del resultado se ven a través del cuerpo
      group.add(m);
      const edge = new THREE.LineLoop(new THREE.BufferGeometry().setFromPoints(ov.corners.map(v3)),
        new THREE.LineBasicMaterial({ color: ov.color || '#38bdf8' }));
      group.add(edge);
    } else if (ov.type === 'lines') {
      const pts = ov.segments.flatMap((s) => [v3(s[0]), v3(s[1])]);
      group.add(new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints(pts),
        new THREE.LineBasicMaterial({ color: ov.color || '#facc15', transparent: true, opacity: 0.8 })));
    } else if (ov.type === 'box') {
      const c = ov.corners.map(v3), pts = [];
      for (let i = 0; i < 8; i++) for (const bit of [1, 2, 4]) if (!(i & bit)) pts.push(c[i], c[i | bit]);
      group.add(new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints(pts),
        new THREE.LineBasicMaterial({ color: ov.color || '#facc15' })));
    } else if (ov.type === 'points') {
      const geo = new THREE.SphereGeometry(0.003, 10, 8);
      const mat = new THREE.MeshBasicMaterial({ color: ov.color || '#facc15' });
      for (const p of ov.points) { const s = new THREE.Mesh(geo, mat); s.position.copy(v3(p)); group.add(s); }
    }
  }
}

// ---------------------------------------------------------------- simulación
async function simulate() {
  if (!state.probe) return;
  $('#simulate').disabled = true;
  try {
    const r = await api('/api/simulate', request());
    if (r._status === 413) { $('#estimate').innerHTML = `<span class="error">${r.error}</span>`; return; }
    state.job = r.job_id;
    $('#cancel').hidden = false;
    $('#progress').hidden = false;
    return await poll(r.job_id);
  } catch (err) {
    $('#result').innerHTML = `<span class="error">${err.message}</span>`;
  } finally {
    state.job = null;
    $('#cancel').hidden = true;
    $('#simulate').disabled = false;
  }
}
async function poll(id) {
  for (;;) {
    const s = await api(`/api/job/${id}`);
    $('#progress .bar div').style.width = `${(s.progress * 100).toFixed(0)}%`;
    $('#progress span').textContent = `${s.stage} · ${fmtTime(s.elapsed)} (estimado ${fmtTime(s.estimate)})`;
    if (s.status === 'done') { await showResult(id); return 'done'; }
    if (s.status === 'error') { $('#result').innerHTML = `<span class="error">${s.error}</span>`; return 'error'; }
    if (s.status === 'cancelled') { $('#progress span').textContent = 'Cancelado'; return 'cancelled'; }
    await new Promise((res) => setTimeout(res, 500));
  }
}
$('#simulate').onclick = simulate;
$('#cancel').onclick = () => { if (state.job) api(`/api/job/${state.job}/cancel`, {}); };

async function showResult(id) {
  const r = await api(`/api/result/${id}`);
  const box = $('#result');
  box.classList.remove('muted');
  box.innerHTML = `<p>${r.summary}</p>` + r.images.map((im) =>
    `<figure><img src="${im.url}" alt="${im.title}"><figcaption>${im.title}${im.colorbar ? ` · ${im.colorbar} [${im.range.map((v) => +v.toPrecision(3)).join(', ')}]` : ''}</figcaption></figure>`).join('')
    + `<table>${Object.entries(r.meta).map(([k, v]) => `<tr><td>${k}</td><td>${typeof v === 'number' ? +v.toPrecision(4) : JSON.stringify(v)}</td></tr>`).join('')}</table>`;
  for (const img of box.querySelectorAll('img')) img.onclick = () => { $('#lightbox img').src = img.src; $('#lightbox').hidden = false; };
  drawOverlays(resultGroup, r.overlays, r.images);
  clearGroup(previewGroup);
  state.lastResult = r;
  frameResult();
  document.body.dataset.result = id;
}
function frameResult() {
  // Encuadra la primera imagen situada en 3D, de frente y desde el lado de la cámara
  const ov = (state.lastResult?.overlays || []).find((o) => o.type === 'plane' && o.image != null);
  if (!ov) return;
  const c = ov.corners.map(v3);
  // Desde el lado en que la imagen se lee sin invertir: con TL, TR, BL en pantalla (dextrógira), el vector hacia
  // el observador es (BL - TL) x (TR - TL)
  const cw = c.map(W);
  const n = W(cw[3].clone().sub(cw[0]).cross(cw[1].clone().sub(cw[0])).normalize());
  const lo = c.reduce((a, p) => a.min(p), c[0].clone()), hi = c.reduce((a, p) => a.max(p), c[0].clone());
  const size = Math.max(c[0].distanceTo(c[1]), c[0].distanceTo(c[3]));
  const mid = lo.add(hi).multiplyScalar(0.5);
  const pad = new THREE.Vector3(size, size, size).multiplyScalar(2.2);
  frameBox(mid.clone().sub(pad).toArray(), mid.clone().add(pad).toArray(), n.toArray());
}
$('#frame-result').onclick = frameResult;
$('#lightbox').onclick = () => { $('#lightbox').hidden = true; };

// ---------------------------------------------------------------- fracturas
function selectBone(bone, point) {
  if (!bone) return;
  const a = v3(bone.start), d = v3(bone.end).sub(a);
  const t = point ? THREE.MathUtils.clamp(point.clone().sub(a).dot(d) / d.lengthSq(), 0, 1) : 0.5;
  state.pendingBone = bone;
  $('#fracture-form').hidden = false;
  $('#fracture-bone').textContent = `Hueso: ${bone.label} (${(bone.length * 1000).toFixed(0)} mm)`;
  const pos = $('#fracture-pos');
  pos.max = bone.length; pos.step = 0.001; pos.value = t * bone.length;
  pos.dispatchEvent(new Event('input'));
}
bindOutput($('#fracture-pos'), (v) => (v * 1000).toFixed(0));
$('#fracture-pos').addEventListener('input', () => drawFractures());
$('#fracture-add').onclick = () => {
  const b = state.pendingBone;
  if (!b) return;
  state.fractures = state.fractures.filter((f) => f.bone !== b.name); // una por hueso
  state.fractures.push({ bone: b.name, label: b.label, kind: $('#fracture-kind').value, position: +$('#fracture-pos').value });
  state.pendingBone = null;
  $('#fracture-form').hidden = true;
  renderFractures();
};
function renderFractures() {
  const ul = $('#fracture-list');
  ul.innerHTML = '';
  state.fractures.forEach((f, i) => {
    const li = document.createElement('li');
    li.textContent = `${f.label}: ${f.kind} a ${(f.position * 1000).toFixed(0)} mm del extremo proximal`;
    const del = document.createElement('button');
    del.textContent = '×'; del.title = 'Quitar';
    del.onclick = () => { state.fractures.splice(i, 1); renderFractures(); };
    li.appendChild(del);
    ul.appendChild(li);
  });
  drawFractures();
  scheduleEstimate();
}
function drawFractures() {
  clearGroup(fractureGroup);
  const items = [...state.fractures];
  if (state.pendingBone) items.push({ bone: state.pendingBone.name, position: +$('#fracture-pos').value, pending: true });
  for (const f of items) {
    const b = state.bones.find((x) => x.name === f.bone);
    if (!b) continue;
    const a = v3(b.start), d = v3(b.end).sub(a);
    const p = a.clone().addScaledVector(d, f.position / b.length);
    const ring = new THREE.Mesh(new THREE.CylinderGeometry(0.016, 0.016, 0.002, 24),
      new THREE.MeshBasicMaterial({ color: f.pending ? 0xfbbf24 : 0xef4444, transparent: true, opacity: 0.85 }));
    ring.position.copy(p);
    ring.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), d.normalize());
    fractureGroup.add(ring);
  }
}

// ---------------------------------------------------------------- arranque
async function init() {
  resize();
  animate();
  const [body, regions, bones, mods] = await Promise.all([api('/api/body'), api('/api/regions'), api('/api/bones'),
    api('/api/modalities')]);
  state.regions = regions; state.bones = bones; state.modalities = mods.modalities; state.fractureKinds = mods.fracture_kinds;
  buildBody(body);
  setupRegions();
  for (const k of state.fractureKinds) $('#fracture-kind').add(new Option(k, k));
  for (const id of ['#tilt-a', '#tilt-b', '#roll']) { bindOutput($(id)); $(id).addEventListener('input', () => updateProbe()); }
  bindOutput($('#distance'));
  $('#distance').addEventListener('input', () => updateProbe());
  setupModalities();
  frameBox(body.bounds[0], body.bounds[1]);
  document.body.dataset.ready = '1';
}

// API para pruebas automáticas y para la consola del navegador
window.wavesimApp = { state, placeProbe: (p, n) => placeProbe(v3(p), v3(n)), selectModality, setParam, simulate,
  estimate, setMode, selectBone: (name, pos) => { const b = state.bones.find((x) => x.name === name); selectBone(b);
    if (pos != null) { $('#fracture-pos').value = pos; $('#fracture-pos').dispatchEvent(new Event('input')); } },
  frameRegion: (id, dir) => {
    $('#region').value = id;
    const r = state.regions.find((x) => x.id === id);
    if (r) frameBox(r.min, r.max, dir);
  },
  setLayer, setOpacity,
  // Posición en píxeles del lienzo de un punto en coordenadas del cuerpo (para las pruebas de lateralidad)
  project: (p) => {
    const v = W(v3(p)).project(camera), r = renderer.domElement.getBoundingClientRect();
    return [r.left + (v.x + 1) / 2 * r.width, r.top + (1 - v.y) / 2 * r.height];
  } };

init().catch((err) => {
  document.body.dataset.error = err.message;
  $('#hint').textContent = `Error al cargar: ${err.message}`;
});
