// Prueba de extremo a extremo de la aplicación de navegador (python -m wavesim.app) con Playwright.
//
// Uso (desde la raíz del repositorio; Node con el paquete `playwright` y Chromium instalados):
//
//     node benchmarks/app_e2e.js            # capturas en docs/img/app_*.png (~3-6 min)
//     node benchmarks/app_e2e.js --body atlas --todas   # atlas real y las 8 modalidades: app_atlas_*.png
//
// Arranca el servidor con el cuerpo paramétrico (o `--body atlas`), abre la app en Chromium, encuadra la pierna derecha,
// coloca la sonda con un clic en la piel, lanza una ecografía y una radiografía (con una fractura de
// tibia puesta desde el panel) y guarda las capturas. Falla (código 1) si algún paso no termina.
const { chromium } = require('playwright');
const { spawn } = require('child_process');
const path = require('path');

const ROOT = path.resolve(__dirname, '..');
const OUT = path.join(ROOT, 'docs', 'img');
const arg = (k, d) => { const i = process.argv.indexOf(k); return i < 0 ? d : (process.argv[i + 1] || true); };
const BODY = arg('--body', 'parametric');
const TODAS = process.argv.includes('--todas');
const PFX = BODY === 'atlas' ? 'app_atlas_' : 'app_';

function startServer() {
  return new Promise((resolve, reject) => {
    const env = { ...process.env, PYTHONPATH: ROOT, NUMBA_NUM_THREADS: process.env.NUMBA_NUM_THREADS || '2' };
    const proc = spawn('python', ['-m', 'wavesim.app', '--no-browser', '--port', '0', '--body', BODY],
      { cwd: ROOT, env });
    let buf = '';
    const timer = setTimeout(() => reject(new Error('El servidor no arrancó: ' + buf)), 60000);
    const onData = (d) => {
      buf += d.toString();
      const m = buf.match(/http:\/\/127\.0\.0\.1:\d+\//);
      if (m) { clearTimeout(timer); resolve({ proc, url: m[0] }); }
    };
    proc.stdout.on('data', onData);
    proc.stderr.on('data', onData);
    proc.on('exit', (c) => reject(new Error(`El servidor terminó (${c}): ${buf}`)));
  });
}

async function runStudy(page, label, timeoutMs) {
  const t0 = Date.now();
  await page.evaluate(() => { delete document.body.dataset.result; });
  await page.click('#simulate');
  await page.waitForFunction(() => document.body.dataset.result || document.querySelector('#result .error'),
    null, { timeout: timeoutMs, polling: 1000 });
  const err = await page.$('#result .error');
  if (err) throw new Error(`${label}: ${await err.textContent()}`);
  const s = ((Date.now() - t0) / 1000).toFixed(1);
  console.log(`${label}: ${s} s · ${await page.textContent('#result p')}`);
}

// Las demás modalidades, con parámetros pequeños, desde la misma sonda (tibia derecha, con la fractura puesta).
async function restoDeModalidades(page) {
  const casos = [
    ['ecografia', 'Ecografía matricial 3D', { sonda: 'matricial', frecuencia_mhz: 1.0, apertura_mm: 10, profundidad_mm: 20 }, 15, 'matricial'],
    ['transmision', 'Transmisión', { frecuencia_mhz: 0.5, ancho_mm: 60 }, 5, 'transmision'],
    ['tac', 'TAC', { proyecciones: 90, longitud_mm: 40, diametro_mm: 120, dx_mm: 1.5 }, 0, 'tac'],
    ['microondas', 'Microondas', { frecuencia_ghz: 1.0, campo_mm: 60, ppw: 8 }, 0, 'microondas'],
    ['luz', 'Luz', { fotones: 100000, campo_mm: 30 }, 0, 'luz'],
    ['rm', 'RM', { campo_mm: 160, voxel_mm: 1.0 }, 0, 'rm'],
    ['eit', 'EIT', { dx_mm: 2.0 }, 0, 'eit'],
  ];
  for (const [key, label, params, dist, name] of casos) {
    await page.selectOption('#modality', key);
    await page.evaluate(([ps, d]) => {
      const a = window.wavesimApp;
      for (const [k, v] of Object.entries(ps)) a.setParam(k, v);
      const di = document.querySelector('#distance');
      if (d) { di.value = d; di.dispatchEvent(new Event('input')); }
    }, [params, dist]);
    await page.waitForTimeout(1000);
    await runStudy(page, label, 20 * 60000);
    await page.waitForTimeout(1200);
    await page.screenshot({ path: path.join(OUT, `${PFX}${name}.png`) });
  }
}

(async () => {
  const { proc, url } = await startServer();
  const browser = await chromium.launch();
  let ok = false;
  try {
    const page = await browser.newPage({ viewport: { width: 1500, height: 900 } });
    page.on('pageerror', (e) => console.error('Error de página:', e.message));
    await page.goto(url);
    await page.waitForFunction(() => document.body.dataset.ready === '1', null, { timeout: 60000 });
    await page.screenshot({ path: path.join(OUT, PFX + 'cuerpo.png') });

    // Lateralidad: visto de frente, la pierna derecha del sujeto queda a la izquierda de la pantalla
    await page.evaluate(() => window.wavesimApp.frameRegion('cuerpo_entero', [0, 1, 0.1]));
    await page.waitForTimeout(500);
    const lado = await page.evaluate(() => {
      const a = window.wavesimApp, mid = (n) => { const b = a.state.bones.find((x) => x.name === n);
        return b.start.map((v, i) => (v + b.end[i]) / 2); };
      return [a.project(mid('tibia_derecha'))[0], a.project(mid('tibia_izquierda'))[0]];
    });
    if (!(lado[0] < lado[1])) throw new Error(`Visor en espejo: tibia derecha en x=${lado[0]}, izquierda en x=${lado[1]}`);

    // Pierna derecha encuadrada desde delante: el centro del visor cae en la piel de la espinilla
    await page.selectOption('#region', 'pierna_derecha');
    await page.waitForTimeout(800);
    const box = await page.locator('#view canvas').boundingBox();
    await page.mouse.click(box.x + box.width / 2, box.y + box.height / 2);
    await page.waitForFunction(() => window.wavesimApp.state.probe !== null);

    // Ecografía de 2 MHz (rápida) en el plano de la sonda, a lo largo de la tibia
    await page.selectOption('#modality', 'ecografia');
    await page.evaluate(() => {
      const a = window.wavesimApp;
      a.setParam('frecuencia_mhz', 2.0); a.setParam('angulos', 3); a.setParam('apertura_mm', 25);
      a.setParam('profundidad_mm', 30);
    });
    await page.waitForTimeout(1500);
    await page.screenshot({ path: path.join(OUT, PFX + 'sonda.png') });
    await runStudy(page, 'Ecografía', 15 * 60000);
    await page.waitForTimeout(1500);
    await page.screenshot({ path: path.join(OUT, PFX + 'ecografia.png') });
    await page.locator('#result figure').first().screenshot({ path: path.join(OUT, PFX + 'ecografia_imagen.png') });

    // Fractura de tibia desde el panel y radiografía desde la misma posición (fuente a 1 m)
    await page.click('#mode-fracture');
    await page.evaluate(() => window.wavesimApp.selectBone('tibia_derecha', 0.21));
    await page.selectOption('#fracture-kind', 'desplazada');
    await page.click('#fracture-add');
    await page.click('#mode-probe');
    await page.selectOption('#modality', 'radiografia');
    await page.evaluate(() => window.wavesimApp.setParam('dx_mm', 0.75));
    await page.waitForTimeout(1500);
    await runStudy(page, 'Radiografía', 10 * 60000);
    await page.evaluate(() => window.wavesimApp.frameRegion('cuerpo_entero', [-1, 0.9, 0.35]));
    await page.waitForTimeout(1500);
    await page.screenshot({ path: path.join(OUT, PFX + 'radiografia.png') });
    await page.locator('#result figure').first().screenshot({ path: path.join(OUT, PFX + 'radiografia_imagen.png') });
    if (TODAS) await restoDeModalidades(page);
    ok = true;
  } catch (e) {
    console.error(e);
  } finally {
    await browser.close();
    proc.kill();
  }
  process.exit(ok ? 0 : 1);
})();
