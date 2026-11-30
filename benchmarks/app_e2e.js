// Prueba de extremo a extremo de la aplicación de navegador (python -m wavesim.app) con Playwright.
//
// Uso (desde la raíz del repositorio; Node con el paquete `playwright` y Chromium instalados):
//
//     node benchmarks/app_e2e.js            # capturas en docs/img/app_*.png (~3-6 min)
//
// Arranca el servidor con el cuerpo paramétrico, abre la app en Chromium, encuadra la pierna derecha,
// coloca la sonda con un clic en la piel, lanza una ecografía y una radiografía (con una fractura de
// tibia puesta desde el panel) y guarda las capturas. Falla (código 1) si algún paso no termina.
const { chromium } = require('playwright');
const { spawn } = require('child_process');
const path = require('path');

const ROOT = path.resolve(__dirname, '..');
const OUT = path.join(ROOT, 'docs', 'img');

function startServer() {
  return new Promise((resolve, reject) => {
    const env = { ...process.env, PYTHONPATH: ROOT, NUMBA_NUM_THREADS: process.env.NUMBA_NUM_THREADS || '2' };
    const proc = spawn('python', ['-m', 'wavesim.app', '--no-browser', '--port', '0', '--body', 'parametric'],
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

(async () => {
  const { proc, url } = await startServer();
  const browser = await chromium.launch();
  let ok = false;
  try {
    const page = await browser.newPage({ viewport: { width: 1500, height: 900 } });
    page.on('pageerror', (e) => console.error('Error de página:', e.message));
    await page.goto(url);
    await page.waitForFunction(() => document.body.dataset.ready === '1', null, { timeout: 60000 });
    await page.screenshot({ path: path.join(OUT, 'app_cuerpo.png') });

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
    await page.screenshot({ path: path.join(OUT, 'app_sonda.png') });
    await runStudy(page, 'Ecografía', 15 * 60000);
    await page.waitForTimeout(1500);
    await page.screenshot({ path: path.join(OUT, 'app_ecografia.png') });
    await page.locator('#result figure').first().screenshot({ path: path.join(OUT, 'app_ecografia_imagen.png') });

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
    await page.screenshot({ path: path.join(OUT, 'app_radiografia.png') });
    await page.locator('#result figure').first().screenshot({ path: path.join(OUT, 'app_radiografia_imagen.png') });
    ok = true;
  } catch (e) {
    console.error(e);
  } finally {
    await browser.close();
    proc.kill();
  }
  process.exit(ok ? 0 : 1);
})();
