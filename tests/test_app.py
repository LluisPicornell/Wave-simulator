"""Pruebas de la aplicación de navegador (``wavesim.app``) con el cuerpo paramétrico.

Rápidas: mallas pequeñas y parámetros mínimos. La prueba de extremo a extremo
con el navegador está en ``benchmarks/app_e2e.js`` (Playwright).
"""

import http.client
import json
import threading
import time

import numpy as np
import pytest

from wavesim.app.modalities import MODALITIES, modality_catalog, resolve_params
from wavesim.app.server import STATIC_DIR, make_server
from wavesim.app.simulate import Cancelled, Pose, build_fractures, plan_study, run_study
from wavesim.body import BodyModel, frame_from_direction, load_body
from wavesim.body.parametric import ParametricBody
from wavesim.phantoms import TISSUE_INDEX, Fracture3D

# Espinilla derecha: la tibia está bajo la piel de la cara anterior de la pierna (y > 0)
SKIN = [-0.09, 0.048, 0.30]
POSE = {"skin_point": SKIN, "beam": [0, -1, 0], "x_axis": [0, 0, 1], "distance": 0.0}

MINIMAL = {
    "ecografia": {"frecuencia_mhz": 1.0, "apertura_mm": 8, "profundidad_mm": 10, "angulos": 1, "ppw": 6},
    "transmision": {"frecuencia_mhz": 0.2, "ancho_mm": 10, "ppw": 6},
    "radiografia": {"campo_mm": 60, "dx_mm": 3},
    "tac": {"proyecciones": 30, "longitud_mm": 10, "diametro_mm": 100, "dx_mm": 3},
    "microondas": {"frecuencia_ghz": 1.0, "campo_mm": 20, "ppw": 8},
    "luz": {"fotones": 10000, "campo_mm": 8, "dx_mm": 0.4},
    "rm": {"campo_mm": 100, "voxel_mm": 2.5},
    "eit": {"electrodos": "8", "dx_mm": 3},
}


@pytest.fixture(scope="module")
def body():
    return ParametricBody()


# --------------------------------------------------------------------------
# Cuerpo paramétrico e interfaz
# --------------------------------------------------------------------------
def test_cuerpo_parametrico_cumple_la_interfaz(body):
    assert isinstance(body, BodyModel)
    names = {b.name for b in body.bones()}
    assert {"tibia_derecha", "perone_izquierdo", "femur_derecho", "radio_izquierdo", "humero_derecho"} <= names
    reg = body.regions()
    assert {"brazo_derecho", "pierna_izquierda", "cabeza", "torax"} <= set(reg)
    groups = {m.group for m in body.meshes()}
    assert {"piel", "musculo", "hueso", "organo"} <= groups
    for m in body.meshes():
        assert m.vertices.dtype == np.float32 and m.faces.dtype == np.int32
        assert m.faces.max() < len(m.vertices)
    lo, hi = body.bounds
    assert hi[2] > 1.7 and lo[2] < 0.01  # de los pies a la cabeza


def test_load_body_elige_atlas_o_avisa():
    """Con el atlas en la caché, ``auto`` lo elige sin aviso; sin él, el paramétrico con aviso."""
    from wavesim.body.download import is_available
    b, warn = load_body("auto")
    if is_available():
        from wavesim.body.atlas import BodyParts3DAtlas
        assert isinstance(b, BodyParts3DAtlas) and warn is None
    else:
        assert isinstance(b, ParametricBody) and "paramétrico" in warn


def test_sample_espinilla_tiene_tibia_bajo_la_piel(body):
    axes = frame_from_direction([0, -1, 0], up_hint=[0, 0, 1])
    center = np.array(SKIN) + axes[:, 2] * 10e-3  # caja de 20 mm de profundidad que empieza en la piel
    ph = body.sample(center, axes, (10e-3, 0.5e-3, 20e-3), 0.5e-3)
    col = ph.labels[:, 0, ph.grid.nx // 2]
    k_skin = int(np.argmax(col == TISSUE_INDEX["skin"]))
    k_bone = int(np.argmax(col == TISSUE_INDEX["cortical_bone"]))
    assert 0 < k_skin < k_bone
    # La tibia está a ~6 mm bajo la piel en la cara anteromedial
    assert 3e-3 < (k_bone - k_skin) * 0.5e-3 < 10e-3
    assert ph.meta["bone"] == "tibia_derecha" and ph.meta["bone_axis"] == "x"
    assert ph.masks["exterior"][0].all() and not ph.masks["exterior"][-1].any()


def test_girar_la_sonda_90_grados_gira_el_fantoma(body):
    a = frame_from_direction([0, -1, 0], up_hint=[0, 0, 1])
    b = np.stack([a[:, 1], -a[:, 0], a[:, 2]], axis=1)  # 90° alrededor del haz
    center = np.array(SKIN) + a[:, 2] * 12e-3
    pa = body.sample(center, a, (21e-3, 21e-3, 4e-3), 1e-3)
    pb = body.sample(center, b, (21e-3, 21e-3, 4e-3), 1e-3)
    expected = np.flip(np.transpose(pa.labels, (0, 2, 1)), axis=1)
    assert np.mean(pb.labels == expected) > 0.995
    assert len(np.unique(pa.labels)) >= 3  # no es un bloque homogéneo


def test_fractura_en_coordenadas_del_hueso(body):
    tib = next(b for b in body.bones() if b.name == "tibia_derecha")
    pos = 0.15
    p = tib.point_at(pos)
    axes = frame_from_direction([0, -1, 0], up_hint=[0, 0, 1])
    fr = [("tibia_derecha", Fracture3D(position=pos, gap=1.5e-3))]
    ph = body.sample(p, axes, (20e-3, 1e-3, 30e-3), 0.5e-3, fractures=fr)
    m = ph.masks["fracture"]
    assert m.any() and ph.meta["label"] == 1
    xs = ph.grid.x[np.nonzero(m)[2]]
    assert abs(np.median(xs)) < 2e-3  # la grieta está donde se pidió (x local = eje del hueso)
    with pytest.raises(KeyError):
        body.sample(p, axes, (5e-3, 1e-3, 5e-3), 1e-3, fractures=[("costilla", Fracture3D())])


# --------------------------------------------------------------------------
# Modalidades
# --------------------------------------------------------------------------
def test_catalogo_y_validacion_de_parametros():
    cat = modality_catalog()
    assert {m["key"] for m in cat["modalities"]} == set(MODALITIES)
    assert "transversal" in cat["fracture_kinds"]
    p = resolve_params("ecografia", {"frecuencia_mhz": 99})
    assert p["frecuencia_mhz"] == 15.0 and p["sonda"] == "lineal"
    with pytest.raises(ValueError):
        resolve_params("ecografia", {"sonda": "inventada"})
    with pytest.raises(ValueError):
        resolve_params("nada", {})


@pytest.mark.parametrize("modality", list(MINIMAL))
def test_cada_modalidad_produce_imagen(body, modality):
    pose = dict(POSE, distance=1.0 if modality == "radiografia" else 0.0)
    fr = build_fractures([{"bone": "tibia_derecha", "kind": "transversal", "position": 0.20}])
    res = run_study(body, Pose.from_json(pose), modality, MINIMAL[modality], fr)
    assert res.images and all(im["png"][:8] == b"\x89PNG\r\n\x1a\n" for im in res.images)
    planes = [o for o in res.overlays if o["type"] == "plane" and o.get("image") is not None]
    assert planes and all(np.asarray(o["corners"]).shape == (4, 3) for o in planes)
    assert res.summary and res.meta["segundos"] > 0


def test_plan_avisa_si_no_cabe_en_memoria(body):
    plan = plan_study(body, Pose.from_json(POSE), "microondas", {"frecuencia_ghz": 10, "campo_mm": 300, "ppw": 20})
    assert not plan.fits and plan.suggestions


def test_cancelacion(body):
    with pytest.raises(Cancelled):
        run_study(body, Pose.from_json(POSE), "rm", MINIMAL["rm"], should_cancel=lambda: True)


# --------------------------------------------------------------------------
# Servidor y API
# --------------------------------------------------------------------------
@pytest.fixture(scope="module")
def server():
    srv = make_server(0, "parametric", workers=1)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    yield srv
    srv.shutdown()
    srv.server_close()
    srv.state.jobs.shutdown()


def _req(server, method, path, body=None, host=None):
    port = server.server_address[1]
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
    headers = {"Host": host or f"127.0.0.1:{port}"}
    data = None
    if body is not None:
        data = json.dumps(body).encode()
        headers["Content-Type"] = "application/json"
    c.request(method, path, body=data, headers=headers)
    r = c.getresponse()
    out = r.status, r.read(), r.getheader("Content-Type")
    c.close()
    return out


def test_servidor_solo_escucha_en_localhost(server):
    assert server.server_address[0] == "127.0.0.1"
    assert _req(server, "GET", "/api/regions", host="evil.example:80")[0] == 403


def test_no_sirve_ficheros_fuera_de_static(server):
    for path in ("/../server.py", "/static/../server.py", "/static/../../body/model.py", "/%2e%2e/server.py",
                 "/static/%2e%2e/simulate.py", "//etc/passwd", "/static//etc/passwd"):
        status, data, _ = _req(server, "GET", path)
        assert status == 404, path
        assert b"import" not in data
    status, data, ctype = _req(server, "GET", "/")
    assert status == 200 and b"<html" in data and ctype.startswith("text/html")
    assert _req(server, "GET", "/static/vendor/three/three.module.js")[0] == 200
    assert (STATIC_DIR / "vendor" / "three" / "LICENSE").is_file()


def test_api_cuerpo_y_catalogos(server):
    status, data, _ = _req(server, "GET", "/api/body")
    body = json.loads(data)
    assert status == 200 and body["warning"] is None and body["meshes"]
    import base64

    m = body["meshes"][0]
    v = np.frombuffer(base64.b64decode(m["vertices"]), "<f4").reshape(-1, 3)
    f = np.frombuffer(base64.b64decode(m["faces"]), "<i4").reshape(-1, 3)
    assert f.max() < len(v)
    regions = json.loads(_req(server, "GET", "/api/regions")[1])
    assert any(r["id"] == "brazo_derecho" and r["label"] == "Brazo derecho" for r in regions)
    bones = json.loads(_req(server, "GET", "/api/bones")[1])
    assert any(b["name"] == "tibia_derecha" for b in bones)
    mods = json.loads(_req(server, "GET", "/api/modalities")[1])
    assert len(mods["modalities"]) == len(MODALITIES)


def test_api_estimacion_simulacion_y_resultado(server):
    req = {"modality": "rm", "params": MINIMAL["rm"], "pose": POSE,
           "fractures": [{"bone": "tibia_derecha", "kind": "transversal", "position": 0.2}]}
    status, data, _ = _req(server, "POST", "/api/estimate", req)
    plan = json.loads(data)
    assert status == 200 and plan["fits"] and plan["seconds"] > 0 and plan["overlays"]
    status, data, _ = _req(server, "POST", "/api/simulate", req)
    job = json.loads(data)["job_id"]
    t0 = time.time()
    while True:
        st = json.loads(_req(server, "GET", f"/api/job/{job}")[1])
        if st["status"] in ("done", "error", "cancelled") or time.time() - t0 > 90:
            break
        time.sleep(0.3)
    assert st["status"] == "done", st
    res = json.loads(_req(server, "GET", f"/api/result/{job}")[1])
    assert res["images"] and res["overlays"]
    status, png, ctype = _req(server, "GET", res["images"][0]["url"])
    assert status == 200 and ctype == "image/png" and png[:4] == b"\x89PNG"
    # La misma petición va a la caché
    again = json.loads(_req(server, "POST", "/api/simulate", req)[1])
    assert again["job_id"] == job and again["cached"]
    assert _req(server, "POST", "/api/estimate", {"modality": "nada", "pose": POSE})[0] == 400


def test_regiones_incluyen_cuerpo_entero_aunque_el_modelo_no_lo_declare(body):
    """La interfaz arranca con «cuerpo_entero»; el atlas no lo declara y el selector salía vacío."""
    from wavesim.app.server import AppState

    class SinCuerpoEntero:
        bounds = body.bounds

        def regions(self):
            return {k: v for k, v in body.regions().items() if k != "cuerpo_entero"}

    st = AppState.__new__(AppState)
    st.body = SinCuerpoEntero()
    ids = [r["id"] for r in st.regions()]
    assert "cuerpo_entero" in ids and len(ids) == len(body.regions())


def test_fluencia_radiografia_coherente_con_el_kerma_de_literatura():
    """~50 µGy/mAs a 1 m y 80 kVp equivalen a ~10⁶ fotones/mm²/mAs con el kerma por fotón del espectro; crece con
    kVp y baja con la filtración."""
    from wavesim.app.simulate import fluence_per_mas_1m as f

    assert 4e5 < f(80.0, 2.5) < 2e6
    assert f(60.0, 2.5) < f(80.0, 2.5) < f(120.0, 2.5)
    assert f(80.0, 0.5) > f(80.0, 2.5) > f(80.0, 6.0)
