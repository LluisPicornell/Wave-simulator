"""Atlas del cuerpo entero: voxelización con mallas sintéticas (sin descarga) y BodyParts3D (si está en la caché)."""

import numpy as np
import pytest

from wavesim.body import download
from wavesim.body.atlas import MeshAtlas, Part
from wavesim.body.mapping import TISSUE_FALLBACK, BoneSpec, classify, resolve
from wavesim.body.synthetic import cylinder_mesh, sphere_mesh
from wavesim.body.voxelize import cluster_decimate, distance_inside, inside_mask, mesh_volume
from wavesim.phantoms import Fracture3D, limb_3d
from wavesim.phantoms.phantom import TISSUE_INDEX


# ---------------------------------------------------------------------------
# Voxelización y distancia
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("backend", ["numpy", "auto"])
def test_esfera_volumen_analitico(backend):
    r, dx = 10e-3, 0.25e-3
    v, f = sphere_mesh(r, n_lat=64, n_lon=128)
    m = inside_mask(v, f, (100, 100, 100), (-12.4e-3,) * 3, dx, backend)
    vol = m.sum() * dx**3
    assert vol == pytest.approx(mesh_volume(v, f), rel=2e-3)
    assert vol == pytest.approx(4 / 3 * np.pi * r**3, rel=4e-3)


def test_malla_con_agujero_vota_en_tres_ejes():
    v, f = sphere_mesh(10e-3, n_lat=32, n_lon=64)
    dx = 0.5e-3
    full = inside_mask(v, f, (50, 50, 50), (-12.25e-3,) * 3, dx)
    holed = inside_mask(v, f[20:], (50, 50, 50), (-12.25e-3,) * 3, dx)  # sin el casquete superior
    assert np.mean(full != holed) < 1e-3


def test_cilindro_oblicuo_en_el_marco_de_la_sonda():
    """Un cilindro inclinado voxelizado en un marco girado: volumen frente a π r² L."""
    r, L = 6e-3, 40e-3
    d = np.array([1.0, 0.4, 0.3])
    d /= np.linalg.norm(d)
    v, f = cylinder_mesh(r, -0.5 * L * d, 0.5 * L * d, n_seg=128)
    atlas = MeshAtlas([Part("tubo", "tendon", "tendon", 50, v, f)])
    q, _ = np.linalg.qr(np.random.default_rng(1).standard_normal((3, 3)))
    ph = atlas.sample(np.zeros(3), q, (0.06, 0.06, 0.06), 0.4e-3)
    vol = np.count_nonzero(ph.labels == TISSUE_INDEX[resolve("tendon")]) * 0.4e-3**3
    assert vol == pytest.approx(np.pi * r**2 * L, rel=0.02)


def test_distancia_exacta():
    rng = np.random.default_rng(0)
    mask = rng.random((20, 18, 16)) > 0.15
    d_np = distance_inside(mask, 1.0, "numpy")
    d_nb = distance_inside(mask, 1.0, "auto")
    out = np.argwhere(~mask)
    pts = np.argwhere(mask)
    ref = np.sqrt(((pts[:, None, :] - out[None, :, :]) ** 2).sum(-1)).min(1)
    np.testing.assert_allclose(d_np[mask], ref, atol=1e-5)
    np.testing.assert_allclose(d_nb[mask], ref, atol=1e-5)


def test_decimado_conserva_la_forma():
    v, f = sphere_mesh(20e-3, n_lat=64, n_lon=128)
    v2, f2 = cluster_decimate(v, f, 4e-3)
    assert len(f2) < 0.15 * len(f)
    assert abs(mesh_volume(v2, f2)) == pytest.approx(mesh_volume(v, f), rel=0.05)


# ---------------------------------------------------------------------------
# Atlas sintético frente a limb_3d
# ---------------------------------------------------------------------------
def _synthetic_leg(ref):
    yl, zl = ref.meta["leg_center"]
    (ty, tz), (fy, fz) = ref.meta["bone_centers"]

    def cyl(r, y, z):
        return cylinder_mesh(r, (-0.1, y, z), (0.1, y, z), n_seg=192)

    parts = [Part("tibia", "cortical_bone", "hueso", 80, *cyl(11e-3, ty, tz), bone=BoneSpec(4e-3, 4e-3, True)),
             Part("perone", "cortical_bone", "hueso", 80, *cyl(7e-3, fy, fz), bone=BoneSpec(2e-3, 2e-3, True))]
    for k, (vy, vz, rv) in enumerate([(2e-3, 5e-3, 2e-3), (-10e-3, 10e-3, 1.5e-3)]):
        parts.append(Part(f"vaso{k}", "blood", "vaso", 50, *cyl(rv, yl + vy, zl + vz)))
    sv, sf = cyl(45e-3, yl, zl)
    return MeshAtlas(parts, surface=(sv, sf, 2, (1,)), fat=5e-3)


def _sample_like(atlas, ref, **kw):
    g = ref.grid
    return atlas.sample((0.0, 0.5 * (g.y[0] + g.y[-1]), 0.0), np.eye(3), (g.nx * g.dx, g.ny * g.dx, g.nz * g.dx),
                        g.dx, background="water", anchor="top", **kw)


def test_pierna_sintetica_coincide_con_limb_3d():
    ref = limb_3d("pierna", roughness=False, length=30e-3, dx=0.5e-3)
    ph = _sample_like(_synthetic_leg(ref), ref)
    assert ph.labels.shape == ref.labels.shape
    assert np.mean(ph.labels == ref.labels) > 0.99
    fa, fb = ref.tissue_fractions(), ph.tissue_fractions()
    for k in set(fa) | set(fb):
        assert fb.get(k, 0.0) == pytest.approx(fa.get(k, 0.0), abs=0.004), k
    assert ph.meta["bone_axis"] == "x" and ph.meta["bone"] == "tibia"


def test_fractura_en_coordenadas_del_hueso_coincide_con_limb_3d():
    fr = Fracture3D(kind="transversal", position=0.0, gap=1e-3)
    ref = limb_3d("pierna", fracture=fr, roughness=False, length=30e-3, dx=0.5e-3)
    # en el atlas la posición se mide desde Bone.axis_start: el centro de un tubo de 0.2 m está a 0.1 m
    fr_atlas = Fracture3D(kind="transversal", position=0.1, gap=1e-3)
    ph = _sample_like(_synthetic_leg(ref), ref, fractures=[("tibia", fr_atlas)])
    for k in ("fracture", "hematoma", "edema"):
        assert ph.masks[k].sum() == pytest.approx(ref.masks[k].sum(), rel=0.1), k


def test_fractura_desplazada_mueve_el_fragmento_distal():
    ref = limb_3d("pierna", roughness=False, length=30e-3, dx=0.5e-3)
    atlas = _synthetic_leg(ref)
    fr = Fracture3D(kind="desplazada", position=0.1, gap=0.5e-3, displacement=2e-3)
    ph = _sample_like(atlas, ref, fractures=[("tibia", fr)])
    pm = ph.meta["part_map"]
    tib = pm == ph.meta["part_names"].index("tibia")
    g = ph.grid
    zc = lambda m: (m * g.z[:, None, None]).sum() / m.sum()  # noqa: E731
    prox, dist = tib & (g.x[None, None, :] < -3e-3), tib & (g.x[None, None, :] > 3e-3)
    # el desplazamiento va en la z del hueso (hacia su cara posterior, -y del cuerpo): se mide en el plano transversal
    yc = lambda m: (m * g.y[None, :, None]).sum() / m.sum()  # noqa: E731
    shift = np.hypot(yc(dist) - yc(prox), zc(dist) - zc(prox))
    assert shift == pytest.approx(2e-3, abs=0.4e-3)


# ---------------------------------------------------------------------------
# Mapeo
# ---------------------------------------------------------------------------
def test_mapeo_de_nombres_fma():
    assert classify("Left femur", {"FMA5018"}).group == "hueso"
    assert classify("Hepatovenous segment VIII", set()).tissue == "liver"
    assert classify("Marginal artery of colon", {"FMA50722"}).tissue == "blood"
    assert classify("Intervertebral disk of axis", {"FMA10446", "FMA55107"}).tissue == "disc"
    assert classify("Right vitreous body", set()).tissue == "vitreous"
    assert classify("Hair of head", set()) is None
    for k in TISSUE_FALLBACK:
        assert resolve(k) in TISSUE_INDEX


# ---------------------------------------------------------------------------
# BodyParts3D (sólo si está descargado)
# ---------------------------------------------------------------------------
needs_atlas = pytest.mark.skipif(not download.is_available(), reason="BodyParts3D no descargado "
                                 "(python -m wavesim.body.download)")


@pytest.fixture(scope="module")
def atlas():
    from wavesim.body.atlas import BodyParts3DAtlas
    return BodyParts3DAtlas.load()


@needs_atlas
def test_atlas_orientacion_y_huesos(atlas):
    lo, hi = atlas.bounds
    assert 1.6 < hi[2] - lo[2] < 1.8 and abs(lo[2]) < 1e-3
    heart = [p for p in atlas.parts if p.tissue == "heart"]
    assert np.mean([p.vertices[:, 0].mean() for p in heart]) > 0  # corazón a la izquierda (+x)
    stern = atlas.part("body_of_sternum").vertices[:, 1].mean()
    vert = atlas.part("fifth_thoracic_vertebra").vertices[:, 1].mean()
    assert stern > vert  # esternón delante (+y)
    bones = {b.name: b for b in atlas.bones()}
    fem = bones["femur_derecho"]
    assert fem.axis_start[2] > fem.axis_end[2]  # proximal arriba
    assert 0.40 < np.linalg.norm(fem.axis_end - fem.axis_start) < 0.50
    assert fem.axis_start[0] < 0  # derecho = -x


@needs_atlas
def test_atlas_regiones(atlas):
    reg = atlas.regions()
    for k in ("brazo_derecho", "antebrazo_izquierdo", "mano_derecha", "muslo_izquierdo", "pierna_derecha",
              "pie_izquierdo", "torax", "abdomen", "pelvis", "cabeza", "columna"):
        assert k in reg
    lo, hi = reg["pierna_derecha"]
    assert hi[0] < 0 and hi[2] < 0.6


@needs_atlas
def test_atlas_muestra_antebrazo(atlas):
    c, A = atlas.probe_pose("radio_derecho", None, (0, 1, 0), depth=20e-3)
    ph = atlas.sample(c, A, (20e-3, 20e-3, 40e-3), 0.5e-3)
    assert ph.masks["exterior"].any() or ph.masks["body"].all()
    col = ph.labels[:, ph.grid.ny // 2, ph.grid.nx // 2]
    assert col[0] == TISSUE_INDEX["skin"] or col[1] == TISSUE_INDEX["skin"]
    assert TISSUE_INDEX["cortical_bone"] in col
    assert ph.meta["bone_axis"] == "x"
    assert set(ph.present_tissues()) >= {"skin", "fat", "muscle", "cortical_bone"}


@needs_atlas
def test_atlas_mallas_de_presentacion(atlas, tmp_path):
    from wavesim.body.atlas import write_display_json
    ms = atlas.meshes("display")
    assert any(m.name == "piel" for m in ms)
    assert write_display_json(tmp_path / "cuerpo.json", ms) < 15e6


@needs_atlas
def test_load_body_elige_el_atlas():
    from wavesim.body import load_body
    from wavesim.body.atlas import BodyParts3DAtlas
    body, warning = load_body("auto")
    assert isinstance(body, BodyParts3DAtlas) and warning is None


# ---------------------------------------------------------------------------
# Lateralidad: +x es la izquierda del sujeto (marco levógiro, x × y = -z, sin espejo anatómico)
# ---------------------------------------------------------------------------
def _marco_pecho(centro=(0.0, 0.15, 1.2)):
    """Caja de la sonda sobre el pecho, haz hacia atrás (-y del cuerpo), x local = x del cuerpo."""
    axes = np.column_stack([[1.0, 0, 0], [0, 0, 1.0], [0, -1.0, 0]])  # z × x = y local, det = +1
    assert np.linalg.det(axes) == pytest.approx(1.0)
    return np.array(centro), axes


def _conteo(ph, nombre):
    """(celdas en x < 0, celdas en x > 0) del tejido `nombre`; el marco local conserva el signo de x."""
    lab = ph.labels == TISSUE_INDEX[nombre]
    n = ph.grid.nx // 2
    return int(lab[:, :, :n].sum()), int(lab[:, :, n:].sum())


@needs_atlas
def test_atlas_lateralidad_organos_y_huesos(atlas):
    """Corazón, estómago, bazo, colon descendente y riñón izquierdo a +x; hígado, vesícula, apéndice y riñón derecho
    a -x; los huesos y las regiones «derecho/izquierdo» cuelgan del lado correcto."""
    def cx(patron):
        import re
        ps = [p for p in atlas.parts if re.search(patron, p.name_en.lower())]
        assert ps, patron
        w = np.array([max(p.volume_cm3, 1e-3) for p in ps])
        return float(np.average([p.vertices[:, 0].mean() for p in ps], weights=w))

    for patron in (r"^stomach$", r"^spleen$", r"^descending colon$", r"^left kidney$", r"cavity of left ventricle",
                   r"wall of (left )?ventricle"):
        assert cx(patron) > 0.01, patron
    for patron in (r"^gallbladder$", r"^appendix$", r"^right kidney$", r"hepatovenous segment|lobe of liver",
                   r"cavity of right atrium"):
        assert cx(patron) < -0.01, patron
    for b in atlas.bones():
        x = 0.5 * (b.axis_start[0] + b.axis_end[0])
        if b.name.endswith(("_derecho", "_derecha")):
            assert x < 0, b.name
        elif b.name.endswith(("_izquierdo", "_izquierda")):
            assert x > 0, b.name
    for k, (lo, hi) in atlas.regions().items():
        if k.endswith(("_derecho", "_derecha")):
            assert 0.5 * (lo[0] + hi[0]) < 0, k
        elif k.endswith(("_izquierdo", "_izquierda")):
            assert 0.5 * (lo[0] + hi[0]) > 0, k


@needs_atlas
def test_atlas_lateralidad_en_sample_y_mallas_sin_espejo(atlas):
    """`sample` conserva el lado (hígado a la derecha, estómago a la izquierda) y todas las mallas tienen volumen
    firmado positivo: el cambio de y (posterior -> anterior) no las dejó del revés ni en espejo."""
    c, A = _marco_pecho()
    ph = atlas.sample(c, A, (0.4, 0.2, 0.2), 2e-3)
    h_der, h_izq = _conteo(ph, "liver")
    e_der, e_izq = _conteo(ph, "stomach")
    assert h_der > 1.2 * h_izq and e_izq > 5 * max(e_der, 1)
    assert all(mesh_volume(p.vertices.astype(np.float64), p.faces) > 0 for p in atlas.parts if p.volume_cm3 > 5)


def test_parametrico_lateralidad():
    """El cuerpo paramétrico sigue el mismo convenio: corazón (sangre) a +x, hígado a -x, huesos con su lado."""
    from wavesim.body.parametric import ParametricBody
    body = ParametricBody()
    c, A = _marco_pecho()
    ph = body.sample(c, A, (0.4, 0.2, 0.2), 4e-3)
    b_der, b_izq = _conteo(ph, "blood")
    h_der, h_izq = _conteo(ph, "liver")
    assert b_izq > 3 * max(b_der, 1) and h_der > 10 * max(h_izq, 1)
    for b in body.bones():
        x = 0.5 * (b.axis_start[0] + b.axis_end[0])
        if b.name.endswith(("_derecho", "_derecha")):
            assert x < 0, b.name
        elif b.name.endswith(("_izquierdo", "_izquierda")):
            assert x > 0, b.name
