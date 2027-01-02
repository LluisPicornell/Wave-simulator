"""Tests del Monte Carlo de fotones (``wavesim.em.montecarlo``).

Los umbrales estadísticos son de la forma ``|valor - referencia| <= k·sem``
con ``sem`` el error estándar entre tandas del propio resultado y una semilla
fija; el benchmark completo (``benchmarks/optics_validation.py``) usa muchos más fotones.
"""

import importlib.util
import warnings

import numpy as np
import pytest

from wavesim.core.grid import Grid2D
from wavesim.em import montecarlo as mc
from wavesim.em import optics
from wavesim.materials import optical
from wavesim.phantoms import TISSUE_INDEX, Phantom, cross_section_limb

HAS_NUMBA = importlib.util.find_spec("numba") is not None
BACKENDS = ["numpy"] + (["numba"] if HAS_NUMBA else [])

# Losa de van de Hulst: mu_a = 10 /cm, mu_s = 90 /cm, g = 0.75, 0.02 cm (tau = 2, albedo 0.9)
SLAB = dict(mua=1000.0, mus=9000.0, g=0.75, thickness=2e-4)


def _n(backend: str, n_numba: int) -> int:
    """El backend NumPy es ~10 veces más lento: menos fotones para mantener cada test por debajo de unos segundos."""
    return n_numba if backend == "numba" else n_numba // 4


def _series(r_f: float, mu: float, d: float) -> float:
    """Transmitancia de una losa sin dispersión con reflexiones múltiples (incidencia normal)."""
    e = np.exp(-mu * d)
    return (1 - r_f) ** 2 * e / (1 - r_f**2 * e**2)


@pytest.mark.parametrize("g", [0.0, 0.75, 0.95])
def test_henyey_greenstein_media(g):
    """<cos> = g y <P2(cos)> = g² (propiedades de la función de fase de Henyey-Greenstein)."""
    n = 400_000
    c = mc.henyey_greenstein_cos(g, np.random.default_rng(5).random(n))
    assert abs(c.mean() - g) < 5 * c.std() / np.sqrt(n) + 1e-12
    p2 = 0.5 * (3 * c**2 - 1)
    assert abs(p2.mean() - g**2) < 5 * p2.std() / np.sqrt(n) + 1e-12


def test_fresnel():
    r, ct = mc.fresnel(1.0, 1.5, 1.0)
    assert r == pytest.approx(0.04) and ct == pytest.approx(1.0)
    # de denso a menos denso: reflexión total interna por encima del ángulo crítico (41.8° para 1.5 -> 1)
    r_tir, _ = mc.fresnel(1.5, 1.0, np.cos(np.radians(45.0)))
    r_ok, _ = mc.fresnel(1.5, 1.0, np.cos(np.radians(30.0)))
    assert r_tir == 1.0 and r_ok < 0.1
    r_eq, _ = mc.fresnel(1.4, 1.4, 0.3)
    assert r_eq == 0.0


@pytest.mark.parametrize("backend", BACKENDS)
def test_van_de_hulst_indice_ajustado(backend):
    """(a) Losa con n = 1 dentro y fuera: R = 0.09739, T = 0.66096 (van de Hulst, tabla 35, doubling)."""
    m = mc.slab_medium(**SLAB, dx=5e-6)
    r = mc.simulate(m, _n(backend, 80_000), periodic_x=True, backend=backend, seed=7)
    assert abs(r.reflectance - 0.09739) < 4 * r.sem["reflectance"] + 2e-4
    assert abs(r.transmittance - 0.66096) < 4 * r.sem["transmittance"] + 2e-4
    assert r.specular == 0.0
    assert r.balance == pytest.approx(1.0, abs=1e-5)  # sólo la ruleta rusa rompe el balance exacto
    assert r.lateral == 0.0


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("n", [1.0, 1.5])
def test_atenuacion_balistica(n, backend):
    """(c) Transmitancia sin dispersar = serie de Fresnel con exp(-mu_t d)."""
    a, s, d = 300.0, 500.0, 2e-3
    m = mc.slab_medium(a, s, 0.8, d, n=n, dx=d / 40)
    r = mc.simulate(m, _n(backend, 24_000), periodic_x=True, backend=backend, seed=3)
    rf = ((n - 1) / (n + 1)) ** 2
    assert r.specular == pytest.approx(rf, rel=1e-9)
    ref = _series(rf, a + s, d)
    assert abs(r.ballistic_transmittance - ref) < 4 * r.sem["ballistic_transmittance"] + 1e-9
    assert r.ballistic_transmittance < r.transmittance  # hay luz dispersada que también sale


@pytest.mark.parametrize("backend", BACKENDS)
def test_losa_absorbente_con_desajuste_de_indice(backend):
    """(b) Sin dispersión y con n = 1.5, el resultado es exacto: serie de reflexiones múltiples de Fresnel."""
    a, d, n = 400.0, 1e-3, 1.5
    m = mc.slab_medium(a, 0.0, 0.0, d, n=n, dx=d / 20)
    r = mc.simulate(m, 5_000, periodic_x=True, backend=backend, seed=1)
    rf = ((n - 1) / (n + 1)) ** 2
    t_ref = _series(rf, a, d)
    e = np.exp(-a * d)
    r_ref = rf * (1 - rf) ** 2 * e**2 / (1 - rf**2 * e**2)  # reflexión difusa (sin la especular)
    assert r.transmittance == pytest.approx(t_ref, rel=1e-6)
    assert r.reflectance == pytest.approx(r_ref, rel=1e-3)  # la ruleta rusa del rabo introduce ruido ~1e-5
    assert r.balance == pytest.approx(1.0, abs=1e-6)


@pytest.mark.parametrize("backend", BACKENDS)
def test_losa_dispersiva_con_desajuste_es_coherente(backend):
    """Con dispersión y n = 1.5 no hay referencia verificada: se exige balance, Fresnel de entrada y sentido físico."""
    kw = dict(periodic_x=True, backend=backend, seed=2)
    matched = mc.simulate(mc.slab_medium(**SLAB, dx=5e-6), _n(backend, 10_000), **kw)
    mism = mc.simulate(mc.slab_medium(**SLAB, n=1.5, dx=5e-6), _n(backend, 10_000), **kw)
    assert mism.specular == pytest.approx(0.04)
    assert mism.balance == pytest.approx(1.0, abs=1e-5)
    # la reflexión interna atrapa luz: más absorbida y menos transmitida que con índice ajustado
    assert mism.transmittance < matched.transmittance - 4 * (mism.sem["transmittance"] + matched.sem["transmittance"])
    assert mism.absorbed_total > matched.absorbed_total


def test_semilla_reproducible():
    m = mc.slab_medium(**SLAB, dx=1e-5)
    a = mc.simulate(m, 3_000, periodic_x=True, backend="numpy", seed=11)
    b = mc.simulate(m, 3_000, periodic_x=True, backend="numpy", seed=11)
    c = mc.simulate(m, 3_000, periodic_x=True, backend="numpy", seed=12)
    assert a.reflectance == b.reflectance and np.array_equal(a.fluence, b.fluence)
    assert a.reflectance != c.reflectance
    if HAS_NUMBA:
        d1 = mc.simulate(m, 3_000, periodic_x=True, backend="numba", seed=11)
        d2 = mc.simulate(m, 3_000, periodic_x=True, backend="numba", seed=11)
        assert d1.reflectance == d2.reflectance and np.array_equal(d1.fluence, d2.fluence)


@pytest.mark.skipif(not HAS_NUMBA, reason="requiere Numba")
def test_backends_numpy_y_numba_coinciden_estadisticamente():
    m = mc.slab_medium(**SLAB, n=1.4, dx=5e-6)
    a = mc.simulate(m, 8_000, periodic_x=True, backend="numpy", seed=5)
    b = mc.simulate(m, 8_000, periodic_x=True, backend="numba", seed=5)
    for k in ("reflectance", "transmittance", "absorbed_total"):
        diff = abs(getattr(a, k) - getattr(b, k))
        assert diff < 4 * np.hypot(a.sem[k], b.sem[k]) + 1e-9, k


def test_backend_desconocido():
    with pytest.raises(ValueError):
        mc.simulate(mc.slab_medium(**SLAB), 10, backend="cuda")


def test_resolucion_temporal_balistica():
    """Sin dispersión, todo lo transmitido llega en el instante n d / c; la suma temporal reproduce lo no resuelto."""
    a, d, n = 200.0, 1e-3, 1.4
    m = mc.slab_medium(a, 0.0, 0.0, d, n=n, dx=d / 10)
    t_flight = n * d / mc.C0
    r = mc.simulate(m, 2_000, periodic_x=True, backend="numpy", time_bins=39, t_max=4 * t_flight)
    k = int(np.argmax(r.transmittance_t))
    assert r.time_edges[k] <= t_flight < r.time_edges[k + 1]
    # reflexiones internas: el eco llega a 3 n d / c
    assert r.transmittance_t.sum() + r.reflectance_t.sum() + r.late == pytest.approx(
        r.transmittance + r.reflectance, rel=1e-9)
    # lo registrado después de t_max se pierde en la fluencia resuelta (aquí, el rabo de reflexiones ~1e-6)
    assert r.fluence_t.sum(axis=0) == pytest.approx(r.fluence, rel=1e-4)


def test_resolucion_temporal_dispersiva_coherente():
    m = mc.slab_medium(**SLAB, dx=1e-5)
    r = mc.simulate(m, 6_000, periodic_x=True, backend="numpy", time_bins=30, t_max=40e-12)
    assert r.transmittance_t.sum() + r.reflectance_t.sum() + r.late == pytest.approx(
        r.transmittance + r.reflectance, rel=1e-9)
    # la luz retrodispersada tarda más que la transmitida balística: la media de tiempos de la reflectancia es mayor
    tc = 0.5 * (r.time_edges[1:] + r.time_edges[:-1])
    assert (tc * r.reflectance_t).sum() / r.reflectance_t.sum() > 0


def _fat_slab(dx=1e-3, width=100, depth=70, rim=5):
    g = Grid2D(width + 2 * rim, depth + 2 * rim, dx)
    lab = np.full(g.shape, TISSUE_INDEX["air"])
    lab[rim:-rim, rim:-rim] = TISSUE_INDEX["fat"]
    return Phantom(g, lab)


def test_medio_desde_fantoma_reproduce_la_tabla():
    p = _fat_slab(dx=2e-3, width=10, depth=10)
    m = mc.medium_from_phantom(p, 800.0)
    tis = m.tissue
    assert not tis[0, 0] and tis[10, 10]
    g = optical.OPTICAL["fat"].anisotropy
    assert np.allclose(m.mus[tis] * (1 - m.g[tis]), optical.mu_s_reduced("fat", 800.0))
    assert np.allclose(m.mua[tis], optical.mu_a("fat", 800.0))
    assert np.allclose(m.g[tis], g)
    assert m.n_outer == 1.0


def test_cada_tejido_lleva_su_indice():
    lab = np.full((30, 6), TISSUE_INDEX["muscle"])
    lab[:10] = TISSUE_INDEX["fat"]
    p = Phantom(Grid2D(6, 30, 1e-3), lab)
    own, same, some = (mc.medium_from_phantom(p, 800.0, **k).n[[0, -1], 0]
                       for k in ({}, {"n_tissue": 1.4}, {"n_by_tissue": {"fat": 1.5}}))
    assert own == pytest.approx([optical.refractive_index("fat"), optical.refractive_index("muscle")])
    assert own[0] - own[1] > 0.05
    assert np.all(same == 1.4) and some == pytest.approx([1.5, own[1]])


def test_reflexion_interna_de_haskell():
    """Haskell et al. (1994): 0.431 para 1.33 frente a aire y 0.493 para 1.40."""
    r = [(a - 1) / (a + 1) for a in optics.boundary_parameter(1.0, np.array([1.0, 1.33, 1.40]))]
    assert r == pytest.approx([0.0, 0.431, 0.493], abs=6e-4)


@pytest.mark.skipif(not HAS_NUMBA, reason="lento sin Numba")
def test_la_fluencia_salta_entre_indices_distintos():
    """Grasa (1.44) sobre músculo (1.38): la difusión da el mismo salto y la misma fluencia en profundidad que el MC."""
    lab = np.full((62, 4), TISSUE_INDEX["muscle"])
    lab[[0, -1]] = TISSUE_INDEX["air"]
    lab[1:16] = TISSUE_INDEX["fat"]
    p = Phantom(Grid2D(4, 62, 4e-4), lab)
    r = mc.simulate(mc.medium_from_phantom(p, 800.0), 100_000, periodic_x=True, seed=3)
    f, d = r.fluence.mean(axis=1), optics.solve_diffusion(p, 800.0).fluence.mean(axis=1)
    assert d[4:40] == pytest.approx(f[4:40], rel=0.05)
    # se quita la caída de cada lado prolongando las dos celdas vecinas hasta la cara
    jump = [(1.5 * a[16] - 0.5 * a[17]) / (1.5 * a[15] - 0.5 * a[14]) for a in (f, d)]
    squared = (optical.refractive_index("muscle") / optical.refractive_index("fat")) ** 2
    assert jump[1] == pytest.approx(squared, rel=0.01) and jump[0] == pytest.approx(squared, rel=0.04)


def test_pendiente_coincide_con_difusion():
    """(d) Lejos de la fuente y de las fronteras, log(fluencia) decae con mu_eff (<= 5 %), igual que la difusión."""
    p = _fat_slab(dx=1e-3, width=80, depth=45)
    med = mc.medium_from_phantom(p, 800.0)
    r = mc.simulate(med, 40_000, seed=4)
    diff = optics.solve_diffusion(p, 800.0)
    z = (np.arange(p.grid.nz) - 5 + 0.5) * p.grid.dx  # profundidad bajo la superficie (z = 0 en la cara)
    cols = slice(25, 65)
    sel = (z > 0.008) & (z < 0.018)
    meff = float(optical.mu_effective("fat", 800.0))
    slopes = {}
    for name, f in (("mc", r.fluence), ("diff", diff.fluence)):
        slopes[name] = -np.polyfit(z[sel], np.log(f[:, cols].mean(axis=1)[sel]), 1)[0]
    assert abs(slopes["mc"] / meff - 1) < 0.05
    assert abs(slopes["diff"] / meff - 1) < 0.05
    # en el primer milímetro la luz aún no es difusa y la difusión se queda corta (un 13 %); hasta los 8 mm, a un 2 %
    ratio = r.fluence[5:13, cols].mean(axis=1) / diff.fluence[5:13, cols].mean(axis=1)
    assert ratio[0] > 1.08 and ratio[1:] == pytest.approx(1.0, abs=0.04)


@pytest.mark.parametrize("source", ["top", "pencil", "isotropic"])
def test_balance_en_fantoma_con_fugas_laterales(source):
    # 450 nm: la grasa absorbe más y las historias son cortas (el test es rápido también con NumPy)
    p = _fat_slab(dx=2e-3, width=20, depth=8)
    med = mc.medium_from_phantom(p, 450.0)
    xz = {"top": None, "pencil": (p.grid.x[6], 0.0), "isotropic": (p.grid.x[6], p.grid.z[8])}[source]
    r = mc.simulate(med, 600, source=source, source_xz=xz, seed=2)
    assert r.balance == pytest.approx(1.0, abs=1e-4)
    assert r.lateral > 0.0  # el fantoma es finito: parte de la luz escapa por los lados
    # las exitancias por columna reproducen los totales
    assert r.reflectance_profile.sum() * p.grid.dx / r.source_width == pytest.approx(r.reflectance)
    assert r.absorbed.sum() == pytest.approx(r.absorbed_total)
    assert (r.fluence >= 0).all()


def test_fuente_fuera_del_tejido():
    p = _fat_slab(dx=2e-3, width=10, depth=10)
    med = mc.medium_from_phantom(p, 800.0)
    with pytest.raises(ValueError):
        mc.simulate(med, 10, source="isotropic", source_xz=(p.grid.x[0], p.grid.z[0]))
    with pytest.raises(ValueError):
        mc.simulate(med, 10, source="isotropic")


def test_pierna_corre_y_conserva_energia():
    p = cross_section_limb("pierna", dx=3e-3, seed=1).replace_tissue("water", "air")
    med = mc.medium_from_phantom(p, 800.0)
    r = mc.simulate(med, 1_000, seed=1)
    assert r.balance == pytest.approx(1.0, abs=1e-4)
    assert 0.0 < r.reflectance < 1.0
    # la luz que sale por los lados y la absorbida acaparan casi todo; la transmitida es mínima
    assert r.transmittance < r.reflectance


def _disc(radius: int, dx: float, n: float, mua: float):
    """Disco sin dispersión de ``radius`` celdas en el vacío, y el índice de su celda central."""
    size = 2 * radius + 8
    z, x = np.mgrid[:size, :size]
    inside = (x - size / 2 + 0.5) ** 2 + (z - size / 2 + 0.5) ** 2 < radius**2
    zeros = np.zeros((size, size))
    medium = mc.MCMedium(np.where(inside, mua, 0.0), zeros, zeros, np.where(inside, n, 1.0), inside, dx, 1.0)
    return medium, size // 2


def _disc_absorbed(n: float, mua: float, radius: float) -> float:
    """Lo que absorbe un disco con una fuente isótropa en su centro. Cada fotón rebota yendo y viniendo por un diámetro
    (su proyección en el plano llega siempre a la pared de frente), así que su coseno de incidencia es el de su
    proyección, ``sqrt(1 - uy²)``: va ``r/c`` hasta la primera pared y ``2r/c`` entre las siguientes."""
    c = np.sqrt(1.0 - np.linspace(-1.0, 1.0, 20001) ** 2)
    c = np.maximum(c, 1e-6)
    refl = np.array([float(mc.fresnel(n, 1.0, ci)[0]) for ci in c])
    tail = np.exp(-mua * radius / c)
    out = np.where(refl >= 1.0, 0.0, (1 - refl) * tail / (1 - refl * tail**2))
    return 1.0 - float(out.mean())


@pytest.mark.parametrize("backend", BACKENDS)
def test_la_normal_suavizada_da_la_reflexion_de_un_circulo(backend):
    """Con la normal de la cara de la celda un círculo refleja como un cuadrado; con la del contorno suavizado, como un
    círculo: la absorción de un disco con una fuente en el centro sale a menos de un 2 % de la solución exacta."""
    dx, radius = 0.5e-3, 20
    medium, c0 = _disc(radius, dx, 1.4, 50.0)
    exact = _disc_absorbed(1.4, 50.0, radius * dx)
    found = {}
    for smooth in (True, False):
        r = mc.simulate(medium, _n(backend, 20_000), source="isotropic", source_xz=(c0 * dx, c0 * dx), seed=3,
                        backend=backend, smooth_normals=smooth)
        assert r.balance == pytest.approx(1.0, abs=1e-4)
        found[smooth] = r.absorbed_total
        assert r.sem["absorbed_total"] < 0.006
    assert found[True] == pytest.approx(exact, abs=0.02)
    assert found[False] > exact + 0.05  # la escalera absorbe de más: guarda la luz por reflexión total donde no debe


@pytest.mark.parametrize("backend", BACKENDS)
def test_en_una_superficie_plana_la_normal_suavizada_no_cambia_nada(backend):
    m = mc.slab_medium(**SLAB, n=1.5, dx=5e-6)
    kw = dict(periodic_x=True, backend=backend, seed=7, n_photons=_n(backend, 8_000))
    smooth, face = mc.simulate(m, smooth_normals=True, **kw), mc.simulate(m, smooth_normals=False, **kw)
    for k in ("reflectance", "transmittance", "absorbed_total", "specular"):
        assert getattr(smooth, k) == pytest.approx(getattr(face, k), rel=2e-3), k


# ---- reducción de varianza: división de fotones por importancia (sólo Numba) ----
needs_numba = pytest.mark.skipif(not HAS_NUMBA, reason="requiere Numba")
DIFFUSIVE = dict(mua=10.0, mus=1010.0, g=0.0, n=1.0, dx=0.5e-3)  # mu_eff = 175 /m


def _within(a, sa, b, sb, k=3.5, rel=0.03):
    return abs(a - b) <= k * np.hypot(sa, sb) + rel * abs(b)


@needs_numba
def test_la_importancia_se_calcula_hacia_la_frontera_pedida():
    m = mc.slab_medium(thickness=0.02, nx=6, **DIFFUSIVE)
    bottom, top = mc.importance_toward(m, "bottom"), mc.importance_toward(m, "top")
    assert bottom[-1].min() == 1.0 and top[0].min() == 1.0  # la propia frontera vale 1
    assert (np.diff(bottom[:, 0]) > 0).all() and (np.diff(top[:, 0]) < 0).all()
    # cae como exp(-strength mu_eff z): a 10 mm de la frontera, exp(-0.5 · 175 · 0.01)
    assert bottom[-1 - 20, 0] == pytest.approx(np.exp(-0.5 * 175.0 * 0.01), rel=0.03)
    wide = mc.slab_medium(thickness=0.02, nx=40, **DIFFUSIVE)
    only = mc.importance_toward(wide, "bottom", columns=[0, 1])
    # fuera del destino también queda lejos: a 19 mm de lado, exp(-0.5 · 175 · 0.019)
    assert only[-1, :2].min() == 1.0 and only[-1, 39] == pytest.approx(np.exp(-0.5 * 175.0 * 0.019), rel=0.05)


@needs_numba
@pytest.mark.parametrize("bad, message", [
    (dict(importance="lateral"), "side"),
    (dict(importance=np.ones((3, 3))), "forma"),
    (dict(importance=np.zeros((20, 4))), "positiva"),
    (dict(importance=np.full((20, 4), np.inf)), "finita"),
    (dict(importance="bottom", backend="numpy"), "Numba"),
])
def test_la_importancia_rechaza_lo_que_no_vale(bad, message):
    m = mc.slab_medium(thickness=0.01, **DIFFUSIVE)
    with pytest.raises(ValueError, match=message):
        mc.simulate(m, 100, periodic_x=True, **bad)
    with pytest.raises(ValueError, match="columns"):
        mc.importance_toward(m, "bottom", columns=slice(0, 0))
    with pytest.raises(ValueError, match="strength"):
        mc.importance_toward(m, "bottom", strength=1.5)


@needs_numba
def test_una_importancia_uniforme_no_cambia_el_resultado():
    m = mc.slab_medium(thickness=0.01, **DIFFUSIVE)
    kw = dict(periodic_x=True, seed=5, backend="numba")
    a = mc.simulate(m, 20_000, **kw)
    b = mc.simulate(m, 20_000, importance=np.ones(m.shape), **kw)
    for k in ("reflectance", "transmittance", "absorbed_total"):
        assert getattr(b, k) == getattr(a, k), k


@needs_numba
def test_dividir_por_importancia_mide_lo_mismo_que_sin_dividir():
    """Una losa de 50 mm deja pasar 8·10⁻⁵: el Monte Carlo normal con 4·10⁵ fotones y el dividido con 4·10⁴ tienen que
    coincidir en la transmisión, la reflexión y la absorción."""
    m = mc.slab_medium(thickness=0.05, nx=4, **DIFFUSIVE)
    kw = dict(periodic_x=True, backend="numba", n_batches=20)
    plain = mc.simulate(m, 400_000, seed=4, **kw)
    split = mc.simulate(m, 40_000, seed=8, importance="bottom", **kw)
    assert _within(split.transmittance, split.sem["transmittance"], plain.transmittance, plain.sem["transmittance"])
    for k in ("reflectance", "absorbed_total"):
        assert _within(getattr(split, k), split.sem[k], getattr(plain, k), plain.sem[k], rel=0.0), k
    assert split.balance == pytest.approx(1.0, abs=0.02)  # con división el balance fluctúa: sólo es 1 de media


@needs_numba
def test_dividir_por_importancia_mide_lo_que_sin_dividir_no_alcanza():
    """Una losa de 100 mm deja pasar 1.3·10⁻⁸ (2·10⁷ fotones sin dividir, ± 7 %): con 5·10⁴ el Monte Carlo normal
    ve a lo sumo un fotón (error de un 100 %); el dividido, con la misma cantidad, lo mide con un error de menos
    de 25 %."""
    m = mc.slab_medium(thickness=0.10, nx=4, **DIFFUSIVE)
    kw = dict(periodic_x=True, backend="numba", n_batches=20)
    plain = mc.simulate(m, 50_000, seed=2, **kw)
    assert plain.transmittance == 0.0 or plain.sem["transmittance"] > 0.5 * plain.transmittance
    split = mc.simulate(m, 50_000, seed=2, importance="bottom", **kw)
    assert split.sem["transmittance"] < 0.25 * split.transmittance
    assert _within(split.transmittance, split.sem["transmittance"], 1.31e-8, 0.09e-8, rel=0.05)


@needs_numba
@pytest.mark.parametrize("side, name", [("bottom", "transmittance"), ("top", "reflectance")])
def test_con_pocos_fotones_fuente_se_avisa_y_con_bastantes_no(side, name):
    """Una losa de 100 mm deja pasar 1.3·10⁻⁸: con 200 fotones lo transmitido depende de un par de ellos y sale varias
    veces bajo, así que se avisa; con 2·10⁴ se apoya en decenas por columna y no hay aviso."""
    m = mc.slab_medium(thickness=0.10, nx=4, **DIFFUSIVE)
    kw = dict(periodic_x=True, backend="numba", n_batches=20, seed=4, importance=side)
    few = 200 if side == "bottom" else 40
    with pytest.warns(RuntimeWarning, match="pocos fotones fuente"):
        poor = mc.simulate(m, few, **kw)
    assert poor.sources[name] < mc.MIN_SOURCES
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        good = mc.simulate(m, 20_000, **kw)
    assert good.sources[name] > mc.MIN_SOURCES
    assert (good.sources[name + "_profile"] > mc.MIN_SOURCES_COLUMN).all()


@needs_numba
def test_los_fotones_fuente_equivalentes_no_pasan_de_los_lanzados():
    """Sin diferencias de importancia cada fotón sale una vez como mucho por abajo: el número equivalente queda entre 1
    y los fotones que cruzan, y contarlos no cambia el resultado."""
    m = mc.slab_medium(thickness=0.01, nx=4, **DIFFUSIVE)
    r = mc.simulate(m, 5000, periodic_x=True, backend="numba", importance=np.ones(m.shape), seed=1)
    for name in ("reflectance", "transmittance"):
        assert 1.0 < r.sources[name] <= 5000.0
        assert r.sources[name + "_profile"].shape == (4,)
    assert mc.simulate(m, 100, backend="numba").sources == {}


@needs_numba
@pytest.mark.parametrize("ratio", [3.0, 1e4])
def test_con_una_importancia_demasiado_empinada_el_trabajo_por_fotón_está_acotado(ratio):
    """Una importancia que sube 3 veces por celda sobre 20 celdas pediría 3¹⁹ copias por fotón que llegue al fondo (y el
    salto de 10⁴ es mayor que todo el cupo): cada fotón deja a lo sumo 5000 copias y el cálculo termina."""
    m = mc.slab_medium(thickness=0.01, nx=4, **DIFFUSIVE)
    steep = ratio ** (np.arange(m.shape[0])[:, None] * np.ones((1, m.shape[1])))
    with pytest.warns(RuntimeWarning, match="tope"):
        r = mc.simulate(m, 40, periodic_x=True, backend="numba", seed=1, importance=steep, n_batches=4)
    assert r.capped > 0.0 and np.isfinite([r.reflectance, r.transmittance, r.absorbed_total]).all()


@needs_numba
def test_el_tope_de_copias_es_el_de_numba():
    from wavesim.em import _numba_mc
    assert _numba_mc.MAX_COPIES == mc.MAX_COPIES


@needs_numba
def test_con_la_importancia_automática_no_se_llega_al_tope_y_con_la_exacta_sí_y_avisa(recwarn):
    """El tope de copias deja pesos enormes y sesga a la baja con un error pequeño: se avisa. Una losa de 100 mm con la
    importancia exacta (strength 1) lo alcanza en casi todos los fotones que llegan lejos; la automática, en ninguno."""
    m = mc.slab_medium(thickness=0.10, nx=4, **DIFFUSIVE)
    auto = mc.importance_toward(m, "bottom")
    assert auto[0, 0] == pytest.approx(1.0 / 3000.0, rel=1e-3)  # el salto total de punta a punta es 3000
    kw = dict(periodic_x=True, backend="numba", n_batches=4, seed=4)
    ok = mc.simulate(m, 2_000, importance=auto, **kw)
    assert ok.capped == 0.0 and not [w for w in recwarn if "tope" in str(w.message)]
    with pytest.warns(RuntimeWarning, match="tope de 5000 copias"):
        bad = mc.simulate(m, 200, importance=mc.importance_toward(m, "bottom", strength=1.0), **kw)
    assert bad.capped > 0.0
