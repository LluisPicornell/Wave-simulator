"""Transporte de fotones, electrones, positrones y protones y dosis en 3D (``wavesim.particles``)."""

from dataclasses import replace

import numpy as np
import pytest

from wavesim.core.grid3d import Grid3D
from wavesim.particles import (Beam, EnergySpectrum, MultiBeam, OrganSource, PointSource, Precision, Segment,
                               _transport as tr, conform, decays, from_tube, gantry, linac_spectrum,
                               precision_for, shield, simulate_dose)
from wavesim.particles.atoms import ENERGY, MEC2, compound, photon_coefficients
from wavesim.particles.tables import build_tables
from wavesim.phantoms import TISSUE_INDEX
from wavesim.phantoms.body3d import body_phantom
from wavesim.phantoms.limb3d import Phantom3D

def block(shape, dx, tissue="water"):
    """Bloque de un solo tejido con el eje z en el centro y la entrada en z = 0."""
    nz, ny, nx = shape
    grid = Grid3D(nx, ny, nz, dx, -0.5 * (nx - 1) * dx, -0.5 * (ny - 1) * dx, 0.5 * dx)
    return Phantom3D(grid, np.full(shape, TISSUE_INDEX[tissue], np.uint8))


@pytest.mark.parametrize("particle, energy", [("foton", 0.08), ("foton", 6.0), ("electron", 8.0), ("positron", 1.0)])
def test_nothing_is_lost_in_an_endless_body(particle, energy):
    """En 100 m de agua se queda todo: la energía de partida y, con positrones, la de la aniquilación."""
    beam = Beam(energy, (0.0, 0.0, 50.0), particle=particle, distance=0.5)
    out = simulate_dose(block((5, 5, 5), 20.0), beam, 60, batches=2, precision=Precision())
    assert out.deposited == pytest.approx(1.0, abs=1e-9)


def test_very_fast_electron_with_low_cuts_keeps_all_its_secondaries():
    pytest.importorskip("numba")
    beam = Beam(250.0, (0.0, 0.0, 50.0), particle="electron", distance=0.5)
    out = simulate_dose(block((5, 5, 5), 20.0), beam, 40, batches=2, precision=Precision(electron_cut=0.01))
    assert out.deposited == pytest.approx(1.0, abs=1e-9)


@pytest.mark.parametrize("energy", [0.06, 1.25])
def test_photons_that_cross_untouched_follow_the_attenuation_law(energy):
    tables = build_tables(["water"])
    cells, h = np.zeros((10, 3, 3), np.uint8), np.array([10.0, 10.0, 1.0])
    size, dose = h * np.array([3, 3, 10]), np.zeros((10, 3, 3))
    stack, state = np.zeros((tr.STACK, 9)), np.zeros(2, np.uint64)
    untouched, n = 0, 4000
    with np.errstate(over="ignore"):
        for i in range(n):
            tr.seed_state(state, 3, i)
            out = tr._photon(state, energy, 15.0, 15.0, 1e-9, 0.0, 0.0, 1.0, 1.0, stack, 0, tables, cells, size, h,
                             dose, np.array([0.01, 0.1]), 0)
            untouched += out[1] > 0 and out[-1] == 0
    mu = np.interp(np.log(energy), np.log(ENERGY), photon_coefficients(compound("water"))["total"])
    expected = np.exp(-10.0 * mu)
    assert untouched / n == pytest.approx(expected, abs=4.0 * np.sqrt(expected * (1 - expected) / n))


def test_random_numbers_are_uniform_and_differ_between_histories():
    state, values = np.zeros(2, np.uint64), []
    with np.errstate(over="ignore"):
        for i in range(2000):
            tr.seed_state(state, 1, i)
            values.append([tr.rand(state) for _ in range(4)])
    values = np.array(values)
    assert 0.0 < values.min() and values.max() < 1.0
    assert values.mean(axis=0) == pytest.approx(0.5, abs=0.03)
    assert np.abs(np.corrcoef(values.T) - np.eye(4)).max() < 0.1
    assert np.unique(values[:, 0]).size == 2000


def test_small_run_works_and_says_what_it_did():
    phantom = block((10, 9, 9), 5e-3)
    out = simulate_dose(phantom, Beam(5.0, (0.0, 0.0, 0.0), particle="electron"), 64, batches=4, seed=2)
    assert out.histories == 64 and out.per == "partícula"
    assert out.dose.shape == phantom.grid.shape and out.dose[:, 4, 4].min() >= 0
    assert set(out.regions) == {"water"}
    mean, _ = out.regions["water"]
    energy = 5.0 * out.deposited * 1.602176634e-13
    assert mean * 1000.0 * phantom.grid.size * phantom.grid.dx ** 3 == pytest.approx(energy, rel=1e-6)
    assert out.scaled(1e9).regions["water"][0] == pytest.approx(1e9 * mean)
    high = tuple(phantom.grid.z[k] if i == 2 else 0.0 for i, k in enumerate((0, 0, 1)))
    assert out.prescribed(2.0, high).dose[1, 4, 4] == pytest.approx(2.0)
    dose, volume = out.volume_histogram("water")
    assert volume[0] == 1.0 and np.all(np.diff(volume) <= 0)


@pytest.mark.parametrize("bad", [
    lambda: Beam(5.0, (0, 0, 0), particle="muon"),
    lambda: Beam(1000.0, (0, 0, 0)),
    lambda: Beam(5.0, (0, 0, 0), distance=-1.0),
    lambda: PointSource("F-19", ((0, 0, 0),)),
    lambda: OrganSource("F-18"),
    lambda: linac_spectrum(7),
])
def test_impossible_sources_are_rejected(bad):
    with pytest.raises(ValueError):
        bad()


def test_beam_covers_its_field_and_comes_from_its_focus():
    phantom = block((20, 20, 20), 0.01)
    beam = Beam(1.0, (0.0, 0.0, 0.1), (0.0, 0.0, 1.0), field=(0.04, 0.02), distance=0.5)
    p = beam.sample(4000, np.random.default_rng(0), phantom)
    origin, going = p[:, 2:5] - 10.0, p[:, 5:8]  # cm; la esquina está a 10 cm del eje
    at_target = origin[:, :2] + going[:, :2] * (50.0 / going[:, 2:])
    assert np.ptp(at_target, axis=0) == pytest.approx([4.0, 2.0], rel=0.01)
    assert np.ptp(origin, axis=0) == pytest.approx([0.0, 0.0, 0.0], abs=1e-9)
    parallel = Beam(1.0, (0.0, 0.0, 0.1), field=0.03, distance=None).sample(4000, np.random.default_rng(0), phantom)
    assert np.hypot(*(parallel[:, 2:4] - 10.0).T).max() == pytest.approx(1.5, rel=0.01)
    assert np.allclose(parallel[:, 5:8], [0.0, 0.0, 1.0])


def test_la_fuga_del_colimador_reparte_lo_pedido_fuera_del_campo():
    """«leakage» es la fluencia de fuera del campo dividida por la de dentro, repartida por el campo del cabezal."""
    phantom = block((20, 20, 20), 0.02)
    target = (0.0, 0.0, 0.2)
    g = phantom.grid
    corner = np.array([g.x0, g.y0, g.z0]) - 0.5 * g.dx

    def fluence(leakage, field, head):
        beam = Beam(1.0, target, (0.0, 0.0, 1.0), field=field, distance=1.0, leakage=leakage, leakage_field=head)
        p = beam.sample(400_000, np.random.default_rng(1), phantom)
        at = 0.01 * p[:, 2:5] + corner  # las filas llevan la posición en cm desde la esquina de la malla
        step = (target[2] - at[:, 2]) / p[:, 7]
        x, y = (at[:, k] + step * p[:, 5 + k] - target[k] for k in (0, 1))
        half, head_half = 0.5 * np.asarray(field, float), 0.5 * np.asarray(head, float)
        core = (np.abs(x) < 0.9 * half[0]) & (np.abs(y) < 0.9 * half[1])
        ring = ((np.abs(x) > 1.1 * half[0]) & (np.abs(x) < 0.9 * head_half[0]) & (np.abs(y) < 0.9 * head_half[1]))
        area_core = 3.24 * half[0] * half[1]
        area_ring = 2 * (0.9 * head_half[0] - 1.1 * half[0]) * 1.8 * head_half[1]
        return (ring.sum() / area_ring) / (core.sum() / area_core)

    assert fluence(0.002, (0.1, 0.1), (0.4, 0.4)) == pytest.approx(0.002, rel=0.1)
    assert fluence(0.005, (0.06, 0.06), (0.3, 0.3)) == pytest.approx(0.005, rel=0.1)
    assert fluence(0.0, (0.1, 0.1), (0.4, 0.4)) == 0.0
    for bad in (dict(leakage=0.2), dict(leakage=0.002, leakage_field=0.05), dict(leakage=0.002, leakage_field=-1.0)):
        with pytest.raises(ValueError):
            Beam(1.0, target, field=(0.1, 0.1), **bad)


def test_gantry_and_several_beams():
    assert gantry(0) == pytest.approx((0.0, 0.0, 1.0))
    assert gantry(90) == pytest.approx((0.0, -1.0, 0.0))  # viene de la izquierda (y > 0)
    phantom = block((20, 20, 20), 0.01)
    beams = tuple(Beam(1.0, (0.0, 0.0, 0.1), gantry(a), distance=0.5) for a in (0, 90))
    p = MultiBeam(beams, (3.0, 1.0)).sample(8000, np.random.default_rng(0), phantom)
    assert len(p) == 8000
    assert np.mean(p[:, 7] > 0.9) == pytest.approx(0.75, abs=0.03)
    for bad in ((), (1.0,), (0.0, 0.0)):
        with pytest.raises(ValueError):
            MultiBeam(beams, bad)


def test_soft_losses_keep_their_mean_and_variance():
    state = np.zeros(2, np.uint64)
    with np.errstate(over="ignore"):
        tr.seed_state(state, 1, 1)
        for mean, variance in ((1.0, 0.1), (1.0, 0.5), (0.1, 0.3)):
            lost = np.array([tr._fluctuate(state, mean, variance) for _ in range(20000)])
            assert lost.min() >= 0.0
            assert lost.mean() == pytest.approx(mean, abs=5 * np.sqrt(variance / lost.size))
            assert lost.var() == pytest.approx(variance, rel=0.15)
        assert tr._fluctuate(state, 0.0, 0.0) == 0.0


def test_spectra():
    six, fifteen = linac_spectrum(6), linac_spectrum(15)
    assert 1.6 < six.mean_energy < 2.1 < 3.5 < fifteen.mean_energy < 4.2
    e = EnergySpectrum(np.array([1.0, 2.0]), np.array([3.0, 1.0])).sample(20000, np.random.default_rng(1))
    assert np.mean(e < 1.5) == pytest.approx(0.75, abs=0.02)
    from wavesim.em.xray import tube_spectrum

    tube = tube_spectrum(120.0)
    assert from_tube(tube).mean_energy == pytest.approx(1e-3 * tube.mean_energy)


def test_precision_follows_the_cell():
    cuts = [precision_for(dx).electron_cut for dx in (2e-4, 1e-3, 2e-3, 5e-3)]
    assert cuts == sorted(cuts) and cuts[0] < cuts[-1] <= 0.2


def test_decays_with_biological_clearance():
    physical = decays("F-18", 1e6)
    assert physical == pytest.approx(1e6 * 109.77 * 60 / np.log(2))
    assert decays("F-18", 1e6, 0.5, 109.77 * 60) == pytest.approx(physical / 4)


# --------------------------------------------------------------------------
# Con Numba: lo que necesita muchas partículas
# --------------------------------------------------------------------------
def test_result_does_not_depend_on_the_threads():
    numba = pytest.importorskip("numba")
    if numba.get_num_threads() < 2:
        pytest.skip("hace falta más de un hilo")
    phantom, beam = block((20, 11, 11), 5e-3), Beam(6.0, (0.0, 0.0, 0.0), field=0.02)
    many = simulate_dose(phantom, beam, 4000, seed=4)
    before = numba.get_num_threads()
    try:
        numba.set_num_threads(1)
        one = simulate_dose(phantom, beam, 4000, seed=4)
    finally:
        numba.set_num_threads(before)
    assert np.array_equal(many.dose, one.dose) and many.regions == one.regions


def test_uncertainty_ignores_the_noise_of_air():
    pytest.importorskip("numba")
    phantom = block((16, 11, 11), 5e-3)
    phantom.labels[12:] = TISSUE_INDEX["air"]
    out = simulate_dose(phantom, Beam(2.0, (0.0, 0.0, 0.0), field=0.03), 4e5)
    assert np.all(out.in_tissue()[12:] == 0) and np.array_equal(out.in_tissue()[:12], out.dose[:12])
    assert 0.0 < out.uncertainty() < 0.1


def test_error_is_the_real_spread():
    """El error estimado con los lotes es el que se ve al repetir la simulación con otras semillas."""
    pytest.importorskip("numba")
    phantom, beam = block((10, 7, 7), 0.01), Beam(2.0, (0.0, 0.0, 0.0), field=0.05)
    runs = [simulate_dose(phantom, beam, 8000, seed=s) for s in range(24)]
    doses = np.array([r.dose for r in runs])
    real = doses.std(axis=0, ddof=1) / doses.mean(axis=0)
    guessed = np.sqrt(np.mean([r.error ** 2 for r in runs], axis=0))
    high = doses.mean(axis=0) > 0.3 * doses.mean(axis=0).max()
    assert np.mean(guessed[high] / real[high]) == pytest.approx(1.0, abs=0.1)


def test_iodine_in_the_thyroid():
    """I-131: el tiroides se queda sus electrones (0.19 MeV por desintegración) y un poco de gamma."""
    pytest.importorskip("numba")
    neck = body_phantom("cuello", dx=2e-3)
    out = simulate_dose(neck, OrganSource("I-131", ("thyroid",)), 2e5)
    assert out.per == "desintegración"
    mass = neck.organ_masses()["thyroid"]
    own = out.regions["thyroid"][0] * mass / 1.602176634e-13  # MeV por desintegración
    assert 0.17 < own < 0.22
    near, far = out.regions["skin"][0], out.regions["thyroid"][0]
    assert 0 < 20 * near < far  # a los vecinos sólo les llega gamma


def test_point_source_falls_with_the_square_of_the_distance():
    """Ir-192 en agua: quitado 1/r², la función radial de la dosis vale 1 a un 5 % entre 1 y 5 cm (TG-43)."""
    pytest.importorskip("numba")
    phantom = block((51, 51, 51), 4e-3)
    center = (0.0, 0.0, phantom.grid.z[25])
    out = simulate_dose(phantom, PointSource("Ir-192", (center,)), 2e6)
    r = np.sqrt(phantom.grid.x ** 2 + phantom.grid.y[:, None] ** 2 + (phantom.grid.z[:, None, None] - center[2]) ** 2)
    radial = [np.average(out.dose[near] * r[near] ** 2) for near in (np.abs(r - d) < 3e-3 for d in (0.01, 0.03, 0.05))]
    assert np.array(radial) / radial[0] == pytest.approx([1.0, 1.0, 1.0], abs=0.06)


def test_annihilation_photons_leave_with_the_right_energy():
    """De un positrón parado salen dos fotones de 511 keV opuestos."""
    state, stack = np.zeros(2, np.uint64), np.zeros((tr.STACK, 9))
    with np.errstate(over="ignore"):
        tr.seed_state(state, 1, 1)
        n = tr._annihilate(state, 0.0, 0.0, 0.0, 1.0, stack, 0)
    assert n == 2
    assert stack[:2, 1] == pytest.approx([MEC2, MEC2])
    assert stack[0, 5:8] == pytest.approx(-stack[1, 5:8])


def field_points(beam, n=200_000, seed=1):
    """Dónde cruza cada partícula el plano del isocentro, en los dos ejes del campo (m)."""
    phantom = block((20, 20, 20), 0.02)
    g = phantom.grid
    corner = np.array([g.x0, g.y0, g.z0]) - 0.5 * g.dx
    p = beam.sample(n, np.random.default_rng(seed), phantom)
    at = 0.01 * p[:, 2:5] + corner  # las filas llevan la posición en cm desde la esquina de la malla
    step = (beam.target[2] - at[:, 2]) / p[:, 7]
    return np.stack([at[:, k] + step * p[:, 5 + k] - beam.target[k] for k in (0, 1)], axis=1), p[:, 8]


def test_las_laminas_recortan_el_campo_y_dejan_pasar_lo_que_se_les_dice():
    """Cada lámina abre lo suyo dentro de las mordazas, y por donde están cerradas pasa «leaf_transmission»."""
    leaves = ((-0.03, 0.03), (-0.01, 0.04), (0.0, 0.0))  # la última, cerrada
    beam = Beam(1.0, (0.0, 0.0, 0.2), field=(0.06, 0.1), leaves=leaves, leaf_width=0.02, leaf_transmission=0.05)
    at, _ = field_points(beam)
    assert np.abs(at[:, 0]).max() <= 0.03 + 1e-6  # tres láminas de 20 mm
    opening = None
    for i, (low, high) in enumerate(leaves):
        band = (at[:, 0] >= 0.02 * i - 0.03) & (at[:, 0] < 0.02 * (i + 1) - 0.03)
        here = at[band, 1]
        gap = (here > low + 1e-9) & (here < high - 1e-9)
        # la fluencia por unidad de superficie es la misma en todas las aberturas y la pedida por donde están cerradas
        if high > low:
            inside = gap.sum() / (high - low)
            opening = opening if opening is not None else inside
            assert inside == pytest.approx(opening, rel=0.05)
            assert (~gap).sum() / (0.1 - (high - low)) == pytest.approx(0.05 * opening, rel=0.15)
        else:
            assert len(here) / 0.1 == pytest.approx(0.05 * opening, rel=0.15)
    beyond = Beam(1.0, (0.0, 0.0, 0.2), field=(0.06, 0.02), leaves=leaves, leaf_width=0.02)
    at, _ = field_points(beyond, 20_000)
    assert np.abs(at[:, 1]).max() <= 0.01 + 1e-6  # las mordazas recortan lo que abren las láminas


def test_las_laminas_se_ajustan_a_lo_que_se_ve_del_blanco():
    """``conform`` abre cada lámina de lado a lado de la sombra del blanco, con su margen."""
    beam = Beam(1.0, (0.0, 0.0, 0.2), field=(0.1, 0.1), distance=1.0)
    x, y, z = np.meshgrid(*[np.linspace(-0.02, 0.02, 9)] * 3, indexing="ij")
    ball = np.stack([x.ravel(), y.ravel(), z.ravel() + 0.2], axis=1)
    ball = ball[np.linalg.norm(ball - [0.0, 0.0, 0.2], axis=1) <= 0.0201]
    shaped = conform(beam, ball, 0.01, margin=0.005, transmission=0.0)
    assert shaped.leaf_width == 0.01 and len(shaped.leaves) == 5  # 40 mm de blanco y 5 de margen a cada lado
    widest = max(high - low for low, high in shaped.leaves)
    assert widest == pytest.approx(0.05, rel=0.05)  # el diámetro y los dos márgenes
    # las de los extremos ven menos blanco, aunque el margen las abra también a lo largo
    assert shaped.leaves[0][1] - shaped.leaves[0][0] < 0.9 * widest
    at, _ = field_points(shaped)
    assert np.abs(at).max() <= 0.027
    far = np.linalg.norm(at, axis=1) > 0.03
    assert far.mean() == pytest.approx(0.0, abs=0.02)  # casi nada cae fuera de la sombra con su margen
    with pytest.raises(ValueError):
        conform(beam, np.empty((0, 3)), 0.01)
    with pytest.raises(ValueError):
        conform(beam, ball, 0.0)


def fluence(beam, along, across, n: int = 400_000) -> float:
    """Fluencia en una franja del plano del isocentro, con 1 la del haz abierto."""
    at, _ = field_points(beam, n)
    inside = (at[:, 0] >= along[0]) & (at[:, 0] < along[1]) & (at[:, 1] >= across[0]) & (at[:, 1] < across[1])
    return inside.sum() / n * beam.flux() / ((along[1] - along[0]) * (across[1] - across[0]))


def test_los_segmentos_suman_su_fluencia_donde_se_solapan():
    """Cada segmento da la suya con sus unidades de monitor: donde se ven dos, llega la suma."""
    wide, half = ((-0.03, 0.03),) * 6, ((0.0, 0.03),) * 6
    beam = Beam(1.0, (0.0, 0.0, 0.2), field=(0.06, 0.06), distance=None, leaf_width=0.01,
                segments=(Segment(wide, 0.4), Segment(half, 1.0)))
    assert fluence(beam, (-0.025, 0.025), (-0.025, -0.005)) == pytest.approx(0.4, rel=0.03)
    assert fluence(beam, (-0.025, 0.025), (0.005, 0.025)) == pytest.approx(1.4, rel=0.03)
    assert beam.flux() == pytest.approx(0.4 * 0.06**2 + 0.06 * 0.03)
    assert len(beam.aperture()) == 2  # el contorno de cada segmento
    one = Beam(1.0, (0.0, 0.0, 0.2), field=(0.06, 0.06), leaves=wide, leaf_width=0.01)
    assert one.flux() == pytest.approx(0.06**2)
    # la fuga del cabezal crece con las unidades de monitor, no con lo que se abre
    leaky = replace(beam, leakage=0.002, leakage_field=(0.3, 0.3))
    assert leaky.flux() - beam.flux() == pytest.approx(0.002 * 1.4 * 0.09)
    for bad, message in (({"leaves": wide}, "no las dos"), ({"segments": ()}, "al menos un segmento"),
                         ({"segments": (Segment(wide, -1.0),)}, "unidades de monitor"),
                         ({"segments": (Segment(wide, 0.0),)}, "unidades de monitor"),
                         ({"segments": (Segment(((0.01, 0.0),)),)}, "al menos tan grande")):
        with pytest.raises(ValueError, match=message):
            replace(beam, **bad)


def rods(*where: float) -> tuple[Beam, np.ndarray, np.ndarray]:
    """Un haz paralelo conformado a un blanco de 60 mm y los puntos de unas barras de 8 mm que lo cruzan."""
    line = np.arange(-0.030, 0.0301, 0.001)
    x, y = np.meshgrid(line, line, indexing="ij")
    target = np.stack([x.ravel(), y.ravel(), np.full(x.size, 0.2)], axis=1)
    organ = target[np.any([np.abs(target[:, 1] - at) < 0.0041 for at in where], axis=0)]
    beam = conform(Beam(1.0, (0.0, 0.0, 0.2), field=(0.08, 0.08), distance=None), target, 0.01, transmission=0.0)
    return beam, organ, target


@pytest.mark.parametrize("keep", [0.0, 0.3])
def test_a_la_sombra_del_organo_protegido_llega_lo_que_se_deja_pasar(keep):
    """Fuera de la sombra la fluencia es la del haz sin segmentar, y dentro, ``keep`` de ella."""
    beam, organ, _ = rods(0.0)
    safe = shield(beam, organ, keep)
    assert len(safe.segments) == (2 if keep == 0.0 else 3)  # los dos lados, y todo el campo si algo pasa
    assert fluence(safe, (-0.025, 0.025), (-0.003, 0.003)) == pytest.approx(keep, abs=0.01)
    for side in ((-0.03, -0.01), (0.01, 0.03)):
        assert fluence(safe, (-0.025, 0.025), side) == pytest.approx(1.0, rel=0.03)
    assert safe.flux() < beam.flux()


def test_entre_dos_organos_protegidos_no_se_tapa_nada():
    """Con dos piezas, cada lámina abre tres huecos en tres segmentos, y el de en medio sigue entero."""
    beam, organ, _ = rods(-0.015, 0.015)
    safe = shield(beam, organ, 0.2)
    assert len(safe.segments) == 4
    for at, want in ((-0.015, 0.2), (0.0, 1.0), (0.015, 0.2), (0.028, 1.0)):
        assert fluence(safe, (-0.025, 0.025), (at - 0.003, at + 0.003)) == pytest.approx(want, rel=0.05)


def test_proteger_lo_que_no_se_ve_o_lo_tapa_todo():
    """Fuera de la abertura el haz queda igual; tapándola entera baja todo, y sin dejar pasar nada no hay haz."""
    beam, organ, target = rods(0.0)
    assert shield(beam, organ + [0.0, 0.1, 0.0], 0.2) is beam
    assert shield(beam, organ, 1.0) is beam
    # la abertura lleva 5 mm de margen sobre el blanco: para taparla entera la sombra se ensancha eso y algo más
    dimmed = shield(beam, target, 0.25, margin=0.006)
    assert [s.leaves for s in dimmed.segments] == [beam.leaves] and dimmed.segments[0].weight == 0.25
    with pytest.raises(ValueError, match="tapa toda"):
        shield(beam, target, 0.0, margin=0.006)
    with pytest.raises(ValueError, match="conformar"):
        shield(replace(beam, leaves=None), organ, 0.2)
    with pytest.raises(ValueError, match="de 0 a 1"):
        shield(beam, organ, 1.5)


def test_la_cuna_atenua_el_haz_segun_el_metal_que_le_pone_delante():
    """El peso de cada fotón es ``exp(-mu·espesor)``, con el espesor que tiene la cuña donde sale."""
    metal = compound("copper")
    thick = 0.01
    mu = 100.0 * metal.density * photon_coefficients(metal)["total"]  # 1/m del cobre a cada energía
    beam = Beam(1.0, (0.0, 0.0, 0.2), field=(0.08, 0.08), wedge=thick)
    at, weight = field_points(beam, 40_000)
    at_1mev = np.interp(0.0, np.log(ENERGY), mu)  # como el código, interpolado en logaritmos
    here = at_1mev * thick * (0.5 + at[:, 0] / 0.08)  # nada en el borde de -x y todo en el de +x
    assert weight == pytest.approx(np.exp(-here), rel=1e-6)
    assert weight.mean() == pytest.approx((1.0 - np.exp(-at_1mev * thick)) / (at_1mev * thick), rel=0.01)
    other = Beam(1.0, (0.0, 0.0, 0.2), field=(0.08, 0.08), wedge=-thick, wedge_axis=1)
    at, weight = field_points(other, 40_000)
    assert weight == pytest.approx(np.exp(-at_1mev * thick * (0.5 - at[:, 1] / 0.08)), rel=1e-6)


def test_la_cuna_endurece_el_espectro_del_acelerador():
    """Los fotones blandos se atenúan más, así que los que quedan son más duros."""
    beam = Beam(linac_spectrum(6), (0.0, 0.0, 0.2), field=(0.1, 0.1))
    phantom = block((20, 20, 20), 0.02)
    plain = beam.sample(80_000, np.random.default_rng(2), phantom)
    mean = np.average(plain[:, 1], weights=plain[:, 8])
    harder = []
    for thick in (0.01, 0.04):
        rows = replace(beam, wedge=thick).sample(80_000, np.random.default_rng(2), phantom)
        harder.append(np.average(rows[:, 1], weights=rows[:, 8]))
    assert mean < harder[0] < harder[1]
    assert harder[1] / mean == pytest.approx(1.12, rel=0.05)  # 40 mm de cobre suben la energía media un 12 %


@pytest.mark.parametrize("bad", [
    lambda: Beam(1.0, (0, 0, 0), field=(0.1, 0.1), wedge=0.01, particle="electron"),
    lambda: Beam(1.0, (0, 0, 0), field=(0.1, 0.1), wedge=0.3),
    lambda: Beam(1.0, (0, 0, 0), field=(0.1, 0.1), wedge=0.01, wedge_material="lead"),
    lambda: Beam(1.0, (0, 0, 0), field=(0.1, 0.1), wedge=0.01, wedge_axis=2),
    lambda: Beam(1.0, (0, 0, 0), field=0.0, wedge=0.01),
    lambda: Beam(1.0, (0, 0, 0), field=(0.1, 0.1), leaves=()),
    lambda: Beam(1.0, (0, 0, 0), field=(0.1, 0.1), leaves=((0.02, -0.02),)),
    lambda: Beam(1.0, (0, 0, 0), field=(0.1, 0.1), leaves=((-0.02, 0.02),), leaf_width=0.0),
    lambda: Beam(1.0, (0, 0, 0), field=(0.1, 0.1), leaves=((-0.02, 0.02),), leaf_transmission=0.5),
    lambda: Beam(1.0, (0, 0, 0), field=0.1, leaves=((-0.02, 0.02),)),
])
def test_cunas_y_laminas_imposibles(bad):
    with pytest.raises(ValueError):
        bad()
