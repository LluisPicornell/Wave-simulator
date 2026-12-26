"""Aviso del progreso de las simulaciones mediante una función."""

import numpy as np
import pytest

from wavesim.core.progress import report
from wavesim.em import simulate_em_plane_wave
from wavesim.phantoms import longitudinal_limb
from wavesim.ultrasound import simulate_bmode


def test_report_calls_every_percent_and_prints_every_tenth(capsys):
    seen = []
    for n in range(1000):
        report(seen.append, n, 1000)
    assert len(seen) == 100 and seen[0] == 0.0 and seen[-1] == pytest.approx(0.99)
    for n in range(1000):
        report(True, n, 1000)
        report(False, n, 1000)
    assert len(capsys.readouterr().out.splitlines()) == 10


def test_scan_progress_covers_all_transmissions_without_changing_the_result():
    ph = longitudinal_limb("tibia", width=16e-3, depth=12e-3, dx=0.2e-3)
    seen = []
    with_callback = simulate_bmode(ph, 1e6, angles=(-5.0, 5.0), progress=seen.append)
    silent = simulate_bmode(ph, 1e6, angles=(-5.0, 5.0))
    assert np.all(np.diff(seen) >= 0) and seen[0] == 0.0 and 0.9 < seen[-1] < 1.0
    assert 0.5 in seen  # empieza la segunda emisión
    assert np.array_equal(with_callback.image.envelope, silent.image.envelope)


def test_an_exception_in_the_callback_stops_the_simulation():
    ph = longitudinal_limb("tibia", width=16e-3, depth=12e-3, dx=1e-3)

    def stop(fraction):
        if fraction > 0.2:
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        simulate_em_plane_wave(ph, 5e9, progress=stop)
