"""Numba y pyopencl son opcionales: el paquete entero debe importarse y resolver sin ellos.

Los demás tests corren casi siempre con Numba instalado y no verían un import sin proteger, así que aquí se bloquean
los dos módulos en un proceso aparte.
"""

import subprocess
import sys

SCRIPT = """
import sys
sys.modules["numba"] = sys.modules["pyopencl"] = None  # importarlos lanza ImportError

import importlib, pkgutil
import numpy as np
import wavesim

for m in pkgutil.walk_packages(wavesim.__path__, "wavesim."):
    if "._numba" not in m.name and "._opencl" not in m.name:
        importlib.import_module(m.name)

from wavesim.em import optics, projection
from wavesim.em.quasistatic import resolve_preconditioner
from wavesim.phantoms import longitudinal_limb

assert resolve_preconditioner("auto") == "jacobi"
p = longitudinal_limb("tibia", None, dx=1e-3, seed=1).replace_tissue("water", "air")
r = optics.solve_diffusion(p, 800)
assert r.residual < 1e-13 and r.transmission > 0
ang = np.arange(0.0, 180.0, 30.0)
mu = r.mu_a[None]
sino = projection.project(mu, p.grid, ang)
assert projection.fbp(sino[0], ang, projection.detector_axis(p.grid), p.grid).shape == p.grid.shape
for call in (lambda: projection.project(mu, p.grid, ang, backend="numba"),
             lambda: optics.solve_diffusion(p, 800, preconditioner="multigrid")):
    try:
        call()
    except ImportError as e:
        assert "wavesim[fast]" in str(e)
    else:
        raise AssertionError("debía pedir Numba")
"""


def test_todo_el_paquete_funciona_sin_numba():
    r = subprocess.run([sys.executable, "-c", SCRIPT], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
