"""Simulador de ondas a través de tejidos humanos."""

import os

# Por defecto los hilos de OpenMP (los de Numba en Linux) esperan girando a que acaben los demás. Si el ordenador tiene
# algo más en marcha, al que falta le quitan el procesador y cada paso de una simulación pasa de 0.2 a 20 ms. Con este
# valor, el que usa el propio OpenMP cuando sabe que le faltan procesadores, se duermen enseguida. Tiene que estar
# puesto antes de que Numba lance el primer cálculo en paralelo.
if "OMP_WAIT_POLICY" not in os.environ:
    os.environ.setdefault("GOMP_SPINCOUNT", "1000")
