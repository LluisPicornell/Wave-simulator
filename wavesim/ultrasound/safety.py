"""Índice mecánico del ultrasonido: cuánto se acerca la presión negativa a la que puede cavitar un tejido.

``MI = p / sqrt(f)``, con ``p`` la presión negativa máxima en MPa y ``f`` la frecuencia central en MHz. Con el índice
de diagnóstico, ``p`` se mide en agua y se reduce 0.3 dB/cm/MHz para suponer el paso por un tejido; aquí la presión es
la que sale de la simulación, ya con la atenuación y el hueso de verdad, que es lo que ITRUSST llama ``MItc``
(índice mecánico transcraneal) y recomienda calcular con modelos numéricos (Murphy et al., arXiv:2311.05359).

El límite de 1.9 es el de la FDA para todo menos el ojo, y ITRUSST lo toma como riesgo no significativo si no hay
burbujas previas (agentes de contraste). No es un umbral de cavitación medido: los experimentos dan mucho más
(cavitación a MI > 3.7 con 246 kHz en cerebro, según la misma revisión).

El modelo es lineal y sin burbujas: no simula la cavitación, sólo dice dónde la presión pasa del límite.
"""

from __future__ import annotations

import numpy as np

#: Límite de la FDA, y nivel de riesgo no significativo de ITRUSST, para el índice mecánico.
MECHANICAL_LIMIT = 1.9


def mechanical_index(pressure: np.ndarray | float, frequency: float) -> np.ndarray | float:
    """Índice mecánico (sin unidades) de una presión en Pa a una frecuencia central en Hz.

    La presión es el valor absoluto máximo que mide la simulación: igual que la negativa si la onda es simétrica
    (lo que es en lineal) y mayor que ella si no, así que en una onda con armónicos el índice sale por exceso.
    """
    return 1e-6 * pressure / np.sqrt(1e-6 * frequency)
