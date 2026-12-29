"""Personas de referencia de la ICRP 89: talla, masa, proporciones y masa de los órganos según la edad y el sexo.

Los valores no están copiados de la publicación, que no es de acceso libre, sino de dos artículos abiertos que la
reproducen, cruzados entre sí donde coinciden:

- Wayson et al., «Suggested reference values for regional blood volumes in children and adolescents», Phys Med Biol
  2018 (PMC6343858), tabla 4: masas de órganos y de músculo por edad y sexo, que da como las de la ICRP 89.
- Lee et al., «The UF family of reference hybrid phantoms for computational radiation dosimetry», Phys Med Biol 2010
  (PMC2800036): la tabla 2 da las medidas del cuerpo, y la 5, la masa de cada órgano de sus maniquíes y lo que se
  desvía de la ICRP 89, de donde salen el timo, los pulmones con su sangre, los ojos, la próstata, el útero y la mama.

La talla, la masa del cuerpo y las de los órganos son de la ICRP 89. La talla sentado y el perímetro de la cabeza de
esa tabla 2 vienen de encuestas antropométricas, no de la publicación.

La referencia da el recién nacido, 1, 5, 10 y 15 años y el adulto, que aquí se sitúa a los 20; entre medias se
interpola en línea recta, que es una aproximación nuestra.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

AGES = (0.0, 1.0, 5.0, 10.0, 15.0, 20.0)
SEXES = ("hombre", "mujer")

#: De aquí en adelante, una fila por sexo con un valor por cada edad de ``AGES``.
HEIGHT_CM = ((51, 76, 109, 138, 167, 176), (51, 76, 109, 138, 161, 163))
MASS_KG = ((3.5, 10, 19, 32, 56, 73), (3.5, 10, 19, 32, 53, 60))
SITTING_CM = ((34.0, 48.8, 60.4, 73.4, 88.8, 91.9), (34.0, 48.8, 60.4, 73.4, 85.5, 86.1))
HEAD_CM = ((33.1, 47.3, 51.1, 52.8, 55.4, 57.2), (33.1, 47.3, 51.1, 52.8, 54.3, 56.1))

_NONE = (0, 0, 0, 0, 0, 0)
#: Masa en gramos. Los pares (riñones, ojos, ovarios...) van juntos; el corazón es la pared, sin la sangre, y el
#: músculo, el esquelético.
ORGAN_G: dict[str, tuple[tuple[float, ...], tuple[float, ...]]] = {
    "muscle": ((800, 1900, 5600, 11000, 24000, 29000), (800, 1900, 5600, 11000, 17000, 17500)),
    "brain": ((380, 950, 1310, 1400, 1420, 1450), (380, 950, 1180, 1220, 1300, 1300)),
    "heart": ((20, 50, 85, 140, 230, 330), (20, 50, 85, 140, 220, 250)),
    "lung": ((60, 150, 300, 500, 900, 1200), (60, 150, 300, 500, 750, 950)),
    "liver": ((130, 330, 570, 830, 1300, 1800), (130, 330, 570, 830, 1300, 1400)),
    "spleen": ((9.5, 29, 50, 80, 130, 150), (9.5, 29, 50, 80, 130, 130)),
    "pancreas": ((6, 20, 35, 60, 110, 140), (6, 20, 35, 60, 100, 120)),
    "kidney": ((25, 70, 110, 180, 250, 310), (25, 70, 110, 180, 240, 275)),
    "adrenal": ((6, 4, 5, 7, 10, 14), (6, 4, 5, 7, 9, 13)),
    "thyroid": ((1.3, 1.8, 3.4, 7.9, 12, 20), (1.3, 1.8, 3.4, 7.9, 12, 17)),
    "thymus": ((13, 30, 30, 37.5, 35, 25), (13, 30, 30, 37.5, 30, 20)),
    "eye": ((6, 7, 11, 12, 13, 15), (6, 7, 11, 12, 13, 15)),
    "testis": ((0.85, 1.5, 1.7, 2, 16, 35), _NONE),
    "prostate": ((0.8, 1.0, 1.2, 1.6, 4.3, 17), _NONE),
    "ovary": (_NONE, (0.3, 0.8, 2, 3.5, 6, 11)),
    "uterus": (_NONE, (4, 1.5, 3, 4, 30, 80)),
    # antes de la pubertad la publicación no da una masa de mama que aquí se pueda contrastar: se deja sin ellas
    "breast": (_NONE, (0, 0, 0, 0, 250, 500)),
}


@dataclass(frozen=True)
class Person:
    """Persona de referencia: medidas en metros y kilos; ``organs``, la masa en kg de cada órgano que tiene."""

    age: float
    sex: str
    height: float
    mass: float
    sitting: float
    #: Perímetro de la cabeza.
    head: float
    organs: dict[str, float]


def person(age: float = AGES[-1], sex: str = "hombre") -> Person:
    """La persona de referencia de esa edad (años; de 20 en adelante, el adulto) y sexo."""
    if sex not in SEXES:
        raise ValueError(f"sexo desconocido '{sex}' (use 'hombre' o 'mujer')")
    if age < 0:
        raise ValueError(f"la edad son años, de 0 en adelante: {age}")
    row = SEXES.index(sex)

    def at(table) -> float:
        return float(np.interp(age, AGES, table[row]))

    organs = {key: 1e-3 * at(grams) for key, grams in ORGAN_G.items() if at(grams) > 0}
    return Person(age, sex, 0.01 * at(HEIGHT_CM), at(MASS_KG), 0.01 * at(SITTING_CM), 0.01 * at(HEAD_CM), organs)
