"""Interfaz común del modelo de cuerpo entero (atlas, app y tejidos la comparten).

Coordenadas del cuerpo: metros, origen entre los pies en el suelo, +z arriba
(cabeza), +y hacia delante (anterior), +x hacia la izquierda del sujeto, en
postura anatómica. Ojo: ese triedro (izquierda, delante, arriba) es **levógiro**
(x × y = -z); un visor que lo trate como dextrógiro verá el cuerpo reflejado en
x. Las caras de las mallas se orientan para que la normal calculada con la regla
de la mano derecha apunte hacia fuera en estas coordenadas.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from ..phantoms.limb3d import Phantom3D


@dataclass
class BodyMesh:
    """Malla para dibujar (coordenadas del cuerpo, metros)."""

    name: str                       # p. ej. "tibia_derecha", "piel", "higado"
    tissue: str                     # clave de wavesim.materials (TISSUE_INDEX)
    group: str                      # "piel", "hueso", "musculo", "organo", ...
    vertices: np.ndarray            # (n, 3) float32
    faces: np.ndarray               # (m, 3) int32


@dataclass
class Bone:
    """Hueso con su eje (de extremo proximal a distal) para colocar fracturas."""

    name: str
    axis_start: np.ndarray          # (3,) extremo proximal del eje del hueso
    axis_end: np.ndarray            # (3,) extremo distal
    mesh_name: str


class BodyModel(Protocol):
    """Modelo de cuerpo entero.

    ``sample(center, axes, size, dx, fractures)``: fantoma local en el marco de
    la sonda. ``axes`` (3×3, columnas ortonormales = x, y, z locales; z local =
    dirección del haz, hacia dentro del cuerpo), ``size`` (Lx, Ly, Lz) metros,
    celdas cúbicas ``dx``. Lo que queda fuera del cuerpo es "air" salvo que se
    pida gel. ``fractures``: lista de (nombre_de_hueso, ``Fracture3D`` en
    coordenadas del hueso: x a lo largo de su eje). ``meta["bone_axis"]`` lo
    más alineado posible y ``meta["frame"] = (center, axes)``.

    Convenciones de ``BodyParts3DAtlas`` (no fijadas por el protocolo): por
    defecto ``center`` es la posición de la sonda, el centro de la cara superior
    del bloque (z local de 0 a Lz, como ``limb_3d``; ``anchor="center"`` lo
    cambia al centro del bloque), y la x de la fractura se mide a lo largo del
    eje del hueso desde su punto medio.
    """

    bounds: tuple[np.ndarray, np.ndarray]

    def meshes(self, level: str = "display") -> list[BodyMesh]: ...

    def bones(self) -> list[Bone]: ...

    def regions(self) -> dict[str, tuple[np.ndarray, np.ndarray]]: ...

    def sample(self, center, axes, size, dx, fractures=()) -> Phantom3D: ...


__all__ = ["BodyMesh", "Bone", "BodyModel"]
