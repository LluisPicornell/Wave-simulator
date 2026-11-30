"""Interfaz común de los modelos de cuerpo entero (atlas BodyParts3D o cuerpo paramétrico).

La aplicación de navegador (``wavesim.app``) y las modalidades sólo programan
contra esta interfaz: cualquier modelo que la cumpla (``BodyModel``) sirve para
dibujar el cuerpo, elegir una región, colocar una sonda y pedir el fantoma 3D
local que ve esa sonda.

Coordenadas del cuerpo: metros, origen entre los pies en el suelo, +z arriba
(cabeza), +y hacia delante (anterior), +x hacia la izquierda del sujeto.
Postura anatómica (de pie, brazos a los lados con las palmas hacia delante).

``sample`` devuelve un ``Phantom3D`` en el **marco de la sonda**: las columnas
de ``axes`` son los ejes x, y, z locales (ortonormales; z local = dirección del
haz, hacia dentro del cuerpo) y ``center`` es el **centro de la caja**. La celda
``[k, j, i]`` del fantoma tiene coordenadas locales ``(grid.x[i], grid.y[j],
grid.z[k])``, centradas en 0 en los tres ejes, y está en el punto del cuerpo
``center + axes @ (x, y, z)`` (``local_to_body``). Lo que queda fuera del
cuerpo es ``"air"``; ``masks["exterior"]`` marca esas celdas (para distinguir el
aire exterior, que se puede sustituir por gel o agua, del aire de los
pulmones). ``meta["frame"] = (center, axes)``.

Fracturas: ``fractures`` es una lista de ``(nombre_de_hueso, Fracture3D)`` con
la fractura en coordenadas del hueso: ``Fracture3D.position`` es la distancia
a lo largo del eje desde ``Bone.axis_start`` (extremo proximal) hacia
``axis_end``; el resto de parámetros tienen el significado de
``phantoms.limb3d_full.Fracture3D`` (``arc_center_deg = 0`` = cara anterior).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np

from ..phantoms.limb3d import Phantom3D


@dataclass
class BodyMesh:
    """Malla triangular para dibujar (coordenadas del cuerpo, metros)."""

    name: str  # p. ej. "tibia_derecha", "piel", "higado"
    tissue: str  # clave de wavesim.materials.TISSUE_INDEX
    group: str  # "piel", "hueso", "musculo", "organo", ...
    vertices: np.ndarray  # (n, 3) float32
    faces: np.ndarray  # (m, 3) int32


@dataclass
class Bone:
    """Hueso largo con su eje (para colocar fracturas y encuadrar la cámara)."""

    name: str
    axis_start: np.ndarray  # (3,) extremo proximal del eje del hueso
    axis_end: np.ndarray  # (3,) extremo distal
    mesh_name: str

    @property
    def length(self) -> float:
        return float(np.linalg.norm(np.asarray(self.axis_end) - np.asarray(self.axis_start)))

    def point_at(self, position: float) -> np.ndarray:
        """Punto del eje a ``position`` metros del extremo proximal."""
        a, b = np.asarray(self.axis_start, float), np.asarray(self.axis_end, float)
        return a + (b - a) * (position / max(self.length, 1e-12))


@runtime_checkable
class BodyModel(Protocol):
    bounds: tuple[np.ndarray, np.ndarray]  # (min xyz, max xyz) en metros

    def meshes(self, level: str = "display") -> list[BodyMesh]:  # "display" = decimado para el navegador
        ...

    def bones(self) -> list[Bone]:
        ...

    def regions(self) -> dict[str, tuple[np.ndarray, np.ndarray]]:  # "brazo_derecho" -> caja (min, max)
        ...

    def sample(self, center, axes, size, dx, fractures=()) -> Phantom3D:
        # Fantoma local en el marco de la sonda: `axes` (3x3, columnas ortonormales = x, y, z locales;
        # z local = dirección del haz, hacia dentro del cuerpo), `size` (Lx, Ly, Lz) metros, celdas cúbicas dx.
        # Lo que queda fuera del cuerpo es "air" salvo que se pida gel. `fractures`: lista de
        # (nombre_de_hueso, Fracture3D en coordenadas del hueso: x a lo largo de su eje). meta["bone_axis"] lo
        # más alineado posible y meta["frame"] = (center, axes).
        ...


# --------------------------------------------------------------------------
# Utilidades de marcos (comunes a todos los modelos)
# --------------------------------------------------------------------------
def orthonormal_axes(axes) -> np.ndarray:
    """Ortonormaliza (Gram-Schmidt a partir de z, luego x) unos ejes 3x3 en columnas, dextrógiros."""
    a = np.asarray(axes, dtype=np.float64).reshape(3, 3)
    z = a[:, 2] / np.linalg.norm(a[:, 2])
    x = a[:, 0] - z * np.dot(a[:, 0], z)
    if np.linalg.norm(x) < 1e-9:  # x paralelo a z: cualquier perpendicular
        x = np.cross(z, [1.0, 0.0, 0.0] if abs(z[0]) < 0.9 else [0.0, 1.0, 0.0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return np.stack([x, y, z], axis=1)


def frame_from_direction(beam, up_hint=(0.0, 0.0, 1.0), roll_deg: float = 0.0) -> np.ndarray:
    """Ejes de sonda con z local = ``beam`` y x local lo más alineado posible con ``up_hint``, girado ``roll_deg``.

    ``roll_deg`` gira la sonda alrededor del haz (x e y locales), de x hacia y.
    """
    z = np.asarray(beam, float)
    z = z / np.linalg.norm(z)
    hint = np.asarray(up_hint, float)
    x = hint - z * np.dot(hint, z)
    if np.linalg.norm(x) < 1e-6:
        x = np.cross(z, [1.0, 0.0, 0.0] if abs(z[0]) < 0.9 else [0.0, 1.0, 0.0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    c, s = np.cos(np.radians(roll_deg)), np.sin(np.radians(roll_deg))
    return np.stack([c * x + s * y, -s * x + c * y, z], axis=1)


def local_grid_shape(size, dx: float) -> tuple[int, int, int]:
    """``(nx, ny, nz)`` de la caja ``size`` con celdas ``dx`` (mínimo 1 celda por eje)."""
    return tuple(max(int(round(float(s) / dx)), 1) for s in size)


def local_to_body(center, axes, local: np.ndarray) -> np.ndarray:
    """Puntos locales ``(..., 3)`` (x, y, z de la sonda) a coordenadas del cuerpo."""
    return np.asarray(center, float) + np.asarray(local, float) @ np.asarray(axes, float).T


def body_to_local(center, axes, points: np.ndarray) -> np.ndarray:
    """Puntos del cuerpo ``(..., 3)`` a coordenadas locales de la sonda."""
    return (np.asarray(points, float) - np.asarray(center, float)) @ np.asarray(axes, float)


def aligned_bone_axis(axes, direction) -> str:
    """Eje local ("x", "y" o "z") más alineado con ``direction`` (el eje de un hueso en el cuerpo)."""
    d = np.asarray(direction, float)
    d = d / max(np.linalg.norm(d), 1e-12)
    k = int(np.argmax(np.abs(np.asarray(axes, float).T @ d)))
    return "xyz"[k]


__all__ = ["BodyMesh", "Bone", "BodyModel", "orthonormal_axes", "frame_from_direction", "local_grid_shape",
           "local_to_body", "body_to_local", "aligned_bone_axis"]
