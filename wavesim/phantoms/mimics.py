"""Imitadores de fractura (negativos difíciles) del corte longitudinal.

Anatomía normal o secuelas antiguas que la ecografía puede confundir con una fractura aguda. Un detector
entrenado sólo con huesos lisos aprende que «cualquier interrupción o bulto de la cortical es fractura»; con
estos imitadores en las muestras negativas (y también en las positivas, para que su presencia no sea un atajo)
tiene que aprender la diferencia.

- ``foramen_nutricio``: canal vascular que atraviesa la cortical cercana en oblicuo, lleno de sangre (arteria y
  venas nutricias). Liso, sin escalón ni hematoma: en ecografía, una línea hipoecoica oblicua que interrumpe la
  cortical. Diámetro 0.4-1.2 mm e inclinación 70-85° respecto a la perpendicular a la cortical (el canal recorre
  varios centímetros a lo largo del hueso). Diámetro: compatible con los estudios de tibias secas (0.6-0.7 mm de
  media en uno, mediana 1.65 mm en otro; resúmenes). Inclinación: el canal tibial mide 31-37 ± 12 mm entre
  sus dos orificios en 106 pacientes (TAC multidetector; Almansour et al., J Clin Med 9:1135, 2020) y 41-51 ± 10
  mm a lo largo del eje (TAC; Li et al., Biomed Res Int 2015:171672), ambos leídos en texto completo; con una
  cortical de 4-7 mm (grosor supuesto, no medido en esos estudios) da atan(20-50 / 4-7) ≈ 70-85°. Hasta dic. 2026
  se usaba 45-70°, demasiado poco oblicuo (``docs/validacion/verificacion_valores.md``).
- ``callo_remodelado``: fractura antigua ya consolidada y remodelada: engrosamiento fusiforme de la cortical
  (cortical lamelar, con su porosidad) de 0.5-2 mm en 10-25 mm, con algo de irregularidad. Etiqueta 0.
- ``callo_en_consolidacion``: fractura de semanas en reparación: collar de hueso nuevo inmaduro (*woven bone*,
  modelado como trabecular, igual que la reacción perióstica de ``Fracture``) de 1-4 mm sobre el periostio, de
  contorno irregular; la mitad de las veces conserva la línea de fractura, rellena de fibrocartílago en lugar de
  sangre (tejido ``epiphyseal_cartilage``: cartílago modelado como fluido; el ``cartilage`` del atlas tiene onda S
  de 400 m/s, que la malla del ecógrafo no resuelve). No es una fractura aguda: ``label = 0``, con
  ``healing = 1`` en el dataset para quien quiera etiquetarla de otro modo. Rangos sin verificar (estimación).
- ``insercion``: inserción tendinosa o cresta (entesis): tramo de 4-12 mm de cortical irregular con espículas y
  pequeñas muescas (0.3-1 mm) y un tendón de 0.8-2 mm (colágeno denso, como la fascia) que llega a 5-20° del
  eje. Rangos estimados, sin verificar.

La fisis normal del niño (``limb.Physis``) es el cuarto imitador; ya está en los negativos pediátricos.

Todos dibujan su geometría con números aleatorios propios (``Mimic.seed``): el resto del fantoma (anatomía,
fractura, microestructura) es idéntico con y sin imitadores, y sin ninguno el fantoma es el de siempre.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .phantom import TISSUE_INDEX
from .roughness import RoughProfile

MIMIC_KINDS = ("foramen_nutricio", "callo_remodelado", "callo_en_consolidacion", "insercion")
#: Imitadores que son una fractura en reparación (no aguda): ``healing = 1`` en el dataset.
HEALING_KINDS = ("callo_en_consolidacion",)
#: Imitadores que cambian la forma del hueso (desplazan las interfaces del periostio y el endostio cercanos).
_SHAPE_KINDS = ("callo_remodelado", "insercion")
#: Partes blandas que un imitador puede ocupar (como ``limb._DISPLACEABLE``).
_SOFT = ("muscle", "fat", "fascia", "periosteum")


@dataclass
class Mimic:
    """Imitador de fractura en el corte longitudinal (ver el docstring del módulo).

    - ``position``: x (m) del centro.
    - ``length``: extensión axial (callos e inserción).
    - ``height``: elevación perióstica máxima (callos) o altura de las espículas (inserción).
    - ``endosteal``: engrosamiento hacia la médula del callo remodelado.
    - ``width``: diámetro del canal nutricio o anchura de la línea residual del callo en consolidación.
    - ``angle_deg``: inclinación respecto a la perpendicular a la cortical del canal nutricio y de la línea
      residual; en la inserción, ángulo del tendón con el eje del hueso (signo = lado por el que llega).
    - ``residual_line``: el callo en consolidación conserva la línea de fractura.
    - ``irregularity``: rugosidad (rms, m) del contorno del callo.
    - ``tendon``: grosor del tendón de la inserción (0 = sin tendón).
    - ``seed``: semilla de los detalles aleatorios (espículas, rugosidad).
    """

    kind: str = "foramen_nutricio"
    position: float = 0.0
    length: float = 0.0
    height: float = 0.0
    endosteal: float = 0.0
    width: float = 0.8e-3
    angle_deg: float = 60.0
    residual_line: bool = False
    irregularity: float = 0.0
    tendon: float = 0.0
    seed: int = 0

    def __post_init__(self):
        if self.kind not in MIMIC_KINDS:
            raise ValueError(f"Imitador '{self.kind}' desconocido; usa uno de {MIMIC_KINDS}")

    @property
    def healing(self) -> bool:
        return self.kind in HEALING_KINDS

    def half_extent(self, cortex: float = 4e-3, core: bool = False) -> float:
        """Media extensión axial (m) que ocupa el imitador en un hueso de cortical ``cortex``.

        El canal nutricio cuenta también el vaso que asoma a las partes blandas (hasta 0.4 ``cortex`` por
        encima del periostio, es decir, 0.9 ``cortex`` desde el centro de la cortical); con ``core=True``, sólo
        su tramo dentro de la cortical (el de la máscara).
        """
        if self.kind == "foramen_nutricio":
            k = 0.5 if core else 0.9
            return k * cortex * np.tan(np.radians(abs(self.angle_deg))) + self.width
        return 0.5 * self.length


def random_mimic(rng: np.random.Generator, kind: str | None = None, kinds: Sequence[str] = MIMIC_KINDS,
                 position: float = 0.0) -> Mimic:
    """Imitador aleatorio (rangos en el docstring del módulo); ``position`` la decide quien lo coloca."""
    kind = kind or str(rng.choice(kinds))
    u = rng.uniform
    sign = float(rng.choice([-1.0, 1.0]))
    seed = int(rng.integers(0, 2**31 - 1))
    if kind == "foramen_nutricio":
        return Mimic(kind, position, width=float(u(0.4e-3, 1.2e-3)), angle_deg=sign * float(u(70.0, 85.0)),
                     seed=seed)
    if kind == "callo_remodelado":
        return Mimic(kind, position, length=float(u(10e-3, 25e-3)), height=float(u(0.5e-3, 2e-3)),
                     endosteal=float(u(0.0, 1e-3)), irregularity=float(u(0.02e-3, 0.1e-3)), seed=seed)
    if kind == "callo_en_consolidacion":
        return Mimic(kind, position, length=float(u(10e-3, 25e-3)), height=float(u(1e-3, 4e-3)),
                     irregularity=float(u(0.05e-3, 0.3e-3)), residual_line=bool(rng.random() < 0.5),
                     width=float(u(0.1e-3, 0.4e-3)), angle_deg=float(rng.normal(0.0, 15.0)), seed=seed)
    return Mimic(kind, position, length=float(u(4e-3, 12e-3)), height=float(u(0.3e-3, 1e-3)),
                 tendon=float(u(0.8e-3, 2e-3)), angle_deg=sign * float(u(5.0, 20.0)), seed=seed)


def _taper(u: np.ndarray) -> np.ndarray:
    """Perfil fusiforme: cos² en |u| < 1, cero fuera."""
    return np.where(np.abs(u) < 1.0, np.cos(0.5 * np.pi * np.clip(u, -1.0, 1.0)) ** 2, 0.0)


def _callus_profile(m: Mimic, xq: np.ndarray) -> np.ndarray:
    """Elevación (m, ≥ 0) del contorno del callo en las abscisas ``xq`` (fusiforme más su rugosidad)."""
    w = _taper((xq - m.position) / (0.5 * m.length))
    h = m.height * w
    if m.irregularity > 0:
        rough = RoughProfile(m.length, m.irregularity, 1.5e-3, np.random.default_rng(m.seed))
        h = h + rough(xq - m.position + 0.5 * m.length) * np.sqrt(w)
    return np.maximum(h, 0.0)


def _insertion_profile(m: Mimic, xq: np.ndarray) -> np.ndarray:
    """Desplazamiento del periostio (m; negativo = espícula hacia la sonda, positivo = muesca) de la inserción."""
    rng = np.random.default_rng(m.seed)
    n = int(rng.integers(3, 8))
    centers = m.position + rng.uniform(-0.5, 0.5, n) * m.length
    sigma = 0.5 * rng.uniform(0.4e-3, 1.2e-3, n)
    pit = rng.random(n) < 0.3  # ~30 % muescas, el resto espículas
    amp = np.where(pit, rng.uniform(0.2, 0.5, n), -rng.uniform(0.3, 1.0, n)) * m.height
    out = np.zeros_like(xq, dtype=float)
    for c, s, a in zip(centers, sigma, amp):
        out += a * np.exp(-0.5 * ((xq - c) / s) ** 2)
    return out


def mimic_offsets(mimics: Sequence[Mimic], xq: np.ndarray) -> np.ndarray | None:
    """Desplazamiento en profundidad (2, n) del periostio y el endostio cercanos por los imitadores de forma.

    Fila 0: periostio cercano (negativo = hacia la sonda); fila 1: endostio cercano (positivo = hacia la
    médula). ``None`` si ningún imitador cambia la forma del hueso. Sólo depende de ``xq`` (no de la malla).
    """
    shaped = [m for m in mimics if m.kind in _SHAPE_KINDS]
    if not shaped:
        return None
    off = np.zeros((2, xq.size))
    for m in shaped:
        if m.kind == "callo_remodelado":
            off[0] -= _callus_profile(m, xq)
            off[1] += m.endosteal * _taper((xq - m.position) / (0.5 * m.length))
        else:
            off[0] += _insertion_profile(m, xq)
    return off


def _layer_zeta(Z: np.ndarray, zs: np.ndarray) -> np.ndarray:
    """Profundidad relativa en la cortical cercana: 0 en el periostio, 1 en el endostio (extrapolada fuera)."""
    return (Z - zs[3][None, :]) / np.maximum(zs[4] - zs[3], 1e-9)[None, :]


def paint_mimics(mimics: Sequence[Mimic], X: np.ndarray, Z: np.ndarray, zs: np.ndarray, zs_plain: np.ndarray,
                 labels: np.ndarray, masks: dict, periosteum: float = 0.15e-3) -> None:
    """Dibuja los imitadores en ``labels`` y su máscara en ``masks["mimic"]``.

    ``zs`` son las interfaces con los imitadores de forma y ``zs_plain`` sin ellos (la diferencia es el hueso
    nuevo o la cortical irregular). No se tocan las celdas de la fractura ni de su hematoma.
    """
    t = TISSUE_INDEX
    soft_idx = [t[k] for k in _SOFT]
    protected = masks["fracture"] | masks["hematoma"]
    mask = masks.setdefault("mimic", np.zeros(labels.shape, dtype=bool))
    x = X[0]
    for m in mimics:
        near = np.abs(X - m.position) <= m.half_extent(float(np.interp(m.position, x, zs[4] - zs[3])))
        if m.kind in _SHAPE_KINDS:
            lo, hi = np.minimum(zs[3], zs_plain[3]), np.maximum(zs[3], zs_plain[3])
            changed = (Z >= lo[None, :]) & (Z < hi[None, :])
            lo, hi = np.minimum(zs[4], zs_plain[4]), np.maximum(zs[4], zs_plain[4])
            changed |= (Z >= lo[None, :]) & (Z < hi[None, :])
            mask |= changed & near
            if m.kind == "insercion" and m.tendon > 0:
                _tendon(m, X, Z, zs, labels, soft_idx, protected)
        elif m.kind == "foramen_nutricio":
            _nutrient_canal(m, X, Z, zs, labels, mask, soft_idx, protected)
        else:
            _healing_callus(m, X, Z, zs, labels, mask, soft_idx, protected, periosteum)


def _line(X, Z, x0: float, z0: float, angle_deg: float):
    """Coordenadas (a lo largo, a través) respecto a una recta por (x0, z0) inclinada ``angle_deg`` de la vertical."""
    th = np.radians(angle_deg)
    return (X - x0) * np.sin(th) + (Z - z0) * np.cos(th), (X - x0) * np.cos(th) - (Z - z0) * np.sin(th)


def _nutrient_canal(m: Mimic, X, Z, zs, labels, mask, soft_idx, protected) -> None:
    """Canal oblicuo liso, lleno de sangre, que cruza la cortical cercana y asoma un poco a cada lado."""
    t = TISSUE_INDEX
    x = X[0]
    zc = 0.5 * float(np.interp(m.position, x, zs[3]) + np.interp(m.position, x, zs[4]))
    _, across = _line(X, Z, m.position, zc, m.angle_deg)
    zeta = _layer_zeta(Z, zs)
    canal = (np.abs(across) <= 0.5 * m.width) & (zeta >= -0.4) & (zeta <= 1.08) & ~protected
    fillable = np.isin(labels, [t["cortical_bone"], t["trabecular_bone"], t["marrow"], t["red_marrow"], *soft_idx])
    canal &= fillable
    labels[canal] = t["blood"]
    mask |= canal & (zeta >= 0.0) & (zeta <= 1.0)


def _healing_callus(m: Mimic, X, Z, zs, labels, mask, soft_idx, protected, periosteum: float) -> None:
    """Collar de hueso inmaduro sobre el periostio (con su periostio encima) y, si la hay, la línea residual."""
    t = TISSUE_INDEX
    x = X[0]
    top = zs[3][None, :]
    h = _callus_profile(m, x)[None, :]
    lens = np.isin(labels, soft_idx) & (h > 0) & (Z < top) & (Z >= top - h) & ~protected
    labels[lens] = t["trabecular_bone"]
    cover = (h > 0) & (Z < top - h) & (Z >= top - h - periosteum) & np.isin(labels, [t["muscle"], t["fat"],
                                                                                      t["fascia"]])
    labels[cover] = t["periosteum"]
    mask |= lens
    if m.residual_line:
        z0 = float(np.interp(m.position, x, zs[3]))
        _, across = _line(X, Z, m.position, z0, m.angle_deg)
        zeta = _layer_zeta(Z, zs)
        line = (np.abs(across) <= 0.5 * m.width) & (zeta <= 1.0) & (lens | (zeta >= 0.0)) & ~protected
        line &= np.isin(labels, [t["cortical_bone"], t["trabecular_bone"]])
        labels[line] = t["epiphyseal_cartilage"]
        mask |= line


def _tendon(m: Mimic, X, Z, zs, labels, soft_idx, protected) -> None:
    """Tendón que llega en oblicuo a la inserción por las partes blandas (no entra en la máscara)."""
    x = X[0]
    z0 = float(np.interp(m.position, x, zs[3]))
    th = np.radians(abs(m.angle_deg))
    side = 1.0 if m.angle_deg >= 0 else -1.0
    # Eje del tendón: sale de la inserción hacia el lado ``side`` y sube hacia la piel con ángulo ``th``
    along = side * (X - m.position) * np.cos(th) - (Z - z0) * np.sin(th)
    across = side * (X - m.position) * np.sin(th) + (Z - z0) * np.cos(th)
    band = (np.abs(across + 0.5 * m.tendon) <= 0.5 * m.tendon) & (along >= 0.0) & (along <= 12e-3)
    band &= np.isin(labels, soft_idx) & (Z < zs[3][None, :]) & ~protected
    # Colágeno denso como la fascia (fluido): el «tendon» del atlas tiene onda S de 500 m/s que la malla del
    # ecógrafo no resuelve (dispersión numérica)
    labels[band] = TISSUE_INDEX["fascia"]


# --------------------------------------------------------------------------
# Vista transversal (eje corto)
# --------------------------------------------------------------------------
@dataclass
class RingMimic:
    """Imitador de fractura en el corte transversal (``cross_section_limb``).

    El corte es perpendicular al eje del hueso, así que cada imitador sale como su sección:

    - ``foramen_nutricio``: el canal oblicuo cortado de través es un agujero elíptico lleno de sangre dentro de
      la cortical, a la profundidad relativa ``depth`` (0 = periostio, 1 = endostio) que corresponda al punto
      del recorrido que cae en el corte. Su eje tangencial mide ``width`` y el radial ``width / sin(obliquity)``
      (el canal corre ``obliquity_deg`` respecto a la perpendicular a la cortical, casi a lo largo del eje).
    - ``callo_remodelado``: engrosamiento de la cortical de ``height`` (y ``endosteal`` hacia la médula) en un
      arco ``arc_deg`` centrado en ``angle_deg`` (perfil cos², más la rugosidad ``irregularity``).
    - ``callo_en_consolidacion``: collar de hueso inmaduro (trabecular) de ``height`` sobre el arco, con el
      periostio encima; ``residual_line``: línea radial de fibrocartílago de anchura ``width`` que cruza el
      collar y la cortical a ``line_offset_deg`` del centro del arco.
    - ``insercion``: espículas y muescas (hasta ``height``) en un arco de ``arc_deg`` y el tendón cortado de
      través (elipse de colágeno denso de grosor ``tendon``) apoyado en la cortical.

    ``angle_deg``: dirección desde el centro del hueso (0 = hacia la sonda, como ``RingFracture``).
    ``seed``: semilla de los detalles aleatorios (espículas, rugosidad).
    """

    kind: str = "foramen_nutricio"
    angle_deg: float = 0.0
    arc_deg: float = 60.0
    height: float = 0.0
    endosteal: float = 0.0
    width: float = 0.8e-3
    depth: float = 0.5
    obliquity_deg: float = 60.0
    residual_line: bool = False
    line_offset_deg: float = 0.0
    irregularity: float = 0.0
    tendon: float = 0.0
    bone_index: int = 0
    seed: int = 0

    def __post_init__(self):
        if self.kind not in MIMIC_KINDS:
            raise ValueError(f"Imitador '{self.kind}' desconocido; usa uno de {MIMIC_KINDS}")

    @property
    def healing(self) -> bool:
        return self.kind in HEALING_KINDS

    def half_arc(self, radius: float) -> float:
        """Media extensión angular (rad) del imitador en un hueso de radio ``radius``."""
        if self.kind == "foramen_nutricio":
            return 0.5 * self.width / max(radius, 1e-6) + 1e-3 / max(radius, 1e-6)
        return np.radians(0.5 * self.arc_deg)


def random_ring_mimic(rng: np.random.Generator, kind: str | None = None, kinds: Sequence[str] = MIMIC_KINDS,
                      angle_deg: float = 0.0, radius: float = 10e-3, bone_index: int = 0) -> RingMimic:
    """Imitador aleatorio del corte transversal, con los rangos de ``random_mimic`` (orden de magnitud, sin
    verificar) llevados a la sección.

    Las extensiones a lo largo de la superficie (10-25 mm de los callos, 4-12 mm de la inserción) pasan a arco
    con el radio ``radius`` del hueso (hasta 270°: el callo puede rodear casi todo el hueso). El corte cae
    cerca del centro del callo, así que su altura es la máxima del rango.
    """
    kind = kind or str(rng.choice(kinds))
    u = rng.uniform
    seed = int(rng.integers(0, 2**31 - 1))

    def arc(lo: float, hi: float) -> float:
        return float(min(np.degrees(u(lo, hi) / max(radius, 1e-6)), 270.0))

    if kind == "foramen_nutricio":
        return RingMimic(kind, angle_deg, width=float(u(0.4e-3, 1.2e-3)), depth=float(u(0.15, 0.85)),
                         obliquity_deg=float(u(70.0, 85.0)), bone_index=bone_index, seed=seed)
    if kind == "callo_remodelado":
        return RingMimic(kind, angle_deg, arc(10e-3, 25e-3), height=float(u(0.5e-3, 2e-3)),
                         endosteal=float(u(0.0, 1e-3)), irregularity=float(u(0.02e-3, 0.1e-3)),
                         bone_index=bone_index, seed=seed)
    if kind == "callo_en_consolidacion":
        return RingMimic(kind, angle_deg, arc(10e-3, 25e-3), height=float(u(1e-3, 4e-3)),
                         irregularity=float(u(0.05e-3, 0.3e-3)), residual_line=bool(rng.random() < 0.5),
                         width=float(u(0.1e-3, 0.4e-3)), line_offset_deg=float(rng.normal(0.0, 15.0)),
                         bone_index=bone_index, seed=seed)
    return RingMimic(kind, angle_deg, arc(4e-3, 12e-3), height=float(u(0.3e-3, 1e-3)), tendon=float(u(0.8e-3, 2e-3)),
                     line_offset_deg=float(rng.choice([-1.0, 1.0]) * u(0.2, 0.5)), bone_index=bone_index, seed=seed)


def _wrap(a: np.ndarray) -> np.ndarray:
    return (a + np.pi) % (2.0 * np.pi) - np.pi


def _arc_weight(m: RingMimic, th: np.ndarray) -> np.ndarray:
    """Perfil cos² del imitador a lo largo del arco (1 en su centro, 0 fuera de ``arc_deg``)."""
    return _taper(_wrap(th - np.radians(m.angle_deg)) / np.radians(0.5 * m.arc_deg))


def _arc_rough(m: RingMimic, th: np.ndarray, radius: float) -> np.ndarray:
    """Rugosidad (m) del contorno del imitador en las direcciones ``th`` (cero sin ``irregularity``)."""
    if m.irregularity <= 0:
        return np.zeros_like(th)
    length = np.radians(m.arc_deg) * radius
    rough = RoughProfile(length, m.irregularity, 1.5e-3, np.random.default_rng(m.seed))
    return rough(np.clip(_wrap(th - np.radians(m.angle_deg)) * radius + 0.5 * length, 0.0, length))


def ring_mimic_offsets(mimics: Sequence[RingMimic], bone_index: int, radius: float):
    """Funciones ``(d_out, d_in, lift)`` de la dirección ``th`` (rad) para el hueso ``bone_index``, o ``None``.

    ``d_out``: desplazamiento hacia fuera del periostio (callo remodelado, inserción: hueso cortical);
    ``d_in``: del endostio (negativo = la cortical crece hacia la médula); ``lift``: collar de hueso inmaduro
    del callo en consolidación sobre el periostio (el periostio de partes blandas sube con él).
    """
    mine = [m for m in mimics if m.bone_index == bone_index and m.kind != "foramen_nutricio"]
    if not mine:
        return None

    def d_out(th):
        out = np.zeros_like(th, dtype=float)
        for m in mine:
            w = _arc_weight(m, th)
            if m.kind == "callo_remodelado":
                out += np.maximum(m.height * w + _arc_rough(m, th, radius) * np.sqrt(w), 0.0)
            elif m.kind == "insercion":
                s = _wrap(th - np.radians(m.angle_deg)) * radius
                out -= _insertion_profile(
                    Mimic("insercion", 0.0, length=np.radians(m.arc_deg) * radius, height=m.height, seed=m.seed), s)
        return out

    def d_in(th):
        out = np.zeros_like(th, dtype=float)
        for m in mine:
            if m.kind == "callo_remodelado":
                out -= m.endosteal * _arc_weight(m, th)
        return out

    def lift(th):
        out = np.zeros_like(th, dtype=float)
        for m in mine:
            if m.kind == "callo_en_consolidacion":
                w = _arc_weight(m, th)
                out += np.maximum(m.height * w + _arc_rough(m, th, radius) * np.sqrt(w), 0.0)
        return out

    return d_out, d_in, lift


def paint_ring_mimics(mimics: Sequence[RingMimic], X: np.ndarray, Z: np.ndarray, bones, geoms, labels: np.ndarray,
                      masks: dict) -> None:
    """Dibuja lo que no es forma del hueso (canal, collar, línea residual, tendón) y la máscara ``mimic``.

    ``bones``: ``BoneSpec`` de la sección; ``geoms[i]``: ``(rb, th, r_out0, r_out, r_in0, r_in, r_lift)`` del
    hueso ``i`` (radios sin y con los imitadores de forma; iguales si no lleva ninguno). No se tocan las
    celdas de la fractura ni de su hematoma.
    """
    t = TISSUE_INDEX
    soft_idx = [t[k] for k in _SOFT]
    protected = masks["fracture"] | masks["hematoma"]
    mask = masks.setdefault("mimic", np.zeros(labels.shape, dtype=bool))
    cort, trab = t["cortical_bone"], t["trabecular_bone"]
    for m in mimics:
        b = bones[m.bone_index]
        bx, bz = b.center
        rb, th, r_out0, r_out, r_in0, r_in, r_lift = geoms[m.bone_index]
        phi = np.radians(m.angle_deg)
        ux, uz = np.sin(phi), -np.cos(phi)
        if m.kind == "foramen_nutricio":
            rc = b.outer_radius - m.depth * b.cortex
            px, pz = bx + ux * rc, bz + uz * rc
            tan_ = (X - px) * uz - (Z - pz) * ux
            rad_ = (X - px) * ux + (Z - pz) * uz
            semi_r = 0.5 * m.width / max(np.sin(np.radians(abs(m.obliquity_deg))), 0.2)
            hole = ((tan_ / (0.5 * m.width)) ** 2 + (rad_ / semi_r) ** 2 <= 1.0) & ~protected
            hole &= np.isin(labels, [cort, trab, t["marrow"], t["red_marrow"], *soft_idx])
            labels[hole] = t["blood"]
            mask |= hole & (rb <= r_out) & (rb >= r_in)
            continue
        near = np.abs(_wrap(th - phi)) <= np.radians(0.5 * m.arc_deg)
        if m.kind in _SHAPE_KINDS:
            changed = ((rb > np.minimum(r_out0, r_out)) & (rb <= np.maximum(r_out0, r_out)))
            changed |= (rb > np.minimum(r_in0, r_in)) & (rb <= np.maximum(r_in0, r_in))
            mask |= changed & near & ~protected
            if m.kind == "insercion" and m.tendon > 0:
                # Tendón cortado de través: elipse aplanada (3 × grosor de ancho) apoyada en la cortical, a un
                # lado del centro de la inserción (``line_offset_deg`` en fracción del arco)
                a = phi + m.line_offset_deg * np.radians(m.arc_deg)
                rc = b.outer_radius + 0.5 * m.tendon + 0.05e-3
                cx, cz = bx + np.sin(a) * rc, bz - np.cos(a) * rc
                tan_ = (X - cx) * (-np.cos(a)) - (Z - cz) * np.sin(a)
                rad_ = (X - cx) * np.sin(a) + (Z - cz) * (-np.cos(a))
                tendon = ((tan_ / (1.5 * m.tendon)) ** 2 + (rad_ / (0.5 * m.tendon)) ** 2 <= 1.0)
                labels[tendon & np.isin(labels, soft_idx) & ~protected] = t["fascia"]
            continue
        # Callo en consolidación: el hueso se pintó hasta ``r_lift``; el collar es hueso inmaduro (trabecular)
        collar = (rb > r_out) & (rb <= r_lift) & (labels == cort) & near & ~protected
        labels[collar] = trab
        mask |= collar
        if m.residual_line:
            a = phi + np.radians(m.line_offset_deg)
            across = (X - bx) * (-np.cos(a)) - (Z - bz) * np.sin(a)
            along = (X - bx) * np.sin(a) + (Z - bz) * (-np.cos(a))
            line = (np.abs(across) <= 0.5 * m.width) & (along > 0) & (rb >= r_in) & (rb <= r_lift) & ~protected
            line &= np.isin(labels, [cort, trab])
            labels[line] = t["epiphyseal_cartilage"]
            mask |= line
