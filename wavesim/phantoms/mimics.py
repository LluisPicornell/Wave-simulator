"""Imitadores de fractura (negativos difíciles) del corte longitudinal.

Anatomía normal o secuelas antiguas que la ecografía puede confundir con una fractura aguda. Un detector
entrenado sólo con huesos lisos aprende que «cualquier interrupción o bulto de la cortical es fractura»; con
estos imitadores en las muestras negativas (y también en las positivas, para que su presencia no sea un atajo)
tiene que aprender la diferencia.

- ``foramen_nutricio``: canal vascular que atraviesa la cortical cercana en oblicuo, lleno de sangre (arteria y
  venas nutricias). Liso, sin escalón ni hematoma: en ecografía, una línea hipoecoica oblicua que interrumpe la
  cortical. Diámetro 0.4-1.2 mm e inclinación 45-70° respecto a la perpendicular a la cortical (el canal recorre
  varios milímetros a lo largo del hueso). **Valores sin verificar** (orden de magnitud de los estudios de
  forámenes en hueso seco, de 0.5-1.5 mm; la inclinación es una estimación).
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
        return Mimic(kind, position, width=float(u(0.4e-3, 1.2e-3)), angle_deg=sign * float(u(45.0, 70.0)),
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
    fillable = np.isin(labels, [t["cortical_bone"], t["trabecular_bone"], t["marrow"], *soft_idx])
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
