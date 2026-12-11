"""Vista transversal (eje corto) para el generador de datasets.

La sonda se apoya en la piel perpendicular al eje del hueso: el corte es una sección axial
(``phantoms.cross_section_limb``) y el hueso sale como un anillo, con la cortical cercana como un arco
hiperecoico y la sombra acústica debajo. Clínicamente se explora en las dos vistas; una red entrenada sólo con
cortes longitudinales no ha visto nunca este aspecto.

La anatomía sale del mismo ``LimbSpec`` del paciente que la vista longitudinal (``cross_spec_from_limb``): el
hueso explorado tiene la cortical y el diámetro medular del paciente y queda bajo piel, grasa y músculo de sus
grosores; el resto de huesos del preset (peroné, cúbito) se escala con él. Se genera la sección completa a la
``dx`` de la ecografía y se recorta una ventana de la anchura y profundidad de la imagen centrada sobre el
hueso, con el gel de acoplamiento (``standoff``) entre la sonda y la piel, igual que el corte longitudinal.

Niños: anatomía del niño (grosores, mineralización, porosidad, periostio y médula roja), corte por la diáfisis
o la metáfisis sin fisis, las fracturas de ``RING_FRACTURE_KINDS`` y las pediátricas que tienen sección
(``RING_PEDIATRIC_KINDS``: rodete, tallo verde, niño que empieza a andar y hematoma subperióstico). Las de
Salter-Harris y la deformación plástica no la tienen (ver ``pediatric.RING_PEDIATRIC_KINDS``).

Imitadores de fractura (``mimics.RingMimic``): foramen nutricio, callos e inserción cortados de través.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

import numpy as np

from ..core.grid import Grid2D
from ..phantoms import CROSS_PRESETS, CrossSectionSpec, LimbSpec, RingFracture, cross_section_limb
from ..phantoms.limb import CORTICAL_FRACTURE_KINDS, RING_FRACTURE_KINDS, random_ring_fracture
from ..phantoms.mimics import RingMimic, random_ring_mimic
from ..phantoms.pediatric import PEDIATRIC_EQUIVALENT, RING_PEDIATRIC_KINDS, random_pediatric_ring_fracture
from ..phantoms.phantom import TISSUE_INDEX, Phantom
from ..phantoms.realism import resolve_realism

VIEWS = ("longitudinal", "transverse")
#: Sección axial de cada preset longitudinal (el hueso explorado es el primero de ``bones``).
CROSS_FOR = {"tibia": "pierna", "tibia_metafisis": "pierna", "antebrazo": "antebrazo", "muslo": "muslo"}
#: Fracturas del corte transversal: grieta radial a través de la cortical (``RingFracture``).
TRANSVERSE_KINDS = RING_FRACTURE_KINDS
_RING_CRACK = "longitudinal/espiroidea"


def cross_spec_from_limb(spec: LimbSpec) -> tuple[CrossSectionSpec, int]:
    """Sección axial equivalente al paciente ``spec`` y el índice del hueso explorado.

    Radio exterior del hueso = (cortical cercana + médula + cortical lejana) / 2; los demás huesos y los vasos del
    preset se escalan con él y la sección se gira para dejar el hueso explorado arriba (x = 0). Piel y grasa son
    las del paciente y el hueso se desplaza en profundidad para que su superficie quede a piel + grasa + músculo
    bajo la piel de encima. Si otro hueso se saliera del músculo, se
    agranda la extremidad (de 0.5 en 0.5 mm) hasta que quepa.
    """
    name = {v: k for k, v in PEDIATRIC_EQUIVALENT.items()}.get(spec.name, spec.name)
    base = CROSS_PRESETS[CROSS_FOR.get(name, "pierna")]
    t = 0
    far = spec.cortex if spec.far_cortex is None else spec.far_cortex
    radius = 0.5 * (spec.cortex + spec.medulla + far)
    s = radius / base.bones[t].outer_radius
    # Se gira la sección para que el hueso explorado quede justo debajo de la sonda (en x = 0): la sonda se
    # apoya perpendicular a la piel que lo cubre, no en la parte alta de la extremidad.
    phi = np.arctan2(base.bones[t].center[0], -base.bones[t].center[1])

    def place(x: float, z: float) -> tuple[float, float]:
        rho, a = np.hypot(x, z) * s, np.arctan2(x, -z) - phi
        return float(rho * np.sin(a)), float(-rho * np.cos(a))

    bones = [replace(b, center=place(*b.center), outer_radius=b.outer_radius * s,
                     cortex=min(b.cortex * s, b.outer_radius * s - 0.5e-3)) for b in base.bones]
    medullary = "trabecular_bone" if spec.trabecular >= 0.25 * spec.medulla else spec.medullary
    bones[t] = replace(bones[t], cortex=min(0.5 * (spec.cortex + far), radius - 0.5e-3), medullary=medullary)
    depth = spec.skin + spec.fat + spec.muscle  # de la piel a la superficie del hueso
    bx, bz = bones[t].center
    r = base.radius * s
    for _ in range(400):
        dz = -np.sqrt(max(r**2 - bx**2, 0.0)) + depth - (bz - radius)
        r_mus = r - spec.skin - spec.fat
        ok = np.hypot(bx, bz + dz) + radius <= r - spec.skin - 0.3e-3
        ok &= all(np.hypot(b.center[0], b.center[1] + dz) + b.outer_radius <= r_mus - 0.5e-3
                  for k, b in enumerate(bones) if k != t)
        if ok:
            break
        r += 0.5e-3
    bones = [replace(b, center=(b.center[0], b.center[1] + dz)) for b in bones]
    vessels = tuple((p[0], p[1] + dz, vr) for p, vr in ((place(vx, vz), vr) for vx, vz, vr in base.vessels))
    return replace(base, radius=float(r), skin=spec.skin, fat=spec.fat, bones=tuple(bones), vessels=vessels,
                   body=spec.body), t


def transverse_kinds(kinds: Sequence[str] | None, child: bool = False) -> tuple[str, ...]:
    """Tipos de fractura del corte transversal para los pedidos (``None`` = todos los de la población).

    Las fracturas corticales del corte longitudinal se ven aquí como la grieta radial de ``RingFracture``;
    las pediátricas con sección (``RING_PEDIATRIC_KINDS``) se mantienen y el resto se descartan. ``child``:
    con ``kinds=None``, un niño puede tener además las pediátricas.
    """
    if kinds is None:
        return TRANSVERSE_KINDS + (RING_PEDIATRIC_KINDS if child else ())
    out = [k for k in kinds if k in TRANSVERSE_KINDS or k in RING_PEDIATRIC_KINDS]
    if any(k in CORTICAL_FRACTURE_KINDS for k in kinds) and _RING_CRACK not in out:
        out.insert(0, _RING_CRACK)
    return tuple(out)


def draw_ring_fracture(rng: np.random.Generator, kinds: Sequence[str], bone_index: int = 0) -> RingFracture:
    """Fractura transversal al azar entre ``kinds``, con grietas de al menos una celda (como el longitudinal)."""
    if not any(k in RING_PEDIATRIC_KINDS for k in kinds):
        return replace(random_ring_fracture(rng, kinds=kinds, bone_index=bone_index), min_gap_cells=1.0)
    kind = str(rng.choice(kinds))
    if kind in RING_PEDIATRIC_KINDS:
        return random_pediatric_ring_fracture(rng, kind, bone_index=bone_index)
    return replace(random_ring_fracture(rng, kind, bone_index=bone_index), min_gap_cells=1.0)


#: Ángulo máximo (grados, desde la vertical) del centro de un imitador transversal: bajo la sonda.
RING_MIMIC_MAX_ANGLE = 35.0
#: Separación mínima (m, a lo largo de la superficie) entre un imitador transversal y la fractura.
_RING_CLEARANCE = 2e-3


def draw_ring_mimic(rng: np.random.Generator, spec: LimbSpec, fracture: RingFracture | None, kinds: Sequence[str],
                    scale: float = 1.0) -> RingMimic:
    """Imitador del corte transversal al azar entre ``kinds``, en la cara del hueso que mira a la sonda.

    El centro se sortea a ±``RING_MIMIC_MAX_ANGLE`` de la vertical y, si hay fractura, a ``_RING_CLEARANCE``
    de su grieta (o de su arco) a lo largo de la superficie; en las muestras sin fractura se sortea un ángulo de
    fractura «virtual» (como el de ``random_ring_fracture``) y se aplica la misma regla, para que la posición no
    delate la etiqueta. ``scale``: talla relativa del niño (altura y grosores; los arcos ya salen del radio
    de su hueso). Si en 50 intentos no hay sitio, se usa el ángulo más alejado de la fractura.
    """
    cs, t = cross_spec_from_limb(spec)
    radius = cs.bones[t].outer_radius
    m = random_ring_mimic(rng, kinds=kinds, radius=radius, bone_index=t)
    if scale != 1.0:
        m = replace(m, height=m.height * scale, endosteal=m.endosteal * scale, tendon=m.tendon * scale)
    ref = float(rng.uniform(-45.0, 45.0))
    half_fr = 0.0
    if fracture is not None:
        ref = fracture.angle_deg
        half_fr = np.radians(0.5 * fracture.arc_deg) if (fracture.buckle > 0 or fracture.subperiosteal > 0) else 0.0
    half = m.half_arc(radius)
    best, best_margin = 0.0, -np.inf
    for _ in range(50):
        a = float(rng.uniform(-RING_MIMIC_MAX_ANGLE, RING_MIMIC_MAX_ANGLE))
        d = abs((a - ref + 180.0) % 360.0 - 180.0)
        margin = (np.radians(d) - half - half_fr) * radius - _RING_CLEARANCE
        if margin >= 0:
            return replace(m, angle_deg=a)
        if margin > best_margin:
            best, best_margin = a, margin
    return replace(m, angle_deg=best)


def _crop(ph: Phantom, i0: int, j0: int, nx: int, nz: int, x0: float, z0: float) -> Phantom:
    sel = (slice(j0, j0 + nz), slice(i0, i0 + nx))
    grid = Grid2D(nx, nz, ph.grid.dx, x0, z0)
    het = ph.heterogeneity[sel] if ph.heterogeneity is not None else None
    por = ph.porosity[sel] if ph.porosity is not None else None
    return Phantom(grid, ph.labels[sel].copy(), {k: m[sel].copy() for k, m in ph.masks.items()}, het, dict(ph.meta),
                   por, ph.pore_fill, ph.mineralization)


def transverse_phantom(spec: LimbSpec, fracture: RingFracture | None, width: float, depth: float, dx: float,
                       seed: int, realism="realista", mimics: Sequence[RingMimic] = ()) -> Phantom:
    """Ventana ``width`` × ``depth`` de la sección axial del paciente, con la sonda arriba y centrada en el hueso.

    Mismas coordenadas que ``longitudinal_limb`` (x en ±width/2, z = 0 en la sonda, gel ``spec.standoff``
    hasta la piel). ``meta`` lleva ``view="transverse"``, la sección completa (``spec``, ``fracture``) y
    ``bone_top_depth``/``skin_depth`` en la ventana.
    """
    cs, t = cross_spec_from_limb(spec)
    real = resolve_realism(realism)
    if real is not None:
        # Como en ``longitudinal_limb``: porosidad y periostio del niño (el tipo de cuerpo lo aplica la sección)
        if spec.porosity_scale != 1.0:
            real = real.scaled(spec.porosity_scale)
        if real.soft is not None and spec.periosteum > 0:
            real = replace(real, soft=replace(real.soft, periosteum=spec.periosteum))
    full = cross_section_limb(cs, fracture, dx=dx, seed=seed, realism=real, mimics=mimics)
    g = full.grid
    bx, bz = cs.bones[t].center
    i_c = int(round((bx - g.x0) / dx))
    col = full.labels[:, i_c]
    j_skin = int(np.argmax(col != TISSUE_INDEX[cs.background]))
    nx, nz = max(int(round(width / dx)), 1), max(int(round(depth / dx)), 1)
    i0 = i_c - nx // 2
    j0 = j_skin - int(round(spec.standoff / dx))
    if i0 < 0 or j0 < 0 or i0 + nx > g.nx or j0 + nz > g.nz:
        raise ValueError("La ventana de la vista transversal se sale de la sección: reduce width o depth")
    ph = _crop(full, i0, j0, nx, nz, -width / 2, 0.0)
    ph.mineralization = spec.mineralization
    z_win = g.z0 + j0 * dx
    ph.meta.update(view="transverse", window_origin=(float(g.x0 + i0 * dx), float(z_win)), bone_index=t,
                   bone_top_depth=float(bz - cs.bones[t].outer_radius - z_win),
                   bone_bottom_depth=float(bz + cs.bones[t].outer_radius - z_win),
                   skin_depth=float(g.z0 + j_skin * dx - z_win), limb_spec_name=spec.name)
    if spec.age is not None:
        ph.meta.update(age=spec.age, sex=spec.sex, mineralization=spec.mineralization)
    return ph
