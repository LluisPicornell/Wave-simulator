"""Fracturas ``Fracture3D`` en cualquier hueso del atlas, en coordenadas del hueso.

Marco del hueso (``atlas.bone_frame``): x a lo largo del eje desde
``Bone.axis_start`` hacia ``axis_end`` con **x = 0 en el punto medio del eje**;
-z = cara anterior (el lado 0 de ``arc_center_deg``; en el pie, el dorso) e y
completa el triedro. Los parámetros tienen el significado de ``limb_3d``
(``phantoms.limb3d_full``): la grieta es el mismo plano rugoso (mismo flujo
aleatorio por semilla), con el mismo grosor, profundidad (``depth_fraction`` o
``span``), arco, hélice espiroidea, desplazamiento del fragmento distal, edema de
médula, reacciones perióstica y endóstica, microfracturas y manguito de
hematoma, y las mismas máscaras ("fracture", "hematoma", "edema").

Diferencia con ``limb_3d``: allí el hueso es un tubo de radio conocido; aquí es
la malla real. La grieta, el edema y el desplazamiento usan las celdas reales
del hueso (``part_map``); lo que necesita un radio (profundidad de la grieta,
lentes de reacción, manguito de hematoma) usa un cilindro equivalente local: el
centro y el radio mediano de la sección de la malla en x = ``position``, y la
cortical de ``mapping.BONE_CORTEX`` en ese punto.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..phantoms.limb import EDEMA_POCKET_RADIUS, MEDULLARY_TISSUES, Fracture
from ..phantoms.limb3d_full import Fracture3D, _sample_ellipsoid, _wrap, _Zone
from ..phantoms.phantom import TISSUE_INDEX
from ..phantoms.roughness import RoughSurface
from .mapping import resolve

_T = TISSUE_INDEX


def _stream(seed: int, key: int) -> np.random.Generator:
    # mismos subflujos que ``limb3d_full._stream`` (fracture = 4, edema = 5, microcracks = 6)
    return np.random.default_rng([int(seed), 0x3D11, key])


@dataclass
class FractureGeometry:
    """Geometría continua de una fractura en un hueso del atlas."""

    part_index: int
    fr: Fracture3D
    origin: np.ndarray       # punto medio del eje (cuerpo)
    R: np.ndarray            # columnas: ejes x, y, z del hueso en coordenadas del cuerpo
    yc: float
    zc: float
    Ro: float
    cortex: float
    crack: RoughSurface
    shift_body: np.ndarray

    @classmethod
    def build(cls, atlas, bone_name: str, fr: Fracture3D | Fracture, seed: int = 0) -> "FractureGeometry":
        if isinstance(fr, Fracture):
            fr = Fracture3D.from_2d(fr)
        if bone_name not in atlas._by_name:
            raise KeyError(f"Hueso desconocido '{bone_name}'")
        i = atlas._by_name[bone_name]
        p = atlas.parts[i]
        if p.bone is None:
            raise ValueError(f"'{bone_name}' no es un hueso")
        f = p.frame
        R = f["R"]
        V = (p.vertices.astype(np.float64) - f["mid"]) @ R
        half = max(2e-3, 0.03 * f["length"])
        sel = np.abs(V[:, 0] - fr.position) < half
        while sel.sum() < 8 and half < f["length"]:
            half *= 2
            sel = np.abs(V[:, 0] - fr.position) < half
        if sel.sum() < 3:
            raise ValueError(f"La posición {fr.position} m está fuera del hueso '{bone_name}'")
        yc, zc = (float(v) for v in V[sel, 1:].mean(0))
        Ro = float(np.median(np.hypot(V[sel, 1] - yc, V[sel, 2] - zc)))
        from .atlas import diaphysis_weight

        b = p.bone
        s = (fr.position + 0.5 * f["length"]) / max(f["length"], 1e-9)
        w = float(diaphysis_weight(np.array([s]))[0]) if b.long else 1.0
        cortex = min((b.epiphysis + (b.diaphysis - b.epiphysis) * w) * atlas.body.cortex, 0.9 * Ro)
        crack_len = 4.0 * Ro + 10e-3
        if fr.spiral_pitch != 0:
            crack_len = max(crack_len, fr.crack_length + 10e-3)
            if fr.displacement != 0 or fr.displacement_y != 0:
                raise ValueError("La fractura espiroidea (spiral_pitch != 0) no admite desplazamiento")
        crack = RoughSurface(crack_len, crack_len, fr.roughness, max(fr.gap, 0.3e-3), _stream(seed, 4),
                             a0=-0.5 * crack_len, b0=-0.5 * crack_len)
        shift = R @ np.array([0.0, fr.displacement_y, fr.displacement])
        return cls(i, fr, f["mid"].copy(), R, yc, zc, Ro, cortex, crack, shift)

    @property
    def displaced(self) -> bool:
        return bool(np.any(self.shift_body != 0))

    def to_bone(self, pts: np.ndarray) -> np.ndarray:
        return (np.asarray(pts, np.float64) - self.origin) @ self.R

    def crack_distance(self, X, Y, Z, x_offset: float = 0.0, angle_deg: float | None = None):
        """Distancia con signo a la superficie de fractura (> 0: fragmento distal), como en ``limb_3d``."""
        th = np.radians(self.fr.angle_deg if angle_deg is None else angle_deg)
        xc = self.fr.position + x_offset
        along = (X - xc) * np.sin(th) + (Z - self.zc) * np.cos(th)
        across = (X - xc) * np.cos(th) - (Z - self.zc) * np.sin(th)
        return across - self.crack(along, Y - self.yc)

    def distal_side(self, pts_body: np.ndarray) -> np.ndarray:
        B = self.to_bone(pts_body)
        return self.crack_distance(B[:, 0], B[:, 1], B[:, 2]) > 0

    def box_body(self) -> np.ndarray:
        """Vértices (cuerpo) de la caja del hueso que puede tocar la fractura."""
        fr = self.fr
        reach = [fr.hematoma_length / 2, fr.edema_length / 2, fr.reaction_length / 2 + 2e-3,
                 abs(np.tan(np.radians(fr.angle_deg))) * 2 * self.Ro + fr.gap]
        if fr.spiral_pitch != 0:
            reach.append(fr.crack_length / 2 + fr.hematoma_thickness)
        reach += [abs(o) + abs(np.tan(np.radians(a))) * 2 * self.Ro + fr.gap for o, a in fr.extra_cracks]
        hx = max(reach) + fr.microcrack_length + 2e-3
        pad = max(fr.hematoma_thickness, fr.periosteal_reaction + 0.5e-3) + 2e-3
        hr = 1.6 * self.Ro + pad + float(np.abs(self.shift_body).max())
        c = np.array([[fr.position + sx * hx, self.yc + sy * hr, self.zc + sz * hr]
                      for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
        return self.origin + c @ self.R.T


def _soft_idx() -> np.ndarray:
    keys = {resolve(k) for k in ("muscle", "fat", "fascia", "periosteum", "tendon", "fat_visceral")}
    return np.array(sorted(_T[k] for k in keys), np.int16)


def apply_fractures(geoms, labels, part_map, masks, to_body, to_local, origin, dx, seed: int = 0) -> None:
    """Graba cada fractura en ``labels`` y en las máscaras del lienzo (orden de ``limb3d_full._apply_fracture``)."""
    soft = _soft_idx()
    med = np.array(sorted({_T[resolve(k)] for k in (*MEDULLARY_TISSUES, "red_marrow")}), np.int16)
    med_edema = np.append(med, _T["edema"])
    shape = labels.shape
    for g in geoms:
        corners = to_local(g.box_body())
        i0 = np.clip(np.floor((corners.min(0) - origin) / dx).astype(int), 0, None)
        i1 = np.minimum(np.ceil((corners.max(0) - origin) / dx).astype(int) + 1, np.array(shape[::-1]))
        if np.any(i1 <= i0):
            continue
        sl = (slice(i0[2], i1[2]), slice(i0[1], i1[1]), slice(i0[0], i1[0]))
        sub_shape = (i1[2] - i0[2], i1[1] - i0[1], i1[0] - i0[0])
        sub_origin = origin + i0 * dx
        kk, jj, ii = np.indices(sub_shape).reshape(3, -1)
        loc = np.stack([ii, jj, kk], 1) * dx + sub_origin
        B = g.to_bone(to_body(loc))
        X, Y, Z = (B[:, a].reshape(sub_shape) for a in range(3))
        out = labels[sl].copy()
        bone = part_map[sl] == g.part_index
        bm = {k: masks[k][sl].copy() for k in ("fracture", "hematoma", "edema")}
        _apply_one(g, X, Y, Z, out, bone, bm, soft, med, med_edema, dx, seed)
        labels[sl] = out
        for k, m in bm.items():
            masks[k][sl] = m


def _apply_one(g: FractureGeometry, X, Y, Z, out, bone, bm, soft, med, med_edema, dx, seed) -> None:
    fr = g.fr
    xc, yc, zc, Ro = fr.position, g.yc, g.zc, g.Ro
    ri_nom = Ro - g.cortex
    dist = g.crack_distance(X, Y, Z)
    sb = g.R.T @ g.shift_body  # desplazamiento en el marco del hueso
    distal = dist > 0
    # marco cilíndrico sano (fh) y con el fragmento distal desplazado (f)
    dy_h, dz_h = Y - yc, Z - zc
    r_h, th_h = np.hypot(dy_h, dz_h), np.arctan2(dy_h, -dz_h)
    dy = np.where(distal, dy_h - sb[1], dy_h)
    dz = np.where(distal, dz_h - sb[2], dz_h)
    r, th = np.hypot(dy, dz), np.arctan2(dy, -dz)
    cortical = bone & (out == _T["cortical_bone"])

    a_ref = np.radians(fr.arc_center_deg)
    ref = (np.sin(a_ref), -np.cos(a_ref))
    far = fr.far_side
    foc = (-ref[0], -ref[1]) if far else ref
    th_focus = a_ref + (np.pi if far else 0.0)

    def arc_ok(t):
        return np.abs(_wrap(t - th_focus)) <= 0.5 * np.radians(fr.arc_deg) + 1e-9

    helical = fr.spiral_pitch != 0
    if helical:
        twist = 0.0 if np.isinf(fr.spiral_pitch) else 2 * np.pi / fr.spiral_pitch
        d_helix = _wrap(th_h - th_focus - twist * (X - xc))
        along_helix = np.abs(X - xc) <= 0.5 * fr.crack_length

    if fr.span is None:
        proj_h = dy_h * ref[0] + dz_h * ref[1]
        away = -(fr.displacement_y * ref[0] + fr.displacement * ref[1])
        depth_ok = Ro - proj_h <= fr.depth_fraction * 2 * Ro + max(away, 0.0)
    else:
        proj = dy * ref[0] + dz * ref[1]
        u = (Ro - r) / max(g.cortex, 1e-9)
        zeta = np.where(proj > 0, u, 3.0 - u)
        zeta = np.where(r <= ri_nom, np.clip(1.5 - 0.5 * proj / max(ri_nom, 1e-9), 1.0, 2.0), zeta)
        depth_ok = (zeta >= fr.span[0]) & (zeta <= fr.span[1])

    crack = np.zeros(out.shape, bool)
    if fr.gap > 0:
        half_gap = 0.5 * max(fr.gap, fr.min_gap_cells * dx)
        if helical:
            sel = cortical & along_helix
            if fr.span is not None:
                u = (Ro - r_h) / max(g.cortex, 1e-9)
                sel &= (u >= fr.span[0]) & (u <= fr.span[1])
            crack = (np.abs(r_h * d_helix - g.crack(X - xc, r_h - Ro)) <= half_gap) & sel
        else:
            sel = bone & depth_ok & arc_ok(th)
            crack = (np.abs(dist) <= half_gap) & sel
            for off, ang in fr.extra_cracks:
                crack |= (np.abs(g.crack_distance(X, Y, Z, off, ang)) <= half_gap) & sel

    # Edema de médula
    ex = (1.0, 0.0, 0.0)
    if fr.edema_depth is None:
        zone = _Zone((xc, yc, zc), (ex, (0.0, 0.0, 1.0), (0.0, 1.0, 0.0)), (fr.edema_length / 2, Ro, Ro), False)
    else:
        e_pt = (xc, yc + foc[0] * ri_nom, zc + foc[1] * ri_nom)
        zone = _Zone(e_pt, (ex, (0.0, -foc[0], -foc[1]), (0.0, -foc[1], foc[0])),
                     (fr.edema_length / 2, fr.edema_depth, fr.edema_length / 2), True)
    zone_mask = np.zeros(out.shape, bool)
    if fr.edema_length > 0:
        zone_mask = zone.contains(X, Y, Z) & np.isin(out, med) & bone
        edema = zone_mask
        if fr.edema_fraction < 1.0:
            pockets = _pockets(zone, fr.edema_fraction, _stream(seed, 5), X, Y, Z)
            edema = zone_mask & ((out != _T["trabecular_bone"]) | pockets)
        out[edema] = _T["edema"]
        bm["edema"] |= edema

    # Reacciones
    half_len = fr.reaction_length / 2
    dth = _wrap(th_h - th_focus)
    if fr.endosteal_reaction > 0:
        q = ((X - xc) / half_len) ** 2 + ((ri_nom - r_h) / fr.endosteal_reaction) ** 2 + (ri_nom * dth / half_len) ** 2
        lens = np.isin(out, med_edema) & bone & (q <= 1.0)
        out[lens] = _T["cortical_bone"]
        bm["edema"] &= ~lens
    if fr.periosteal_reaction > 0:
        def lens_of(lx, t):
            return ((X - xc) / lx) ** 2 + ((r_h - Ro) / t) ** 2 + (Ro * dth / lx) ** 2 <= 1.0

        lens = np.isin(out, soft) & lens_of(half_len, fr.periosteal_reaction)
        out[lens] = _T["trabecular_bone"]
        rim = np.isin(out, soft) & lens_of(half_len + 2e-3, fr.periosteal_reaction + 0.5e-3)
        out[rim] = _T["edema"]
        bm["edema"] |= rim

    out[crack] = _T["hematoma"]
    bm["fracture"] |= crack & cortical
    bm["hematoma"] |= crack

    if fr.microcracks > 0 and zone_mask.any():
        inside = np.isin(out, med_edema) & bone
        micro = _microcracks(zone, fr, dx, _stream(seed, 6), X, Y, Z) & inside
        out[micro] = _T["hematoma"]
        bm["fracture"] |= micro
        bm["hematoma"] |= micro

    if fr.gap > 0 and fr.hematoma_thickness > 0 and fr.hematoma_length > 0:
        d_ref = _wrap(th_h - a_ref)
        near_half = np.cos(d_ref) > 0
        if helical:
            reaches = along_helix & (fr.span is None or fr.span[0] <= 0)
        elif fr.span is None:
            away = -(fr.displacement_y * ref[0] + fr.displacement * ref[1])
            reaches = Ro * (1.0 - np.cos(d_ref)) <= fr.depth_fraction * 2 * Ro + max(away, 0.0) + 1e-12
        else:
            reaches = (near_half & (fr.span[0] <= 0)) | (~near_half & (fr.span[1] >= 3))
        radial = ((r_h - Ro) / fr.hematoma_thickness) ** 2
        if helical:
            sleeve = radial + (Ro * d_helix / (fr.hematoma_length / 2)) ** 2 <= 1.0
        else:
            sleeve = (((X - xc) / (fr.hematoma_length / 2)) ** 2 + radial <= 1.0) & arc_ok(th_h)
        hem = sleeve & reaches & np.isin(out, soft)
        out[hem] = _T["hematoma"]
        bm["hematoma"] |= hem


def _near(X, Y, Z, c, reach):
    """Celdas de la sub-caja cuyo punto (marco del hueso) está a menos de ``reach`` de ``c`` en cada eje."""
    return (np.abs(X - c[0]) <= reach) & (np.abs(Y - c[1]) <= reach) & (np.abs(Z - c[2]) <= reach)


def _pockets(zone: _Zone, fraction: float, rng, X, Y, Z) -> np.ndarray:
    """Bolsas esféricas de edema (Poisson booleano, como ``limb3d_full._edema_pockets``)."""
    out = np.zeros(X.shape, bool)
    if fraction <= 0:
        return out
    r = EDEMA_POCKET_RADIUS
    n = int(round(-np.log1p(-min(fraction, 0.99)) * zone.volume / (4.0 / 3.0 * np.pi * r**3)))
    cand = zone.contains(X, Y, Z)
    if not cand.any():
        return out
    idx = np.flatnonzero(cand)
    P = np.stack([X.ravel()[idx], Y.ravel()[idx], Z.ravel()[idx]], 1)
    flat = out.ravel()
    for c in _sample_ellipsoid(rng, n, zone.center, zone.axes, zone.semi, zone.half):
        flat[idx[((P - c) ** 2).sum(1) <= r * r]] = True
    return out


def _microcracks(zone: _Zone, fr: Fracture3D, dx: float, rng, X, Y, Z) -> np.ndarray:
    """Discos finos de orientación aleatoria con centro en la zona (como ``limb3d_full._microcracks``)."""
    out = np.zeros(X.shape, bool)
    n = fr.microcracks
    centers = _sample_ellipsoid(rng, n, zone.center, zone.axes, zone.semi, zone.half)
    normals = rng.standard_normal((n, 3))
    normals /= np.linalg.norm(normals, axis=1, keepdims=True) + 1e-30
    radii = 0.5 * fr.microcrack_length * rng.uniform(0.5, 1.5, n)
    half_w = 0.5 * max(fr.microcrack_gap, fr.min_gap_cells * dx)
    for c, nv, a in zip(centers, normals, radii):
        win = _near(X, Y, Z, c, a + half_w)
        if not win.any():
            continue
        px, py, pz = X[win] - c[0], Y[win] - c[1], Z[win] - c[2]
        dn = px * nv[0] + py * nv[1] + pz * nv[2]
        out[win] |= (np.abs(dn) <= half_w) & (px * px + py * py + pz * pz - dn * dn <= a * a)
    return out


__all__ = ["FractureGeometry", "apply_fractures"]
