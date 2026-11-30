"""Resonancia magnética 3D sobre ``Phantom3D``: campo de susceptibilidad, desplazamiento químico, adquisición 3D
cartesiana y cortes de grosor y orientación arbitrarios.

Los volúmenes son ``(nz, ny, nx)`` como en ``Grid3D``. Todo es el motor analítico de ``imaging.mri_scan`` llevado a
3D (ecuación de señal por tejido y k-space recortado); el simulador de Bloch espacial de ``spatial.py`` es 2D y
sólo se usa aquí para el perfil de corte.

**Campo B0 de susceptibilidad (3D).** El mismo núcleo dipolar de ``susceptibility.py`` sin la reducción a 2D:

    ΔB(k)/B0 = D(k) χ(k),      D(k) = 1/3 - (k·b)² / |k|²

con FFT 3D de todo el volumen (rellenado repitiendo el borde). Con un volumen finito no hace falta suponer un
objeto infinito en ninguna dirección: los extremos de una pierna de longitud finita, o un fragmento de hueso,
producen el campo de un objeto 3D. El término ``k = 0`` vale 0 (media angular de ``D`` sobre la esfera, que
corresponde a una frontera esférica en el infinito); sólo desplaza la frecuencia central. Soluciones exactas: la
esfera (``ΔB/B0 = Δχ/3 (a/r)³ (3 cos²θ - 1)`` fuera, 0 dentro) y el cilindro infinito con B0 oblicuo
(``sphere_field``, ``cylinder_field3d``).

**Desplazamiento químico y distorsión.** En la lectura con gradiente, un núcleo con desvío de frecuencia ``Δf``
(el desplazamiento de la grasa, ``-3.4 ppm``, o el ΔB0 de la susceptibilidad) aparece desplazado ``Δf / BW``
píxeles hacia ``+`` de la lectura (``BW`` en Hz/píxel; la misma convención que ``spatial.py``). Se aplica
repartiendo cada vóxel entre sus dos vecinos con la señal conservada (el solape de señal ``pile-up`` sale solo).
Agua y grasa de cada tejido se separan con ``materials.mri.FAT_FRACTION``.

**Adquisición 3D** (``mri_scan3d``): ``FFT3`` de la señal ideal, recorte a la matriz de adquisición (resolución
finita y Gibbs) y ruido gaussiano complejo, igual que el 2D en tres ejes.

**Corte oblicuo** (``slice_scan``): se muestrea la señal ideal sobre un plano de orientación arbitraria con
interpolación trilineal (los bordes del volumen se prolongan), se promedia a lo largo de la normal con un perfil de
corte (rectangular ideal o el calculado con el motor de Bloch para un pulso con selección de corte) y la imagen 2D
resultante se adquiere con el mismo k-space recortado que ``mri_scan``. Un volumen extruido cortado
perpendicularmente a la extrusión es el corte 2D exacto.

Memoria: ``mri_scan3d`` guarda unos 6 volúmenes de ``complex128`` del tamaño de la malla rellenada.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..materials.mri import CHI_WATER, FAT_FRACTION, FAT_PEAKS, GAMMA_BAR, SUSCEPTIBILITY_PPM
from ..phantoms.limb3d import Phantom3D
from ..phantoms.phantom import TISSUE_INDEX
from .imaging import MRIImage
from .sequences import Sequence, resolve, tissue_signal
from .susceptibility import b0_unit_vector

__all__ = [
    "susceptibility_map3d", "dipole_field3d", "sphere_field", "cylinder_field3d", "MRI3DPhysics", "field_map_hz3d",
    "signal_volumes", "displace_along_axis", "MRIVolume", "mri_scan3d", "SliceProfile", "ideal_slice_profile",
    "bloch_slice_profile", "slice_basis", "resample_slice", "SliceImage", "slice_scan",
]


# ----------------------------------------------------------------------------------------------------------
# Campo de susceptibilidad

def susceptibility_map3d(phantom: Phantom3D) -> np.ndarray:
    """Mapa ``(nz, ny, nx)`` de susceptibilidad SI (ppm)."""
    return phantom.property_map(lambda k: SUSCEPTIBILITY_PPM[k], dtype=np.float64)


def dipole_field3d(chi_ppm: np.ndarray, direction=(1.0, 0.0, 0.0), reference: float = CHI_WATER,
                   padding: float | tuple[float, float, float] = 0.5) -> np.ndarray:
    """Campo relativo ``ΔB/B0`` (ppm) de un mapa 3D de susceptibilidad ``chi_ppm`` (ppm).

    ``direction``: ``"x"``, ``"y"``, ``"z"`` o vector ``(bx, by, bz)`` de B0 (ejes de ``Grid3D``).
    ``reference``: susceptibilidad del medio hasta el infinito. ``padding``: fracción del tamaño que se añade a
    cada lado repitiendo el borde, igual en los tres ejes o ``(x, y, z)``; 0 en un eje invariante (volumen
    extruido) evita rellenar lo que ya es periódico. El tamaño de celda no interviene (núcleo sólo de ``k̂``).
    """
    bx, by, bz = b0_unit_vector(direction)
    d = np.asarray(chi_ppm, dtype=float) - reference
    nz, ny, nx = d.shape
    px_, py_, pz_ = (padding, padding, padding) if np.isscalar(padding) else padding
    pz, py, px = (int(np.ceil(p * n)) for p, n in ((pz_, nz), (py_, ny), (px_, nx)))
    dp = np.pad(d, ((pz, pz), (py, py), (px, px)), mode="edge")
    kz = np.fft.fftfreq(dp.shape[0])[:, None, None]
    ky = np.fft.fftfreq(dp.shape[1])[None, :, None]
    kx = np.fft.rfftfreq(dp.shape[2])[None, None, :]
    k2 = kx**2 + ky**2 + kz**2
    kb = kx * bx + ky * by + kz * bz
    with np.errstate(invalid="ignore", divide="ignore"):
        kernel = 1.0 / 3.0 - kb**2 / k2
    kernel[0, 0, 0] = 0.0
    field_ = np.fft.irfftn(kernel * np.fft.rfftn(dp), s=dp.shape, axes=(0, 1, 2))
    return field_[pz:pz + nz, py:py + ny, px:px + nx]


def sphere_field(X: np.ndarray, Y: np.ndarray, Z: np.ndarray, radius: float, delta_chi: float,
                 direction=(0.0, 0.0, 1.0)) -> np.ndarray:
    """Solución exacta ``ΔB/B0`` (unidades de ``delta_chi``) de una esfera centrada en 0: 0 dentro y
    ``Δχ/3 (a/r)³ (3 cos²θ - 1)`` fuera (``θ`` medido desde B0)."""
    b = np.array(b0_unit_vector(direction))
    r2 = X**2 + Y**2 + Z**2
    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.sqrt(r2)
        cos2 = np.where(r2 > 0, (X * b[0] + Y * b[1] + Z * b[2]) ** 2 / np.where(r2 > 0, r2, 1.0), 0.0)
        out = delta_chi / 3.0 * (radius / np.where(r > 0, r, 1.0)) ** 3 * (3.0 * cos2 - 1.0)
    return np.where(r2 <= radius**2, 0.0, out)


def cylinder_field3d(X: np.ndarray, Y: np.ndarray, Z: np.ndarray, radius: float, delta_chi: float, axis="y",
                     direction=(0.0, 0.0, 1.0)) -> np.ndarray:
    """Solución exacta del cilindro infinito de eje ``axis`` (``"x"``, ``"y"``, ``"z"`` o vector) que pasa por 0.

    Con ``θ`` el ángulo entre B0 y el eje: ``Δχ (1/3 - sin²θ/2)`` dentro y ``Δχ sin²θ/2 (a/ρ)² cos 2φ`` fuera,
    con ``ρ`` la distancia al eje y ``φ`` medido desde la proyección de B0 sobre el plano normal al eje.
    Para ``θ = 90°`` es la solución 2D de ``susceptibility.cylinder_field``.
    """
    n = np.array(b0_unit_vector(axis))
    b = np.array(b0_unit_vector(direction))
    b_perp = b - (b @ n) * n
    s2 = float(b_perp @ b_perp)  # sin²θ
    r = np.stack([X, Y, Z], axis=0)
    r_perp = r - (np.tensordot(n, r, axes=1))[None] * n[:, None, None, None]
    rho2 = (r_perp**2).sum(0)
    inside = rho2 <= radius**2
    if s2 < 1e-12:
        return np.where(inside, delta_chi / 3.0, 0.0)
    bh = b_perp / np.sqrt(s2)
    proj = np.tensordot(bh, r_perp, axes=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        cos2phi = np.where(rho2 > 0, (2 * proj**2 - rho2) / np.where(rho2 > 0, rho2, 1.0), 1.0)
        out = 0.5 * s2 * delta_chi * radius**2 / np.where(rho2 > 0, rho2, 1.0) * cos2phi
    return np.where(inside, delta_chi * (1.0 / 3.0 - s2 / 2.0), out)


# ----------------------------------------------------------------------------------------------------------
# Física de los artefactos y volúmenes de señal

@dataclass(frozen=True)
class MRI3DPhysics:
    """Artefactos del motor analítico 3D (por defecto ninguno; ``MRI3DPhysics.all()`` activa todos).

    - ``chemical_shift``: la grasa se desplaza ``Δf / BW`` píxeles en la lectura (``fat_model``: ``"single"`` o
      ``"multipeak"``, de ``materials.mri.FAT_PEAKS``).
    - ``susceptibility``: distorsión de la lectura por el ΔB0 del mapa de χ (``dipole_field3d``);
      ``b0_direction``: vector de B0 (por defecto, el eje del hueso, x); ``center_frequency``: resta la mediana
      de ΔB0 en los tejidos acuosos (ajuste de frecuencia del equipo).
    - ``bandwidth``: Hz/píxel de la lectura.
    """

    chemical_shift: bool = False
    fat_model: str = "single"
    susceptibility: bool = False
    b0_direction: str | tuple = (1.0, 0.0, 0.0)
    center_frequency: bool = True
    field_padding: float = 0.5
    bandwidth: float = 130.0

    @classmethod
    def all(cls, **kw) -> "MRI3DPhysics":
        return cls(chemical_shift=True, susceptibility=True, **kw)


def field_map_hz3d(phantom: Phantom3D, b0: float, physics: MRI3DPhysics) -> np.ndarray:
    """ΔB0 en Hz en cada vóxel (0 si ``physics.susceptibility`` es falso)."""
    if not physics.susceptibility:
        return np.zeros(phantom.grid.shape)
    from .spatial import _WATER_TISSUES

    ppm = dipole_field3d(susceptibility_map3d(phantom), physics.b0_direction, padding=physics.field_padding)
    hz = ppm * 1e-6 * GAMMA_BAR * b0
    if physics.center_frequency:
        water = np.isin(phantom.labels, [TISSUE_INDEX[k] for k in _WATER_TISSUES])
        if water.any():
            hz = hz - np.median(hz[water])
    return hz


def signal_volumes(phantom: Phantom3D, seq: Sequence, b0: float) -> tuple[np.ndarray, np.ndarray]:
    """Volúmenes de señal ideal del agua y de la grasa (``(nz, ny, nx)``); su suma es ``tissue_signal`` por tejido.

    La fracción de grasa de la señal es ``FAT_FRACTION``, corregida por el residuo de la saturación grasa si la
    secuencia la lleva (``f = ff r / (1 - ff (1 - r))``).
    """
    r = seq.fat_sat_residual if seq.fat_sat else 1.0
    sig, ffe = {}, {}
    for k in phantom.present_tissues():
        ff = FAT_FRACTION.get(k, 0.0)
        sig[k] = tissue_signal(k, seq, b0)
        ffe[k] = ff * r / (1.0 - ff * (1.0 - r))
    total = phantom.property_map(lambda k: sig[k], dtype=np.float64)
    fat = phantom.property_map(lambda k: sig[k] * ffe[k], dtype=np.float64)
    return total - fat, fat


def displace_along_axis(volume: np.ndarray, shift: np.ndarray | float, axis: int) -> np.ndarray:
    """Desplaza la señal de cada elemento ``shift`` posiciones (fraccionarias) a lo largo de ``axis``.

    Reparte linealmente entre las dos posiciones vecinas: la suma de la señal se conserva (si no sale del borde,
    donde se pierde) y donde varias posiciones convergen se suman (acumulación de señal). ``shift`` es escalar o
    del tamaño de ``volume``.
    """
    v = np.moveaxis(np.asarray(volume, float), axis, -1)
    n = v.shape[-1]
    s = np.broadcast_to(np.moveaxis(np.broadcast_to(shift, volume.shape), axis, -1), v.shape)
    pos = np.arange(n) + s
    i0 = np.floor(pos).astype(np.int64)
    w1 = pos - i0
    rows = np.arange(v[..., 0].size).reshape(v.shape[:-1])[..., None] * n
    out = np.zeros(v.size)
    for off, w in ((0, 1.0 - w1), (1, w1)):
        idx = i0 + off
        ok = (idx >= 0) & (idx < n)
        np.add.at(out, (rows + idx)[ok], (v * w)[ok])
    return np.moveaxis(out.reshape(v.shape), -1, axis)


def _axis_index(readout: str) -> int:
    if readout not in ("x", "y", "z"):
        raise ValueError("readout debe ser 'x', 'y' o 'z'")
    return {"z": 0, "y": 1, "x": 2}[readout]


def _fat_offsets_hz(physics: MRI3DPhysics, b0: float) -> list[tuple[float, float]]:
    if not physics.chemical_shift:
        return [(0.0, 1.0)]
    if physics.fat_model not in FAT_PEAKS:
        raise ValueError(f"modelo de grasa desconocido '{physics.fat_model}' (use {', '.join(FAT_PEAKS)})")
    peaks = FAT_PEAKS[physics.fat_model]
    tot = sum(a for _, a in peaks)
    return [(ppm * 1e-6 * GAMMA_BAR * b0, a / tot) for ppm, a in peaks]


def _distorted_signal(water, fat, field_hz, physics, b0, shift_scale, axis) -> np.ndarray:
    """Agua y grasa desplazadas en la lectura. ``shift_scale`` = vóxel de la imagen / vóxel de la malla."""
    sc = shift_scale / physics.bandwidth
    out = displace_along_axis(water, field_hz * sc, axis) if (field_hz != 0).any() else water.copy()
    if not fat.any():
        return out
    for df, amp in _fat_offsets_hz(physics, b0):
        out = out + displace_along_axis(fat * amp, (field_hz + df) * sc, axis)
    return out


# ----------------------------------------------------------------------------------------------------------
# Adquisición 3D cartesiana

@dataclass
class MRIVolume:
    magnitude: np.ndarray  # (mz, my, mx)
    ideal: np.ndarray  # señal (con la física activada) a la resolución del fantoma, sin ruido
    kspace: np.ndarray  # k-space recortado, centrado (fftshift), sin ruido
    sequence: Sequence
    b0: float
    voxel: tuple[float, float, float]  # tamaño de vóxel adquirido (x, y, z) en m
    snr: float
    x: np.ndarray
    y: np.ndarray
    z: np.ndarray
    field_hz: np.ndarray | None = None


def _matrix(n: int, length: float, voxel: float, minimum: int = 4) -> int:
    return int(max(min(int(round(length / voxel)), n), min(minimum, n)))


def _crop_recon(ideal: np.ndarray, matrix: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray]:
    """k-space centrado recortado a ``matrix`` y su reconstrucción (FFT inversa con la normalización del 2D)."""
    k = np.fft.fftshift(np.fft.fftn(ideal))
    sl = tuple(slice(n // 2 - m // 2, n // 2 - m // 2 + m) for n, m in zip(ideal.shape, matrix))
    kc = k[sl]
    img = np.fft.ifftn(np.fft.ifftshift(kc)) * (np.prod(matrix) / ideal.size)
    return kc, img


def mri_scan3d(phantom: Phantom3D, sequence: Sequence | str = "T2", b0: float = 1.5, voxel=1e-3, snr: float = 40.0,
               rng: np.random.Generator | None = None, readout: str = "x",
               physics: MRI3DPhysics | None = None) -> MRIVolume:
    """Adquisición 3D cartesiana del fantoma: señal ideal, desplazamientos de la lectura, k-space 3D recortado y ruido.

    ``voxel``: tamaño del vóxel adquirido, escalar o ``(vx, vy, vz)`` (m), >= ``dx`` del fantoma. ``snr``: señal del
    músculo entre la desviación del ruido complejo de la imagen (0 = sin ruido). ``readout``: eje de lectura
    (``"x"``, ``"y"`` o ``"z"``) para el desplazamiento químico y la distorsión.
    """
    physics = physics or MRI3DPhysics()
    seq = resolve(sequence, b0)
    rng = rng or np.random.default_rng(0)
    g = phantom.grid
    vx, vy, vz = (voxel, voxel, voxel) if np.isscalar(voxel) else voxel
    water, fat = signal_volumes(phantom, seq, b0)
    field_hz = field_map_hz3d(phantom, b0, physics)
    axis = _axis_index(readout)
    v_read = (vz, vy, vx)[axis]
    if physics.chemical_shift or physics.susceptibility:
        ideal = _distorted_signal(water, fat, field_hz, physics, b0, v_read / g.dx, axis)
    else:
        ideal = water + fat
    matrix = (_matrix(g.nz, g.nz * g.dx, vz), _matrix(g.ny, g.ny * g.dx, vy), _matrix(g.nx, g.nx * g.dx, vx))
    kc, img = _crop_recon(ideal, matrix)
    present = phantom.present_tissues()
    ref = (tissue_signal("muscle", seq, b0) if "muscle" in present
           else max(tissue_signal(k, seq, b0) for k in present))
    sigma = ref / snr if snr else 0.0
    if sigma:
        img = img + rng.normal(0, sigma, img.shape) + 1j * rng.normal(0, sigma, img.shape)
    mz, my, mx = matrix
    x = g.x0 + np.arange(mx) * g.nx * g.dx / mx
    y = g.y0 + np.arange(my) * g.ny * g.dx / my
    z = g.z0 + np.arange(mz) * g.nz * g.dx / mz
    return MRIVolume(np.abs(img), ideal, kc, seq, b0, (g.nx * g.dx / mx, g.ny * g.dx / my, g.nz * g.dx / mz), snr,
                     x, y, z, field_hz if physics.susceptibility else None)


# ----------------------------------------------------------------------------------------------------------
# Perfil de corte

@dataclass
class SliceProfile:
    """Peso de cada posición ``s`` (m) a lo largo de la normal del corte."""

    s: np.ndarray
    w: np.ndarray
    thickness: float
    kind: str = "ideal"
    fwhm_nominal: float | None = None  # anchura a media altura con el gradiente nominal BW_rf/(γ̄ thickness) (Bloch)

    @property
    def fwhm(self) -> float:
        return _fwhm(self.s, self.w)


def _fwhm(s: np.ndarray, w: np.ndarray) -> float:
    """Anchura a media altura de un perfil con un máximo central (interpolación lineal en los cruces)."""
    w = np.abs(w)
    half = w.max() / 2
    i = int(np.argmax(w))
    left = i
    while left > 0 and w[left - 1] >= half:
        left -= 1
    right = i
    while right < w.size - 1 and w[right + 1] >= half:
        right += 1
    sl = s[left] if left == 0 else (
        s[left - 1] + (half - w[left - 1]) / (w[left] - w[left - 1]) * (s[left] - s[left - 1]))
    sr = s[right] if right == w.size - 1 else (
        s[right] + (w[right] - half) / (w[right] - w[right + 1]) * (s[right + 1] - s[right]))
    return float(sr - sl)


def ideal_slice_profile(thickness: float, ds: float) -> SliceProfile:
    """Perfil rectangular de anchura ``thickness`` con muestras (puntos medios) cada ``<= ds``."""
    m = max(int(np.ceil(thickness / ds)), 1)
    s = (np.arange(m) + 0.5) / m * thickness - thickness / 2
    return SliceProfile(s, np.full(m, 1.0 / m), thickness, "ideal")


def bloch_slice_profile(thickness: float, flip: float = np.pi / 2, duration: float = 2e-3, tbw: float = 4.0,
                        n_iso: int = 481, extent: float = 4.0, n_pulse: int = 128) -> SliceProfile:
    """Perfil de corte de un pulso sinc con ventana de Hamming y selección de corte, con el motor de Bloch espacial.

    Isocromatos a lo largo de la normal (``s``), un pulso ``RF`` con forma y gradiente de selección ``G``, y el
    lóbulo de reenfoque de área ``-G tau / 2``; el perfil es ``|M_xy(s)|`` (relajación despreciable durante el
    pulso). La respuesta de Bloch depende sólo de ``γ G s``, así que se simula una vez con el ``G`` nominal
    (``BW_rf / (γ̄ thickness)``) y se escala el eje ``s`` para que la anchura a media altura sea ``thickness``, que
    equivale a elegir el ``G`` que la da. ``extent``: semianchura simulada en múltiplos de ``thickness``.
    """
    from .spatial import RF, Free, Isochromats, simulate

    t = (np.arange(n_pulse) + 0.5) / n_pulse - 0.5
    shape = np.sinc(tbw * t) * (0.54 + 0.46 * np.cos(2 * np.pi * t))
    grad = tbw / (duration * GAMMA_BAR * thickness)  # T/m
    s = np.linspace(-extent * thickness, extent * thickness, n_iso)
    iso = Isochromats(np.zeros(n_iso), s, 1.0, 10.0, 10.0)
    _, st = simulate(iso, [RF(flip, 0.0, duration, shape, gz=grad), Free(duration / 2, 0.0, -grad * duration / 2)],
                     backend="numpy")
    mxy = np.abs(st.f.sum(axis=0))
    nominal = _fwhm(s, mxy)
    scale = thickness / nominal
    return SliceProfile(s * scale, mxy / mxy.sum(), thickness, "bloch", nominal)


# ----------------------------------------------------------------------------------------------------------
# Cortes oblicuos

def slice_basis(normal, in_plane=None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Base ortonormal ``(u, v, n)`` del corte: ``n`` la normal, ``u`` el eje horizontal de la imagen y ``v`` el
    vertical (``±u × n``, con el signo que da ``v·z >= 0``: la profundidad crece hacia abajo en la imagen).

    ``u`` por defecto es el eje x proyectado sobre el plano (el eje y si la normal es casi x). Para ``n = y`` da
    ``u = x`` y ``v = z``: el corte longitudinal de ``Phantom3D.slice_y``."""
    n = np.array(b0_unit_vector(normal))
    if in_plane is None:
        ref = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    else:
        ref = np.array(b0_unit_vector(in_plane))
    u = ref - (ref @ n) * n
    if np.linalg.norm(u) < 1e-9:
        raise ValueError("la dirección en el plano no puede ser paralela a la normal")
    u = u / np.linalg.norm(u)
    v = np.cross(u, n)
    if v[2] < -1e-12 or (abs(v[2]) <= 1e-12 and (v[1] < -1e-12 or (abs(v[1]) <= 1e-12 and v[0] < 0))):
        v = -v
    return u, v, n


def _trilinear(vol: np.ndarray, fz: np.ndarray, fy: np.ndarray, fx: np.ndarray) -> np.ndarray:
    """Interpolación trilineal en coordenadas de índice (los bordes se prolongan)."""
    nz, ny, nx = vol.shape
    fz, fy, fx = (np.clip(f, 0.0, n - 1.0) for f, n in ((fz, nz), (fy, ny), (fx, nx)))
    k0, j0, i0 = (np.minimum(np.floor(f).astype(np.int64), n - 2) if n > 1 else np.zeros(f.shape, np.int64)
                  for f, n in ((fz, nz), (fy, ny), (fx, nx)))
    tz, ty, tx = fz - k0, fy - j0, fx - i0
    k1, j1, i1 = (np.minimum(a + 1, n - 1) for a, n in ((k0, nz), (j0, ny), (i0, nx)))
    out = 0.0
    for kk, wz in ((k0, 1 - tz), (k1, tz)):
        for jj, wy in ((j0, 1 - ty), (j1, ty)):
            for ii, wx in ((i0, 1 - tx), (i1, tx)):
                out = out + vol[kk, jj, ii] * (wz * wy * wx)
    return out


def resample_slice(volumes, grid, center, normal, in_plane=None, fov: tuple[float, float] | None = None,
                   profile: SliceProfile | None = None, step: float | None = None):
    """Muestrea volúmenes ``(nz, ny, nx)`` sobre un plano y promedia a lo largo de la normal con ``profile``.

    ``center``: punto ``(x, y, z)`` del plano que cae en el píxel ``(nv//2, nu//2)``; ``fov = (fu, fv)``: tamaño de
    la imagen en m (por defecto, el del volumen en x y z); ``step``: paso del muestreo (por defecto ``dx``).
    Con ``profile=None`` el corte es una sola muestra (grosor nulo). Devuelve ``(lista de imágenes (nv, nu), u, v,
    n)``; ``volumes`` puede ser un array o una lista.
    """
    single = isinstance(volumes, np.ndarray)
    vols = [volumes] if single else list(volumes)
    u, v, n = slice_basis(normal, in_plane)
    step = step or grid.dx
    fu, fv = fov if fov is not None else (grid.nx * grid.dx, grid.nz * grid.dx)
    nu, nv = max(int(round(fu / step)), 1), max(int(round(fv / step)), 1)
    a = (np.arange(nu) - nu // 2) * step
    b = (np.arange(nv) - nv // 2) * step
    c = np.asarray(center, float)
    pts = c + a[None, :, None] * u + b[:, None, None] * v  # (nv, nu, 3)
    s_vals, w_vals = (np.zeros(1), np.ones(1)) if profile is None else (profile.s, profile.w / profile.w.sum())
    outs = [np.zeros((nv, nu)) for _ in vols]
    origin = np.array([grid.x0, grid.y0, grid.z0])
    for s, w in zip(s_vals, w_vals):
        p = (pts + s * n - origin) / grid.dx
        for o, vol in zip(outs, vols):
            o += w * _trilinear(vol, p[..., 2], p[..., 1], p[..., 0])
    return (outs[0] if single else outs), a, b, (u, v, n)


@dataclass
class SliceImage(MRIImage):
    center: tuple[float, float, float] = (0.0, 0.0, 0.0)
    basis: tuple = field(default_factory=tuple)  # (u, v, n)
    thickness: float = 0.0
    profile: SliceProfile | None = None


def slice_scan(phantom: Phantom3D, sequence: Sequence | str = "T2", b0: float = 1.5, voxel: float = 1e-3,
               center=None, normal=(0.0, 1.0, 0.0), in_plane=None, thickness: float = 0.0,
               profile: str | SliceProfile = "ideal", fov: tuple[float, float] | None = None, snr: float = 40.0,
               rng: np.random.Generator | None = None, readout: str = "u",
               physics: MRI3DPhysics | None = None) -> SliceImage:
    """Imagen 2D de un corte de grosor y orientación arbitrarios del fantoma 3D.

    ``center``: punto del plano (por defecto, el centro del volumen, vóxel ``(nz//2, ny//2, nx//2)``);
    ``normal``, ``in_plane``: ver ``slice_basis``; ``thickness`` (m, 0 = corte de grosor nulo); ``profile``:
    ``"ideal"`` (rectangular), ``"bloch"`` (``bloch_slice_profile``) o un ``SliceProfile``; ``fov = (fu, fv)``.
    ``readout``: ``"u"`` (horizontal de la imagen) o ``"v"``, para el desplazamiento químico y la distorsión por
    susceptibilidad (``physics``; el campo y las señales de agua y grasa se promedian en el corte como la señal).
    """
    physics = physics or MRI3DPhysics()
    seq = resolve(sequence, b0)
    rng = rng or np.random.default_rng(0)
    g = phantom.grid
    if center is None:
        center = (g.x0 + (g.nx // 2) * g.dx, g.y0 + (g.ny // 2) * g.dx, g.z0 + (g.nz // 2) * g.dx)
    if isinstance(profile, str):
        if profile not in ("ideal", "bloch"):
            raise ValueError("profile debe ser 'ideal', 'bloch' o un SliceProfile")
        if thickness <= 0:
            prof = None
        else:
            prof = ideal_slice_profile(thickness, g.dx / 2) if profile == "ideal" else bloch_slice_profile(thickness)
    else:
        prof = profile
    water, fat = signal_volumes(phantom, seq, b0)
    field_hz = field_map_hz3d(phantom, b0, physics)
    (w2, f2, h2), _, _, basis = resample_slice([water, fat, field_hz], g, center, normal, in_plane, fov, prof)
    nv, nu = w2.shape
    if readout not in ("u", "v"):
        raise ValueError("readout debe ser 'u' o 'v'")
    axis = 1 if readout == "u" else 0
    mu, mv = _matrix(nu, nu * g.dx, voxel, 8), _matrix(nv, nv * g.dx, voxel, 8)
    if physics.chemical_shift or physics.susceptibility:
        # el desplazamiento es Δf/BW píxeles de la imagen adquirida: en celdas del muestreo, por su tamaño relativo
        v_acq = (nu * g.dx / mu) if axis == 1 else (nv * g.dx / mv)
        ideal = _distorted_signal(w2, f2, h2, physics, b0, v_acq / g.dx, axis)
    else:
        ideal = w2 + f2
    _, img = _crop_recon(ideal, (mv, mu))
    present = phantom.present_tissues()
    ref = (tissue_signal("muscle", seq, b0) if "muscle" in present
           else max(tissue_signal(k, seq, b0) for k in present))
    sigma = ref / snr if snr else 0.0
    if sigma:
        img = img + rng.normal(0, sigma, img.shape) + 1j * rng.normal(0, sigma, img.shape)
    wdt, hgt = nu * g.dx, nv * g.dx
    xs = (np.arange(mu) - mu // 2) * wdt / mu
    zs = (np.arange(mv) - mv // 2) * hgt / mv
    hx, hz = 0.5 * wdt / mu, 0.5 * hgt / mv
    extent = ((xs[0] - hx) * 1e3, (xs[-1] + hx) * 1e3, (zs[-1] + hz) * 1e3, (zs[0] - hz) * 1e3)
    return SliceImage(np.abs(img), ideal, seq, b0, wdt / mu, extent, snr, xs, zs, tuple(float(c) for c in center),
                      basis, float(thickness), prof)
