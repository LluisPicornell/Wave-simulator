"""Lectura de BodyParts3D 4.0 (OBJ dentro del zip) y caché derivada en ``.npz``.

Los ficheros descargados se tratan como datos no fiables: el zip no se extrae
(se leen sus miembros ``*.obj`` en memoria, sin usar sus rutas), de cada OBJ sólo
se interpretan las líneas ``v`` y ``f`` y las de cabecera ``# Clave : valor``, y
las tablas son texto tabulado. Nada de ellos se ejecuta.

Coordenadas: BodyParts3D usa milímetros con +X a la izquierda del sujeto, +Y
hacia atrás (posterior) y +Z arriba (``coordinate_system.png`` de la
distribución; comprobado con el corazón a la izquierda y el esternón delante de
las vértebras). Se pasan al marco del cuerpo de ``wavesim.body.model``: metros,
+x izquierda, +y anterior (``y = -Y``), +z arriba, origen en el suelo (el punto
más bajo de la piel) entre los pies (centro en x e y de los huesos del pie). El
cambio de signo de y es una reflexión: se invierte el orden de los vértices de
cada cara para conservar la orientación hacia fuera.
"""

from __future__ import annotations

import re
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import download

#: Versión del formato de la caché derivada (cámbiala si cambia el contenido).
CACHE_VERSION = 1


@dataclass
class RawPart:
    """Una malla elemental de BodyParts3D (en coordenadas del cuerpo, metros)."""

    file_id: str
    fma: str
    name_en: str
    vertices: np.ndarray  # (n, 3) float32
    faces: np.ndarray     # (m, 3) int32
    volume_cm3: float     # volumen declarado en la cabecera del OBJ


_HDR = re.compile(r"^#\s*([^:]+?)\s*:\s*(.*?)\s*$")


def parse_obj(text: str) -> tuple[dict, np.ndarray, np.ndarray]:
    """Cabecera, vértices (mm, float64) y caras (índices desde 0) de un OBJ de triángulos de BodyParts3D."""
    hdr: dict[str, str] = {}
    vl, fl = [], []
    for line in text.splitlines():
        if line.startswith("v "):
            vl.append(line[2:])
        elif line.startswith("f "):
            fl.append(line[2:])
        elif line.startswith("#"):
            m = _HDR.match(line)
            if m:
                hdr[m.group(1)] = m.group(2)
    v = np.array(" ".join(vl).split(), dtype=np.float64).reshape(-1, 3)
    tok = " ".join(fl).replace("//", " ").split()
    # "f a//na b//nb c//nc": índice de vértice y de normal alternados; sólo triángulos
    f = np.array(tok, dtype=np.int64).reshape(-1, 6)[:, ::2] - 1
    if f.size and (f.min() < 0 or f.max() >= len(v)):
        raise ValueError("Índices de cara fuera de rango en el OBJ")
    return hdr, v, f.astype(np.int32)


def read_zip(zip_path: Path) -> list[tuple[dict, np.ndarray, np.ndarray]]:
    """Todos los OBJ del zip (sin extraerlo)."""
    out = []
    with zipfile.ZipFile(zip_path) as z:
        for info in z.infolist():
            if not info.filename.lower().endswith(".obj") or info.file_size > 200_000_000:
                continue
            out.append(parse_obj(z.read(info).decode("latin-1")))
    return out


_FOOT = re.compile(r"calcane|talus|navicular bone of|cuboid|cuneiform bone|metatarsal|phalanx of .*toe")


def _body_transform(raw) -> tuple[np.ndarray, float]:
    """Desplazamiento (mm) que lleva el suelo a z = 0 y el centro de los pies a x = y = 0."""
    skin = [v for h, v, _ in raw if h.get("English name", "").lower() == "skin"]
    feet = [v for h, v, _ in raw if _FOOT.search(h.get("English name", "").lower())]
    zmin = skin[0][:, 2].min() if skin else min(v[:, 2].min() for _, v, _ in raw)
    fv = np.vstack(feet) if feet else np.vstack([v for _, v, _ in raw])
    c = 0.5 * (fv.min(0) + fv.max(0))
    return np.array([c[0], c[1], zmin]), 1e-3


def derived_dir() -> Path:
    return download.data_dir() / "derived"


def load_parts(cache: bool = True) -> list[RawPart]:
    """Mallas elementales de BodyParts3D en coordenadas del cuerpo (lee la caché ``.npz`` si existe)."""
    d = derived_dir()
    npz = d / f"parts_v{CACHE_VERSION}.npz"
    if cache and npz.is_file():
        with np.load(npz, allow_pickle=False) as z:  # cada z[...] relee el array: se lee una sola vez
            vo, fo, V, F = z["v_off"], z["f_off"], z["vertices"], z["faces"]
            fid, fma, name, vol = z["file_id"], z["fma"], z["name"], z["volume"]
        return [RawPart(str(fid[i]), str(fma[i]), str(name[i]), V[vo[i]:vo[i + 1]], F[fo[i]:fo[i + 1]], float(vol[i]))
                for i in range(len(vo) - 1)]
    zp = download.data_dir() / download.FILES[0].name
    if not zp.is_file():
        raise FileNotFoundError(f"Falta {zp}: ejecuta `python -m wavesim.body.download`")
    raw = read_zip(zp)
    shift, scale = _body_transform(raw)
    parts = []
    for h, v, f in raw:
        vb = (v - shift) * scale
        vb[:, 1] *= -1.0  # +Y posterior -> +y anterior
        try:
            vol = float(h.get("Volume(cm3)", "nan"))
        except ValueError:
            vol = float("nan")
        parts.append(RawPart(h.get("File ID", ""), h.get("Concept ID", ""), h.get("English name", ""),
                             vb.astype(np.float32), np.ascontiguousarray(f[:, ::-1]), vol))
    parts.sort(key=lambda p: p.file_id)
    if cache:
        d.mkdir(parents=True, exist_ok=True)
        nv = np.cumsum([0] + [len(p.vertices) for p in parts])
        nf = np.cumsum([0] + [len(p.faces) for p in parts])
        np.savez(npz, vertices=np.vstack([p.vertices for p in parts]), faces=np.vstack([p.faces for p in parts]),
                 v_off=nv, f_off=nf, file_id=np.array([p.file_id for p in parts]),
                 fma=np.array([p.fma for p in parts]), name=np.array([p.name_en for p in parts]),
                 volume=np.array([p.volume_cm3 for p in parts]))
    return parts


def element_concepts(path: Path | None = None) -> dict[str, set[str]]:
    """``{file_id: {FMA de los conceptos compuestos que lo incluyen}}`` (``isa_element_parts.txt``)."""
    path = path or download.data_dir() / "isa_element_parts.txt"
    out: dict[str, set[str]] = {}
    with open(path, encoding="latin-1") as fh:
        next(fh)
        for line in fh:
            cols = line.rstrip("\n").split("\t")
            if len(cols) >= 3:
                out.setdefault(cols[2].strip(), set()).add(cols[0].strip())
    return out


__all__ = ["RawPart", "parse_obj", "read_zip", "load_parts", "element_concepts", "derived_dir", "CACHE_VERSION"]
