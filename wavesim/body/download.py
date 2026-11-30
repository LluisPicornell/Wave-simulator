"""Descarga reproducible del atlas BodyParts3D 4.0 (árbol IS-A) a la caché de wavesim.

Uso::

    python -m wavesim.body.download            # descarga (o reanuda) y verifica
    python -m wavesim.body.download --check    # sólo verifica lo que ya hay
    python -m wavesim.body.download --where    # imprime el directorio de la caché

Los datos NUNCA van al repositorio: se guardan en ``$WAVESIM_CACHE/bodyparts3d/4.0``
(por defecto ``~/.cache/wavesim/bodyparts3d/4.0``). Cada fichero tiene fijados su
URL, su tamaño y su SHA-256; la descarga se reanuda con cabeceras ``Range`` si se
corta, y un fichero cuyo tamaño o suma no coinciden se aparta con extensión
``.bad`` y no se usa.

Fuente: https://dbarchive.biosciencedbc.jp/en/bodyparts3d/download.html (LSDB
Archive, directorio ``LATEST`` = release 4.0 del 16-5-2013; los ficheros llevan
fecha 22-5-2013). Licencia (página "License", actualizada el 27-2-2025): Creative
Commons Attribution 4.0 International, con la atribución exacta ``ATTRIBUTION``,
que se escribe también en ``LICENSE_BodyParts3D.txt`` junto a los datos.

Los ficheros descargados son datos no fiables: viven en un directorio propio y
``wavesim.body.atlas`` sólo los lee como texto (tablas tabuladas) y como OBJ
dentro del zip, sin extraerlo ni ejecutar nada de él.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
import urllib.request
from dataclasses import dataclass
from pathlib import Path

BASE_URL = "https://dbarchive.biosciencedbc.jp/data/bodyparts3d/LATEST/"
VERSION = "4.0"
LICENSE_URL = "https://dbarchive.biosciencedbc.jp/en/bodyparts3d/lic.html"
ATTRIBUTION = ("BodyParts3D, © The Database Center for Life Science licensed under "
               "CC Attribution 4.0 International")
REFERENCE = ("Mitsuhashi N, Fujieda K, Tamura T, Kawamoto S, Takagi T, Okubo K. BodyParts3D: 3D structure "
             "database for anatomical concepts. Nucleic Acids Res. 2009;37(Database issue):D782-5. PMID 18835852.")


@dataclass(frozen=True)
class RemoteFile:
    name: str
    size: int
    sha256: str

    @property
    def url(self) -> str:
        return BASE_URL + self.name


#: Ficheros del árbol IS-A (el que tiene más partes elementales: 1651 en la 4.0).
FILES: tuple[RemoteFile, ...] = (
    RemoteFile("isa_BP3D_4.0_obj_99.zip", 142903898,
               "40665852c49f218326590e204db91064a1ecfc3c6f8cbd7bbbcaac62c7cd409e"),
    RemoteFile("isa_parts_list_e.txt", 128086,
               "ab7796deedd49205e77f3609a1cb8c53e2bbee14ecb5c9a6ca05227469780513"),
    RemoteFile("isa_element_parts.txt", 1142159,
               "a3de74423f943b0d724ae8f59b3a817f87c423a544f8db98113b1980817cbeaf"),
    RemoteFile("isa_inclusion_relation_list.txt", 207664,
               "26e7d818e03a8c909fe09c561f38d0d513423c87681f9450a803bc38f5b07564"),
)

TOTAL_BYTES = sum(rf.size for rf in FILES)


def cache_root() -> Path:
    """Directorio raíz de la caché de wavesim (``WAVESIM_CACHE`` o ``~/.cache/wavesim``)."""
    env = os.environ.get("WAVESIM_CACHE")
    return Path(env).expanduser() if env else Path.home() / ".cache" / "wavesim"


def data_dir() -> Path:
    """Directorio de los ficheros originales de BodyParts3D."""
    return cache_root() / "bodyparts3d" / VERSION


def sha256_of(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def verify(rf: RemoteFile, directory: Path | None = None) -> bool:
    """``True`` si el fichero está completo y su SHA-256 es el fijado."""
    p = (directory or data_dir()) / rf.name
    return p.is_file() and p.stat().st_size == rf.size and sha256_of(p) == rf.sha256


def is_available(directory: Path | None = None) -> bool:
    """``True`` si todos los ficheros están descargados (comprueba el tamaño, no la suma: es rápido)."""
    d = directory or data_dir()
    return all((d / rf.name).is_file() and (d / rf.name).stat().st_size == rf.size for rf in FILES)


def _download(rf: RemoteFile, directory: Path, timeout: float = 60.0, retries: int = 20) -> None:
    """Descarga reanudable de ``rf`` a ``directory/rf.name`` a través de un ``.part``."""
    part = directory / (rf.name + ".part")
    for _ in range(retries):
        have = part.stat().st_size if part.exists() else 0
        if have > rf.size:
            part.unlink()
            have = 0
        if have == rf.size:
            break
        req = urllib.request.Request(rf.url, headers={"User-Agent": "wavesim-download"})
        if have:
            req.add_header("Range", f"bytes={have}-")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                mode = "ab"
                if have and resp.status != 206:  # el servidor ignoró el Range: se empieza de cero
                    have, mode = 0, "wb"
                with open(part, mode) as f:
                    while True:
                        block = resp.read(1 << 20)
                        if not block:
                            break
                        f.write(block)
                        have += len(block)
                        print(f"\r  {rf.name}: {have / 1e6:8.1f} / {rf.size / 1e6:.1f} MB", end="", flush=True)
            print()
        except (OSError, TimeoutError) as exc:  # corte de red: se reanuda en la siguiente vuelta
            print(f"\n  corte en {have} bytes ({exc}); reanudando", file=sys.stderr)
    else:
        raise RuntimeError(f"No se pudo completar {rf.name} tras {retries} intentos")
    digest = sha256_of(part)
    if digest != rf.sha256:
        bad = part.with_suffix(part.suffix + ".bad")
        part.replace(bad)
        raise RuntimeError(f"SHA-256 de {rf.name} = {digest}, se esperaba {rf.sha256} (apartado en {bad})")
    part.replace(directory / rf.name)


def write_license(directory: Path) -> Path:
    """Escribe la atribución y la licencia junto a los datos (obligatorio al redistribuir)."""
    p = directory / "LICENSE_BodyParts3D.txt"
    p.write_text(f"{ATTRIBUTION}\n\nLicencia: https://creativecommons.org/licenses/by/4.0/\n"
                 f"Condiciones de la base de datos: {LICENSE_URL}\nFuente: {BASE_URL} (release {VERSION})\n"
                 f"Referencia: {REFERENCE}\n", encoding="utf-8")
    return p


def download(directory: Path | None = None) -> Path:
    """Descarga (o completa) y verifica todos los ficheros; devuelve el directorio."""
    d = directory or data_dir()
    d.mkdir(parents=True, exist_ok=True)
    for rf in FILES:
        if verify(rf, d):
            print(f"  {rf.name}: ya descargado y verificado")
            continue
        _download(rf, d)
        print(f"  {rf.name}: {rf.size} bytes, SHA-256 correcto")
    write_license(d)
    return d


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Descarga BodyParts3D 4.0 (IS-A) a la caché de wavesim")
    ap.add_argument("--check", action="store_true", help="sólo verifica tamaño y SHA-256")
    ap.add_argument("--where", action="store_true", help="imprime el directorio de datos")
    args = ap.parse_args(argv)
    if args.where:
        print(data_dir())
        return 0
    if args.check:
        ok = True
        for rf in FILES:
            good = verify(rf)
            ok &= good
            print(f"  {rf.name}: {'correcto' if good else 'FALTA o no coincide'}")
        return 0 if ok else 1
    print(f"Descargando BodyParts3D {VERSION} ({TOTAL_BYTES / 1e6:.1f} MB) a {data_dir()}")
    download()
    print(f"Atribución obligatoria: {ATTRIBUTION}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
