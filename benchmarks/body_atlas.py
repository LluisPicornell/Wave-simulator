"""Banco del atlas del cuerpo entero (BodyParts3D): tiempos, memoria, volúmenes de órganos y figura.

Uso (desde la raíz del repositorio, con el atlas descargado: ``python -m wavesim.body.download``)::

    NUMBA_NUM_THREADS=2 PYTHONPATH=$(pwd) python benchmarks/body_atlas.py            # tablas
    NUMBA_NUM_THREADS=2 PYTHONPATH=$(pwd) python benchmarks/body_atlas.py --figure   # y docs/img/atlas.png

Mide: la descarga (tamaño), la carga desde la caché, el muestreo en el marco de
la sonda de un bloque de 6×6×6 cm sobre el radio y la tibia derechos a 0.5 y
0.25 mm (tiempo y pico de memoria del proceso), los volúmenes de los órganos
(suma de los volúmenes de sus mallas, teorema de la divergencia) frente a las
masas de referencia del adulto varón (ICRP 89) divididas por una densidad de
~1.05 g/cm³, como comprobación grosera, y el tamaño de las mallas de
presentación en JSON.
"""

from __future__ import annotations

import argparse
import resource
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from wavesim.body import download  # noqa: E402
from wavesim.body.atlas import BodyParts3DAtlas, write_display_json  # noqa: E402
from wavesim.body.voxelize import mesh_volume  # noqa: E402
from wavesim.phantoms import Fracture3D  # noqa: E402

#: Masas de referencia del varón adulto (g), ICRP Publication 89 (Valentin, Ann ICRP 32, 2002). Cifras
#: citadas de memoria: NO verificadas en esta sesión; sirven sólo como orden de magnitud.
ICRP89_MALE_G = {"liver": 1800, "kidney": 310, "spleen": 150, "heart": 330, "brain": 1450, "stomach": 150,
                 "pancreas": 140}

#: Partes del atlas que forman cada órgano (patrón del nombre FMA en inglés).
ORGANS = {
    "liver": r"hepatovenous segment|caudate lobe of liver",
    "kidney": r"^(left|right) kidney$",
    "spleen": r"^spleen$",
    "heart": r"wall of (left |right )?(atrium|ventricle)|papillary muscle",
    "brain": r"gyrus|occipital lobe|lobule|insula|cerebellum|white matter|thalamus|putamen|caudate nucleus"
             r"|globus pallidus|amygdala|hippocampus|corpus callosum|pons|midbrain|medulla oblongata",
    "stomach": r"^stomach$",
    "pancreas": r"pancreas",
}


def rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e3


def organ_volumes(atlas) -> list[tuple[str, float, float]]:
    import re
    rows = []
    for organ, pat in ORGANS.items():
        parts = [p for p in atlas.parts if re.search(pat, p.name_en.lower())]
        vol = sum(abs(mesh_volume(p.vertices, p.faces)) for p in parts) * 1e6
        rows.append((organ, vol, ICRP89_MALE_G[organ] / 1.05))
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--figure", action="store_true", help="genera docs/img/atlas.png")
    args = ap.parse_args(argv)
    if not download.is_available():
        print("Falta el atlas: python -m wavesim.body.download")
        return 1
    print(f"Descarga: {download.TOTAL_BYTES / 1e6:.1f} MB ({len(download.FILES)} ficheros)")
    t = time.time()
    atlas = BodyParts3DAtlas.load()
    print(f"Carga desde la caché: {time.time() - t:.1f} s, {len(atlas.parts)} mallas, "
          f"{sum(len(p.faces) for p in atlas.parts) / 1e6:.2f} M triángulos, RSS {rss_mb():.0f} MB")

    c, A = atlas.probe_pose("radio_derecho", None, (0, 1, 0), depth=5e-3)
    atlas.sample(c, A, (10e-3, 10e-3, 10e-3), 0.5e-3)  # compilación de Numba fuera de la medida
    print("\n| bloque | dx (mm) | celdas | tiempo (s) | ns/celda | pico RSS (MB) |")
    print("|---|---|---|---|---|---|")
    samples = {}
    for bone in ("radio_derecho", "tibia_derecha"):
        c, A = atlas.probe_pose(bone, None, (0, 1, 0), depth=30e-3)  # piel en la cara superior del bloque
        mid = 0.5 * atlas.part(bone).frame["length"]
        fr = [(bone, Fracture3D(kind="transversal", position=mid + 5e-3, gap=0.6e-3))]
        for dx in (0.5e-3, 0.25e-3):
            t = time.time()
            ph = atlas.sample(c, A, (60e-3, 60e-3, 60e-3), dx, fractures=fr)
            el = time.time() - t
            print(f"| 6 cm sobre {bone} | {dx * 1e3:.2f} | {ph.grid.size / 1e6:.1f} M | {el:.1f} | "
                  f"{el / ph.grid.size * 1e9:.0f} | {rss_mb():.0f} |")
            samples[(bone, dx)] = ph

    print("\n| órgano | volumen de las mallas (cm³) | referencia ICRP 89 / 1.05 (cm³) | cociente |")
    print("|---|---|---|---|")
    for organ, vol, ref in organ_volumes(atlas):
        print(f"| {organ} | {vol:.0f} | {ref:.0f} | {vol / ref:.2f} |")
    lung = atlas.fields["lung"]
    csf = atlas.fields["csf"]
    print(f"| pulmón (cavidad torácica derivada) | {lung.data.sum() * lung.dx**3 * 1e6:.0f} | — | — |")
    print(f"| LCR (cavidad craneal derivada) | {csf.data.sum() * csf.dx**3 * 1e6:.0f} | — | — |")
    body = atlas.depth_field
    print(f"| cuerpo entero (interior de la piel, 3 mm) | {(body.data > 0).sum() * body.dx**3 * 1e6:.0f} | — | — |")

    ms = atlas.meshes("display")
    with tempfile.TemporaryDirectory() as d:
        size = write_display_json(Path(d) / "cuerpo.json", ms)
    nv, nf = sum(len(m.vertices) for m in ms), sum(len(m.faces) for m in ms)
    print(f"\nMallas de presentación: {len(ms)} mallas, {nv} vértices, {nf} triángulos, JSON {size / 1e6:.1f} MB, "
          f"binario float32+int32 {(12 * nv + 12 * nf) / 1e6:.1f} MB")
    if args.figure:
        figure(atlas, ms, samples)
    return 0


def _project(ax, meshes, color_of, light=(0.3, 1.0, 0.4)):
    """Vista frontal (x horizontal, z vertical, mirando desde delante) con algoritmo del pintor y sombreado."""
    from matplotlib.collections import PolyCollection
    polys, cols, depth = [], [], []
    light = np.asarray(light, float) / np.linalg.norm(light)
    for m in meshes:
        t = m.vertices[m.faces].astype(np.float64)
        n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-30
        shade = 0.35 + 0.65 * np.abs(n @ light)
        base = np.array(color_of(m))
        polys.append(t[:, :, [0, 2]])
        cols.append(np.clip(base[None, :3] * shade[:, None], 0, 1))
        depth.append(t[:, :, 1].mean(1))
    P, C, D = np.concatenate(polys), np.concatenate(cols), np.concatenate(depth)
    order = np.argsort(D)  # de atrás (-y) hacia delante (+y): lo anterior se pinta encima
    # +x (izquierda del sujeto) a la derecha de la imagen: el observador está delante, frente al sujeto
    ax.add_collection(PolyCollection(P[order], facecolors=C[order], edgecolors="none"))
    ax.set_aspect("equal")
    ax.autoscale_view()
    ax.set_axis_off()


def figure(atlas, ms, samples) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.colors as mcolors
    import matplotlib.pyplot as plt
    from wavesim.materials.tissues import TISSUES

    keys = list(TISSUES)
    cmap = mcolors.ListedColormap([TISSUES[k].color for k in keys])
    fig = plt.figure(figsize=(16, 10))
    gs = fig.add_gridspec(2, 4, width_ratios=[1, 1, 1.3, 1.3])
    ax0 = fig.add_subplot(gs[:, 0])
    _project(ax0, [m for m in ms if m.group == "piel"], lambda m: mcolors.to_rgb("#e7a98b"))
    ax0.set_title("Superficie (piel de BodyParts3D)")
    ax1 = fig.add_subplot(gs[:, 1])
    groups = {"hueso": "#e8e2d0", "organo": "#8c564b", "corazon": "#b2182b", "vaso": "#7b0d1e", "cerebro": "#c7a5d8",
              "pulmon": "#9ecae1", "via_aerea": "#9ecae1", "cartilago": "#7fb3d5", "diente": "#ffffff"}
    _project(ax1, [m for m in ms if m.group in groups], lambda m: mcolors.to_rgb(groups[m.group]))
    ax1.set_title("Huesos, órganos y vasos")
    for row, bone in enumerate(("radio_derecho", "tibia_derecha")):
        ph = samples[(bone, 0.25e-3)]
        g = ph.grid
        j = g.ny // 2
        ax = fig.add_subplot(gs[row, 2])
        ax.imshow(ph.labels[:, j, :], cmap=cmap, vmin=0, vmax=len(keys) - 1, interpolation="nearest",
                  extent=[g.x[0] * 1e3, g.x[-1] * 1e3, (g.z[-1] - g.z[0]) * 1e3, 0])
        ax.set_title(f"{bone}: longitudinal, 0.25 mm", fontsize=10)
        ax.set_xlabel("x local, a lo largo del hueso (mm)")
        ax.set_ylabel("profundidad z (mm)")
        ax = fig.add_subplot(gs[row, 3])
        i = g.index_of(-10e-3, 0, 0)[2]
        ax.imshow(ph.labels[:, :, i], cmap=cmap, vmin=0, vmax=len(keys) - 1, interpolation="nearest",
                  extent=[g.y[0] * 1e3, g.y[-1] * 1e3, (g.z[-1] - g.z[0]) * 1e3, 0])
        ax.set_title(f"{bone}: transversal, x = -10 mm", fontsize=10)
        ax.set_xlabel("y local (mm)")
    present = sorted({k for ph in samples.values() for k in ph.present_tissues()}, key=keys.index)
    handles = [plt.Rectangle((0, 0), 1, 1, color=TISSUES[k].color) for k in present]
    fig.legend(handles, [TISSUES[k].name for k in present], loc="lower center", ncol=6, fontsize=8)
    fig.suptitle("Atlas BodyParts3D 4.0 (CC BY 4.0, © DBCLS) y fantomas locales con fractura transversal")
    out = ROOT / "docs" / "img" / "atlas.png"
    fig.savefig(out, dpi=90, bbox_inches="tight")
    print(f"Figura: {out}")


if __name__ == "__main__":
    raise SystemExit(main())
