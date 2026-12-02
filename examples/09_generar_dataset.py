"""Genera un dataset etiquetado (fractura sí/no + máscara) para entrenar una red neuronal.

Ejemplos:
    python examples/09_generar_dataset.py --modalidad ct --n 200
    python examples/09_generar_dataset.py --modalidad mri --n 200 --secuencia STIR
    python examples/09_generar_dataset.py --modalidad ultrasound --n 200 --workers 4 --randomize
    python examples/09_generar_dataset.py --modalidad ultrasound --n 200 --workers 4 --randomize --guardar-raw \\
        --imagenes-por-paciente 4 --particiones 0.8 0.1 0.1
    python examples/09_generar_dataset.py --modalidad ultrasound --n 200 --workers 4 --imitadores 0.3 --transversal 0.3
    python examples/09_generar_dataset.py --modalidad axial --n 200 --workers 4 --ninos 0.2 --imitadores 0.2

``--modalidad axial``: trazas de transmisión axial de un aparato portátil de cribado (sin imagen; aparato,
colocación de la sonda, ruido y acoplamiento sorteados en cada muestra; ``wavesim.datasets.axial``).

Se puede interrumpir y repetir el mismo comando: salta las muestras ya escritas (``--no-reanudar`` las rehace).
Formato de las muestras y carga en PyTorch: docs/dataset.md.
"""

import argparse
from pathlib import Path

from wavesim.datasets import MODALITIES, generate_dataset
from wavesim.datasets.axial import generate_axial_dataset
from wavesim.datasets.generate import LABEL_MODES
from wavesim.phantoms import MIMIC_KINDS


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--modalidad", choices=MODALITIES + ("axial",), default="ct")
    parser.add_argument("--n", type=int, default=20)
    parser.add_argument("--preset", default="tibia",
                        choices=["tibia", "antebrazo", "muslo", "tibia_metafisis", "radio_distal_pediatrico",
                                 "tibia_distal_pediatrica", "tibia_proximal_pediatrica"])
    parser.add_argument("--semilla", type=int, default=0)
    parser.add_argument("--prob-fractura", type=float, default=0.5)
    parser.add_argument("--secuencia", default="STIR", help="secuencia de RM (T1, T2, PD_FS, STIR, GRE, UTE)")
    parser.add_argument("--workers", type=int, default=1, help="procesos en paralelo (el resultado no depende de él)")
    parser.add_argument("--randomize", action="store_true",
                        help="ecografía: sortea el ecógrafo (f0, ángulos, apertura, TGC, ruido...)")
    parser.add_argument("--rango-f0", type=float, nargs=2, default=None, metavar=("MIN", "MAX"),
                        help="MHz: ecografía con --randomize (2.5-5 por defecto) o axial (0.5-1 por defecto); "
                             "el coste crece como f0³")
    parser.add_argument("--label-mode", choices=LABEL_MODES, default="visible",
                        help="visible: label=1 sólo si la modalidad puede ver la fractura; present: label=1 si la hay")
    parser.add_argument("--solo-visibles", action="store_true", help="no genera fracturas invisibles para la modalidad")
    parser.add_argument("--guardar-raw", action="store_true", help="ecografía: guarda también IQ y RF de canal")
    parser.add_argument("--imagenes-por-paciente", type=int, default=1,
                        help="imágenes que comparten anatomía (las particiones se hacen por paciente)")
    parser.add_argument("--particiones", type=float, nargs=3, default=(0.8, 0.1, 0.1), metavar=("TRAIN", "VAL", "TEST"))
    parser.add_argument("--no-reanudar", action="store_true", help="rehace las muestras que ya existen")
    parser.add_argument("--ninos", type=float, default=0.0, metavar="FRACCION",
                        help="fracción de pacientes niños (1 = todos; con un preset pediátrico, todos)")
    parser.add_argument("--edades", type=float, nargs=2, default=(0.5, 16.0), metavar=("MIN", "MAX"),
                        help="edades de los niños (años)")
    parser.add_argument("--imitadores", type=float, default=0.0, metavar="FRACCION",
                        help="fracción de muestras longitudinales con un imitador de fractura (negativo difícil), "
                             "con o sin fractura")
    parser.add_argument("--tipos-imitador", nargs="+", choices=MIMIC_KINDS, default=None,
                        help="imitadores entre los que sortear (todos por defecto)")
    parser.add_argument("--transversal", type=float, default=0.0, metavar="FRACCION",
                        help="fracción de muestras en vista transversal (eje corto; 1 = todas)")
    parser.add_argument("--gemelo", action="store_true",
                        help="axial: simula también la gemela sana y mide la visibilidad (el doble de coste)")
    parser.add_argument("--guardar-limpias", action="store_true", help="axial: guarda también las trazas sin ruido")
    parser.add_argument("--salida", default=None)
    args = parser.parse_args()

    out = (Path(args.salida) if args.salida
           else Path(__file__).resolve().parent.parent / "outputs" / f"dataset_{args.modalidad}")
    if args.modalidad == "axial":
        f_range = args.rango_f0 or (0.5, 1.0)
        generate_axial_dataset(out, args.n, args.preset, seed=args.semilla, fracture_prob=args.prob_fractura,
                               workers=args.workers, label_mode=args.label_mode,
                               samples_per_patient=args.imagenes_por_paciente, splits=tuple(args.particiones),
                               resume=not args.no_reanudar, f_range=(f_range[0] * 1e6, f_range[1] * 1e6),
                               child_fraction=args.ninos, age_range=tuple(args.edades), mimic_fraction=args.imitadores,
                               mimic_kinds=args.tipos_imitador, twin_check=args.gemelo,
                               save_clean=args.guardar_limpias)
        print("Dataset en", out)
        return
    f_range = args.rango_f0 or (2.5, 5.0)
    extra = {"sequence": args.secuencia} if args.modalidad == "mri" else {}
    generate_dataset(out, args.n, args.modalidad, args.preset, seed=args.semilla, fracture_prob=args.prob_fractura,
                     workers=args.workers, randomize=args.randomize, label_mode=args.label_mode,
                     only_visible=args.solo_visibles, save_raw=args.guardar_raw,
                     images_per_patient=args.imagenes_por_paciente, splits=tuple(args.particiones),
                     resume=not args.no_reanudar, f_range=(f_range[0] * 1e6, f_range[1] * 1e6),
                     child_fraction=args.ninos, age_range=tuple(args.edades), mimic_fraction=args.imitadores,
                     mimic_kinds=args.tipos_imitador, transverse_fraction=args.transversal, **extra)
    print("Dataset en", out)


if __name__ == "__main__":  # necesario con --workers > 1 (los procesos «spawn» reimportan este fichero)
    main()
