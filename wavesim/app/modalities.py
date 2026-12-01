"""Modalidades de estudio que ofrece la aplicación y sus parámetros (los declara el backend).

El frontend genera el formulario de cada modalidad a partir de ``/api/modalities``
(``modality_catalog()``); el backend valida lo que llega con ``resolve_params``
(rellena los valores por defecto, recorta a los rangos y rechaza opciones que
no existen), de modo que un parámetro sólo se define en un sitio.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

from ..mri.sequences import SEQUENCES
from ..phantoms.limb3d_full import FRACTURE_KINDS_3D


@dataclass
class Param:
    key: str
    label: str
    type: str  # "number", "select" o "bool"
    default: object
    min: float | None = None
    max: float | None = None
    step: float | None = None
    unit: str = ""
    options: list[tuple[str, str]] = field(default_factory=list)  # (valor, etiqueta)
    help: str = ""
    log: bool = False  # deslizador logarítmico

    def to_json(self) -> dict:
        d = asdict(self)
        d["options"] = [{"value": v, "label": lab} for v, lab in self.options]
        d["integer"] = isinstance(self.default, int) and not isinstance(self.default, bool)
        return d


@dataclass
class Modality:
    key: str
    label: str
    description: str
    params: list[Param]
    #: Qué coloca el usuario: "sonda" (apoyada en la piel), "fuente" (a distancia), "corte" (plano de
    #: imagen por el punto elegido) o "anillo" (electrodos alrededor del miembro en ese punto).
    placement: str = "sonda"
    #: Rango del deslizador de distancia a la piel (mm): (mín, máx, por defecto, etiqueta).
    distance: tuple[float, float, float, str] = (0.0, 30.0, 0.0, "Distancia a la piel")
    approximations: str = ""

    def to_json(self) -> dict:
        return {
            "key": self.key, "label": self.label, "description": self.description,
            "params": [p.to_json() for p in self.params], "placement": self.placement,
            "distance": {"min": self.distance[0], "max": self.distance[1], "default": self.distance[2],
                         "label": self.distance[3]},
            "approximations": self.approximations,
        }


_COUPLING = Param("acoplamiento", "Acoplamiento", "select", "gel",
                  options=[("gel", "Gel (lo que hay entre sonda y piel)"), ("agua", "Inmersión en agua")],
                  help="La ecografía no atraviesa el aire: el hueco entre la sonda y la piel se llena de gel "
                       "o se sumerge el miembro en agua.")

MODALITIES: dict[str, Modality] = {m.key: m for m in [
    Modality(
        "ecografia", "Ecografía (modo B)",
        "Elastodinámica FDTD (ondas P y S, conversión de modo en el hueso, atenuación GSLS) en el plano de la "
        "sonda y reconstrucción por suma con retardos.",
        [
            Param("frecuencia_mhz", "Frecuencia central", "number", 3.0, 0.5, 15.0, 0.1, "MHz", log=True),
            Param("sonda", "Tipo de sonda", "select", "lineal",
                  options=[("lineal", "Lineal"), ("convexa", "Convexa (sector)"), ("matricial", "Matricial (3D)")]),
            Param("emision", "Emisión", "select", "plana",
                  options=[("plana", "Onda plana (compuesta)"), ("focalizada", "Focalizada línea a línea")]),
            Param("angulos", "Ángulos de onda plana", "number", 3, 1, 9, 2, "",
                  help="Ondas planas compuestas (una simulación FDTD por ángulo)."),
            Param("apertura_mm", "Anchura de la sonda", "number", 25.0, 5.0, 60.0, 1.0, "mm"),
            Param("profundidad_mm", "Profundidad de imagen", "number", 30.0, 5.0, 120.0, 1.0, "mm"),
            Param("ppw", "Puntos por longitud de onda", "number", 7.0, 6.0, 15.0, 0.5, "",
                  help="Resolución de la malla en el tejido más lento (≥ 6 para que la dispersión numérica "
                       "sea pequeña)."),
            _COUPLING,
        ],
        "sonda", (0.0, 30.0, 0.0, "Distancia sonda-piel (gel)"),
        "2D en el plano de la sonda (el haz se supone invariante en elevación); la sonda convexa se aproxima "
        "con una lineal y ondas planas inclinadas ±20°; la matricial necesita la ecografía 3D (si no está, "
        "se hace el corte 2D).",
    ),
    Modality(
        "transmision", "Ultrasonido de baja frecuencia en transmisión",
        "Un emisor en la sonda y una fila de receptores al otro lado del miembro: mapa de presión máxima en el "
        "plano y tiempo de vuelo y pérdida a través del hueso.",
        [
            Param("frecuencia_mhz", "Frecuencia", "number", 0.5, 0.1, 1.5, 0.05, "MHz", log=True),
            Param("apertura_mm", "Anchura del emisor", "number", 15.0, 3.0, 40.0, 1.0, "mm"),
            Param("ancho_mm", "Anchura del dominio", "number", 50.0, 10.0, 150.0, 5.0, "mm"),
            Param("ppw", "Puntos por longitud de onda", "number", 7.0, 6.0, 15.0, 0.5, ""),
            _COUPLING,
        ],
        "sonda", (0.0, 30.0, 0.0, "Distancia emisor-piel"),
        "2D en el plano de la sonda; los receptores están al final del dominio (atraviesa el miembro entero).",
    ),
    Modality(
        "radiografia", "Radiografía",
        "Proyección de haz cónico policromática (Beer-Lambert con NIST, espectro del tubo, panel plano con "
        "ruido de Poisson) desde la posición de la fuente hacia el detector al otro lado.",
        [
            Param("kvp", "Tensión del tubo", "number", 60.0, 40.0, 150.0, 1.0, "kVp"),
            Param("mas", "Carga", "number", 4.0, 0.5, 100.0, 0.5, "mAs", log=True),
            Param("filtro_al_mm", "Filtro de aluminio", "number", 2.5, 0.0, 6.0, 0.5, "mm"),
            Param("campo_mm", "Campo (lado)", "number", 200.0, 40.0, 450.0, 10.0, "mm"),
            Param("dx_mm", "Vóxel", "number", 1.0, 0.25, 4.0, 0.25, "mm", log=True),
        ],
        "fuente", (300.0, 1500.0, 1000.0, "Distancia fuente-piel"),
        "Detector plano perpendicular al rayo central, sin rejilla ni scatter (primario); el número de fotones "
        "por píxel sale de los mAs con un kerma de tubo de ~50 µGy/mAs a 1 m y 80 kVp (orden de magnitud "
        "de la literatura).",
    ),
    Modality(
        "tac", "TAC de haz cónico (región)",
        "Órbita circular de 360° alrededor del eje de la región (el del hueso más cercano) y reconstrucción FDK.",
        [
            Param("kvp", "Tensión del tubo", "number", 120.0, 70.0, 140.0, 5.0, "kVp"),
            Param("proyecciones", "Proyecciones", "number", 180, 30, 720, 10, ""),
            Param("longitud_mm", "Longitud del volumen", "number", 60.0, 10.0, 300.0, 5.0, "mm"),
            Param("diametro_mm", "Diámetro del volumen", "number", 120.0, 30.0, 400.0, 5.0, "mm"),
            Param("dx_mm", "Vóxel", "number", 1.0, 0.25, 4.0, 0.25, "mm", log=True),
        ],
        "corte", (0.0, 0.0, 0.0, ""),
        "Sin scatter ni movimiento; dosis no calculada.",
    ),
    Modality(
        "microondas", "Microondas",
        "Maxwell FDTD 3D (Yee, CPML) con los tejidos de Gabriel a la frecuencia elegida: onda plana que incide "
        "desde la antena; mapas de |E| y de SAR en el plano de la sonda.",
        [
            Param("frecuencia_ghz", "Frecuencia", "number", 2.45, 0.1, 10.0, 0.05, "GHz", log=True),
            Param("polarizacion", "Polarización (E)", "select", "paralela",
                  options=[("paralela", "Paralela al hueso"), ("perpendicular", "Perpendicular al hueso"),
                           ("x", "Eje largo de la sonda"), ("y", "Eje corto de la sonda")]),
            Param("campo_mm", "Lado de la caja", "number", 80.0, 20.0, 300.0, 5.0, "mm"),
            Param("ppw", "Puntos por longitud de onda", "number", 10.0, 8.0, 20.0, 1.0, ""),
            Param("medio", "Medio exterior", "select", "aire", options=[("aire", "Aire"), ("agua", "Agua")]),
        ],
        "fuente", (0.0, 200.0, 20.0, "Distancia antena-piel"),
        "Onda plana de incidencia normal (no se modela la antena); el cuerpo se recorta en las caras de la "
        "caja de campo total.",
    ),
    Modality(
        "luz", "Luz (óptica)",
        "Transporte de fotones por Monte Carlo (o difusión) en el plano de la sonda: fluencia de un haz fino "
        "que entra por la piel.",
        [
            Param("longitud_onda_nm", "Longitud de onda", "number", 800.0, 400.0, 1400.0, 10.0, "nm"),
            Param("metodo", "Método", "select", "montecarlo",
                  options=[("montecarlo", "Monte Carlo"), ("difusion", "Difusión")]),
            Param("fotones", "Fotones", "number", 100000, 10000, 2000000, 10000, "", log=True),
            Param("campo_mm", "Tamaño del corte", "number", 30.0, 5.0, 80.0, 1.0, "mm"),
            Param("dx_mm", "Celda", "number", 0.2, 0.05, 1.0, 0.05, "mm", log=True),
        ],
        "fuente", (0.0, 50.0, 0.0, "Distancia fuente-piel"),
        "2D (el haz fino es una línea en elevación); índice de refracción 1.4 en todo el tejido.",
    ),
    Modality(
        "rm", "Resonancia magnética",
        "Ecuaciones de señal de cada secuencia (o simulador de Bloch espacial) en el corte elegido.",
        [
            Param("secuencia", "Secuencia", "select", "T2",
                  options=[(k, f"{k}: {s.name}") for k, s in SEQUENCES.items()]),
            Param("b0", "Campo B0", "select", "1.5", options=[("1.5", "1.5 T"), ("3.0", "3 T")]),
            Param("orientacion", "Orientación del corte", "select", "sonda",
                  options=[("sonda", "Plano de la sonda"), ("axial", "Axial"), ("coronal", "Coronal"),
                           ("sagital", "Sagital"), ("transversal_hueso", "Transversal al hueso")]),
            Param("campo_mm", "Campo de visión", "number", 160.0, 20.0, 450.0, 10.0, "mm"),
            Param("voxel_mm", "Vóxel en el plano", "number", 0.8, 0.2, 3.0, 0.1, "mm", log=True),
            Param("motor", "Motor", "select", "analytic",
                  options=[("analytic", "Ecuaciones de señal"), ("bloch", "Bloch espacial (lento)")]),
        ],
        "corte", (0.0, 0.0, 0.0, ""),
        "Corte 2D de espesor una celda; sin bobinas ni movimiento (salvo con Bloch).",
    ),
    Modality(
        "eit", "Impedancia eléctrica (EIT)",
        "Régimen cuasiestático div(σ* ∇φ) = 0 en el corte transversal del miembro, con un anillo de electrodos "
        "en la piel y el protocolo adyacente; con fractura, reconstrucción de diferencias frente al sano.",
        [
            Param("frecuencia_khz", "Frecuencia", "number", 50.0, 1.0, 1000.0, 1.0, "kHz", log=True),
            Param("electrodos", "Electrodos", "select", "16",
                  options=[("8", "8"), ("16", "16"), ("32", "32")]),
            Param("ancho_mm", "Ancho de electrodo", "number", 8.0, 2.0, 20.0, 1.0, "mm"),
            Param("dx_mm", "Celda", "number", 1.0, 0.25, 3.0, 0.25, "mm", log=True),
        ],
        "anillo", (0.0, 0.0, 0.0, ""),
        "2D (corte transversal, corriente por metro de profundidad); electrodos ideales.",
    ),
]}


def modality_catalog() -> dict:
    return {"modalities": [m.to_json() for m in MODALITIES.values()],
            "fracture_kinds": list(FRACTURE_KINDS_3D)}


def resolve_params(modality: str, params: dict | None) -> dict:
    """Parámetros completos y validados de ``modality`` (valores por defecto, rangos y opciones)."""
    if modality not in MODALITIES:
        raise ValueError(f"Modalidad desconocida '{modality}'")
    params = params or {}
    out = {}
    for p in MODALITIES[modality].params:
        v = params.get(p.key, p.default)
        if p.type == "number":
            try:
                v = float(v)
            except (TypeError, ValueError):
                raise ValueError(f"{p.label}: '{v}' no es un número") from None
            if v != v:  # NaN
                raise ValueError(f"{p.label}: valor no válido")
            lo = p.min if p.min is not None else v
            hi = p.max if p.max is not None else v
            v = min(max(v, lo), hi)
            if isinstance(p.default, int):
                v = int(round(v))
        elif p.type == "select":
            v = str(v)
            if v not in [o[0] for o in p.options]:
                raise ValueError(f"{p.label}: opción '{v}' no válida")
        elif p.type == "bool":
            v = bool(v)
        out[p.key] = v
    return out


__all__ = ["Param", "Modality", "MODALITIES", "modality_catalog", "resolve_params"]
