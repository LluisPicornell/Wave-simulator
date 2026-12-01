"""Registro central de tejidos.

Cada tejido tiene una clave (``"cortical_bone"``...), un nombre legible y un
color para las figuras. Sus propiedades físicas viven en un módulo por física
(``acoustic``, ``dielectric``, ``xray``, ``optical``, ``mri``), cada uno con sus
propias fuentes bibliográficas. ``tests/test_materials.py`` comprueba que todas
las tablas cubren todos los tejidos de este registro.

Para añadir un tejido nuevo: añádelo aquí (al final, para no cambiar los
índices de los anteriores en los mapas de etiquetas) y en cada tabla de
propiedades.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TissueInfo:
    key: str
    name: str
    color: str


TISSUES: dict[str, TissueInfo] = {
    t.key: t
    for t in [
        TissueInfo("water", "agua / gel de acoplamiento", "#9ecae1"),
        TissueInfo("air", "aire", "#ffffff"),
        TissueInfo("skin", "piel", "#e7a98b"),
        TissueInfo("fat", "grasa subcutánea", "#f6e27f"),
        TissueInfo("muscle", "músculo", "#c0392b"),
        TissueInfo("blood", "sangre (vaso)", "#7b0d1e"),
        TissueInfo("cortical_bone", "hueso cortical", "#f4f1e8"),
        TissueInfo("trabecular_bone", "hueso trabecular", "#c9b99a"),
        TissueInfo("marrow", "médula ósea amarilla", "#e9c46a"),
        TissueInfo("hematoma", "hematoma (sangre en la fractura)", "#5e2a84"),
        TissueInfo("edema", "médula con edema óseo", "#2a9d8f"),
        # Tejido conectivo denso (colágeno tipo I): fascia superficial y profunda,
        # septos de la grasa y perimisio del músculo. Sólo aparece en el modo realista.
        TissueInfo("fascia", "fascia / septo conectivo", "#b0bec5"),
        # Capa fibrosa que envuelve la cortical (0.1-0.3 mm en el adulto).
        TissueInfo("periosteum", "periostio", "#a1887f"),
        # Tejidos del cuerpo entero (atlas anatómico). Todas las tablas de propiedades los cubren; las
        # fuentes y la fiabilidad de cada valor están en cada módulo y en docs/validacion/tejidos_cuerpo.md.
        TissueInfo("lung", "pulmón inflado", "#f4b6c2"),
        TissueInfo("brain_grey", "sustancia gris", "#b8a39b"),
        TissueInfo("brain_white", "sustancia blanca", "#e6ddd3"),
        TissueInfo("csf", "líquido cefalorraquídeo", "#bde0fe"),
        TissueInfo("liver", "hígado", "#8c3b2e"),
        TissueInfo("kidney", "riñón", "#a14a5a"),
        TissueInfo("spleen", "bazo", "#6d2c4a"),
        TissueInfo("heart", "miocardio", "#b03a48"),
        TissueInfo("stomach", "estómago", "#d9886b"),
        TissueInfo("intestine", "intestino", "#d8a47f"),
        TissueInfo("bladder", "vejiga", "#e3c16f"),
        TissueInfo("cartilage", "cartílago", "#9fd3c7"),
        TissueInfo("tendon", "tendón / ligamento", "#d7ccc8"),
        TissueInfo("disc", "disco intervertebral", "#80cbc4"),
        TissueInfo("vitreous", "humor vítreo", "#d0f0fd"),
        TissueInfo("lens", "cristalino", "#e8f5c8"),
        TissueInfo("tooth", "diente (esmalte y dentina)", "#fffde7"),
        TissueInfo("nerve", "nervio", "#ffe082"),
        TissueInfo("red_marrow", "médula ósea roja", "#c2185b"),
        TissueInfo("fat_visceral", "grasa visceral", "#ffe9a0"),
        # Hueso en crecimiento (fantomas pediátricos, ``wavesim.phantoms.pediatric``): la fisis o cartílago
        # de crecimiento y el cartílago hialino de la epífisis aún no osificada. Fuentes y fiabilidad en
        # docs/validacion/pediatrico.md.
        TissueInfo("physis", "fisis (cartílago de crecimiento)", "#4db6ac"),
        TissueInfo("epiphyseal_cartilage", "cartílago epifisario", "#b2dfdb"),
    ]
}


def tissue_keys() -> list[str]:
    return list(TISSUES)


def check_known(key: str) -> None:
    if key not in TISSUES:
        raise KeyError(f"Tejido desconocido '{key}'. Disponibles: {', '.join(TISSUES)}")
