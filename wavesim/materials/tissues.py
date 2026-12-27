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
        # Fibrocartílago que une los fragmentos antes de osificarse (consolidación).
        TissueInfo("soft_callus", "callo blando (fibrocartílago)", "#8fbc8f"),
        # Órganos: sólo aparecen en el cuerpo entero (``phantoms.body3d``)
        TissueInfo("lung", "pulmón", "#b8d8e8"),
        TissueInfo("liver", "hígado", "#8c3b2a"),
        TissueInfo("kidney", "riñón", "#a8483c"),
        TissueInfo("spleen", "bazo", "#6d2e46"),
        TissueInfo("pancreas", "páncreas", "#e0a458"),
        TissueInfo("heart", "miocardio", "#a4161a"),
        TissueInfo("gut_wall", "pared digestiva, vejiga y uréteres", "#d98880"),
        TissueInfo("gut_content", "contenido digestivo", "#a3b18a"),
        TissueInfo("gray_matter", "sustancia gris", "#9a8c98"),
        TissueInfo("white_matter", "sustancia blanca", "#ece4db"),
        TissueInfo("csf", "líquido cefalorraquídeo", "#48bfe3"),
        TissueInfo("cartilage", "cartílago", "#80b918"),
        TissueInfo("tooth", "diente", "#fffbea"),
        TissueInfo("vitreous", "humor vítreo", "#56cfe1"),
        TissueInfo("lens", "cristalino", "#f4d35e"),
        TissueInfo("urine", "orina", "#ffe66d"),
        TissueInfo("bile", "bilis", "#588157"),
        TissueInfo("gland", "glándula (tiroides, próstata, testículo...)", "#cc7f9b"),
        TissueInfo("nerve", "médula espinal y nervios", "#ffd6a5"),
    ]
}

#: Tejidos que sólo hay en el cuerpo entero.
ORGAN_TISSUES: tuple[str, ...] = tuple(TISSUES)[list(TISSUES).index("lung"):]


def tissue_keys() -> list[str]:
    return list(TISSUES)


def check_known(key: str) -> None:
    if key not in TISSUES:
        raise KeyError(f"Tejido desconocido '{key}'. Disponibles: {', '.join(TISSUES)}")
