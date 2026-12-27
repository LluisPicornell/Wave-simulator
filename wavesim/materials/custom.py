"""Materiales propios: añade a las tablas de todas las físicas un material definido por el usuario.

Sirve para lo que no es tejido (implantes, tornillos, yeso, maniquíes de calibración, geles) o para un tejido con
propiedades distintas de las de la tabla. Se parte de un tejido ``base`` y se cambia sólo lo que se dé::

    titanio = register_material("titanio", "cortical_bone", density=4500, c_p=6070, c_s=3125, composition={"Ti": 100})
    fantoma.labels[mascara] = TISSUE_INDEX[titanio]

La clave devuelta lleva una huella de las propiedades (``"titanio·3fa1b2c4"``): registrar dos veces lo mismo da la
misma clave, y dos materiales distintos con el mismo nombre conviven sin invalidar los fantomas ya hechos ni las
tablas en caché.

Límites:

- Rayos X: la composición admite cualquier elemento hasta el uranio, con su borde K. Los bordes L de los más pesados
  (a menos de 22 keV) salen suavizados en un 2.5 % de su energía.
- Permitividad y conductividad propias son constantes con la frecuencia (sin dispersión).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace

from . import dielectric, optical, xray
from .acoustic import ACOUSTIC
from .mri import FAT_FRACTION, MRI, SUSCEPTIBILITY_PPM, MRIProps
from .thermal import THERMAL
from .tissues import TISSUES, TissueInfo, check_known


def register_material(
    name: str,
    base: str = "water",
    *,
    color: str | None = None,
    density: float | None = None,
    c_p: float | None = None,
    c_s: float | None = None,
    alpha_p: float | None = None,
    alpha_s: float | None = None,
    alpha_exponent: float | None = None,
    echogenicity: float | None = None,
    b_over_a: float | None = None,
    thermal_conductivity: float | None = None,
    heat_capacity: float | None = None,
    perfusion: float | None = None,
    vasodilation: float | None = None,
    water: float | None = None,
    permittivity: float | None = None,
    conductivity: float | None = None,
    composition: dict[str, float] | None = None,
    mu_a: float | None = None,
    mu_s_reduced: float | None = None,
    refraction: float | None = None,
    proton_density: float | None = None,
    t1: float | None = None,
    t2: float | None = None,
    susceptibility_ppm: float | None = None,
) -> str:
    """Registra un material y devuelve su clave, válida en cualquier fantoma y modalidad.

    ``density`` en kg/m³ (vale para el ultrasonido y para los rayos X), velocidades en m/s, atenuaciones en
    dB/(cm·MHz^y), ``echogenicity`` como en ``ultrasound.medium.SCATTER_STRENGTH``, ``b_over_a`` es el parámetro
    de no linealidad B/A (sólo cuenta en los fluidos: ``c_s = 0``), ``thermal_conductivity`` en W/(m·K),
    ``heat_capacity`` en J/(kg·K), ``perfusion`` en ml de sangre por minuto y kg, ``vasodilation`` cuántas veces
    llega a multiplicarse ese riego al calentarse y ``water`` la fracción de agua en masa (las dos, en
    ``wavesim.thermal``), ``conductivity`` (la eléctrica) en
    S/m, ``composition`` en porcentaje de masa por elemento, coeficientes ópticos en 1/m, ``refraction`` es el índice
    de refracción, T1 y T2 en ms y susceptibilidad en ppm (SI). Lo que no se da se copia de ``base``.
    """
    given = {k: v for k, v in locals().items() if k not in ("name", "base") and v is not None}
    check_known(base)
    if (permittivity is None) != (conductivity is None):
        raise ValueError("la permitividad y la conductividad van juntas: da las dos o ninguna")
    if (mu_a is None) != (mu_s_reduced is None):
        raise ValueError("los coeficientes ópticos de absorción y de dispersión van juntos: da los dos o ninguno")
    for key in ("density", "c_p", "permittivity", "t1", "t2", "heat_capacity", "thermal_conductivity", "refraction"):
        if key in given and given[key] <= 0:
            raise ValueError(f"{key} tiene que ser positivo")
    if vasodilation is not None and vasodilation < 1:
        raise ValueError("vasodilation es cuántas veces sube el riego al calentarse: no puede bajar de 1")
    if water is not None and not 0 <= water <= 1:
        raise ValueError("water es la fracción de agua en masa, de 0 a 1")
    if composition is not None:
        _check_composition(composition)

    digest = hashlib.sha256(json.dumps([name, base, given], sort_keys=True).encode()).hexdigest()[:8]
    key = f"{name}·{digest}"
    if key in TISSUES:
        return key

    acoustic = {"density": density, "c_p": c_p, "c_s": c_s, "alpha_p": alpha_p, "alpha_s": alpha_s,
                "y": alpha_exponent, "b_over_a": b_over_a}
    ACOUSTIC[key] = replace(ACOUSTIC[base], **{k: float(v) for k, v in acoustic.items() if v is not None})
    heat = {"conductivity": thermal_conductivity, "heat_capacity": heat_capacity, "perfusion": perfusion,
            "vasodilation": vasodilation, "water": water}
    THERMAL[key] = replace(THERMAL[base], **{k: float(v) for k, v in heat.items() if v is not None})
    _register_scattering(key, base, echogenicity)
    if permittivity is not None:
        dielectric.COLE_COLE[key] = dielectric.ColeCole(float(permittivity), (), float(conductivity))
    else:
        dielectric.MIXTURES[key] = ((base, 1.0),)
    _register_xray(key, base, density, composition)
    optics = {} if mu_a is None else {"absorption": mu_a / 100.0, "scat_a": mu_s_reduced / 100.0, "scat_b": 0.0}
    if refraction is not None:
        optics["refraction"] = float(refraction)
    optical.OPTICAL[key] = replace(optical.OPTICAL[base], **optics)
    _register_mri(key, base, proton_density, t1, t2, susceptibility_ppm)
    TISSUES[key] = TissueInfo(key, name, color or TISSUES[base].color)
    # El índice va al final: los mapas de etiquetas ya creados siguen siendo válidos
    from ..phantoms.phantom import TISSUE_INDEX

    TISSUE_INDEX[key] = len(TISSUE_INDEX)
    return key


def _check_composition(composition: dict[str, float]) -> None:
    for element, percent in composition.items():
        if element not in xray.ATOMIC_NUMBER:
            raise ValueError(f"no hay ningún elemento '{element}' (se escriben con su símbolo, de H a U)")
        if percent <= 0:
            raise ValueError(f"el porcentaje de {element} tiene que ser positivo")
    total = sum(composition.values())
    if not 98.0 <= total <= 102.0:
        raise ValueError(f"la composición suma {total:.1f} % en lugar de 100 %")


def _register_scattering(key: str, base: str, echogenicity: float | None) -> None:
    # Importación local: medium depende de phantoms, que a su vez depende de materials
    from ..ultrasound.medium import DEFAULT_EXPONENT, SCATTER_EXPONENT, SCATTER_STRENGTH

    SCATTER_STRENGTH[key] = SCATTER_STRENGTH[base] if echogenicity is None else float(echogenicity)
    SCATTER_EXPONENT[key] = SCATTER_EXPONENT.get(base, DEFAULT_EXPONENT)


def _register_xray(key: str, base: str, density: float | None, composition: dict[str, float] | None) -> None:
    if composition is not None:
        xray.COMPOSITION[key] = {k: float(v) for k, v in composition.items()}
        xray.DENSITY_G_CM3[key] = (ACOUSTIC[base].density if density is None else density) / 1000.0
        return
    # Misma composición que la base, con la atenuación proporcional a la densidad
    scale = 1.0 if density is None else density / ACOUSTIC[base].density
    xray.VOLUME_MIXTURES[key] = ((base, scale),)


def _register_mri(key: str, base: str, pd: float | None, t1: float | None, t2: float | None,
                  chi: float | None) -> None:
    b = MRI[base]
    MRI[key] = MRIProps(b.pd if pd is None else float(pd), b.t1 if t1 is None else (float(t1),) * 2,
                        b.t2 if t2 is None else (float(t2),) * 2, b.t2_prime_15)
    # Con T1 o T2 propios la señal ya no es la mezcla de agua y grasa de la base
    FAT_FRACTION[key] = FAT_FRACTION.get(base, 0.0) if t1 is None and t2 is None else 0.0
    SUSCEPTIBILITY_PPM[key] = SUSCEPTIBILITY_PPM[base] if chi is None else float(chi)
