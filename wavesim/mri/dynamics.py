"""Lo que se mueve en una resonancia: la respiración, la persona y la sangre.

**Movimiento.** Cada línea del espacio k se lee en un TR distinto, así que si algo se mueve entre una y otra, los datos
dejan de casar: con un movimiento periódico salen copias en la dirección de fase (fantasmas), y con uno brusco, bordes
repetidos. ``Motion`` da la posición en cada TR y ``spatial.acquire`` lee cada línea con el cuerpo donde estaba. El
movimiento durante un mismo TR no se incluye.

**Flujo.** La sangre que atraviesa el corte se renueva entre un TR y el siguiente:

- la que llega no ha recibido los pulsos anteriores y viene con toda su magnetización: en un eco de gradiente brilla;
- en un espín-eco, la que sale entre el pulso de 90° y el de 180° no hace eco: los vasos quedan negros.

Un corte de grosor ``d`` cruzado a velocidad ``v`` se renueva en ``d/v``. La sangre que está a una distancia ``s`` de la
entrada lleva ``s/(v TR)`` pulsos recibidos, y la señal es la media en ``s`` (:func:`inflow_magnetization`), exacta para
un corte de bordes nítidos y sangre que llega sin excitar. Cada punto de la sección lleva su velocidad: la parabólica de
Poiseuille, de cero en la pared al doble de la media en el eje, o la misma en toda ella. No se incluye el desfase por
fluir a lo largo de un gradiente (los equipos lo compensan), ni el latido.

**Velocidad.** En contraste de fase, dos lecturas con un gradiente bipolar opuesto dejan en la sangre una diferencia de
fase proporcional a su velocidad, ``π v / venc``. Por encima de ``venc`` da la vuelta (:func:`velocity_from_phase`).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

MOTIONS = ("breathing", "rigid", "jump")
FLOW_PROFILES = ("poiseuille", "tapon")


@dataclass(frozen=True)
class Motion:
    """Desplazamiento (m) del cuerpo hacia ``z`` negativa, que es donde está la superficie de arriba.

    - ``"breathing"``: respirar. La superficie de arriba sube ``amplitude`` y baja cada ``period`` segundos, con más
      tiempo abajo (``1 - cos⁴``, Lujan et al., Med Phys 26:715, 1999); el lado apoyado no se mueve, y en medio, en
      proporción.
    - ``"rigid"``: todo a la vez, en un vaivén de amplitud ``amplitude`` a cada lado.
    - ``"jump"``: todo se desplaza ``amplitude`` de golpe a los ``period`` segundos.
    """

    amplitude: float
    period: float = 4.0
    kind: str = "breathing"

    def __post_init__(self):
        if self.kind not in MOTIONS:
            raise ValueError(f"movimiento desconocido '{self.kind}' (use {', '.join(MOTIONS)})")
        if self.period <= 0:
            raise ValueError("el periodo del movimiento debe ser positivo")

    def displacement(self, t: np.ndarray) -> np.ndarray:
        """Desplazamiento (m) de la parte que más se mueve, en los instantes ``t`` (s)."""
        t = np.asarray(t, float)
        if self.kind == "breathing":
            return -self.amplitude * (1.0 - np.cos(np.pi * t / self.period)**4)
        if self.kind == "rigid":
            return -self.amplitude * np.sin(2 * np.pi * t / self.period)
        return np.where(t < self.period, 0.0, -self.amplitude)

    def share(self, z: np.ndarray) -> np.ndarray:
        """Parte de ese desplazamiento que hace lo que está en ``z``: con la respiración, de 1 arriba a 0 abajo."""
        if self.kind != "breathing" or z.size < 2:
            return np.ones(z.size)
        return (z.max() - z) / (z.max() - z.min())


@dataclass(frozen=True)
class Flow:
    """Sangre que cruza un corte de ``thickness`` m.

    ``speed`` (m/s): la del eje del vaso con ``profile="poiseuille"``, el doble de la media; con ``"tapon"``, la de
    toda la sección.
    """

    speed: float
    thickness: float = 5e-3
    profile: str = "poiseuille"

    def __post_init__(self):
        if self.thickness <= 0:
            raise ValueError("el flujo necesita un grosor de corte positivo")
        if self.profile not in FLOW_PROFILES:
            raise ValueError(f"perfil desconocido '{self.profile}' (use {', '.join(FLOW_PROFILES)})")

    def share(self, blood: np.ndarray) -> np.ndarray:
        """Parte de ``speed`` que lleva cada isocromato, de su ``Isochromats.blood``."""
        return np.asarray(blood, float) if self.profile == "poiseuille" else (np.asarray(blood) > 0).astype(float)

    def staying(self, share: np.ndarray, te: float, refocused: bool) -> np.ndarray:
        """Parte de la sangre excitada que sigue en el corte cuando llega el pulso de 180°."""
        if not refocused:
            return np.ones_like(share)
        return np.maximum(1.0 - abs(self.speed) * share * te / 2 / self.thickness, 0.0)


def inflow_magnetization(a: np.ndarray, b: np.ndarray, fresh: np.ndarray, turnover: np.ndarray) -> np.ndarray:
    """Mz media, al empezar el TR, de lo que cruza el corte (cada elemento con su ``turnover``).

    Cada TR cambia ``Mz`` en ``a·Mz + b`` y la sangre llega con ``fresh``. ``turnover``: parte del corte que se renueva
    en un TR. Los pulsos recibidos van de 0 en la entrada a ``1/turnover`` en la salida.
    """
    safe = np.clip(turnover, 1e-12, 1.0)  # quieta del todo o renovada entera, sin dividir por cero
    keeps = np.abs(1 - a) > 1e-14
    settled = b / np.where(keeps, 1 - a, 1.0)
    whole = np.floor(1 / safe)
    last = a**whole
    powers = np.where(keeps, (1 - last) / np.where(keeps, 1 - a, 1.0), whole)
    moved = settled + (fresh - settled) * safe * (powers + (1 / safe - whole) * last)
    return np.where(np.asarray(turnover) >= 1, fresh, moved)


def velocity_from_phase(first: np.ndarray, second: np.ndarray, venc: float) -> np.ndarray:
    """Velocidad (m/s) a partir de las dos imágenes complejas del contraste de fase."""
    return venc / np.pi * np.angle(first * np.conj(second))
