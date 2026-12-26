"""Lenguaje de escenas: cuerpos, fracturas, equipo y simulaciones descritos en un archivo ``.onda``.

    from wavesim.lang import Session

    s = Session("resultados")
    s.run('''
        cuerpo pierna { fractura { tipo: desplazada } }
        ecografia eco { cuerpo: pierna, frecuencia: 3 MHz }
        guardar eco en "eco.png"
    ''')

La guía del lenguaje está en ``docs/lenguaje.md`` y la lista de instrucciones, generada desde ``registry``, en
``docs/referencia.md``.
"""

from .errors import SceneCancelled, SceneError
from .session import Check, Session

__all__ = ["Check", "SceneCancelled", "SceneError", "Session"]
