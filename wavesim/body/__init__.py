"""Modelos de cuerpo entero: la interfaz común (``model``) y sus implementaciones.

- ``wavesim.body.atlas``: atlas anatómico real (BodyParts3D), con sus datos en
  una caché local (no en el repositorio).
- ``wavesim.body.parametric``: cuerpo simple de cilindros y elipsoides con los
  huesos largos de ``phantoms.limb_3d``, para desarrollar y probar sin el atlas.

``load_body()`` elige el atlas si está disponible y, si no, el paramétrico.
"""

from __future__ import annotations

from .model import (
    BodyMesh, BodyModel, Bone, aligned_bone_axis, body_to_local, frame_from_direction, local_grid_shape,
    local_to_body, orthonormal_axes,
)


def load_body(kind: str = "auto", **kwargs) -> tuple[BodyModel, str | None]:
    """Modelo de cuerpo y aviso (``None`` si no hay nada que avisar).

    ``kind``: ``"auto"`` (atlas si ``wavesim.body.atlas`` se importa y tiene sus
    datos en caché; si no, paramétrico con aviso), ``"atlas"`` (error si no
    está) o ``"parametric"``. ``kwargs`` van al constructor del modelo.
    """
    if kind not in ("auto", "atlas", "parametric"):
        raise ValueError(f"Modelo de cuerpo desconocido '{kind}' (auto, atlas o parametric)")
    if kind in ("auto", "atlas"):
        reason = None
        try:
            from . import atlas  # opcional: lo añade el módulo del atlas

            available = getattr(atlas, "is_available", None)
            if available is None:
                try:
                    from .download import is_available as available
                except ImportError:
                    available = None
            loader = next((getattr(atlas, n) for n in ("load_atlas", "load", "AtlasBody", "BodyAtlas")
                           if hasattr(atlas, n)), None)
            if available is not None and not available():
                reason = "el atlas BodyParts3D no está descargado en la caché (python -m wavesim.body.download)"
            elif loader is None:
                reason = "wavesim.body.atlas no expone un cargador conocido"
            else:
                return loader(**kwargs), None
        except ImportError:
            reason = "el módulo wavesim.body.atlas no está instalado"
        except (FileNotFoundError, OSError) as exc:
            reason = f"no se pudo leer el atlas ({exc})"
        if kind == "atlas":
            raise RuntimeError(f"No hay atlas: {reason}")
        from .parametric import ParametricBody

        return ParametricBody(**kwargs), f"Se usa el cuerpo paramétrico (simplificado): {reason}."
    from .parametric import ParametricBody

    return ParametricBody(**kwargs), None


__all__ = ["BodyMesh", "BodyModel", "Bone", "aligned_bone_axis", "body_to_local", "frame_from_direction",
           "local_grid_shape", "local_to_body", "orthonormal_axes", "load_body"]
