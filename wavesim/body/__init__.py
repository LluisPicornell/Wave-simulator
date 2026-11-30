"""Modelo de cuerpo entero: interfaz común (``model``) y atlas BodyParts3D (``atlas``).

Uso::

    python -m wavesim.body.download          # una vez: BodyParts3D 4.0 a la caché (144 MB)

    from wavesim.body import BodyParts3DAtlas
    atlas = BodyParts3DAtlas.load()
    center, axes = atlas.probe_pose("tibia_derecha", 0.0, side=(0, 1, 0))
    ph = atlas.sample(center, axes, (60e-3, 60e-3, 60e-3), 0.25e-3,
                      fractures=[("tibia_derecha", Fracture3D(position=5e-3))])

Datos: "BodyParts3D, © The Database Center for Life Science licensed under CC
Attribution 4.0 International".
"""

from .atlas import BodyParts3DAtlas, MeshAtlas, Part, is_available, write_display_json
from .model import Bone, BodyMesh, BodyModel

__all__ = ["Bone", "BodyMesh", "BodyModel", "BodyParts3DAtlas", "MeshAtlas", "Part", "is_available",
           "write_display_json"]
