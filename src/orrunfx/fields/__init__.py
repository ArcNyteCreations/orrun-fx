# SPDX-License-Identifier: GPL-3.0-or-later
"""Field (signed distance) modeling for hard-surface parts in the node graph (docs/FIELD_MODELING.md).

The field maths, booleans with fillet and chamfer seams, grooves, shells and the dense meshers live in the
character core's field modeler (``orrunfx.fields.core``: recipe, sdf, contour, gpu). This package puts it on the
node graph:

- ``model.FieldModel``: what a ``field`` wire carries, an immutable recipe tree whose node ids are the graph's
  node names, so every face of a mesh can say which node made it.
- ``mesh.mesh_field``: a narrow-band dual contourer that only samples blocks of space near the surface, so
  fine detail costs surface area, not volume.
"""
