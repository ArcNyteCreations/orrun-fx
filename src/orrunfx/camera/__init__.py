# SPDX-License-Identifier: GPL-3.0-or-later
"""Film cameras (docs/CAMERAS.md): a chain of nodes (body, lens, focus, rig, operator, shake) that ends in one camera path.

``optics`` holds the lens and sensor settings, ``motion`` where objects are on every frame, ``rigs`` how a camera on a
rig, in an operator's hands or near a crash moves, ``solve`` the whole chain for a scene, ``nodes`` the node types.
``orrunfx.core.render_camera.camera_at(scene, frame)`` is the one place everything else reads a camera from."""
