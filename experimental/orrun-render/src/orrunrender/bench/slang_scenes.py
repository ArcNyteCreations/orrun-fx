# SPDX-License-Identifier: GPL-3.0-or-later
"""Scenes the Slang renderer is checked on against the Warp references for FR8 (strands, PR 406) and FR9 (posed
bodies through shell maps, PR 418), lit by the sun the Slang port has today (mesh lamps and field subsurface come
with the Slang film-mode phase; then the FR7 finger gate runs the full ``scenes.finger_macro``).

- ``groom_sun``: a curly brown groom (Catmull-Rom strands) on a field head sphere: R, TT/TRT and fibre-to-fibre
  light, strand shadows on the field and field occlusion of strands.
- ``white_tuft``: white fibres in a white furnace (energy: all light comes back out).
- ``vellus_macro``: the FR8 finger macro (a field capsule, ``strands.vellus`` 6-18 micron hairs) under the sun:
  near-field hair coverage and the scale-aware field offsets at 2 cm framing.
- ``posed_finger``: FR9's bench finger (``bench.shell``) bent through its prism-tet shell, with vellus on the rest
  store carried by the same pose.
"""

from __future__ import annotations

import math


from ..scene import Camera, Scene, quat_from_axis_angle
from . import scenes as SC

SUN = {"power": 3.0, "rotation": tuple(quat_from_axis_angle([1.0, 0.6, 0.0], math.radians(40))),
       "angle": math.radians(2.0)}


def groom_sun(strands: int = 2000, width: int = 128, height: int = 128, max_bounces: int = 6) -> Scene:
    s = Scene(camera=Camera(position=(0.0, -2.6, 1.25), target=(0.0, 0.0, 0.95), fov_deg=40, width=width,
                            height=height), environment=(0.08, 0.09, 0.11), max_bounces=max_bounces)
    grey = s.add_material((0.5, 0.45, 0.4), name="head")
    s.add_field("head", SC.field_sphere((0.0, 0.0, 1.0), 0.5, 0.02), grey)
    s.add_lamp("sun", **SUN)
    radius = 0.004 if strands >= 5000 else 0.004 * math.sqrt(5000 / max(strands, 1))
    s.add_strands(SC.strand_curves(SC.curly_groom(strands), radius, 0.45, 0.35, 0.3, basis="catmull_rom"))
    return s


def white_tuft(width: int = 64, height: int = 64) -> Scene:
    s = SC.furnace("hair", albedo=1.0, width=width, height=height)
    s.max_bounces = 16
    return s


def vellus_macro(width: int = 192, height: int = 128, vellus: int = 3000, cell: float = 0.25e-3) -> Scene:
    # melanin 0.12: the frozen fr8_vellus pictures were rendered with vellus's old, darker default
    s = SC.finger_macro(width=width, height=height, vellus=vellus, cell=cell, melanin=0.12)
    s.meshes.clear()  # the key quad: the sun stands in for it until mesh lamps run on Slang
    for m in s.materials:
        if m.is_emissive:
            m.emission = (0.0, 0.0, 0.0)
    s.add_lamp("sun", **SUN)
    return s


def posed_finger(width: int = 128, height: int = 128, angle: float = 50.0, cell: float = 2.5e-4,
                 max_bounces: int = 6, glossy: bool = False):
    """FR9's bench finger (``scenes.posed_finger``: a capsule store bent ``angle`` degrees through its shell) in
    plain skin colour under the sun (field subsurface comes with the Slang film mode). Returns (scene, shell, rest
    sheet vertices) as ``scenes.posed_finger``."""
    from .field import MATERIALS  # noqa: PLC0415

    s, sh, v = SC.posed_finger(width=width, height=height, angle=angle, cell=cell, max_bounces=max_bounces,
                               skin=False)
    if glossy:
        s.materials[0].bsdf = MATERIALS["glossy"]
    s.add_lamp("sun", **SUN)
    return s, sh, v
