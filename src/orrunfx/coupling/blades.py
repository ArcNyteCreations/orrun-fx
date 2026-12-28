# SPDX-License-Identifier: GPL-3.0-or-later
"""Boxes that cut cloth."""

from __future__ import annotations

from dataclasses import replace


def with_blades(scene):
    """The scene with a one-way coupling to the cloth for every solver whose boxes cut it (``cut_by``) and that has none."""
    names = {b.strip() for o in (*scene.garments, *scene.straps) for b in o.cut_by.split(",")}
    have = {r["source"] for r in scene.coupling if r["target"] == "cloth"}
    need = sorted({o.solver for o in (*scene.animated_boxes, *scene.rigid_boxes) if o.name in names} - have)
    if not need:
        return scene
    return replace(scene, coupling=[*scene.coupling, *({"source": s, "target": "cloth", "mode": "one_way"} for s in need)])
