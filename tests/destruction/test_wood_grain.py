# SPDX-License-Identifier: GPL-3.0-or-later
"""Wood breaks like wood (docs/FIELD_MODELING.md, F3b): long splinters along the grain, glue far weaker across
the grain than along it, so cracks open along the fibres first."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from orrunfx.core.commands import Engine
from orrunfx.destruction.build import bonds_for, break_up
from orrunfx.destruction.materials import structural
from orrunfx.scene.scene import Breakable


def _post(e: Engine, material: str = "oak") -> str:
    e.create_node("field_box", "post_shape", {"size": [0.08, 0.08, 0.4], "center": [0, 0, 0.2]})
    e.create_node("field_material", "post", {"material": material})
    e.connect("post_shape", "field", "post", "field")
    e.field_to_physical("post", resolution=48, pieces=24)
    return "post_post"


def _splinters(fr, grain):
    g = np.asarray(grain) / np.linalg.norm(grain)
    asp, ang, w = [], [], []
    for p in fr.pieces:
        c = p.vertices - p.vertices.mean(0)
        _, s, vt = np.linalg.svd(c, full_matrices=False)
        asp.append(s[0] / max(s[1], 1e-12))
        ang.append(np.degrees(np.arccos(min(1.0, abs(float(vt[0] @ g))))))
        w.append(p.volume)
    asp, ang, w = map(np.asarray, (asp, ang, w))
    o = np.argsort(asp)
    median = asp[o][np.searchsorted(np.cumsum(w[o]) / w.sum(), 0.5)]
    return float(median), float((w * (ang < 15)).sum() / w.sum())


def test_oak_splinters_are_long_and_follow_the_grain():
    e = Engine()
    name = _post(e)
    b = next(b for b in e.scene.breakables if b.name == name)
    assert abs(b.grain[2]) > 0.99  # auto grain: the post's long axis
    median, aligned = _splinters(break_up(b), b.grain)
    assert median >= 4.0 and aligned >= 0.8, (median, aligned)


def test_glue_across_the_grain_is_a_tenth_for_oak():
    m = structural("oak")
    assert m.cross_grain == 0.1
    b = Breakable(name="beam", half_extents=(0.3, 0.03, 0.03), material="oak", pieces=12, grain=(1.0, 0.0, 0.0))
    fr = break_up(b)
    bonds = bonds_for(b, fr, 0, None)
    for bd in bonds:
        c = float(bd.normal @ np.array([1.0, 0, 0])) ** 2
        assert np.isclose(bd.tension, m.tensile * bd.area * (0.1 + 0.9 * c))
    # timber keeps its old, even glue
    t = replace(b, material="timber")
    tensile = structural("timber").tensile
    assert all(np.isclose(bd.tension, tensile * bd.area) for bd in bonds_for(t, break_up(t), 0, None))


@pytest.mark.usefixtures("vulkan")
def test_an_oak_post_struck_end_on_splits_along_the_grain_first():
    e = Engine()
    name = _post(e)
    e.scene.breakables = [replace(b, strength=0.1) for b in e.scene.breakables]
    e.create_object("rigid_box", "hammer", position=[0, 0, 0.62], half_extents=[0.08, 0.08, 0.08], density=7850.0,
                    velocity=[0, 0, -3.0])
    first = None
    for _ in range(4):
        e.step(1)
        glue = e.sim.solvers["rigid"].glue
        broken = glue.broken_mask()
        if broken.any():
            first = broken.copy()
            break
    assert first is not None, "the hammer broke nothing"
    c = np.array([float(bd.normal[2]) ** 2 for bd in glue.bonds])
    mine = np.array([bd.group == name for bd in glue.bonds])
    assert int((first & mine & (c > 0.5)).sum()) == 0  # no crack across the fibres yet
    assert int((mine & (c > 0.5)).sum()) > 0  # though there are bonds across them to break
