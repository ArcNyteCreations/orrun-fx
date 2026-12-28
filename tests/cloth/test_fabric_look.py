# SPDX-License-Identifier: GPL-3.0-or-later
"""The threads of woven cloth in a final render (cloth/fabric_look.py)."""

import numpy as np
import pytest

from orrunfx.cloth import fabric_look
from orrunfx.core import looks
from orrunfx.core.commands import Engine


@pytest.mark.parametrize("fabric", sorted(fabric_look.WOVEN))
def test_the_look_reads_the_cut_and_the_colour(fabric):
    text = fabric_look.text(fabric)
    shader = looks.load(text)[0]
    assert len(shader.lobes) == 1 and {"base", "n", "sheen", "sheen_w"} <= set(shader.lobes[0].has)
    a = fabric_look.attrs(np.zeros((5, 3)), np.tile([0.0, 0.0, 1.0], (5, 1)), (0.1, 0.2, 0.3), 0.9)
    assert a["uv"].shape == (5, 2) and a["tint"][0] == pytest.approx([0.1, 0.2, 0.3, 0.9])


def test_wool_is_drawn_with_its_threads_in_its_own_colour():
    pytest.importorskip("orrunrender")
    from orrunfx.render.orrun import ShotCamera, build_scene, shot_from_engine

    e = Engine()
    e.dress(outfit={"name": "k", "resolution": 0.05, "pieces": [{"kind": "top", "name": "shirt", "material": "linen", "length": "waist"},
                                                               {"kind": "top", "name": "coat", "material": "wool", "length": "hip", "colour": [0.4, 0.1, 0.1]}]})  # fmt: skip
    scene = build_scene(shot_from_engine(e, ShotCamera(eye=(0.0, -3.0, 1.2), target=(0.0, 0.0, 1.1))), 64, 64)
    scene = scene[0] if isinstance(scene, tuple) else scene
    coat, shirt = ([m for m in scene.meshes if m.name.startswith(f"k_{n}.") and "thread" not in m.name] for n in ("coat", "shirt"))
    assert coat and shirt and not any(m.attrs and "tint" in m.attrs for m in shirt)
    for m in coat:
        assert m.attrs["uv"].shape == (len(m.vertices), 2) and np.ptp(m.attrs["uv"], axis=0).max() > 0.1  # metres of cloth, as cut
        r, g, b, rough = m.attrs["tint"][0]
        assert r > 5 * g and g == pytest.approx(b) and rough > 0.9
