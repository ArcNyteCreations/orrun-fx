# SPDX-License-Identifier: GPL-3.0-or-later
"""Each family of nodes in a picture (docs/plans/blender-nodes.md, 7): a final render without the app, and the same with one wire
taken out, which has to look different."""

import numpy as np
import pytest

pytest.importorskip("orrunrender")
pytest.importorskip("slangpy")
from orrunfx.app.node_scenes import SCENES, build, cut
from orrunfx.core.commands import Engine
from orrunfx.core.look_nodes import looks_on
from orrunfx.render import orrun as O
from orrunfx.terrain.images import read_rgb


@pytest.fixture
def send():
    from orrunfx.app.vk.viewport import vulkan_available

    if not vulkan_available():
        pytest.skip("no Vulkan device (GPU or lavapipe)")
    e = Engine()
    e.new_scene()

    def call(command, **arguments):
        return getattr(e, command)(**arguments)

    call.engine = e
    return call


@pytest.mark.parametrize("name", list(SCENES))
def test_a_final_render_shows_it(send, name, tmp_path):
    s = build(send, name)
    send("set_render_settings", width=96, height=54, spp=8, denoise=False, output=str(tmp_path / "with_#.exr"),
         camera={"eye": list(s.eye), "target": list(s.target), "fov": s.fov})
    assert not send("render_final", frames="1").get("notes")
    cut(send, s.without)
    send("set_render_settings", output=str(tmp_path / "without_#.exr"))
    send("render_final", frames="1")
    a, b = (np.asarray(read_rgb(tmp_path / f"{k}_1.png"), float) for k in ("with", "without"))
    off = np.abs(a - b).max(-1) / max(a.max(), 1.0)
    assert (off > 0.1).mean() > 0.01, f"only {(off > 0.1).sum()} of {off.size} pixels change"


def test_each_copy_has_its_own_random_number(send):
    build(send, "copies")
    (m,) = [m for m in O.build_scene(O.shot_from_engine(send.engine, camera=O.ShotCamera((0, -5, 3), (0, 0, 0))), 64, 48)[0].meshes if m.attrs]
    r = np.asarray(m.attrs["obj_random"], float)
    assert len(np.unique(r)) == 26 * 32 and 0.4 < r.mean() < 0.6 and r.min() >= 0 and r.max() < 1
    assert looks_on(send.engine.geometry("look"))
