# SPDX-License-Identifier: GPL-3.0-or-later
"""The whole way with nothing stubbed: a body mesh goes in, its flesh is set up, an elbow bends, and a shot
carried on from a checkpoint is the shot that never stopped."""

from pathlib import Path

import numpy as np
import pytest

from orrunfx.core import checkpoint
from orrunfx.core.commands import Engine
from orrunfx.scene.scene import AnimatedBox, Keyframe

BODIES = Path(__file__).resolve().parents[1] / "data" / "bodies" / "makehuman.npz"

pytestmark = [pytest.mark.nightly, pytest.mark.timeout(1500)]


@pytest.fixture(scope="module")
def engine(tmp_path_factory):
    d = np.load(BODIES)
    path = tmp_path_factory.mktemp("body") / "ann.obj"
    path.write_text("".join(f"v {x:.6f} {y:.6f} {z:.6f}\n" for x, y, z in d["woman_points"])
                    + "".join("f " + " ".join(str(i + 1) for i in f) + "\n" for f in d["faces"]))
    e = Engine()
    e.import_body(str(path), "Ann", up="z", look=False)
    e.flesh_setup("Ann")
    e.flesh_set("Ann", settings={"region": "left elbow"})  # a tenth of the body: minutes on a processor, not an hour
    return e


def test_the_elbow_bends(engine):
    """The skin's marks are judged on the whole body (experimental/flesh-body/gpu_check.py): an arm cut off by itself misses
    them where it is cut."""
    r = engine.flesh_test("Ann", ["elbow"])["tests"]["elbow"]
    assert "broke_down" not in r["misses"] and r["worst_inside_out_pct"] < 3 and r["stretch_p99"] < 2, r


def test_a_shot_carries_on_from_a_checkpoint(engine):
    """With a box that moves past the arm: the flesh is told where it is."""
    engine.scene.animated_boxes = [AnimatedBox("block", (0.1, 0.1, 0.1), [Keyframe(0.0, (2.0, 0.0, 1.0)), Keyframe(1.0, (2.0, 0.0, 3.4))])]

    def sim():
        engine.build()
        return engine.sim

    a = sim()
    a.step(2)
    arrays, scalars = checkpoint.snapshot(a)
    a.step(2)
    want, _ = checkpoint.snapshot(a)
    b = sim()
    checkpoint.resume(b, arrays, scalars)
    b.step(2)
    np.testing.assert_allclose(b.solvers["character"].runs[0].flesh.boxes[0, :3], (2.0, 0.0, 1.0 + 2.4 * 4 / engine.scene.settings.fps), atol=0.11)
    got, _ = checkpoint.snapshot(b)
    assert [k for k in want if k not in got or not np.array_equal(want[k], got[k], equal_nan=want[k].dtype.kind in "fc")] == []


def test_a_box_dents_the_arm_and_comes_back_out(engine):
    from orrunfx.flesh.setup import prepare
    from orrunfx.flesh.model import TissueSettings
    from orrunfx.flesh.solver import TissueSolver
    from orrunfx.solvers.character import load_character

    c = engine.scene.characters[0]
    ch = load_character(c)
    m = prepare(ch, c.package, TissueSettings.of(c.flesh))
    free = m.hold == 0
    top = m.x[free][m.x[free][:, 2].argmax()]  # the upper side of the arm
    half = np.array([0.03, 0.03, 0.03])
    box = lambda deep: [[*(top + [0, 0, half[2] - deep]), 0, 0, 0, 1, *half]]  # noqa: E731
    s = TissueSolver(m, ch, boxes=box(-0.02))
    s.set_pose(ch.skeleton.bind)
    s.step_frame()
    was = s.nodes.copy()
    for k in range(8):
        s.set_boxes(box(-0.02 + 0.03 * min(1, (k + 1) / 5)))
        s.step_frame()
    inside = lambda x: (half - np.abs(x[free] - box(0.01)[0][:3])).min(1).max()  # noqa: E731
    assert inside(was) > 0.005 and inside(s.nodes) < 0.002, (inside(was), inside(s.nodes))
    for _ in range(8):
        s.set_boxes(box(-0.02))
        s.step_frame()
    assert np.abs(s.nodes - was).max() < 0.004
    s.close()
