# SPDX-License-Identifier: GPL-3.0-or-later
"""The Pose tool's live flesh runs in a process of its own (A7 part 3): it poses the body's skin, serves
another body after a rebuild, and a crash there only costs the next request a fresh process (the app's
LiveFlesh rebuilds its body whenever ``built`` is not its own)."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("splatchar")

from orrunfx.core.liveflesh import FleshProcess, body_key


@pytest.fixture(scope="module")
def package(tmp_path_factory):
    from splatchar.package import publish
    from splatchar.rig import build_plan

    return str(publish(build_plan("biped").character, str(tmp_path_factory.mktemp("biped")), note="biped").path)


def test_poses_rebuilds_and_survives_a_crash(package):
    p = FleshProcess()
    try:
        key = body_key("hero", package, (0.0, 0.0, 0.0), {}, "cpu")
        tris, device = p.build("hero", package, (0.0, 0.0, 0.0), {}, "cpu")
        assert device == "cpu" and tris.ndim == 2 and len(tris) > 100 and list(p.held) == [key]
        rest = p.call(("pose", {}))
        assert rest[0] == "mesh" and rest[1].dtype == np.float32 and rest[2] > 0
        bent = p.call(("pose", {"upperarm.L": [0.0, 60.0, 0.0]}))[1]
        assert bent.shape == rest[1].shape and np.abs(bent - rest[1]).max() > 0.05
        moved = p.build("hero", package, (1.0, 0.0, 0.0), {}, "cpu")
        assert len(moved[0]) == len(tris) and len(p.held) == 2  # both bodies held
        assert np.allclose(p.call(("pose", {}))[1], rest[1] + np.float32([1.0, 0.0, 0.0]), atol=1e-4)
        # the first body is still held: posing it costs no rebuild, and a muscle activation bulges it
        again = p.call(("pose", {}, None, key))[1]
        assert np.allclose(again, rest[1], atol=1e-4)
        flexed = p.call(("pose", {}, {"lowerarm_flex_pos.L": 1.0}, key))[1]
        assert np.abs(flexed - rest[1]).max() > 1e-4
        assert p.call(("nonsense",))[0] == "error"  # a bad request is answered, not fatal
        p.proc.kill()  # a crash in the flesh process...
        p.proc.wait()
        reply = p.call(("pose", {}))  # ...costs a fresh process, which holds no body yet
        assert reply[0] == "error" and not p.held and p.alive
        p.build("hero", package, (0.0, 0.0, 0.0), {}, "cpu")
        assert p.call(("pose", {}))[0] == "mesh"
        # one locked step builds a body when the process holds another, then poses it
        pts, tris2, ms = p.pose(("other", package, (0.0, 2.0, 0.0), {}, "cpu"), {})
        assert list(p.held)[-1][0] == "other" and len(tris2) == len(tris) and ms > 0
        assert np.allclose(pts, rest[1] + np.float32([0.0, 2.0, 0.0]), atol=1e-4)
    finally:
        p.close()
    assert not p.alive
