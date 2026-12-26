# SPDX-License-Identifier: GPL-3.0-or-later
"""Character keys as frame channels: the curves blend, the older seconds commands, and a change of frame rate."""

from __future__ import annotations

import pytest

from orrunfx.anim import keys as K
from orrunfx.scene.scene import Character, character_from_dict


def test_curves_blend_uses_the_core_with_handles_and_velocity():
    from orrunfx.solvers.character import character_pose, pose_at

    c = Character("h", "p", fps=24.0, blend="curves", channels={
        "l_lowarm.rx": [K.make(0, 0.0, "bezier", hr=[6.0, 10.0], ht="free"), [24, 90.0, "linear"]],
        "root.x": {"keys": [[0, 0.0, "linear"], [24, 1.0, "linear"]], "extrapolation": "linear"}})  # fmt: skip
    p = pose_at(c, 0.5)
    assert 45.0 < p["l_lowarm"][0] < 90.0 and p["l_lowarm"][1] == 0.0
    op = character_pose(c, 2.0)
    assert op.root[0] == pytest.approx(2.0) and op.channel_rates["root.x"] == pytest.approx(1 / 24)
    assert c.keys and c.keys[0].pose["l_lowarm"][0] == 0.0  # the seconds view for the old commands


def test_old_commands_edit_keys_without_dropping_channel_handles():
    c = character_from_dict({"name": "h", "package": "p", "fps": 24.0, "blend": "curves", "channels": {
        "a.rx": [K.make(0, 0.0, "bezier", hr=[3.0, 1.0], ht="free"), [24, 1.0, "ease"]], "a.ry": [[0, 0.0, "ease"],
        [24, 0.0, "ease"]], "a.rz": [[0, 0.0, "ease"], [24, 0.0, "ease"]]}})  # fmt: skip
    keys = list(c.keys)
    keys[1].pose["a"] = (2.0, 0.0, 0.0)  # an old command moves the second key's value
    c.keys = keys
    assert c.channels["a.rx"][0]["hr"] == [3.0, 1.0]  # untouched key keeps its handle
    assert K.value(c.channels["a.rx"][1]) == 2.0


def test_fps_change_rescales_frames_and_keeps_seconds():
    c = character_from_dict({"name": "h", "package": "p", "fps": 30.0, "blend": "curves",
                             "channels": {"a.rx": [[3, 0.0, "ease"], [18, 1.0, "linear"], [57, 2.0, "smooth"]]}})
    before = {k.time for k in c.keys}
    f0 = K.frame(next(iter(c.channels.values()))[0])
    c.fps = 60.0
    assert K.frame(next(iter(c.channels.values()))[0]) == pytest.approx(f0 * 2)
    assert {k.time for k in c.keys} == before
