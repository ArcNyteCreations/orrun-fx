# SPDX-License-Identifier: GPL-3.0-or-later
# ruff: noqa: F811 (the fixtures `app` and `w` are imported)
"""One true frame number: every readout is the playhead, Jump to End is End, and a render takes each frame's own pose."""

import numpy as np
import pytest
from test_object_ops import add, app, settle, w  # noqa: F401 - the fixtures too


def slide(app, w):
    """A box keyed from x = 0 at frame 0 to x = 2 at frame 40; End is 54."""
    k = add(app, w, "field_box")
    w.engine.key_object(k, 0)
    w.engine.transform_object(k, move=[2, 0, 0], frame=40)
    w.engine.key_object(k, 40)
    w.set_play_range(0, 54)
    w._refresh_scene()
    w._refresh_flags()
    settle(app, w)
    return k


def readouts(w):
    return {w.slider.value(), w.stage._frame, int(w.frame_label.text().split()[1]), int(w.stage.view_text.text().split("(")[1].split(")")[0])}


def test_jump_to_end_is_end_on_every_readout_at_once(app, w):
    slide(app, w)
    w._stage_timer.stop()  # not only at the next look round
    w.jump_end()
    assert readouts(w) == {54}
    w.jump_start()
    assert readouts(w) == {0}
    w.slider.setValue(17)
    assert readouts(w) == {17}


def test_the_first_frame_does_not_take_the_pose_at_the_playhead(app, w):
    pytest.importorskip("orrunrender")
    from orrunfx.app.final_render import shot_at

    slide(app, w)

    def middle_at(frame):
        f = shot_at(w.viewport, w.engine, None, frame).fields[0]
        lo, hi = (np.asarray(v, float) for v in f.field.bounds()) if hasattr(f, "field") else f.store.bounds()
        return float((lo[0] + hi[0]) / 2)

    parked = {}
    for playhead in (0, 40):
        w.slider.setValue(playhead)
        w._refresh_flags()
        settle(app, w)
        w.viewport.overlay_field.fine = True  # as once its full bake is in: then the view's own bricks are taken
        parked[playhead] = [middle_at(f) for f in (0, 40)]
    assert np.allclose(parked[0], parked[40], atol=0.1), f"{parked}: the same but for the size of a brick"
    assert abs(parked[40][1] - parked[40][0] - 2) < 0.2, parked


def test_the_frame_at_the_playhead_is_blurred_by_its_own_motion(app, w):
    pytest.importorskip("orrunrender")
    from orrunfx.app.final_render import shot_at
    from orrunfx.render import orrun as O

    k = add(app, w, "field_box")
    w.engine.animate_objects([k], [2.0, 0.0, 0.0], 0.0, 40 / w.engine.scene.settings.fps)
    w.set_play_range(0, 54)
    w._refresh_scene()
    w.slider.setValue(20)
    w._refresh_flags()
    settle(app, w)
    live = w.viewport.overlay_field
    live.fine = True
    f = shot_at(w.viewport, w.engine, None, 20).fields[0]
    assert f.near is not None
    assert np.allclose(f.near, O.field_near(w.engine, live.node, 20)) and not np.allclose(f.near, O.field_near(w.engine, live.node, 0))
