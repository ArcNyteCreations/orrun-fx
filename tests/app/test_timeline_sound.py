# SPDX-License-Identifier: GPL-3.0-or-later
# ruff: noqa: F811 (the fixtures `app` and `w` are imported)
"""Sound with the timeline (docs/plans/motion-cleanup.md M6, A10): what plays from a frame starts at that sample, the picture keeps
to what is heard, and sounds are moved and changed on the timeline."""

import time

import numpy as np
import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import QPoint, QPointF, Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from test_object_ops import add, app, settle, w  # noqa: E402, F401 - the fixtures too

from orrunfx.app import timeline_sound as TS  # noqa: E402
from orrunfx.app.clean_panel import SettingsDialog  # noqa: E402
from orrunfx.audio import wav  # noqa: E402
from orrunfx.audio.mixdown import RATE  # noqa: E402


class Ears:
    """Speakers that keep what they were given, and when."""

    def __init__(self):
        self.got: list[np.ndarray] = []
        self.opened = 0

    def __call__(self):
        self.opened += 1
        return self

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def write(self, x, rate):
        self.got.append(np.array(x[0]))
        time.sleep(x.shape[1] / rate)

    @property
    def heard(self):
        return np.concatenate(self.got) if self.got else np.zeros(0)


@pytest.fixture
def ramp(tmp_path):
    """Four seconds whose sample n has the value n / (8 * RATE): any sample says where it is from."""
    p = tmp_path / "ramp.wav"
    x = np.arange(4 * RATE) / RATE / 8
    wav.write(p, np.stack([x, x], 1), RATE, 24)
    return p


def until(app, ready, seconds=5.0):
    end = time.perf_counter() + seconds
    while not ready() and time.perf_counter() < end:
        app.processEvents()
        time.sleep(0.005)
    assert ready()


@pytest.fixture
def loud(app, w, ramp):
    """The window with the ramp on its timeline from frame 0, and ears for speakers."""
    ears = Ears()
    w.sound.speaker.opens = ears
    w._sound_edit("add_sound", file=str(ramp), frame=0.0)
    settle(app, w)
    until(app, lambda: not w.sound.loading and len(w.sound.mixed))
    w.slider.setValue(0)
    time.sleep(0.15)
    w.ears = ears
    yield w
    w.stop()
    w.sound.speaker.stop()


def test_a_piece_starts_at_its_sample(loud):
    s = loud.sound
    s.speaker.play(s.mixed, 1.5)
    time.sleep(0.2)
    s.speaker.stop()
    heard = loud.ears.heard[-RATE // 10 :]
    first = next(x for x in loud.ears.got if abs(x[0] - 1.5 / 8) < 1e-3)
    assert round(float(first[0]) * 8 * RATE) == pytest.approx(1.5 * RATE, abs=1), "to the sample"
    assert np.allclose(np.diff(heard), 1 / RATE / 8, atol=1e-6), "and nothing is left out"
    piece = s.piece(24)
    assert len(piece) == int(TS.SCRUB * RATE) and piece[0, 0] == 0 == piece[-1, 0]
    assert piece[2000, 0] == pytest.approx((RATE + 2000) / RATE / 8, abs=1e-6)


def test_the_picture_keeps_to_what_is_heard(app, loud):
    w = loud
    assert w.sync_mode == "audio" and w._keeps_time()
    seen = []
    w.slider.valueChanged.connect(lambda f: seen.append((f, w.sound.frame_now())))
    w.toggle_play()
    until(app, lambda: w.slider.value() >= 8)
    time.sleep(0.4)  # the window is busy with something for ten frames
    until(app, lambda: w.slider.value() >= 24)
    w.stop()
    shown = [(f, now) for f, now in seen if now >= f]
    assert len(shown) >= 3 and all(now - f < 1.05 for f, now in shown), "never more than a frame behind"
    frames = [f for f, _ in seen]
    assert max(np.diff(frames)) >= 8, "frames were left out to catch up"
    first = next(x for x in w.ears.got if len(x))
    assert first[0] * 8 * 24 < 3, "from where the playhead stood"
    n = len(w.ears.got)
    time.sleep(0.1)
    assert len(w.ears.got) <= n + 1, "Stop is heard at once"


def test_play_every_frame_leaves_none_out(app, loud):
    w = loud
    w.set_sync("every_frame")
    seen = []
    w.slider.valueChanged.connect(seen.append)
    w.toggle_play()
    until(app, lambda: w.slider.value() >= 4)
    time.sleep(0.3)
    until(app, lambda: w.slider.value() >= 8)
    w.stop()
    assert seen[:8] == list(range(1, 9))
    w.set_sync("audio")


def test_scrubbing_is_heard_and_can_be_switched_off(app, loud):
    w, n = loud, len(loud.ears.got)
    w.slider.setValue(30)
    time.sleep(0.25)
    assert len(w.ears.got) > n
    middle = np.concatenate(w.ears.got[n:])[1500]
    assert middle * 8 == pytest.approx(30 / 24 + 1500 / RATE, abs=1e-3)
    w.act_audio_scrub.trigger()
    n = len(w.ears.got)
    w.slider.setValue(40)
    time.sleep(0.15)
    assert len(w.ears.got) == n
    w.act_audio_scrub.trigger()


def test_drag_settings_mute_and_remove_on_the_timeline(app, loud):
    w, sl = loud, loud.slider
    sl.resize(900, sl.minimumHeight())
    assert len(sl.sounds) == 1 and sl.sound_height() > 0 and sl.sounds[0]["to"] == pytest.approx(96)
    assert sl.sounds[0]["wave"][-1] == pytest.approx(0.5, abs=0.01)
    a = sl.sound_rect(sl.sounds[0]).center().toPoint()
    QTest.mousePress(sl, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, a)
    QTest.mouseMove(sl, a + QPoint(round(24 * sl.px_per_frame()), 0))
    sl.grab()
    QTest.mouseRelease(sl, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, a + QPoint(round(24 * sl.px_per_frame()), 0))
    settle(app, w)
    assert w.engine.scene.sounds[0]["start"] == 24
    until(app, lambda: not w.sound.loading and not w.sound.mixed[RATE - 10].any())
    assert sl.sound_at(QPointF(sl.x_of(60), a.y())) is not None and sl.sound_at(QPointF(sl.x_of(10), a.y())) is None
    acts = {x.text().rstrip("…"): x for x in w.sound.menu("sound1").actions()}
    acts["Sound Settings"].trigger()
    dlg = next(d for d in w.findChildren(SettingsDialog) if d.isVisible())
    dlg._set("volume", 0.5)
    dlg.accept()
    settle(app, w)
    assert w.engine.scene.sounds[0]["volume"] == 0.5
    acts["Mute"].trigger()
    settle(app, w)
    until(app, lambda: not w.sound.loading and not len(w.sound.mixed))
    acts["Remove Sound"].trigger()
    settle(app, w)
    until(app, lambda: not sl.sounds)
    assert sl.sound_height() == 0
    w.engine.undo()


def test_without_speakers_the_picture_plays_alone(app, loud):
    def none():
        raise OSError("taken")

    loud.sound.speaker.opens = none
    loud.toggle_play()
    until(app, lambda: loud.slider.value() >= 3)
    loud.stop()


def test_overlapping_sounds_lie_under_each_other(app):
    from orrunfx.app.timeline import TimelineWidget

    t = TimelineWidget()
    wave = np.ones(50)
    t.set_sounds([{"id": k, "label": k, "line": False, "mute": False, "from": a, "to": b, "wave": wave} for k, a, b in (("a", 0, 50), ("b", 20, 70), ("c", 60, 90))])
    assert {x["id"]: x["row"] for x in t.sounds} == {"a": 0, "b": 1, "c": 0}
    t.resize(600, t.minimumHeight())
    t.grab()


def test_the_playhead_moved_while_it_plays_goes_on_from_there(app, loud):
    w = loud
    w.toggle_play()
    until(app, lambda: w.slider.value() >= 3)
    w.slider.setValue(48)
    assert w.sound.frame_now() == pytest.approx(48, abs=2)
    until(app, lambda: w.slider.value() > 48)
    n = len(w.ears.got)
    w.slider.setValue(5)
    until(app, lambda: w.slider.value() > 5)
    assert w.slider.value() < 40, "and back"
    until(app, lambda: any(4.5 < x[0] * 8 * 24 < 40 for x in w.ears.got[n:]))  # heard from there too
    w.stop()


def test_a_sound_taken_off_while_it_plays_is_silent(app, loud):
    w = loud
    w.toggle_play()
    until(app, lambda: w.slider.value() >= 2)
    w._sound_edit("remove_sound", sound=w.engine.scene.sounds[0]["id"])
    until(app, lambda: not len(w.sound.mixed))
    time.sleep(0.1)
    n = len(w.ears.got)
    time.sleep(0.3)
    assert len(w.ears.got) == n and w.play_timer.isActive()
    w.stop()
