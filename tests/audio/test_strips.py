# SPDX-License-Identifier: GPL-3.0-or-later
"""Sounds on the timeline (audio/strips.py): the commands, the file, and what a video of the scene gets to hear."""

import json

import numpy as np
import pytest

from orrunfx.audio import strips as ST
from orrunfx.audio import wav
from orrunfx.audio.mixdown import RATE
from orrunfx.audio.voice.onto_video import mix, problem, sounds_of
from orrunfx.core.commands import CommandError, Engine


@pytest.fixture
def tick(tmp_path):
    """One second whose sample n has the value n / RATE / 2, so that any sample says where it is from."""
    p = tmp_path / "ramp.wav"
    x = np.arange(RATE) / RATE / 2
    wav.write(p, np.stack([x, x], 1), RATE, 24)
    return p


def test_commands_undo_and_the_file(tick, tmp_path):
    e = Engine()
    got = e.add_sound(str(tick), frame=12, name="Ramp")
    assert got == {"id": "sound1", "frames": pytest.approx(24.0)}
    e.set_sound("sound1", {"volume": 0.5, "offset_start": 6, "pan": -1})
    assert e.list_sounds()["sounds"][0] == {"id": "sound1", "file": str(tick), "name": "Ramp", "start": 12.0, "offset_start": 6.0,
                                            "offset_end": 0.0, "volume": 0.5, "pan": -1.0, "mute": False}  # fmt: skip
    e.save_scene(str(tmp_path / "a.orrun"))
    assert json.loads((tmp_path / "a.orrun").read_text())["sounds"][0]["start"] == 12.0
    again = Engine()
    again.load_scene(str(tmp_path / "a.orrun"))
    assert again.scene.sounds == e.scene.sounds
    e.set_sound("sound1", {"pan": None})
    assert ST.of(e.scene.sounds[0], "pan") == 0.0
    e.undo(), e.undo()
    assert e.scene.sounds == [{"id": "sound1", "file": str(tick), "start": 12.0, "name": "Ramp"}]
    e.remove_sound("sound1")
    assert not e.scene.sounds
    e.undo()
    assert e.add_sound(str(tick))["id"] == "sound2"


@pytest.mark.parametrize("bad", [{"volume": -1}, {"pan": 2}, {"start": float("nan")}, {"mute": 1}, {"loud": 1}, {}, {"id": "x"}])
def test_refusals_change_nothing(tick, bad):
    e = Engine()
    e.add_sound(str(tick))
    was = json.dumps(e.scene.to_dict())
    with pytest.raises(CommandError):
        e.set_sound("sound1", bad)
    assert json.dumps(e.scene.to_dict()) == was


def test_no_such_file_and_no_such_sound(tmp_path):
    e = Engine()
    with pytest.raises(CommandError, match="no sound file"):
        e.add_sound(str(tmp_path / "no.wav"))
    with pytest.raises(CommandError, match="no sound 'x'"):
        e.remove_sound("x")


def test_every_sample_lands_where_it_belongs(tick):
    x = {"id": "a", "file": str(tick), "start": 24.0, "offset_start": 6.0, "offset_end": 12.0}
    total = ST.lay_all(np.zeros((3 * RATE, 2), np.float32), [x, {**x, "id": "b", "mute": True}], 0.0, 24.0)
    a, b = RATE + RATE // 4, RATE + RATE // 2  # heard from 1.25 s to 1.5 s
    assert np.flatnonzero(total[:, 0])[[0, -1]].tolist() == [a, b - 1]
    assert total[a, 0] == pytest.approx(0.125, abs=1e-6), "leaving out the start does not move the rest"
    later = ST.lay_all(np.zeros((RATE, 2), np.float32), [x], 24.0, 24.0)
    assert np.array_equal(later, total[RATE : 2 * RATE])


def test_a_rendered_video_hears_the_same(tick, tmp_path):
    e = Engine()
    e.add_sound(str(tick), frame=24, values={"offset_start": 6, "offset_end": 12, "volume": 0.5})
    want = ST.lay_all(np.zeros((2 * RATE, 2), np.float32), e.scene.sounds, 12.0, 24.0)
    heard = sounds_of(e.scene, range(12, 60))
    assert not problem(heard)
    got, _ = wav.read(mix(heard, 2.0, tmp_path / "v.wav"))
    assert np.abs(got - want).max() < 1e-5 and want.any()
    late, _ = wav.read(mix(sounds_of(e.scene, range(32, 60)), 1.0, tmp_path / "w.wav"))  # from the middle of it
    assert np.abs(late - ST.lay_all(np.zeros((RATE, 2), np.float32), e.scene.sounds, 32.0, 24.0)).max() < 1e-5 and late.any()


def test_sounds_never_change_a_simulation():
    from orrunfx.core.simcache import SIM_IGNORED

    assert "sounds" in SIM_IGNORED
