# SPDX-License-Identifier: GPL-3.0-or-later
"""What a story sounds like: places to the sample, speeds, fades, music under speech, levels; and subtitle files."""

from __future__ import annotations

import numpy as np
import pytest

from orrunfx.audio import mixdown as X
from orrunfx.audio import wav
from orrunfx.story import captions, sound
from orrunfx.story import model as M
from orrunfx.story import options as O

R = X.RATE


def mix(e):
    return sound.mix(e.story.story, base=e.story.base)


def tone_at(x, f=None):
    """The loudest pitch of a sound, in Hz."""
    s = np.abs(np.fft.rfft(x[:, 0] * np.hanning(len(x))))
    return np.argmax(s) * R / len(x)


@pytest.mark.parametrize("start", [0.0, 0.5, 1.23456, 2.0])
def test_a_sound_starts_on_its_sample(engine, start):
    e = engine
    e.story_add(seconds=3)
    e.story_sound("click.wav", start=start)
    x = mix(e)
    assert len(x) == 3 * R
    assert abs(int(np.argmax(np.abs(x[:, 0]))) - round(start * R)) <= 1


def test_a_sound_on_a_card_goes_where_the_card_goes(engine):
    e = engine
    e.story_add(seconds=1)
    e.story_add(seconds=1)
    e.story_sound("click.wav", card="card2", start=0.25)
    assert np.argmax(np.abs(mix(e)[:, 0])) == round(1.25 * R)
    e.story_move("card2", 0)
    assert np.argmax(np.abs(mix(e)[:, 0])) == round(0.25 * R)


@pytest.mark.parametrize(("end", "codec"), [("mp4", "h264"), ("webm", "vp9"), ("mov", "h264"), ("mkv", "ffv1")])
def test_sound_in_videos_starts_on_its_sample_too(files, end, codec):
    from orrunfx.render import picture as P

    x = np.zeros(2 * R)
    x[30_000] = 0.9
    wav.write(files / "c.wav", x)
    P.write_video(files / f"c.{end}", (np.zeros((36, 64, 3)) for _ in range(48)), 24, {"video_codec": codec, "video_sound": str(files / "c.wav")})
    for start in (0.0, 0.3, 0.5):
        got = X.read(files / f"c.{end}", start, 1.0)
        assert len(got) == R
        assert abs(int(np.argmax(np.abs(got[:, 0]))) - (30_000 - round(start * R))) <= 1, start


@pytest.mark.parametrize("speed", [0.5, 2.0, 1.3])
def test_speed_with_and_without_the_pitch(engine, speed):
    e = engine
    e.story_add(seconds=6)
    e.story_sound("tone.wav", speed=speed)
    for keep, want in ((True, 440.0), (False, 440.0 * speed)):
        e.story_change("sound1", keep_pitch=keep)
        x = mix(e)
        on = np.flatnonzero(np.abs(x[:, 0]) > 0.05)
        assert on[-1] / R == pytest.approx(2.0 / speed, abs=0.06)
        assert tone_at(x[R // 4 : R // 4 + R // 2]) == pytest.approx(want, rel=0.01)


def test_a_cards_sound_follows_its_speed_changes(engine, files):
    x = np.zeros(2 * R)
    for k in (0.5, 1.0, 1.5):
        x[int(k * R) : int(k * R) + 200] = 0.8
    wav.write(files / "three.wav", x)
    from orrunfx.render import picture as P

    P.write_video(files / "clicks.mkv", (np.zeros((36, 64, 3)) for _ in range(48)), 24, {"video_codec": "ffv1", "video_sound": str(files / "three.wav")})
    e = engine
    for keep in (True, False):
        for settings in ({"hold_start": 0.5}, {"reverse": True}, {"retime": "0:0 0.75:0.75 1.75:0.75 3:2"}, {"retime": "0:0 0.4:0.4 1.2:1.6 1.6:2"}):
            card = e.story_add("clicks.mkv", keep_pitch=keep, **settings)["id"]
            k = M.layout(e.story.story).slots[0].clock
            y = np.abs(mix(e)[:, 0])
            for s in (0.5, 1.0, 1.5):
                t = k.when(s)
                assert t is not None
                near = y[max(0, int((t - 0.03) * R)) : int((t + 0.03) * R)]
                assert near.max() > 0.25, (settings, keep, s)
            e.story_remove(card)


def test_fades_pan_mono_and_volume_over_time(engine, files):
    wav.write(files / "one.wav", np.stack([np.full(2 * R, 0.5), np.full(2 * R, 0.25)], 1))
    e = engine
    e.story_add(seconds=2)
    e.story_sound("one.wav", sound_fade_in=0.5, sound_fade_out=1.0)
    x = mix(e)
    t = np.arange(2 * R) / R
    assert np.allclose(x[:, 0], 0.5 * np.minimum(1, np.minimum(t / 0.5, 2 - t)), atol=1e-4)
    e.story_change("sound1", sound_fade_in=0.0, sound_fade_out=0.0, pan=-0.5)
    assert mix(e)[R] == pytest.approx([0.5, 0.125], abs=1e-4)
    e.story_change("sound1", pan=0.0, mono=True)
    assert mix(e)[R] == pytest.approx([0.375, 0.375], abs=1e-4)
    e.story_change("sound1", mono=False, keys={"volume": "0:0 2:1"})
    assert mix(e)[R] == pytest.approx([0.25, 0.125], abs=2e-3)


def test_repeat_and_length(engine):
    e = engine
    e.story_add(seconds=5)
    e.story_sound("tone.wav", start=1.0, repeat=True)
    x = np.abs(mix(e)[:, 0])
    assert x[: R - 10].max() == 0.0
    assert x[-R // 10 :].max() > 0.3
    e.story_change("sound1", seconds=2.5)
    x = np.abs(mix(e)[:, 0])
    assert x[int(3.6 * R) :].max() == 0.0
    assert x[int(3.3 * R) : int(3.4 * R)].max() > 0.3


def test_music_gives_way_to_speech(engine):
    e = engine
    e.story_add(seconds=6)
    e.story_sound("tone.wav", name="music", repeat=True, gives_way=12.0, volume=0.5)
    alone = np.abs(mix(e)[:, 0]).max()
    e.story_sound("click.wav", name="voice", start=2.0, speech=True, seconds=1.0, volume=0.0001)
    assert np.abs(mix(e)[: R, 0]).max() == pytest.approx(alone, rel=1e-3)  # a voice nobody hears moves nothing
    e.story_change("voice", volume=1.0)
    x = mix(e)[:, 0]
    assert np.abs(x[int(2.003 * R) : int(2.008 * R)]).max() == pytest.approx(alone * 10 ** (-12 / 20), rel=0.05)
    assert np.abs(x[: int(1.8 * R)]).max() == pytest.approx(alone, rel=1e-3)
    assert np.abs(x[int(3.0 * R) :]).max() == pytest.approx(alone, rel=1e-3)


def test_nothing_clips_and_the_level_is_met(engine):
    from orrunfx.audio.voice.loudness import integrated

    e = engine
    e.story_add(seconds=2)
    for _ in range(5):
        e.story_sound("tone.wav")
    assert np.abs(mix(e)).max() <= 1.0
    e.story_set(loudness=-23.0)
    assert integrated(mix(e).T, R) == pytest.approx(-23.0, abs=0.1)


def test_sounds_cross_equally_loud_while_pictures_do(engine):
    e = engine
    e.story_add("v.mkv")
    e.story_add("v.mkv", change="crossfade", change_seconds=0.5)
    x = mix(e)
    assert len(x) == int(3.5 * R)
    s = X.samples(1.5)
    alone = np.abs(x[X.samples(0.5) : X.samples(1.0), 0]).max()
    k = np.arange(X.samples(0.5)) / X.samples(0.5)
    # two takes of one tone: both gains, added with their phase
    phase = 2 * np.pi * 440 * 1.5
    g = np.abs(np.cos(0.5 * np.pi * k) * np.exp(1j * phase) + np.sin(0.5 * np.pi * k))
    peak = np.abs(x[s : s + len(k), 0]).reshape(-1, 240).max(1)
    assert np.allclose(peak, alone * g.reshape(-1, 240).max(1), atol=0.03)


@pytest.mark.parametrize("name", [k for k, o in O.SOUND.items()])
def test_every_setting_of_a_sound_changes_it(engine, files, name):
    rng = np.random.default_rng(0)
    wav.write(files / "noise.wav", rng.normal(0, 0.1, (R, 2)))
    e = engine
    e.story_add(seconds=3)
    e.story_sound("noise.wav", name="n", echo=0.5 if name == "echo_seconds" else 0.0, **({"speed": 1.5} if name == "keep_pitch" else {}))
    e.story_sound("noise.wav", name="other", start=0.2, speech=name != "speech", gives_way=0.0 if name != "speech" else 20.0)
    before = mix(e)
    o = O.SOUND[name]
    value = (not o.default) if o.spec.toggle else {"volume": 0.5, "speed": 1.2, "gives_way": 20.0}.get(name, 0.4 if name != "seconds" else 0.7)
    e.story_change("n", **{name: value})
    assert np.abs(mix(e) - before).max() > 1e-3


def test_bands_do_what_they_say(engine):
    rng = np.random.default_rng(0)
    x = rng.normal(0, 0.05, (4 * R, 2)).astype(np.float32)

    def level(y, lo, hi):
        s = np.abs(np.fft.rfft(y[:, 0])) ** 2
        f = np.fft.rfftfreq(len(y), 1 / R)
        return 10 * np.log10(s[(f > lo) & (f < hi)].mean())

    for kw, band, db in (({"bass": 9.0}, (30, 80), 9), ({"middle": -9.0}, (950, 1050), -9), ({"treble": 9.0}, (12_000, 20_000), 9)):
        y = X.shaped(x, **kw)
        assert level(y, *band) - level(x, *band) == pytest.approx(db, abs=0.7)
    y = X.shaped(np.array(x), echo=0.5, echo_seconds=0.1)
    d = R // 10
    assert np.allclose(y[2 * d : 3 * d], x[2 * d : 3 * d] + 0.5 * x[d : 2 * d] + 0.25 * x[:d], atol=1e-5)
    t = np.arange(R) / R
    s = np.repeat((0.3 * np.sin(2 * np.pi * 440 * t))[:, None], 2, 1).astype(np.float32)
    assert tone_at(X.shaped(s, pitch=12.0)[R // 4 : 3 * R // 4]) == pytest.approx(880, rel=0.01)


# -- what characters say ---------------------------------------------------------------------------------------------
def test_what_is_said_is_written_when_it_is_said(engine, scene):
    e = engine
    e.story_add(str(scene.path), first=0, last=47)
    card = e.story.story.cards[0]
    card["facts"]["said"] = [[12.0, 1.0, "Look up."]]
    rows = lambda: [(round(a, 3), round(b, 3), t) for a, b, t in M.subtitles(e.story.story)]  # noqa: E731
    assert rows() == [(0.5, 1.5, "Look up.")]
    e.story_add(seconds=1, at=0)
    assert rows() == [(1.5, 2.5, "Look up.")]
    e.story_change("card1", first=6, speed=2.0)
    assert rows() == [(1.125, 1.625, "Look up.")]
    e.story_change("card1", speed=1.0, first=0)
    e.story_split("card1", 1.0)
    assert [r[2] for r in rows()] == ["Look up.", "Look up."]
    e.story_subtitle("Regarde.", 1.4, 1.2)
    assert [r[2] for r in rows()] == ["Regarde."]
    e.story_set(subtitles_said=False)
    e.story_remove("subtitle1")
    assert rows() == []


@pytest.mark.parametrize("kind", ["srt", "vtt"])
def test_subtitles_there_and_back(tmp_path, kind):
    rows = [(0.0, 1.5, "One line"), (1.5, 3.25, "Two\n[i]lines[/i] & <more>" if kind == "vtt" else "Two\n[i]lines[/i] & more"), (3725.004, 3726.0, "An hour later — ça va?")]
    assert captions.read(captions.write(tmp_path / f"x.{kind}", rows)) == rows


def test_subtitles_of_others():
    text = "\ufeff1\r\n00:00:01,000 --> 00:00:02,500 X1:10\r\n<font color='red'>Hi</font> <b>there</b>\r\n\r\n2\r\n0:00:03.5 --> 0:00:04.25\r\n{\\an8}Up\r\n"
    assert captions.parse(text) == [(1.0, 2.5, "Hi [b]there[/b]"), (3.5, 4.25, "Up")]
    vtt = "WEBVTT - a file\n\nNOTE hello\n\nintro\n00:01.000 --> 00:02.000 align:start\n<v Mira>Tom &amp; Kim\n"
    assert captions.parse(vtt) == [(1.0, 2.0, "Tom & Kim")]
