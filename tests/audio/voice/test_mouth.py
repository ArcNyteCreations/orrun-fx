# SPDX-License-Identifier: GPL-3.0-or-later
"""Speech worn by another head (audio/voice/mouth.py, FaceTrack.worn): whatever the size of its shapes, its lips open and meet
as the voice's did."""

import numpy as np
import pytest

from orrunfx.audio.voice.lipsync import CONTACT, FaceTrack
from orrunfx.audio.voice.mouth import lift, measure
from orrunfx.character import face as F

NAMES = ("jawOpen", "mouthClose", "mouthFunnel", "mouthLowerDownLeft", "mouthLowerDownRight", "mouthUpperUpLeft", "mouthUpperUpRight",
         "mouthFrownLeft", "browInnerUp")  # fmt: skip


def head(size: float = 1.0, jaw: float = 1.0, lips: float = 1.0):
    """A head of points: two rows of lip, a chin, teeth behind the lips, a brow. Eyes 0.06 m apart, times ``size``."""
    x = np.linspace(-0.02, 0.02, 21)
    row = lambda y, z: np.c_[x, np.full(21, y), np.full(21, z)]  # noqa: E731
    rest = np.concatenate([row(-0.03, -0.060), row(-0.03, -0.061), row(-0.025, -0.09), row(-0.02, -0.059), row(-0.02, -0.062), row(-0.03, 0.02)])
    upper, lower, chin, _, teeth, brow = (slice(21 * i, 21 * i + 21) for i in range(6))
    s = np.zeros((len(NAMES), len(rest), 3))
    for part in (lower, chin, teeth):
        s[0, part, 2] = -0.030 * jaw
    s[1, lower, 2] = 0.030 * jaw
    s[2, upper, 2], s[2, lower, 2] = 0.002, -0.002
    for k, side in ((3, x > -1e-9), (4, x < 1e-9)):
        s[k, lower, 2] = -0.008 * lips * side
        s[k + 2, upper, 2] = 0.008 * lips * side
    s[7, lower, 2] = -0.001
    s[8, brow, 2] = 0.01
    return rest * size, s * size, np.array([[0.03, 0, 0], [-0.03, 0, 0]]) * size


def spoken():
    """A track fitted on the plain head: open, half open, shut with the jaw down (an m), silent."""
    rest, shapes, eyes = head()
    m = measure(NAMES, rest, shapes, eyes)
    w = np.zeros((4, len(NAMES)))
    w[0, [0, 3, 4, 5, 6]] = 0.4, 0.5, 0.5, 0.3, 0.3
    w[1, [0, 2, 7]] = 0.15, 0.4, 0.2
    w[2, [0, 1]] = 0.2, 0.2
    return FaceTrack(NAMES, w, 60.0, m, lift(np.einsum("tn,npc->tpc", w, shapes), m.spots) / 0.06)


def openings(track, rest, shapes, eyes):
    m = measure(NAMES, rest, shapes, eyes)
    up, low = (lift(np.einsum("tn,npc->tpc", track.worn(m).weights, shapes), m.spots) / np.linalg.norm(eyes[0] - eyes[1])).T
    return up - low


@pytest.mark.parametrize("other", [{}, {"size": 0.7}, {"jaw": 1.8}, {"lips": 3.0}, {"lips": 0.3}, {"size": 1.3, "jaw": 1.5, "lips": 2.5}])
def test_the_mouth_opens_and_shuts_as_the_voices_did(other):
    track = spoken()
    wanted = track.lips[:, 0] - track.lips[:, 1]
    assert wanted[0] > 0.2 and abs(wanted[2]) < 1e-9
    assert np.abs(openings(track, *head(**other)) - wanted).max() < CONTACT


def test_bigger_lip_shapes_are_used_less_and_the_rest_of_the_face_is_left():
    track = spoken()
    track.weights[:, 8] = 0.5
    got = track.worn(measure(NAMES, *head(lips=3.0))).weights
    assert got[0, 3] < 0.5 * track.weights[0, 3]
    assert np.allclose(got[:, 8], 0.5)
    assert np.abs(got[3, :8]).max() < 1e-6  # silence stays silent


@pytest.mark.parametrize("other", [{}, {"jaw": 1.8}, {"lips": 0.3}])
def test_lips_meet_although_other_shapes_hold_them_open(other):
    """A quick m or b: the fit still asks for a funnel, which opens the lips, while the voice's own lips have met."""
    track = spoken()
    track.weights[1, 2] = 1.0
    track.lips[1] = -0.01
    got = track.worn(measure(NAMES, *head(**other)))
    assert abs(openings(track, *head(**other))[1]) < CONTACT
    assert got.weights[1, 2] <= 1.0 and got.weights[0, 2] == 0.0  # it gives way, and is never added


def test_lips_are_found_in_front_of_the_teeth():
    rest, shapes, eyes = head()
    spots = measure(NAMES, rest, shapes, eyes).spots
    assert (rest[spots][..., 1] == -0.03).all() and (rest[spots[:, 0], 2] > rest[spots[:, 1], 2]).all()


def test_a_head_without_lip_shapes_only_gets_the_sizes():
    rest, shapes, eyes = head(jaw=1.5)
    m = measure(NAMES[:3], rest, shapes[:3], eyes)
    assert m.lifts is None
    track = spoken()
    assert track.worn(m).weights[0, 0] == pytest.approx(track.weights[0, 0] / 1.5, rel=0.05)


@pytest.mark.parametrize("missing", [(), (1,), (0, 1)])
@pytest.mark.parametrize("blinks", [True, False])
def test_a_face_without_eyeballs_still_opens_its_mouth(tmp_path, missing, blinks):
    """The import saves 0, 0, 0 as the centre of an eyeball it can't find: that is no place to measure from."""
    rest, shapes, eyes = head()
    lids = np.concatenate([eyes + (0, -0.01, 0.002), eyes + (0, -0.01, -0.002)])  # left, right, left, right
    rest = np.concatenate([rest, lids, [[0, 0, 0.1], [0, 0, 0.1 - 1.7]]]) + (0, 0, 1.6)  # a whole person stands on the ground
    n = len(shapes[0])
    moves = np.zeros((len(NAMES) + 2, len(rest), 3), np.float32)
    moves[: len(NAMES), :n] = shapes
    if blinks:
        moves[-2, [n, n + 2], 2] = moves[-1, [n + 1, n + 3], 2] = -0.004
    none = np.zeros(0, np.int32)
    saved = {f"eye{k}": none if k in missing else np.array([n + k]) for k in (0, 1)}
    saved |= {f"centre{k}": np.zeros(3) if k in missing else eyes[k] + (0, 0, 1.6) for k in (0, 1)}
    np.savez(tmp_path / F.FILE, version=F.VERSION, names=np.array([*NAMES, "eyeBlinkLeft", "eyeBlinkRight"]), ids=np.arange(len(rest)), moves=moves,
             rest=rest, points=len(rest), lids0=none, lids1=none, radius0=0.0125, radius1=0.0125, **saved)  # fmt: skip
    got = F.Face(tmp_path / F.FILE).mouth()
    want = measure(NAMES, *head())
    assert got.lifts is not None and np.allclose(got.sizes[: len(NAMES)], want.sizes, rtol=0.06)
    track = spoken()
    assert np.allclose(track.worn(got).weights[:, 0], track.worn(want).weights[:, 0], atol=0.05)
