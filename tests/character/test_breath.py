# SPDX-License-Identifier: GPL-3.0-or-later
"""Breathing (character/breath.py) against what is measured on people, on a made person."""

import numpy as np
import pytest

pytest.importorskip("pxr")

from orrunfx.character import breath as B  # noqa: E402
from orrunfx.character import face as F  # noqa: E402
from orrunfx.character import person as P  # noqa: E402
from orrunfx.character.core.flesh.pose import world_from_spec  # noqa: E402
from orrunfx.core.commands import CommandError, Engine  # noqa: E402
from orrunfx.flesh.setup import triangles  # noqa: E402
from orrunfx.solvers.character import load_character, worn_pose_at  # noqa: E402


@pytest.fixture(scope="module")
def package(tmp_path_factory):
    return P.build("Ann", P.Spec(age=30, sex="female"), tmp_path_factory.mktemp("breath"), look=False)[0]


@pytest.fixture
def ann(package):
    e = Engine()
    e.new_scene()
    e.create_object("character", "Ann", package=package, tier="far", output="mesh")
    return e


def body(e):
    c = e.scene.find("Ann")
    return c, load_character(c)


def curve(e, seconds, rate=30):
    c, ch = body(e)
    tr = B.track(c, B.height(ch))
    t = np.arange(0, seconds, 1 / rate)
    return t, np.array([tr.litres(x)[0] for x in t]), tr


@pytest.mark.parametrize("effort, breaths, litres", [(0.0, (11, 15), (0.3, 0.5)), (0.25, (13, 17), (0.35, 0.65)), (0.75, (33, 43), (1.5, 2.5)), (1.0, (47, 60), (1.7, 3.0))])
def test_rates_and_depths_are_a_persons(ann, effort, breaths, litres):
    ann.character_breathing("Ann", effort=effort)
    _t, v, tr = curve(ann, 60)
    ins = [p for p in tr.parts if p[4] == "in" and p[0] < 60]
    assert breaths[0] <= len(ins) <= breaths[1]
    assert litres[0] <= np.mean([p[3] - p[2] for p in ins]) <= litres[1]
    assert np.abs(np.diff(v)).max() < 0.4  # no jump from frame to frame


def test_the_chest_and_belly_move_as_measured(ann):
    """A quiet breath, sitting (Takashima 2017): breastbone 1.9 to 2.8 mm forward and as much up, belly 4.8 forward; and the skin gains the air."""
    _c, ch = body(ann)
    s, p, f = B.swell_of(ch), np.asarray(ch.body.points, float), triangles(ch)
    d = s.skin @ np.array([0.27, 0.23])
    p = p - [0, 0, s.low + 0.5 * s.long]  # small holes (eyes, mouth) far from the middle would count for much
    vol = lambda x: np.einsum("ij,ij->i", x[f[:, 0]], np.cross(x[f[:, 1]], x[f[:, 2]])).sum() / 6 * 1e3  # noqa: E731
    assert vol(p + d) - vol(p) == pytest.approx(0.5, rel=0.08)
    p = np.asarray(ch.body.points, float)
    u = (p[:, 2] - s.low) / s.long
    front = (np.abs(p[:, 0]) < 0.02) & (p[:, 1] < np.interp(p[:, 2], s.line[:, 2], s.line[:, 1]) - 0.03)
    for (lo, hi), ahead, up in (((0.86, 0.94), 1.9, 1.9), ((0.68, 0.76), 2.8, 2.6), ((0.33, 0.45), 4.8, 0.9)):
        w = front & (u > lo) & (u < hi)
        assert -1e3 * d[w, 1].mean() == pytest.approx(ahead, abs=1.3)
        assert 1e3 * d[w, 2].mean() == pytest.approx(up, abs=0.8)
    hands = s.arms > 0.99
    assert np.abs(d[hands]).max() < 1e-4 and np.abs(d[u < 0]).max() == 0


def test_the_skeleton_breathes_and_resting_hands_stay(ann):
    c, ch = body(ann)
    J = list(ch.skeleton.joints)
    ann.char_rig_key("Ann", 0.0, {"l_lowarm": {"flexion": 60}, "r_lowarm": {"flexion": 60}, "c_spine1": {"flexion": 15}})
    still = world_from_spec(ch, worn_pose_at(c, 0.0))

    def most(joint):
        return max(1e3 * np.linalg.norm(world_from_spec(ch, worn_pose_at(c, t))[J.index(joint), :3, 3] - still[J.index(joint), :3, 3]) for t in np.arange(0, 4, 0.1))

    ann.character_breathing("Ann", effort=0.25)
    assert most("l_uparm") < 3 and most("root") < 1e-6
    ann.character_breathing("Ann", effort=1.0)
    assert 8 < most("l_uparm") < 30 and 5 < most("c_head") < 25 and most("l_talocrural") < 1e-6
    assert most("l_wrist") > 8
    ann.character_breathing("Ann", hands=True)
    assert most("l_wrist") < 0.5 and most("l_uparm") > 8


def test_the_mouth_opens_only_when_winded_and_not_while_talking(ann, tmp_path):
    from orrunfx.audio import wav

    c, ch = body(ann)
    face = F.find(c.package)
    ann.character_breathing("Ann", effort=0.25)
    assert F.moves_at(c, face, ch, 1.0) is None or np.abs(F.moves_at(c, face, ch, 1.0)).max() < 1e-4
    ann.character_breathing("Ann", effort=0.9)
    assert B.face_weights(c, ch, 1.0)["jawOpen"] > 0.1
    assert max(np.abs(B.nostrils(c, ch, face, t)).max() for t in np.arange(0, 2, 0.05)) == pytest.approx(B.WIDEST, rel=0.35)

    # two phrases with a gap to breathe in
    rate = 24000
    x = np.zeros(int(4.0 * rate))
    for a, b in ((0.0, 1.6), (2.1, 4.0)):
        t = np.arange(int(a * rate), int(b * rate))
        x[t] = 0.3 * np.sin(2 * np.pi * 180 * t / rate)
    wav.write(tmp_path / "line.wav", x, rate, 24)
    c.speech = [{"name": "line 1", "sound": str(tmp_path / "line.wav"), "start": 48.0, "volume": 1.0, "text": ""}]
    t, v, tr = curve(ann, 8)
    assert len(tr.speech) == 2 and tr.speech[0][0] == pytest.approx(2.0, abs=0.1)
    for a, b in tr.speech:
        said = (t > a + 0.05) & (t < b - 0.05)
        assert (np.diff(v[said]) <= 1e-9).all()  # they only breathe out while they speak
        assert v[said][0] - v[said][-1] > 0.4
        assert B.face_weights(c, ch, 0.5 * (a + b)) == {}


def test_running_tires_and_rest_calms(ann):
    assert B.needs(0.0) == pytest.approx(0.25) and B.needs(1.3) < 0.45 and 0.7 < B.needs(3.0) < 1.0
    c, _ch = body(ann)
    from orrunfx.anim import keys as K

    ann.character_breathing("Ann", running=True)
    c.channels = {**c.channels, "root.x": [K.make(0, 0.0, "linear"), K.make(60 * 24, 210.0, "linear")], "root.y": [K.make(0, 0.0, "linear")]}
    e = [ann.breathing_at("Ann", f * 24)["effort"] for f in (1, 30, 59, 100, 300)]
    assert e[0] < 0.3 and e[0] < e[1] < e[2] and e[2] > 0.65 and e[2] > e[3] > e[4] and e[4] < 0.3
    ann.character_breathing("Ann", tiring=10)
    assert ann.breathing_at("Ann", 10 * 24)["effort"] > 0.65


def test_holds_sighs_and_bad_values(ann):
    ann.character_breathing("Ann", effort=0.25, holds=[[96, 168, "full"], [240, 288, "empty"]], sighs=[480], uneven=0)
    t, v, _tr = curve(ann, 28, 60)
    held, empty = v[(t > 4.02) & (t < 6.98)], v[(t > 10.02) & (t < 11.98)]
    assert np.ptp(held) < 1e-6 and held[0] > 0.5 and np.ptp(empty) < 1e-6 and empty[0] <= 0
    assert v[(t > 20) & (t < 24)].max() > 1.8 * np.percentile(v[t < 3], 99)
    before = ann.breathing_at("Ann")
    for bad in ({"effort": 2}, {"holds": [[10, 5, "full"]]}, {"holds": [[0, 9, "full"], [5, 12, "full"]]}, {"unkey": ["body"]}, {"depth": "deep"}):
        with pytest.raises(CommandError):
            ann.character_breathing("Ann", **bad)
    assert ann.breathing_at("Ann") == before


def test_it_is_saved_and_moves_the_skin_and_clothes(ann, tmp_path):
    from orrunfx.solvers.character import CharacterSolver

    ann.character_outfit("Ann", ann.list_outfits()["outfits"] and next(iter(ann.list_outfits()["outfits"])))
    ann.character_breathing("Ann", effort=1.0, key=True, frame=0)
    ann.save_scene(str(tmp_path / "s.json"))
    e = Engine()
    e.load_scene(str(tmp_path / "s.json"))
    assert e.breathing_at("Ann") == ann.breathing_at("Ann")
    sol = CharacterSolver()
    sol.build(e.scene, "cpu")
    try:
        skins, shirts = [], []
        for k in range(24):
            sol.advance_to(k / 24)
            skins.append(sol.skin_mesh("Ann")[0].copy())
            shirts.append(np.concatenate(sol.outfit("Ann").points))
    finally:
        sol.close()
    for x in (skins, shirts):
        travel = 1e3 * np.linalg.norm(np.ptp(np.stack(x), axis=0), axis=1)
        assert 10 < np.percentile(travel, 99.5) < 60, travel.max()
