# SPDX-License-Identifier: GPL-3.0-or-later
"""Sewn outfits on people made in the app (cloth/worn.py): cut to their body, fitted once, kept with the scene. The sewing
itself runs in test_worn_sewn.py; here it is stood in for, so these run anywhere."""

import json

import numpy as np
import pytest
from scipy.spatial import ConvexHull, cKDTree

from orrunfx.character import person as P
from orrunfx.cloth import arrange as A
from orrunfx.cloth import worn as W
from orrunfx.cloth.pattern import build_garment
from orrunfx.core.commands import CommandError, Engine
from orrunfx.scene.scene import PoseKey, Scene


@pytest.fixture(scope="module")
def package(tmp_path_factory):
    return P.build("Ann", P.Spec(age=30, sex="female"), tmp_path_factory.mktemp("worn"), look=False)[0]


@pytest.fixture
def engine(package):
    e = Engine()
    e.create_object("character", "Ann", package=package, tier="far", position=[1.0, 0.5, 0.0])
    return e


@pytest.fixture
def sewn(monkeypatch):
    """Stands in for the solver: each stage hands back where its pieces started, 1 cm higher."""
    seen = []

    def run(s, seconds, tell, still_after=None):
        r = s.outfits[0]
        seen.append(s)
        tell(0.5)
        out = {}
        given = W.starts(s)
        for g in s.garments:
            x = given[g.name]["points"] if g.name in given else build_garment(g.panels, g.seams, g.resolution, g.tacks, g.fasteners).positions
            out[g.name] = W._pack(x + [0.0, 0.0, 0.01])
        for h in s.hardware:
            out[h.name] = {"position": list(h.position), "rotation": list(h.rotation)}
        assert r["character"] == "Ann"
        return out, {g.name: 0.001 for g in s.garments}

    monkeypatch.setattr(W, "_run", run)
    return seen


@pytest.fixture
def still(sewn, monkeypatch):
    """Nobody moves: the skin at rest stands in for the simulated flesh too (a minute a time on a processor)."""
    from orrunfx.solvers import character as C

    def frames(c, fps, device, after=1.0):
        assert not c.keys
        x, t = A.rest_body(c)
        return np.zeros(1), x[None].astype(np.float32), t, 0.5

    monkeypatch.setattr(C, "character_frames", frames)
    return sewn


def tunic(e, **more):
    return e.dress("a wool tunic with long sleeves", character="Ann", resolution=0.05, **more)


def test_patterns_are_cut_round_the_person(engine):
    r = tunic(engine)
    assert r["garments"] == ["Ann_outfit_top"] and r["body"] == []
    assert not engine.scene.animated_boxes  # no mannequin inside them
    b = r["outfit"]["body"]
    assert b["height"] == pytest.approx(1.63, abs=0.03) and 0.75 < b["chest"] < 0.95
    g = engine.scene.garments[0]
    x = build_garment(g.panels, g.seams, g.resolution).positions
    skin, _ = A.rest_body(engine.scene.characters[0])
    assert np.abs(x[:, 0].mean() - 1.0) < 0.05
    assert cKDTree(skin).query(x)[0].min() > 0.004  # nothing starts on the skin
    assert {"source": "character", "target": "cloth", "mode": "one_way"} in engine.scene.coupling
    assert [w["state"] for w in engine.list_worn()] == ["new"]


def test_a_second_outfit_replaces_the_first(engine):
    tunic(engine)
    engine.dress("a cotton skirt and a cape", character="Ann", name="evening", resolution=0.05)
    assert [r["name"] for r in engine.scene.outfits] == ["evening"]
    assert {g.name for g in engine.scene.garments} == {"evening_skirt", "evening_cape"}
    assert {a.target for a in engine.scene.attachments} == {"Ann"}
    engine.undo()
    assert [g.name for g in engine.scene.garments] == ["Ann_outfit_top"]


def test_waistband_goes_to_the_waist(engine):
    engine.dress("a cotton skirt", character="Ann", resolution=0.05)
    goal = np.array([a.slide_to for a in engine.scene.attachments]) + engine.scene.characters[0].position
    skin, _ = A.rest_body(engine.scene.characters[0])
    d = cKDTree(skin).query(goal)[0]
    assert len(goal) > 10 and d.max() < 0.03 and np.ptp(goal[:, 2]) < 0.035  # (a flared skirt dips a little)


@pytest.mark.slow
def test_fitting_keeps_the_drape_and_follows_the_pose(engine, sewn, monkeypatch):
    monkeypatch.setattr(W, "MOVE", 0.25)
    monkeypatch.setattr(W, "MEET", 0.1)
    tunic(engine)
    engine.set_param("Ann", "keys", [PoseKey(0.0, {"l_uparm": (0.0, 40.0, 0.0)}), PoseKey(1.0, {})])
    with pytest.raises(W.NotFitted):
        W.starts(engine.scene)
    r = engine.fit_outfit("Ann")
    assert r["status"] == "done" and r["posed"] and len(sewn) == 2
    assert engine.list_worn()[0]["state"] == "fitted"
    # the second stage ends on the skin the shot starts with, given way for the cloth as in the shot
    from orrunfx.solvers.character import character_frames
    from orrunfx.solvers.skin_folds import parted, room_for

    c, (_, frames, _, _) = engine.scene.characters[0], sewn[1].body_frames["Ann"]
    _, shot, tris, _ = character_frames(c, 24.0, "cpu")
    shot = parted(shot[:1], tris, W.resting(c, 24.0, "cpu"), room_for(engine.scene.garments))[0][0] - c.position
    assert np.linalg.norm(frames[-1] - shot, axis=1).max() < 1e-3 and np.abs(frames[0] - shot).max() > 0.05
    # another first pose: only the move is done again
    engine.set_param("Ann", "keys", [PoseKey(0.0, {"l_uparm": (0.0, 20.0, 0.0)}), PoseKey(1.0, {})])
    assert engine.list_worn()[0]["state"] == "pose"
    engine.fit_outfit("Ann_outfit")
    assert len(sewn) == 3
    # a changed pattern: sewn anew
    engine.set_panel("Ann_outfit_top", "front", material="silk")
    assert engine.list_worn()[0]["state"] == "new"
    engine.fit_outfit("Ann")
    assert len(sewn) == 5


def test_moving_the_person_keeps_the_fit(engine, still):
    tunic(engine)
    engine.fit_outfit("Ann")
    a = W.starts(engine.scene)["Ann_outfit_top"]["points"]
    engine.set_param("Ann", "position", [3.0, 0.5, 0.0])
    assert engine.list_worn()[0]["state"] == "fitted"
    b = W.starts(engine.scene)["Ann_outfit_top"]["points"]
    assert np.allclose(b - a, [2.0, 0.0, 0.0], atol=1e-5)


def test_what_is_worn_over_the_skin_can_be_read(engine, still):
    tunic(engine)
    assert W.worn(engine.scene, "Ann") is None
    engine.fit_outfit("Ann")
    x, t, names = W.worn(engine.scene, "Ann")
    assert names == ["Ann_outfit_top"] and t.max() < len(x) and abs(x[:, 0].mean()) < 0.05


def test_saved_and_opened_again(engine, still, tmp_path):
    tunic(engine)
    engine.fit_outfit("Ann")
    engine.save_scene(str(tmp_path / "a.orrun"))
    s = Scene.load(tmp_path / "a.orrun")
    assert W.state(s, s.outfits[0]) == "fitted"
    assert np.allclose(W.starts(s)["Ann_outfit_top"]["points"], W.starts(engine.scene)["Ann_outfit_top"]["points"])


def test_cancelled_fitting_changes_nothing(engine, still, monkeypatch):
    tunic(engine)

    def run(s, seconds, tell, still_after=None):
        engine.cancel_fit()
        if tell(0.1):
            raise W.Stopped
        raise AssertionError("went on")

    monkeypatch.setattr(W, "_run", run)
    steps = len(engine.get_history()["undo"])
    assert engine.fit_outfit("Ann")["status"] == "cancelled"
    assert engine.list_worn()[0]["state"] == "new" and len(engine.get_history()["undo"]) == steps


def test_a_stop_pressed_before_the_fitting_starts_counts(engine, still):
    tunic(engine)
    engine.cancel_fit()
    assert engine.fit_outfit("Ann")["status"] == "cancelled"
    assert engine.fit_outfit("Ann")["status"] == "done"  # and only for that one


def test_a_piece_taken_away_stays_away_in_an_outfit_file(engine, tmp_path):
    engine.dress("a wool tunic, a cape", character="Ann")
    cape = next(g.name for g in engine.scene.garments if "cape" in g.name)
    engine.delete_object(cape)
    assert cape not in engine.list_worn()[0]["pieces"]
    engine.save_outfit("Ann", str(tmp_path / "a.outfit.json"))
    engine.take_off_outfit("Ann")
    engine.load_outfit(str(tmp_path / "a.outfit.json"), "Ann")
    assert [g.name for g in engine.scene.garments] == ["Ann_outfit_top"]
    assert engine.list_worn()[0]["pieces"] == ["Ann_outfit_top"] and not any(cape in (a.object, a.target) for a in engine.scene.attachments)


def test_a_changed_body_gets_its_clothes_cut_again(engine, monkeypatch, tmp_path):
    from orrunfx.character import dressing
    from orrunfx.character import person as P

    tunic(engine)
    before = [p.outline for p in engine.scene.garments[0].panels]
    monkeypatch.setattr(dressing, "characters_dir", lambda: tmp_path)
    got = engine.change_person("Ann", age=9, look=False)
    assert P.spec_of(got["package"]).age == 9
    g = engine.scene.garments[0]
    assert max(v for _u, v in g.panels[0].outline) < 0.95 * max(v for _u, v in before[0])
    assert engine.list_worn()[0]["state"] == "new"
    engine.undo()  # one step: the body and the clothes
    assert [p.outline for p in engine.scene.garments[0].panels] == before


def test_removing_the_person_or_the_pieces(engine):
    tunic(engine)
    engine.take_off_outfit("Ann")
    assert not engine.scene.garments and not engine.scene.outfits
    engine.undo()
    assert engine.scene.garments and engine.scene.outfits
    engine.delete_object("Ann")
    assert not engine.scene.outfits
    with pytest.raises(CommandError, match="no sewn outfit"):
        engine.fit_outfit("Ann")


def test_damaged_records_are_refused(engine, still, tmp_path):
    tunic(engine)
    engine.fit_outfit("Ann")
    engine.save_scene(str(tmp_path / "a.orrun"))
    d = json.loads((tmp_path / "a.orrun").read_text())
    d["outfits"][0]["fit"]["start"]["Ann_outfit_top"]["points"] = "not a shape"
    (tmp_path / "b.orrun").write_text(json.dumps(d))
    with pytest.raises(CommandError, match="fit it again"):
        Engine().load_scene(str(tmp_path / "b.orrun"))


# -- guides ---------------------------------------------------------------------------------------------------------
def test_people_offer_guides_at_rest(engine):
    names = [p["name"] for p in engine.arrangement_points()["points"]]
    assert {"torso_front_chest", "arm_l_outer_upper", "leg_r_front_lower"} <= set(names)


def test_own_guide_between_two_joints(engine):
    joints = engine.list_body_guides("Ann")["joints"]
    assert "l_lowarm" in joints and "l_wrist" in joints
    made = engine.add_body_guide("Bracer", "Ann", "l_lowarm", "l_wrist", 0.05, points=6)
    assert len(made["places"]) == 12
    pts = {p["name"]: p for p in engine.arrangement_points()["points"]}
    J = A.rest_joints(engine.scene.characters[0])
    axis = J["l_lowarm"] - J["l_wrist"]
    for n in made["places"]:
        p = pts[n]
        assert abs(np.dot(p["normal"], axis)) < 1e-4
        assert np.linalg.norm(np.cross(np.array(p["position"]) - J["l_wrist"], axis)) / np.linalg.norm(axis) == pytest.approx(0.08, abs=1e-3)
    engine.create_object("garment", "bracer", panels=[{"name": "p", "outline": [[0, 0], [0.2, 0], [0.2, 0.15], [0, 0.15]]}])
    engine.arrange_panel("bracer", "p", "Bracer_start_1")
    assert engine.scene.outfits[0]["pieces"] == ["bracer"]  # put on a person, so it is fitted with what they wear
    engine.remove_body_guide("Bracer")
    assert engine.list_body_guides()["guides"] == []
    with pytest.raises(CommandError, match="no joint"):
        engine.add_body_guide("X", "Ann", "tail", "l_wrist", 0.05)


def test_a_garments_finish_is_drawn_only_and_undone(engine):
    r = tunic(engine)
    g = r["garments"][0] if isinstance(r.get("garments"), list) else engine.scene.garments[0].name
    got = engine.set_cloth_finish(g, thickness=0.004, offset=1.0, rim=False, subdivisions=1, stitches=False)
    assert got == {"garment": g, "solidify": True, "thickness": 0.004, "offset": 1.0, "rim": False, "subdivisions": 1, "stitches": False}
    assert engine.undo()["resimulate"] is False  # the frames stay
    assert engine.scene.garments[0].solid_thickness == 0.0 and engine.scene.garments[0].subdivisions == 2
    assert engine.undo()["resimulate"] is True and not engine.scene.outfits  # the outfit itself
    engine.redo()
    n = len(engine.get_history()["undo"])
    engine.set_cloth_finish(g, solidify=True)
    assert len(engine.get_history()["undo"]) == n  # nothing changed
    for bad in ({"thickness": -1.0}, {"offset": 2}, {"subdivisions": 1.5}, {"subdivisions": 9}, {"rim": 1}):
        with pytest.raises(CommandError):
            engine.set_cloth_finish(g, **bad)
    with pytest.raises(CommandError, match="no garment"):
        engine.set_cloth_finish("nobody")


def test_layers_go_on_one_at_a_time(engine, still):
    engine.dress("a linen shirt, wool trousers, a leather belt with a brass buckle and a wool cape", character="Ann", resolution=0.05)
    r = engine.scene.outfits[0]
    steps = W.dressing(engine.scene, r)
    assert steps[-1] == set(r["pieces"]) and [len(b - a) for a, b in zip([set(), *steps], steps)][:2] == [1, 1]
    assert [next(iter(b - a)).split("_")[-1] for a, b in zip([set(), *steps], steps)][:2] == ["pants", "top"]  # from the skin out
    belt = next(s for s in steps if "Ann_outfit_belt" in s)
    assert {h.name for h in engine.scene.hardware} <= belt  # the buckle goes on with its belt
    with pytest.raises(W.NotFitted):
        W.starts(engine.scene)  # several layers are not sewn in the shot
    engine.fit_outfit("Ann")
    assert [{g.name for g in s.garments} for s in still] == [{n for n in s if not n.endswith("buckle")} for s in steps]
    for s, before in zip(still[1:], steps, strict=False):  # what is on already starts as it hung
        assert set(W.starts(s)) == before
    assert W.state(engine.scene, r) == "fitted" and set(r["fit"]["rest"]) == set(r["pieces"])


def test_a_belt_closes_round_the_padded_coat_that_is_on(engine, still, tmp_path):
    engine.dress("a quilted canvas gambeson and a leather belt with a brass buckle", character="Ann", resolution=0.05)
    s, r = engine.scene, engine.scene.outfits[0]
    belt = next(g for g in s.garments if g.name.endswith("_belt"))
    cut, band = belt.shrink_weft, belt.panels[0]
    engine.fit_outfit("Ann")  # the coat stays as wide as it was laid out: more than the belt was cut for
    top = next(g for g in s.garments if g.name.endswith("_top"))
    gm, x = build_garment(top.panels, top.seams, top.resolution, top.tacks, top.fasteners), W._points(r["fit"]["rest"][top.name])
    trunk = np.array([not p.name.startswith(("sleeve", "cuff")) for p in top.panels])[gm.vertex_panel]
    q = x[trunk & (abs(x[:, 2] - band.position[2] - 0.02) < 0.03), :2]
    h = q[ConvexHull(q).vertices]
    clothes = np.linalg.norm(np.roll(h, -1, 0) - h, axis=1).sum()
    once = (band.holes[0][0] - band.outline[0][0]) * belt.shrink_weft  # up to the hole the prong goes through
    assert belt.shrink_weft > cut and once == pytest.approx(clothes, abs=0.03)
    assert W.state(s, r) == "fitted"
    engine.save_outfit("Ann", str(tmp_path / "a.outfit.json"))  # somebody else's belt closes round their own clothes
    assert "shrink_weft" not in json.loads((tmp_path / "a.outfit.json").read_text())["settings"].get("belt", {})
    engine.undo()
    assert next(g for g in engine.scene.garments if g.name.endswith("_belt")).shrink_weft == cut


def test_a_belt_pulls_loose_cloth_in(engine, still):
    """Let out to where a loose tabard hung, the knight's belt slid down over his hips."""
    engine.dress("a linen shirt and a leather belt with a brass buckle", character="Ann", resolution=0.05)
    cut = next(g for g in engine.scene.garments if g.name.endswith("_belt")).shrink_weft
    engine.fit_outfit("Ann")
    assert next(g for g in engine.scene.garments if g.name.endswith("_belt")).shrink_weft == cut


def test_a_shot_starts_on_the_body_its_fit_ended_on(engine, still):
    """What the cloth pressed in is kept, turned and moved with the person, and given back over the shot's first half second."""
    tunic(engine)
    engine.fit_outfit("Ann")
    engine.set_param("Ann", "keys", [PoseKey(0.0, {"l_uparm": (0.0, 40.0, 0.0)})])
    c, r = engine.scene.characters[0], engine.scene.outfits[0]
    r["fit"]["pose"] = W.first_pose(c)
    rest, faces = W.at_rest(c)
    skin, base = W.gloved_body(rest, faces, rest)
    used, new = np.unique(base[40:], return_inverse=True)  # the fit left 40 triangles out
    now = skin[used].copy()
    now[100:300] += [0.0, 0.0002, 0.0]  # (further, and the pushed skin folds over: those triangles are left out)
    r["fit"]["flesh"] = W._flesh(skin, base, used, now, new.reshape(-1, 3))
    W.check_outfits(engine.scene)
    times, frames = np.arange(25) / 24.0, np.repeat(skin[None], 25, 0)
    out, tris, soft = W.body_start(engine.scene, r, c, times, skin, frames, base, np.zeros(len(skin), bool))
    assert np.abs(out[0][used] - now).max() < 1e-6 and np.abs(out[-1] - skin).max() < 1e-9
    assert len(tris) == len(base) - 40 and set(np.flatnonzero(soft)) == set(used[100:300])
    assert np.abs(np.diff(out, axis=0)).max() < 0.002  # no jump on the way
    r["fit"]["flesh"]["by"] = "AAAA"
    with pytest.raises(ValueError, match="damaged"):
        W.check_outfits(engine.scene)


def test_a_buckle_is_kept_where_it_hung():
    from types import SimpleNamespace as O

    from orrunfx.cloth.pattern import euler_matrix

    turn = [0.0, 0.0, np.sqrt(0.5), np.sqrt(0.5)]  # a quarter turn about z
    cloth = O(hardware_transform=lambda n: np.array([0.1, 0.2, 1.0, *turn]), used={})
    got = W._take(O(solvers={"cloth": cloth}), O(garments=[], straps=[], hardware=[O(name="buckle")], characters=[]))["buckle"]
    assert got["position"] == [0.1, 0.2, 1.0]
    assert np.allclose(euler_matrix(got["rotation"]), [[0, -1, 0], [1, 0, 0], [0, 0, 1]], atol=1e-4)


def test_a_cloak_goes_over_plate_armor_and_a_gambeson_under_it(engine):
    """What goes over is cut clear of the plates and sewn again when they change; what is worn beneath does not meet them."""
    from orrunfx.solvers.skin_folds import folded_over

    engine.character_armor("Ann", armor="shoulder guard")
    engine.dress("a wool cloak", character="Ann", resolution=0.05)
    r = W.record_of(engine.scene, "Ann")
    c = W.person(engine.scene, r)
    assert W.over_armor(engine.scene, r)
    x, t = W.plates(c, W._alone(c, []), [0.0])
    g = engine.scene.garments[0]
    gm = build_garment(g.panels, g.seams, g.resolution, g.tacks, g.fasteners)
    n = len(gm.positions)
    both, tris = np.concatenate([gm.positions, x[0] + c.position]), np.concatenate([np.asarray(gm.triangles), t + n])
    assert len(t) and not folded_over(both, tris, np.arange(len(both)) < n).any()
    was = W.key_of(engine.scene, r)
    engine.character_armor("Ann", armor="knight")
    assert W.key_of(engine.scene, W.record_of(engine.scene, "Ann")) != was
    engine.dress("a quilted canvas gambeson, a wool cloak", character="Ann", resolution=0.05)
    assert not W.over_armor(engine.scene, W.record_of(engine.scene, "Ann"))


def test_what_happens_in_the_shot_does_not_ask_for_a_new_fitting(engine, still):
    tunic(engine)
    engine.create_object("rigid_box", "Crate", position=[3.0, 0.0, 0.5])
    engine.fit_outfit("Ann")
    engine.drag("Ann_outfit_top", "front:0:2", [[0.0, 1.0, 0.0, 0.9], [1.0, 1.2, 0.0, 0.9]])
    engine.attach("Ann_outfit_top", "front:0:4", release=1.0)
    engine.attach("Ann_outfit_top", "back:0:4", target="Crate")
    assert engine.list_worn()[0]["state"] == "fitted"
    still.clear()
    engine.fit_outfit("Ann", again=True)
    assert still and not still[-1].attachments  # none of them is there while it is sewn
    engine.attach("Ann_outfit_top", "front:0:6")  # held all along: that changes how it hangs
    assert engine.list_worn()[0]["state"] == "new"


def test_a_failed_fitting_leaves_no_stopped_simulation(engine, still, monkeypatch):
    tunic(engine)

    class Sim:
        closed = False

        def close(self):
            self.closed = True

    engine.sim = Sim()

    def run(*a, **k):
        raise RuntimeError("too close")

    monkeypatch.setattr(W, "_run", run)
    with pytest.raises(CommandError, match="too close"):
        engine.fit_outfit("Ann")
    assert engine.sim is None


def test_fitting_without_a_vulkan_device_says_so(engine, monkeypatch):
    from orrunfx.solvers import cloth_unified

    monkeypatch.setattr(cloth_unified, "available", lambda: (False, "no Vulkan device for the sims"))
    with pytest.raises(RuntimeError, match="needs the cloth solver: no Vulkan device"):
        W._run(Scene(), 1.0, lambda share: False)


def test_a_name_somebody_else_wears_is_refused(engine, package):
    engine.create_object("character", "Bea", package=package, tier="far", position=[-1.0, 0.0, 0.0])
    tunic(engine, name="guard")
    with pytest.raises(CommandError, match="'guard' is what 'Ann' wears"):
        engine.dress("a wool tunic", character="Bea", name="guard")
    with pytest.raises(CommandError, match="'guard' is what 'Ann' wears"):
        engine.dress("a wool tunic", name="guard")
    assert [r["character"] for r in engine.scene.outfits] == ["Ann"]


def test_an_outfit_file_keeps_settings_and_a_moved_zipper(engine, tmp_path):
    top = {"kind": "top", "name": "jacket", "opening": "front", "closure": "zipper"}
    engine.dress(outfit={"name": "o", "resolution": 0.05, "pieces": [top, {"kind": "skirt"}]}, character="Ann")
    jacket = next(g for g in engine.scene.garments if g.name == "o_jacket")
    was = jacket.closures[0]["a_edge"]
    p = next(q for q in jacket.panels if q.name == jacket.closures[0]["a"])
    engine.insert_pattern_point("o_jacket", p.name, 0, 0.5)
    engine.set_closure("o_jacket", opens=[1.0, 2.0])
    skirt = next(g for g in engine.scene.garments if g.name == "o_skirt")
    skirt.resolution, skirt.tear = 0.04, 1.0
    engine.save_outfit("Ann", str(tmp_path / "a.outfit.json"))
    engine.take_off_outfit("Ann")
    assert not engine.scene.snaps
    engine.load_outfit(str(tmp_path / "a.outfit.json"), "Ann")
    jacket, skirt = (next(g for g in engine.scene.garments if g.name.endswith(n)) for n in ("_jacket", "_skirt"))
    assert (skirt.resolution, skirt.tear) == (0.04, 1.0)
    c = jacket.closures[0]
    assert c["a_edge"] == was + 1 and c["opens"] == [1.0, 2.0]
    assert set(c["snaps"]) == {n.name for n in engine.scene.snaps}


def test_names_and_bindings_reach_every_kind_of_piece(engine):
    pieces = [{"kind": "skirt", "name": "petticoat", "hem": "ragged"}, {"kind": "pants", "name": "hose", "binding": "leather"}]
    for piece in pieces:
        engine.dress(outfit={"name": "o", "resolution": 0.05, "pieces": [piece]}, character="Ann")
        g = engine.scene.garments[0]
        assert g.name == f"o_{piece['name']}" and bool(g.bindings) == ("binding" in piece)
    with pytest.raises(CommandError, match="belt takes no name"):
        engine.dress(outfit={"name": "o", "pieces": [{"kind": "belt", "name": "sash"}]}, character="Ann")


def test_a_fit_is_kept_when_the_project_folder_moves():
    from orrunfx.core.commands import Engine
    from orrunfx.scene.scene import Character

    e = Engine()
    r = {"name": "o", "character": "Ann", "at": [0.0, 0.0, 0.0], "spec": {}, "pieces": [], "fit": {}}
    keys = []
    for at in ("/film/people/ann_v001/ann.usda", "D:\\work\\people\\ann_v001\\ann.usda", "/film/people/ann_v002/ann.usda"):
        e.scene.characters = [Character("Ann", package=at)]
        keys.append(W.key_of(e.scene, r))
    assert keys[0] == keys[1] != keys[2]


@pytest.mark.parametrize("second", [0.002, 0.09])
def test_a_piece_whose_seam_is_left_open_is_sewn_once_more(engine, still, monkeypatch, second):
    """A cuff that catches on something leaves its seam open: sewn again, slower, and the better of the two is kept."""
    tunic(engine)
    run, tries, said = W._run, [], []
    opened = iter([0.055, second])

    def caught(s, seconds, tell, still_after=None):
        shapes, _ = run(s, seconds, tell, still_after)
        tries.append((s.garments[0].sew_time, shapes, gap := next(opened)))
        shapes[s.garments[0].name] = {**shapes[s.garments[0].name], "try": len(tries)}
        return shapes, {g.name: gap for g in s.garments}

    monkeypatch.setattr(W, "_run", caught)
    was = engine.scene.garments[0].sew_time
    done = W.fit(engine.scene, engine.scene.outfits[0], lambda share, words: said.append(words))
    assert [t[0] for t in tries] == pytest.approx([was, 1.5 * was]) and engine.scene.garments[0].sew_time == was
    assert done["rest"]["Ann_outfit_top"]["try"] == (2 if second < 0.055 else 1) and done["gaps"]["Ann_outfit_top"] == min(0.055, second)
    assert any("again" in w for w in said)


def test_a_layer_sewn_once_more_still_starts_from_the_layers_under_it(engine, still):
    """Slowed down after the outfit was marked as sewn, it counted as another outfit, and the fitting stopped with an error."""
    engine.dress("a linen shirt and trousers", character="Ann")
    r = engine.scene.outfits[0]
    under, both = W.dressing(engine.scene, r)[:2]
    (first,) = (g for g in engine.scene.garments if g.name in under)
    on = {first.name: W._pack(build_garment(first.panels, first.seams, first.resolution, first.tacks, first.fasteners).positions)}
    s = W._stage(engine.scene, r, None, on, both, slower=1.5)
    assert set(W.starts(s)) == {first.name}
    was = {g.name: g.sew_time for g in engine.scene.garments}
    assert {g.name: g.sew_time / was[g.name] for g in s.garments} == pytest.approx({n: 1.0 if n in under else 1.5 for n in both})
