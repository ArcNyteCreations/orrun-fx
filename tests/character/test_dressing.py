# SPDX-License-Identifier: GPL-3.0-or-later
"""Ready outfits, hairstyles, beards and ages (docs/plans/outfits-hair-ages.md). Bodies are checked by numbers; no pictures."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial import cKDTree

from orrunfx.character import ages
from orrunfx.character import hairdo as H
from orrunfx.character import person as P
from orrunfx.character import wardrobe as WD
from orrunfx.character.outfits import OUTFITS
from orrunfx.core.character_view import vertex_normals
from orrunfx.core.commands import CommandError, Engine


@pytest.fixture(scope="module")
def people(tmp_path_factory):
    out = tmp_path_factory.mktemp("dressing")
    return {n: P.build(n, P.Spec(age=a, sex=s), out, look=False)[0] for n, a, s in (("Kid", 9, "female"), ("Man", 40, "male"))}


@pytest.fixture
def scene(people):
    e = Engine()
    for n, package in people.items():
        e.create_object("character", n, package=package, tier="far", output="mesh")
    return e


def _who(e, name):
    return next(c for c in e.scene.characters if c.name == name)


# -- ages -----------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("sex", ["female", "male"])
@pytest.mark.parametrize("age", [2.5, 6.5, 10.5, 14.5, 20])
def test_heights_and_heads_are_the_published_ones(age, sex):
    x = P.shape(P.Spec(age=age, sex=sex))
    assert np.ptp(x[:, 2]) == pytest.approx(ages.height(age, sex), rel=0.01)
    if age < 18:
        row = min(ages.HEADS, key=lambda r: abs(r[0] - age))
        assert ages.shape_heads(x) == pytest.approx(row[1], abs=0.35)


def test_known_heights():
    """CDC 2000 stature-for-age, 50th centile at 10 years: girls 138 cm, boys 139 cm."""
    assert ages.height(10, "female") == pytest.approx(1.38, abs=0.01)
    assert ages.height(10, "male") == pytest.approx(1.39, abs=0.01)
    assert ages.height(80, "female") < ages.height(30, "female")


def test_older_packages_keep_their_body(people, tmp_path):
    spec = json.loads((Path(people["Kid"]).parent / "person.json").read_text())
    del spec["growth"]
    (tmp_path / "person.json").write_text(json.dumps(spec))
    old = P.spec_of(tmp_path / "x.usda")
    assert old.growth == 1
    body = P.part_points("body")
    was, now = P.artists_shape(old.age, old.sex)[body], P.shape(old)[body]
    assert np.allclose(now - now.min(0), was - was.min(0), atol=1e-6)  # the same body, stood on the floor


# -- outfits --------------------------------------------------------------------------------------------------------
def _turn(ch, world, joint, axis, degrees):
    from scipy.spatial.transform import Rotation

    r = Rotation.from_rotvec(np.radians(degrees) * np.asarray(axis, float)).as_matrix()
    names, parents = list(ch.skeleton.joints), list(ch.skeleton.parents)
    below = {names.index(joint)}
    for i, p in enumerate(parents):
        if p in below:
            below.add(i)
    w = world.copy()
    o = world[names.index(joint), :3, 3]
    for i in below:
        w[i, :3, :3], w[i, :3, 3] = r @ w[i, :3, :3], r @ (w[i, :3, 3] - o) + o
    return w


def _poses(ch):
    b = np.asarray(ch.skeleton.bind, float)
    x, y = (1, 0, 0), (0, 1, 0)
    stride = _turn(ch, _turn(ch, _turn(ch, b, "l_upleg", x, -30), "r_upleg", x, 18), "r_lowleg", x, 30)
    sit, arms = b, _turn(ch, _turn(ch, b, "l_uparm", y, -70), "r_uparm", y, 70)
    for s in "lr":
        sit = _turn(ch, _turn(ch, sit, f"{s}_upleg", x, -85), f"{s}_lowleg", x, 85)
    return {"rest": b, "stride": stride, "sit": sit, "arms up": arms}


@pytest.mark.parametrize("who", ["Kid", "Man"])
def test_every_outfit_fits_and_moves(people, who):
    """No cloth inside skin that is drawn: at rest none to speak of, posed under half a percent."""
    from orrunfx.character.core.package import read_character

    package = people[who]
    ch = read_character(package)
    b = WD.body_of(package)
    bind = np.linalg.inv(np.asarray(ch.skeleton.bind, float))
    posed = {}
    for n, w in _poses(ch).items():
        m = (w @ bind)[:, :3]
        s = np.einsum("nj,jab,nb->na", b.W, m, np.c_[b.skin, np.ones(len(b.skin))], optimize=True)
        posed[n] = w, s, vertex_normals(s, b.tris).astype(float)
    # the ones with the most to go wrong; the others are cut by the same makers
    for name in ("t-shirt and jeans", "winter coat", "village dress", "traveller", "jumper and skirt"):
        g = WD.make(package, {"outfit": name})
        covered = np.zeros(len(b.skin), bool)
        for p in g.settings["pieces"].values():
            on = WD._covers(b, p)
            covered |= on if on is not None else False
        shown = ~WD._deep(b, covered)
        for pose, (w, s, normal) in posed.items():
            tree, inside, count = cKDTree(s[shown]), 0, 0
            for piece, x in zip(g.pieces, g.pose(w, (0, 0, 0)).points, strict=True):
                assert np.isfinite(x).all()
                used = np.unique(piece.tris)
                q = x[used[used < piece.outer]].astype(float)  # (a hem's folded-in edge lies on the skin)
                far, i = tree.query(q)
                up = np.einsum("ij,ij->i", q - s[shown][i], normal[shown][i])
                beside = np.sqrt(np.maximum(far**2 - up**2, 0.0))
                inside += int(((up < -1e-3) & (up > -0.06) & (beside < 8e-3)).sum())
                count += len(q)
            assert inside / count < (1e-3 if pose == "rest" else 5e-3), (name, pose)


def test_every_outfit_reads():
    for name in OUTFITS:
        s = WD.settings_of({"outfit": name})
        assert s["pieces"] and all(len(p["colour"]) == 3 for p in s["pieces"].values())


def test_choices(scene):
    got = scene.character_outfit("Kid", "winter coat", colours={"coat": "red"}, fabrics={"coat": "canvas"}, without=["scarf"])
    assert "scarf" not in got["pieces"]
    assert got["pieces"]["coat"] == {**got["pieces"]["coat skirt"], "kind": "top"}  # a coat's skirts go with it
    scene.character_outfit("Kid", colours={"coat": [0.1, 0.2, 0.3]})
    c = _who(scene, "Kid")
    assert c.outfit["without"] == ["scarf"] and c.outfit["fabrics"] == {"coat": "canvas"}
    scene.undo()
    assert _who(scene, "Kid").outfit["colours"] == {"coat": "red"}
    for bad in ({"outfit": "toga"}, {"colours": {"hat": "red"}}, {"colours": {"coat": "reddish"}}, {"fabrics": {"coat": "tin"}},
                {"pieces": {"coat": {"sleeve": 9}}}, {"fit": "huge"}):  # fmt: skip
        with pytest.raises(CommandError):
            scene.character_outfit("Kid", **bad)
    scene.character_outfit("Kid", "none")
    assert _who(scene, "Kid").outfit == {}


def test_the_body_under_18_keeps_its_base_layer(scene, people):
    """Whatever is worn or taken off, the package is the same one, and its skin under the base layer isn't there."""
    before = Path(people["Kid"]).stat().st_mtime_ns
    for o in ("summer dress", "none"):
        scene.character_outfit("Kid", o)
        assert P.spec_of(_who(scene, "Kid").package).base_layer
    assert Path(people["Kid"]).stat().st_mtime_ns == before
    with pytest.raises(CommandError):
        scene.new_person("Teen", age="teenager", base_layer=False)


def test_drawn_with_the_scene_and_saved(scene, tmp_path):
    from orrunfx.core.snapshot import snapshot

    whole = snapshot_triangles(scene)
    scene.character_outfit("Man", "shirt and trousers", colours={"top": "sky"})
    scene.step(1)
    s = snapshot(scene)
    top = s.cloth["Man.top"]
    assert top["kind"] == "outfit" and top["of"] == "Man" and top["colours"][""] == s.cloth["Man.top"]["colours"][""]
    assert len(s.characters["Man"]["mesh"]["triangles"]) < whole  # what is under the clothes isn't drawn
    f = tmp_path / "a.orrun"
    scene.save_scene(str(f))
    e = Engine()
    e.load_scene(str(f))
    assert _who(e, "Man").outfit == _who(scene, "Man").outfit


def snapshot_triangles(e) -> int:
    from orrunfx.core.snapshot import snapshot

    e.step(1)
    return len(snapshot(e).characters["Man"]["mesh"]["triangles"])


# -- hair -----------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("style", list(H.STYLES))
def test_styles_stay_out_of_the_head_and_off_the_eyes(people, style):
    from orrunfx.hair.field import MeshSurface

    h = H.grow(people["Kid"], {"style": style, "count": 2000})
    head = MeshSurface(*h.surface)
    x = h.guides
    near = x[..., 2] > h.surface[0][:, 2].min() + 0.02  # (past the neck there is no head to be in)
    deep, _n, _on = head.query(x[near])
    assert (deep > -2e-3).all()
    m = H.marks_of(P.shape(P.spec_of(people["Kid"])))
    before = (np.abs(x[..., 0]) < 1.4 * m.half) & (np.abs(x[..., 2] - m.eye[2]) < 0.4 * m.half) & (x[..., 1] < m.eye[1])
    assert before.any(1).mean() < 0.02


def test_long_hair_stays_off_the_shoulders_when_the_head_turns(people):
    from orrunfx.character.core.package import read_character

    package = people["Man"]
    ch = read_character(package)
    b = WD.body_of(package)
    names = list(ch.skeleton.joints)
    bind = np.asarray(ch.skeleton.bind, float)
    w = _turn(ch, bind, "c_head", (0, 0, 1), 60)
    skin = np.asarray(ch.body.points, float)
    h = H.grow(package, {"style": "long straight", "count": 2000})
    mover = H.Mover(h, bind[names.index("c_head")], 24.0, (0, 0, -9.81))
    mover.start(w[names.index("c_head")])
    got = mover.pose(w[names.index("c_head")], skin, skin, np.zeros(3), [(b.skin, b.skin_normal)])
    x = (h.guides + got.guides) @ got.head[:3, :3].T + got.head[:3, 3]
    q = x[x[..., 2] < b.joints["c_neck"][2] - 0.02]
    far, i = cKDTree(b.skin).query(q)
    up = np.einsum("ij,ij->i", q - b.skin[i], b.skin_normal[i])
    assert len(q) > 500 and (up[far < 0.05] < -2e-3).mean() < 0.02


def test_beards(people, scene):
    h = H.grow(people["Man"], {"beard": "full"})
    m = H.marks_of(P.shape(P.spec_of(people["Man"])))
    root = h.face[h.beard_from :, 0]
    assert len(root) > 5000 and not h.has_hair
    assert (root[:, 2] < m.ear[2] + 0.15 * m.tall).all() and (root[:, 1] < m.ear[1] + 0.05 * m.tall).all()
    kid = H.grow(people["Kid"], {"beard": "full"})  # whatever a file says
    assert kid.beard_from == len(kid.face)
    with pytest.raises(CommandError, match="beards are for"):
        scene.character_facial_hair("Kid", beard="full")
    scene.character_facial_hair("Man", beard="goatee", brows="bushy", colour="red")
    scene.character_hair("Man", "side part")
    hair = _who(scene, "Man").hairstyle
    assert (hair["beard"], hair["brows"], hair["style"]) == ("goatee", "bushy", "side part")
    assert (hair["melanin"], hair["redness"]) == H.COLOURS["red"]
    scene.character_hair("Man", "none")
    assert "style" not in _who(scene, "Man").hairstyle and _who(scene, "Man").hairstyle["beard"] == "goatee"


def test_growing_up_keeps_the_rest(scene, monkeypatch, tmp_path):
    from orrunfx.character import dressing

    monkeypatch.setattr(dressing, "characters_dir", lambda: tmp_path)
    scene.character_outfit("Kid", "tracksuit")
    scene.character_hair("Kid", "bob")
    before = _who(scene, "Kid").package
    got = scene.change_person("Kid", age="elder", look=False)
    c = _who(scene, "Kid")
    assert got["age"] == 80 and c.package != before and c.outfit == {"outfit": "tracksuit"} and c.hairstyle["style"] == "bob"
    assert WD.make(c.package, c.outfit) is not None
    scene.undo()
    assert _who(scene, "Kid").package == before


def test_clothes_come_along_in_a_live_pose(people):
    """What the Pose tool and the playblast draw is what the cooked frame draws."""
    from orrunfx.solvers.character import live_outfit, pose_at

    e = Engine()
    e.create_object("character", "Kid", package=people["Kid"], tier="far", output="mesh", position=[0.5, 0.0, 0.0])
    e.character_outfit("Kid", "villager")
    e.character_motion("Kid", "stand", seconds=1)
    e.step(5)
    c, so = e.scene.characters[0], e.sim.solvers["character"]
    pieces, hidden = live_outfit(c, 5 / 24, pose_at(c, 5 / 24))
    cooked = so.outfit("Kid").cloth("Kid")
    assert list(pieces) == list(cooked) and hidden.any()
    for n, p in pieces.items():
        assert np.abs(p["points"] - cooked[n]["points"]).max() < 2e-3, n


def test_what_the_review_found(people, scene, tmp_path):
    """Clothes in exports, a character's object settings on its clothes, the last colour said, rest keys and older bodies."""
    from orrunfx.core.cache import CacheRecorder, outfit_pieces
    from orrunfx.render.object_settings import owner

    scene.character_outfit("Kid", "winter coat", colours={"coat": "red"})
    scene.character_outfit("Kid", pieces={"coat": {"colour": "blue"}})
    kid = _who(scene, "Kid")
    assert WD.settings_of(kid.outfit)["pieces"]["coat"]["colour"] == WD.colour_of("blue")
    scene.character_outfit("Kid", colours={"coat": "red"})
    assert WD.settings_of(kid.outfit)["pieces"]["coat"]["colour"] == WD.colour_of("red")
    assert owner("Kid.coat.buttons", {"Kid"}) == "Kid"
    rec = CacheRecorder()
    scene.step(1)
    rec.record(scene.sim)
    worn = outfit_pieces(scene.scene)
    assert "Kid.coat" in worn and set(worn) <= set(rec.frames[0]["cloth"])
    counts, indices = rec.faces["Kid"]
    assert len(indices) == counts.sum() < len(scene.sim.solvers["character"].skin_faces("Kid")[1])
    rec.write_usda(str(tmp_path / "a.usda"), scene.scene)
    text = (tmp_path / "a.usda").read_text()
    assert "Kid_coat" in text and "displayColor" in text


def test_simulated_flesh_goes_when_they_become_a_child(scene, people, monkeypatch):
    c = _who(scene, "Man")
    c.tier, c.flesh = "tissue", {"cell": 0.008, "before": {"tier": "far", "flesh": {}, "activation": c.activation}}
    monkeypatch.setattr(P, "build", lambda *a, **k: (people["Kid"], {}))  # (a body that is made already)
    scene.change_person("Man", age=9, look=False)
    assert (_who(scene, "Man").tier, _who(scene, "Man").flesh) == ("far", {})
    scene.undo()
    assert _who(scene, "Man").tier == "tissue"


def test_change_person_keeps_what_was_not_said(scene, monkeypatch):
    from orrunfx.scene.scene import PoseKey

    c, made = _who(scene, "Man"), []
    monkeypatch.setattr(P, "build", lambda n, spec, *a, **k: (made.append(spec) or c.package, {}))
    old = P.Spec(age=40, sex="male", growth=1, skin_mm=0.6)
    monkeypatch.setattr(P, "spec_of", lambda _p: old)
    c.keys = [PoseKey(0.0, {}), PoseKey(1.0, {"l_uparm": (0.0, 40.0, 0.0)}, (1.0, 0.0, 0.0, 30.0))]
    scene.character_hair("Man", "short")
    assert "melanin" not in c.hairstyle
    scene.change_person("Man", eyes="blue")
    c = _who(scene, "Man")
    assert made[-1].growth == 1 and made[-1].skin_mm == 0.6
    assert [k.time for k in c.keys] == [0.0, 1.0] and c.keys[1].root == pytest.approx((1.0, 0.0, 0.0, 30.0))
    scene.change_person("Man", age=8)
    c = _who(scene, "Man")
    assert made[-1].growth == 2 and [k.time for k in c.keys] == [0.0, 1.0]
    assert 0.5 < c.keys[1].root[0] < 0.9 and c.keys[1].root[3] == pytest.approx(30.0)
    assert H.settings_of({"style": "bob"}, 80)["melanin"] == H.COLOURS["grey"][0]
    assert H.settings_of({"style": "bob"}, 8)["melanin"] == H.COLOURS["brown"][0]


def test_clothes_go_out_with_the_skeleton(scene):
    from orrunfx.interchange.gather import gather

    scene.character_outfit("Man", "shirt and trousers", colours={"top": "red"})
    scene.step(1)
    doc = gather(scene, bones=True)
    by = {n.name: n for n in doc.nodes}
    whole = scene.sim.solvers["character"].skin_faces("Man")[0]
    assert len(by["Man_skin"].data.counts) < len(whole) and by["Man_skin"].data.skin is not None
    red = next(m for m in doc.materials if m.name == "Man.top")
    assert red.colour[0] > 2 * red.colour[1]


def test_hair_deep_in_a_bent_neck_comes_out():
    from orrunfx.character.hairdo import _off_the_neck

    a, z = np.meshgrid(np.linspace(0, 2 * np.pi, 40, endpoint=False), np.linspace(0, 0.1, 21))
    skin = np.stack([0.05 * np.cos(a), 0.05 * np.sin(a), z], 2).reshape(-1, 3)
    q = np.arange(20 * 40).reshape(20, 40)
    b = np.roll(q, -1, 1)
    tris = np.concatenate([np.stack([q, b, b + 40], 2), np.stack([q, b + 40, q + 40], 2)]).reshape(-1, 3)
    x = np.tile([0.05, 0.0, 0.05], (3, 6, 1))
    x[:, 2:, 0] -= np.array([0.01, 0.025, 0.035])[:, None]
    assert np.hypot(*_off_the_neck(x, skin, tris)[:, 2:, :2].reshape(-1, 2).T).min() > 0.049

    back = skin.reshape(21, 40, 3)[:, :21].reshape(-1, 3)  # the patch: half the neck, hair hanging free in front of it
    q = np.arange(20 * 21).reshape(20, 21)[:, :-1]
    tris = np.concatenate([np.stack([q, q + 1, q + 22], 2), np.stack([q, q + 22, q + 21], 2)]).reshape(-1, 3)
    free = np.tile([0.06, -0.035, 0.05], (1, 6, 1))
    assert np.allclose(_off_the_neck(free, back, tris), free)
