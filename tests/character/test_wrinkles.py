# SPDX-License-Identifier: GPL-3.0-or-later
"""Moving wrinkles of an imported face (docs/plans/wrinkle-maps.md): which face shape brings in which crease and where, and
a made-up Character Creator file whose pictures reach the skin's tiles."""

from __future__ import annotations

import json

import dressed_body as D
import numpy as np
import pytest
import test_import_skin_detail as T

from orrunfx.character import body_look as BL
from orrunfx.character import cc_look as CC
from orrunfx.character import look_read as LR
from orrunfx.character import wrinkles as W
from orrunfx.character.import_face import SHAPES

coarse_grid = T.coarse_grid
SIDED = {1: ("blink", "browRaiseInner", "browRaiseOuter", "chinRaise", "squintInner", "purse_D", "purse_U", "lips_D", "lips_U"),
         2: ("browsDown", "browsLateral", "mouthStretch", "neckStretch", "noseWrinkler", "noseCrease"),
         3: ("cheekRaiseInner", "cheekRaiseOuter", "cheekRaiseUpper", "smile", "lips_D", "lips_U")}  # fmt: skip
MORE = {2: ("smileNoseCrease",), 3: ("browRaiseCorrection",)}


def names(skin: int, rules) -> list[str]:
    return [f"head_wm{skin}_normal_head_wm{13 if r.startswith('lips') else skin}_{r}{'' if r.endswith(('_U', '_D')) else '_'}{s}" for r in rules for s in "LR"]


FILE = [*(n for k, rs in SIDED.items() for n in names(k, rs)), "head_wm1_normal_head_wm1_jawOpen"]
FULL = FILE + [n for k, rs in MORE.items() for n in names(k, rs)]


def rules_of(texts) -> list[W.Rule]:
    return [W.parse_rule(t) for t in texts]


def on(shapes, texts=FILE, settings=None) -> dict[str, float]:
    rules = rules_of(texts)
    a = W.amounts(rules, np.ones(len(rules)), shapes, settings)
    return {r.key: round(float(x), 4) for r, x in zip(rules, a, strict=True) if x > 0}


# -- rules ----------------------------------------------------------------------------------------------------------
def test_every_rule_of_a_file_is_known_and_has_a_place():
    rules = rules_of(FULL)
    assert len(FILE) == 43 and len(FULL) == 47 and None not in rules and len(set(rules)) == 47
    assert [W.Rule.of(r.key) for r in rules] == rules
    uv = np.stack(np.meshgrid(*[np.linspace(0, 1, 401)] * 2), -1).reshape(-1, 2)
    for r in rules:
        assert W.region(r, uv).max() > 0.9
    assert W.parse_rule("head_wm1_normal_head_wm1_earWiggle_L") is None and W.parse_rule("blink_L") is None


def test_the_drivers_name_our_shapes_and_rules_a_file_can_have():
    ours = {n.removesuffix("Left").removesuffix("Right") for n in SHAPES}
    assert set(W.DRIVERS) <= ours
    driven = {r for d in (*W.DRIVERS.values(), W._BOTH_LIPS) for r in d} | {"browRaiseCorrection"}
    assert driven == {r for rs in W.REGIONS.values() for r in rs}


def test_shapes_bring_in_their_own_side_and_add_up():
    assert on({"eyeBlinkLeft": 1.0}) == {"1:blink:L": 1.0, "1:squintInner:L": 0.3}
    assert on({"jawOpen": 0.5}) == {"1:jawOpen:": 0.5}
    got = on({"mouthSmileRight": 0.5, "cheekSquintRight": 0.4})
    assert got["3:cheekRaiseInner:R"] == pytest.approx(0.7) and got["3:smile:R"] == 0.5 and got["3:lips3_U:R"] == 0.5
    assert not any(k.endswith(":L") for k in got) and "1:lips1_U:R" not in got
    both = on({"browInnerUp": 1.0})
    assert both["1:browRaiseInner:L"] == both["1:browRaiseInner:R"] == 1.0
    assert on({"mouthLeft": 1.0})["1:lips1_D:R"] == 0.7
    assert on({"tongueOut": 1.0}) == on({}) == {}


def test_a_brow_raised_and_drawn_together_has_a_skin_of_its_own_where_the_file_brings_one():
    shapes = {"browInnerUp": 0.8, "browDownLeft": 0.5}
    plain, own = on(shapes), on(shapes, FULL)
    assert plain["1:browRaiseInner:L"] == 0.8 and plain["2:browsLateral:L"] == pytest.approx(0.524)
    assert own["3:browRaiseCorrection:L"] == pytest.approx(0.524) and own["1:browRaiseInner:L"] == pytest.approx(0.276)
    assert "2:browsLateral:L" not in own


def test_the_settings_turn_regions_up_down_and_later():
    face = {"eyeBlinkLeft": 0.5, "jawOpen": 0.5}
    got = on(face, settings={"strength": 2.0, "regions": {"blink": 0.5}, "curves": {"jaw": 2.0}})
    assert got["1:blink:L"] == 0.5 and got["1:jawOpen:"] == 0.5 and got["1:squintInner:L"] == pytest.approx(0.3)
    assert on(face, settings={"strength": 0}) == {}
    for bad in ({"strength": 3}, {"regions": {"ear": 1}}, {"curves": {"jaw": 0.1}}, {"loud": 1}, {"strength": True}):
        with pytest.raises(ValueError, match="wrinkles"):
            W.settings_of(bad)


def test_flow_says_where_a_crease_starts():
    rules = rules_of(FILE)[:1]
    v = np.linspace(0, 1, 5)
    early, late = (W.gains(rules, np.ones(1), v[:, None], np.full((5, 3), f))[:, 0] for f in (1.0, 0.0))
    np.testing.assert_allclose(early, v)
    np.testing.assert_allclose(late, v**2)


def test_only_the_users_strength_goes_past_the_whole_skin():
    rules = rules_of(FILE)[:1]
    m, f = np.array([[1.0], [0.5], [0.0]]), np.ones((3, 3))
    region = W._REGION_OF[rules[0].name]
    k = rules[0].skin
    assert W.gains(rules, np.array([3.0]), m, f)[:, k].tolist() == [1.0, 1.0, 0.0]  # shapes that add up
    got = W.gains(rules, np.array([2.0]), m, f, {"regions": {region: 2.0}})
    assert got[:, k].tolist() == [2.0, 1.0, 0.0]
    # half the strength is half the creases, also where shapes add up past the whole skin (3 of them, at half: 1.5)
    got = W.gains(rules, np.array([1.5]), m, f, {"strength": 0.5})
    assert got[:, k].tolist() == [0.5, 0.5, 0.0]


# -- places ---------------------------------------------------------------------------------------------------------
def test_our_own_regions_mirror_and_share_the_middle():
    u, v = np.meshgrid(np.linspace(0, 1, 401), np.linspace(0, 1, 401))
    uv = np.stack([u, v], -1).reshape(-1, 2)
    for r in rules_of(FULL):
        got = W.region(r, uv).reshape(u.shape)
        if not r.side:
            assert got[int(0.52 * 400), 200] < 0.01 < 0.9 < got[int(0.75 * 400), 200]  # round the mouth, not on it
            continue
        far = W.region(W.Rule(r.skin, r.name, "R" if r.side == "L" else "L"), uv).reshape(u.shape)
        np.testing.assert_allclose(got, far[:, ::-1], atol=1e-9)
        assert got[u < 0.489 if r.side == "L" else u > 0.511].max() < 0.01
        assert np.abs(np.diff(got + far, axis=1)).max() < 0.25  # no step where the two sides meet


def test_character_creators_own_regions_are_read_where_it_is_installed(tmp_path, monkeypatch):
    monkeypatch.setenv("ProgramFiles", str(tmp_path))
    monkeypatch.delenv("ProgramW6432", raising=False)
    assert W.installed_masks() is None
    at = tmp_path / "Reallusion" / "Character Creator 4" / "Program" / "Assets" / "ExternalFiles" / "WrinkleResource" / "WrinkleMasks"
    at.mkdir(parents=True)
    files = {f for f, *_ in W.MASKS.values()} | {f for p in W.SPLIT_MASKS.values() for f, _ in p}
    for i, f in enumerate(sorted(files)):
        img = np.zeros((8, 8, 4), np.uint8) + np.array([10, 20, 30, 40], np.uint8) + 50 * (i % 4)
        (at / f"head_{f}.tga").write_bytes(T.tga(img))
        if f == "wm1_msk_03":
            up = i
        if f == "wm1_msk_04":
            other = i
    masks = W.installed_masks()
    mid = np.array([[0.5, 0.5]])
    of = lambda name, side: float(W.region(W.Rule(0, name, side), mid, masks)[0] * 255)  # noqa: E731
    assert len(files) == 10
    assert of("purse_U", "L") == pytest.approx(40 + 50 * (up % 4)) and of("purse_U", "R") == pytest.approx(10 + 50 * (other % 4))
    assert of("jawOpen", "") == pytest.approx(10 + 50 * (up % 4)) and of("purse_D", "R") == pytest.approx(30 + 50 * (up % 4))


# -- a file ---------------------------------------------------------------------------------------------------------
SIZE = 1024


def skins():
    """(colour, normal, roughness) of the resting skin and of three wrinkle skins."""
    y, x = np.mgrid[0:SIZE, 0:SIZE]
    base = np.round(np.array([200, 160, 140.0]) - 20 * np.sin(2 * np.pi * x / 128)[..., None]).astype(np.uint8)
    out = [(base, T.normals_of(SIZE, 64, 0.2), np.full((SIZE, SIZE, 3), 120, np.uint8))]
    for k in range(3):
        darker = np.round(base * (0.9 - 0.1 * k)).astype(np.uint8)
        out.append((darker, T.normals_of(SIZE, 64, 0.35 + 0.05 * k, along=k % 2), np.full((SIZE, SIZE, 3), 140 + 20 * k, np.uint8)))
    return out


def creased_file(folder, leave_out=()):
    pictures, says = {}, {}
    for k, (c, n, r) in enumerate(skins()):
        for what, im in (("Diffuse", c), ("Normal", n), ("Roughness", r), ("Flow", np.full((SIZE, SIZE, 3), 255, np.uint8))):
            name = f"{what}{k}.png"
            if (what, k) in leave_out:
                pass
            elif k or what != "Flow":
                D.write_png(folder / name, im)
            if k:
                says[f"{what}_{k}"] = {"Texture Path": f"./{name}"}
            elif what != "Flow":
                pictures["Base Color" if what == "Diffuse" else what] = {"Texture Path": f"./{name}", "Strength": 100}
    mat = {"Textures": pictures,
           "Custom Shader": {"Variable": {"Original Roughness Strength": [1.0], "Micro Roughness Scale": [0.0]}},
           "Wrinkle": {"Textures": says, "WrinkleRules": [*FILE, "head_wm1_normal_head_wm1_earWiggle_L"], "WrinkleEaseStrength": [50.0] * 44,
                       "WrinkleRuleWeights": [0.5 if "blink" in n else 1.0 for n in FILE] + [1.0], "WrinkleOverallWeight": 1.0}}  # fmt: skip
    (folder / "girl.json").write_text(json.dumps({"girl": {"Object": {"girl": {"Meshes": {"b": {"Materials": {"Std_Skin_Head": mat}}}}}}}))
    v, f, uv, m = T.ball()
    head = LR.Material("Std_Skin_Head", *(lambda c: (c, LR._orm(0.5, 0.0), np.full((4, 4), 255, np.uint8)))(skins()[0][0]), skins()[0][1], True)
    # the ball's head pictures sit in a quarter of the square: spread it so that the middle of a face is on it
    uv = np.where((m == 0)[:, None, None], uv * [0.9, 0.9] + [0.05, 0.05], uv)
    look = LR.FileLook(m, uv, [head, T.material("Std_Skin_Arm", 256)], [])
    CC.finish(look, folder / "girl.fbx")
    return v, f, look


@pytest.fixture(scope="module")
def creased(tmp_path_factory):
    folder = tmp_path_factory.mktemp("creased")
    v, f, look = creased_file(folder)
    pkg = folder / "b_v001" / "b.usda"
    pkg.parent.mkdir()
    return pkg, v, f, look, BL.bake(pkg, v, f, look, BL.AUTO)


def test_the_file_s_block_is_read(creased):
    _p, _v, _f, look, report = creased
    c = look.materials[0].creases
    assert look.materials[1].creases is None and len(c.rules) == 43
    assert c.rules[W.Rule(0, "blink", "L")] == 0.5 and all(s is not None for s in c.skins)
    said = " ".join(report["notes"])
    assert "earWiggle" in said and "moving wrinkles" in said and "Wrinkle" not in said


def test_what_the_wrinkle_skins_change_is_in_the_tiles(creased):
    """Each wrinkle skin's bump, roughness and colour is the resting skin's plus what its tiles hold."""
    pkg, v, f, look, _r = creased
    got = BL.find(pkg, f)
    k = next(i for i, p in enumerate(got.doc["parts"]) if "Head" in p["name"])
    head, arm = got.stores()[k], got.stores()[1 - k]
    assert "wrinkle1" in head.tile_channels and "wrinkle1" not in arm.tile_channels
    p, g, along, uv = T.spots(v, f, look, 0)
    lin = lambda c: LR._to_linear(np.asarray(c, float) / 255.0)  # noqa: E731
    base = look.materials[0]
    for i, skin in enumerate(look.materials[0].creases.skins):
        change = head._own_sample(f"wrinkle{i + 1}_colour", p, g, 0)
        want = lin(T.at(skin.colour, uv)) - lin(T.at(base.colour, uv))
        assert np.abs(change - want).mean() < 0.1 * np.abs(want).mean()
        bent = head._own_sample(f"wrinkle{i + 1}", p, g, 0)
        rough = (T.at(skin.orm, uv) - T.at(base.orm, uv))[:, 1] / 255.0
        assert np.abs(bent[:, 2] - rough).max() < 0.02 and rough.mean() > 0.03
        assert np.abs(bent[:, :2]).mean() > 0.02


def test_a_face_creases_the_shell_and_a_still_one_does_not(creased):
    shell = pytest.importorskip("orrunrender.shell")
    pkg, v, f, look, _r = creased
    got = BL.find(pkg, f)
    assert got.creases
    still = got.posed_parts(v, shell.ShellMap, None, {}, {})
    assert all(sh.wrinkle is None for *_x, sh in still)
    says = got.doc["parts"][0]["wrinkles"]
    assert says["weights"][says["rules"].index("1:blink:L")] == 0.5
    face = {"browInnerUp": 1.0, "browDownLeft": 1.0, "browDownRight": 1.0}
    parts = got.posed_parts(v, shell.ShellMap, None, face, {})
    g = parts[0][3].wrinkle
    assert g[:, 0].max() > 0.5 and g[:, 1].max() > 0.5 and g[:, 2].max() == 0.0 and all(sh.wrinkle is g for *_x, sh in parts)
    arm = np.setdiff1d(np.arange(len(v)), f[look.material == 0])
    where = got.arrays["ids0"]
    assert g[: len(where)][np.isin(where, arm)].max() < 1e-6 or g.shape[0] != len(where)
    half = got.posed_parts(v, shell.ShellMap, None, face, {"strength": 0.5})[0][3].wrinkle
    assert half.max() < g.max()


def test_a_set_with_a_picture_missing_is_left_out_and_said(tmp_path):
    _v, _f, look = creased_file(tmp_path, leave_out={("Normal", 2)})
    c = look.materials[0].creases
    assert c.skins[1] is None and not any(r.skin == 1 for r in c.rules) and any("wrinkle set 2 left out" in n for n in look.notes)


def test_hard_breathing_creases_the_skin_too(monkeypatch):
    from types import SimpleNamespace

    from orrunfx.character import breath, face
    from orrunfx.core import character_view as CV
    from orrunfx.solvers import character as SC

    f = SimpleNamespace(names=["jawOpen", "blinkLeft"], index={"jawOpen": 0, "blinkLeft": 1})
    monkeypatch.setattr(face, "find", lambda package: f)
    monkeypatch.setattr(face, "weights_at", lambda c, face, t: np.array([0.1, 0.5]))
    monkeypatch.setattr(SC, "load_character", lambda c: None)
    monkeypatch.setattr(breath, "face_weights", lambda c, ch, t: {"jawOpen": 0.4})
    entry = {"look": SimpleNamespace(creases=True)}
    CV._add_creases(entry, SimpleNamespace(package="x", wrinkles={}), 0.0)
    assert entry["face"] == {"jawOpen": 0.4, "blinkLeft": 0.5}
