# SPDX-License-Identifier: GPL-3.0-or-later
"""Sewn clothes and plates on one person (character/padding.py): what is beneath comes in under them, a sleeve stays on its arm."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from orrunfx.character import armory as AY
from orrunfx.character import padding as PD
from orrunfx.character import person as P
from orrunfx.character import plates as PL
from orrunfx.character.wardrobe import _body


@pytest.fixture(scope="module")
def man(tmp_path_factory):
    return P.build("Man", P.Spec(age=40, sex="male"), tmp_path_factory.mktemp("padding"), look=False)[0]


@pytest.fixture(scope="module")
def knight(man):
    a = AY.make(man, {"armor": "wandering knight", "over": 0.016, "detail": 0.01})
    return a, a.pose(a.bind).cloth("Man")


def tube(a, r: float = 0.24, n: int = 60, rows: int = 24) -> tuple[np.ndarray, np.ndarray]:
    """A loose tube of cloth round the chest."""
    trunk = np.concatenate([p.solid.skin for p in a.plates if p.group == "trunk"])
    mid, z = 0.5 * (trunk.min(0) + trunk.max(0)), np.linspace(trunk[:, 2].min() - 0.15, trunk[:, 2].max() - 0.1, rows)
    t = 2 * np.pi * np.arange(n) / n
    x = np.stack([mid[0] + r * np.cos(t)[None].repeat(rows, 0), mid[1] + r * np.sin(t)[None].repeat(rows, 0), z[:, None].repeat(n, 1)], -1).reshape(-1, 3)
    i = np.arange(rows * n).reshape(rows, n)
    p, q, u, v = i[:-1], np.roll(i, -1, 1)[:-1], i[1:], np.roll(i, -1, 1)[1:]
    return x, np.concatenate([np.stack([p, q, v], -1).reshape(-1, 3), np.stack([p, v, u], -1).reshape(-1, 3)])


def outside(x: np.ndarray, plates, reach: float = 0.1) -> np.ndarray:
    """How far each point stands out of the plate it faces; 0 beside plates."""
    from scipy.spatial import KDTree

    far, i = KDTree(plates[0]).query(x)
    v = x - plates[0][i]
    up = np.einsum("ij,ij->i", v, plates[1][i])
    side = np.linalg.norm(v - up[:, None] * plates[1][i], axis=1)
    return np.where((far < reach) & (side < 0.003 + 0.4 * np.abs(up)), np.maximum(up, 0.0), 0.0)


def trunk_of(a, plates):
    k = PD.groups_of(a).index("trunk")
    return tuple(p[plates[3] == k] for p in plates)


def test_the_plates_are_found_where_they_are_drawn(knight):
    a, drawn = knight
    turn = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    there = {k: {**v, "points": (v["points"] @ turn.T + [1.0, 2.0, 0.3]).astype(np.float32)} for k, v in drawn.items()}
    x, n, *_ = PD.sheets(a, drawn, "Man")
    y, m, *_ = PD.sheets(a, there, "Man")
    assert len(x) > 1000 and np.abs(x @ turn.T + [1.0, 2.0, 0.3] - y).max() < 1e-4 and np.abs(n @ turn.T - m).max() < 1e-4


def test_loose_cloth_comes_in_under_the_breastplate(knight):
    a, drawn = knight
    plates = trunk_of(a, PD.sheets(a, drawn, "Man"))
    x, tris = tube(a)
    assert (outside(x, plates) > 0.02).sum() > 100
    up = np.full(len(PD.groups_of(a)), -1.0)
    got = PD.lay(x, tris, plates, up)
    assert (outside(got, plates) > 0.001).mean() < 0.01
    low = x[:, 2] < plates[0][:, 2].min() - 0.13
    assert np.linalg.norm(got - x, axis=1)[low].max() < 0.02  # and hangs as it did farther down


def test_a_cloak_is_lifted_off_the_breastplate(knight):
    a, drawn = knight
    plates = trunk_of(a, PD.sheets(a, drawn, "Man"))
    x, tris = tube(a, 0.10)
    back = plates[0] - 0.02 * plates[1]
    from scipy.spatial import KDTree

    x = back[KDTree(back).query(x)[1]]  # 2 cm inside it
    got = PD.lay(x, tris, plates, np.full(len(PD.groups_of(a)), 1.0), 0.002)
    far, i = KDTree(plates[0]).query(got)
    assert np.median(np.einsum("ij,ij->i", got - plates[0][i], plates[1][i])) > 0.001


def test_a_sleeve_answers_to_its_own_arm():
    assert PD.answers("trunk", 0) and not PD.answers("trunk", 1) and not PD.answers("trunk", 2)
    assert PD.answers("l forearm", 1) and not PD.answers("l forearm", 2) and not PD.answers("l forearm", 0)
    assert PD.answers("r shoulder", 0) and PD.answers("r shoulder", 2) and not PD.answers("r shoulder", 1)
    assert PD.answers("r shin", 4) and not PD.answers("r shin", 3) and PD.answers("l tasset", 3)


def test_which_limb_cloth_goes_round(man):
    from pathlib import Path

    b = _body(str(man), Path(man).stat().st_mtime_ns)
    j = b.joints
    x = np.stack([j["c_spine3"], 0.5 * (j["l_lowarm"] + j["l_wrist"]), 0.5 * (j["r_lowarm"] + j["r_wrist"]), j["l_lowleg"], j["r_lowleg"]]).astype(float)
    assert PD.limbs(x, b, []).tolist() == [0, 1, 2, 3, 4]
    assert PD.limbs(x, b, [np.array([0, 1])])[0] in (1, 2)  # a sleeve's point near the hip is still the sleeve's


def test_what_goes_over_the_plates():
    def g(name, panel, material="wool"):
        return SimpleNamespace(name=name, panels=[SimpleNamespace(name=panel, material=material)])

    assert PD.goes_over(g("a_scarf", "front")) and PD.goes_over(g("a_cape", "cloak"))
    assert not PD.goes_over(g("a_hauberk", "front", "mail")) and not PD.goes_over(g("a_cape", "cloak", "mail"))


def test_an_inner_layer_stays_inside_the_next(knight, man):
    from pathlib import Path

    a, drawn = knight
    plates = trunk_of(a, PD.sheets(a, drawn, "Man"))
    up, skin = np.full(len(PD.groups_of(a)), -1.0), _body(str(man), Path(man).stat().st_mtime_ns).skin
    x, tris = tube(a, 0.25)
    y = tube(a, 0.245)[0]
    limb = np.zeros(len(x), int)
    first = PD.lay(x, tris, plates, up, PD.LAYER)
    sheet = PD.sheet_of(first, tris, first - x, limb, skin)
    second = PD.lay(y, tris, plates, up, 2 * PD.LAYER, outer=[sheet])
    n = PL.normals(first, tris)
    n *= np.sign(np.einsum("ij,ij->i", n, first - first.mean(0)).mean())
    moved = np.linalg.norm(first - x, axis=1) > 0.005
    assert (np.einsum("ij,ij->i", second - first, n)[moved] > 0.002).mean() < 0.03


@pytest.fixture
def dressed(man):
    """A man in armor over a tunic that was never fitted, as its first sewn frame would be drawn: (scene, characters, cloth)."""
    from orrunfx.core import cloth_view as CV
    from orrunfx.core.commands import Engine

    e = Engine()
    e.create_object("character", "Man", package=man, tier="far", position=[1.0, 0.5, 0.0])
    e.character_armor("Man", armor="wandering knight", over=0.016)
    e.dress("a wool tunic with long sleeves", character="Man", resolution=0.05)
    c = e.scene.characters[0]
    a = AY.make(c.package, c.armor, c.outfit)
    drawn = a.pose(a.bind).cloth("Man")
    worn = {k: {**v, "points": np.asarray(v["points"]) + np.float32(c.position)} for k, v in drawn.items()}
    cloth = CV.gather(SimpleNamespace(scene=e.scene, sim=None))
    for v in cloth.values():
        v["simulated"] = True
    return e.scene, {"Man": {"outfit": worn}}, cloth


def test_clothes_sewn_in_the_shot_go_under_the_plates_with_their_trims(dressed):
    from orrunfx.core import cloth_view as CV

    scene, who, cloth = dressed
    name, e = next(iter(cloth.items()))
    was = e["points"].copy()
    e["stitches"] = [("where it was", None, None)]
    PD.together(scene, who, cloth)
    assert np.linalg.norm(e["points"] - was, axis=1).max() > 0.01
    assert len(e["stitches"]) == len(CV.trims(scene.garments[0], e["points"])[0]) and not any(isinstance(x[0], str) for x in e["stitches"])
    assert name == scene.garments[0].name


def test_panels_not_sewn_yet_are_left_alone(dressed):
    scene, who, cloth = dressed
    e = next(iter(cloth.values()))
    e["simulated"], was = False, e["points"].copy()
    PD.together(scene, who, cloth)
    assert np.array_equal(e["points"], was)


def test_a_bake_plays_when_the_persons_files_are_gone(dressed):
    scene, who, cloth = dressed
    e = next(iter(cloth.values()))
    was = e["points"].copy()
    scene.characters[0].package = "/nowhere/man.usda"
    PD.together(scene, who, cloth)
    assert np.array_equal(e["points"], was)
