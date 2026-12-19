# SPDX-License-Identifier: GPL-3.0-or-later
"""C1: a family member as brick stores (smooth skin, regions, skin generator, stores, rebake)."""

import dataclasses
import json

import numpy as np
import pytest

pytest.importorskip("warp")
pytest.importorskip("splatchar")

from orrunfx.character import regions as R  # noqa: E402
from orrunfx.character import skin_maps as M  # noqa: E402
from orrunfx.character import stores as S  # noqa: E402
from orrunfx.unified import bricks as B  # noqa: E402

COARSE = {"hero": 0.002, "nails": 0.001, "body": 0.008, "eye": 0.001}


@pytest.fixture(scope="module")
def src():
    from orrunfx.character.c1_bench import founder

    return founder()


def test_smooth_skin_passes_through_the_member_mesh(src):
    s = src.surface
    assert len(s.points) > 30 * len(src.mesh_points)
    d = src.distance(src.mesh_points)
    assert np.abs(d).max() < 1e-6  # interpolating: the member's own vertices are on the smooth skin
    inside = src.distance(src.joint("c_spine1")[None])[0] if src.has("c_spine1") else src.distance(
        src.joints.mean(0)[None])[0]
    assert inside < -0.02


def test_regions_find_nails_veins_and_palms(src):
    nl = R.nails(src)
    assert len(nl) == 10 and {n.side for n in nl} == {"l", "r"}
    for n in nl:
        assert 0.002 < min(n.half) and max(n.half) < 0.012
    assert len(R.veins(src, 0)) >= 8
    s = src.surface
    idx = np.arange(0, len(s.points), 13)
    w = R.regions(src, s.points[idx], src.vertex_normals[idx], nl)
    assert set(R.REGIONS) <= set(w)
    for v in w.values():
        assert v.min() >= 0 and v.max() <= 1
    assert (w["palm"] > 0.5).sum() > 50 and (w["nail_bed"] > 0.5).sum() > 5


def test_nail_plate_is_one_plate_on_the_back(src):
    """The plate is the arch's upper half: no second plate on the far side of the finger, under the pad."""
    for n in R.nails(src)[:5]:
        u, v, w = n.axes
        g = np.linspace(-0.02, 0.02, 41)
        a, b, c = np.meshgrid(g, g, g, indexing="ij")
        p = n.centre + a.reshape(-1, 1) * u + b.reshape(-1, 1) * v + c.reshape(-1, 1) * w
        inside = S.nail_sdf(n, p) < 0
        assert inside.any()
        assert c.reshape(-1)[inside].min() > -0.005  # the arch and its gentle drop toward the root, no deeper


def test_generator_layers(src):
    s = src.surface
    idx = np.arange(0, len(s.points), 11)
    p, n = s.points[idx], src.vertex_normals[idx]
    nl, vl = R.nails(src), R.veins(src, int(src.seed))
    a = M.generate(src, src.probe(p), n, None, nl, vl)
    b = M.generate(src, src.probe(p), n, None, nl, vl)
    np.testing.assert_array_equal(a.marked, b.marked)  # seeded, repeatable
    w = R.regions(src, p, n, nl)
    mel = a.column("melanin", marked=False)
    epi = a.column("epidermis_mm", marked=False)
    palm, back = w["palm"] > 0.8, (w["hand"] > 0.8) & (w["palm"] < 0.1) & (w["nail_bed"] < 0.1)
    assert mel[palm].mean() < 0.6 * mel[back].mean()  # palms are paler
    assert epi[palm].mean() > 3 * epi[back].mean()  # and thick-skinned
    assert 0 < (a.marks > 0.02).mean() < 0.2  # marks are sparse
    for name, (lo, hi) in (("melanin", (0.0, 0.6)), ("oxygenation", (0.0, 1.0)), ("blood", (0.0, 0.2))):
        v = a.column(name)
        assert v.min() >= lo and v.max() <= hi


@pytest.fixture(scope="module")
def hands(src):
    return S.build(src, parts=("hands", "nails"), cells=COARSE)


def test_hands_bake_as_hero_instances(hands, tmp_path):
    names = [p.name for p in hands.parts]
    assert {"hand_l", "hand_r", "nails_l", "nails_r"} <= set(names)
    asm = hands.assembly
    assert (asm.inst_priority > 0).sum() == 2
    hl = hands.part("hand_l")
    assert hl.store.tile_channels["skin_epi"].codec == S.SKIN_CODEC["hero"]
    nl = [n for n in hands.nail_list if n.side == "l" and n.finger == "index"][0]
    carved = hl.store.sample_sdf(S._inverse(hl.xf, nl.centre[None]))[0]
    assert carved > 0.4 * (S.NAIL_THICK - S.NAIL_LIFT)  # the nail bed sits below the skin around it
    # the assembly gives the skin where the member's skin is
    tip = hands.src.joint("l_index3")
    q = hands.src.distance.closest(tip[None])[0] if hasattr(hands.src.distance, "closest") else tip[None]
    q = np.asarray(q, np.float64).reshape(-1, 3)
    assert abs(float(asm.sample_sdf(q)[0])) < 2 * COARSE["hero"]
    nb = hands.bytes()
    assert nb["hand_l"]["bytes_per_brick"] > 512
    out = hands.save(tmp_path / "member")
    doc = json.loads((out / "character.json").read_text())
    assert doc["format"] == "orrunfx-character-bricks/1"
    assert {p["name"] for p in doc["parts"]} == set(names)
    back = B.open_store(out / "assembly")
    np.testing.assert_array_equal(back.inst_priority, asm.inst_priority)


def test_shape_change_rebakes_only_touched_bricks(src):
    cs = S.build(src, parts=("hands",), cells=COARSE)
    before_r = {k: np.asarray(v).copy() for k, v in cs.part("hand_r").store.levels[0].tiles.items()}
    tip = src.joint("l_index3")
    pts = src.mesh_points.copy()
    sel = np.linalg.norm(pts - tip, axis=1) < 0.012
    pts[sel] += (pts[sel] - tip) * 0.1
    fresh = dict(mesh_points=pts, _surface=None, _distance=None, _vn=None)
    rep = cs.update(dataclasses.replace(src, **fresh))
    assert 0 < rep["hand_l"]["rebaked"] < 0.3 * rep["hand_l"]["bricks"]
    assert rep["hand_r"]["rebaked"] == 0
    ref = S.build(dataclasses.replace(src, **fresh), parts=("hands",), cells=COARSE)
    for name in ("hand_l", "hand_r"):
        a, b = cs.part(name).store, ref.part(name).store
        for x, y in zip(a.levels, b.levels, strict=True):
            np.testing.assert_array_equal(x.key, y.key)
            assert np.abs(x.sdf.astype(int) - y.sdf.astype(int)).max() <= 1
    for k, v in cs.part("hand_r").store.levels[0].tiles.items():  # untouched: bit for bit
        np.testing.assert_array_equal(v, before_r[k])


def test_skin_trait_change_retiles_without_shape(src, hands):
    cs = S.build(src, parts=("hands",), cells=COARSE)
    sdf = [np.asarray(L.sdf).copy() for L in cs.part("hand_l").store.levels]
    darker = dataclasses.replace(src, traits={**src.traits, "melanin": src.traits["melanin"] * 2},
                                 _surface=src.surface, _distance=src._distance, _vn=src._vn)
    rep = cs.update(darker)
    assert not rep["hand_l"]["shape"]
    st = cs.part("hand_l").store
    for L, old in zip(st.levels, sdf, strict=True):
        np.testing.assert_array_equal(L.sdf, old)
    a = hands.part("hand_l").store
    _bi, _f, old_epi = a._texels(0, a.tile_channels["skin_epi"])
    _bi, _f, new_epi = st._texels(0, st.tile_channels["skin_epi"])
    assert np.median(new_epi[..., 0]) > 1.5 * np.median(old_epi[..., 0])


def test_a_moved_hand_is_baked_again_in_its_new_frame(src):
    from orrunfx.character.skin_surface import HAND_JOINTS

    cs = S.build(src, parts=("hands", "nails"), cells=COARSE)
    ji = [i for i, n in enumerate(src.joint_names) if any(n.startswith(f"l_{j}") for j in HAND_JOINTS)]
    w = src.weights[:, ji].sum(1)
    shift = np.array([0.03, 0.0, 0.0])
    pts = src.mesh_points + w[:, None] * shift  # the hand slides 3 cm, the forearm stretches
    joints = src.joints.copy()
    joints[ji] += shift
    new = dataclasses.replace(src, mesh_points=pts, joints=joints, _surface=None, _distance=None, _vn=None)
    rep = cs.update(new)
    assert rep["hand_l"].get("rebuilt") and rep["nails_l"]["rebuilt"]
    assert not rep["hand_r"].get("rebuilt")
    tip = new.distance.closest(new.joint("l_index3")[None])[0].reshape(-1, 3)
    assert abs(float(cs.assembly.sample_sdf(tip)[0])) < 2 * COARSE["hero"]
