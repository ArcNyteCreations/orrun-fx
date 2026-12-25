# SPDX-License-Identifier: GPL-3.0-or-later
"""People made by age wear the creator's skin (character/person_skin.py)."""

from pathlib import Path

import numpy as np
import pytest
from orrunfx.character import person as P
from orrunfx.character import person_skin as PS
from orrunfx.character import skin_optics as SO
from orrunfx.character.scan_skin import srgb_to_lab


# the tests with a baked person: minutes on a processor, and on every test process at once each bake hit its 10 min limit
# (2026-12-25). So one process, more room, and not on pull requests (the merge queue and the nightly run them)
baked_person = [pytest.mark.slow, pytest.mark.timeout(1800)]


def with_a_person(test):
    for mark in baked_person:
        test = mark(test)
    return test


@pytest.fixture(scope="module")
def baked(tmp_path_factory):
    """A person's baked skin store, coarse, and where the parts of the face are."""
    from orrunfx.character.body_look import BodyLook

    kept = {}
    wear = PS.wear
    with pytest.MonkeyPatch.context() as m:
        m.setattr(PS, "wear", lambda st, src, *a, **k: (kept.update(src=src), wear(st, src, *a, **k)))
        package, _r = P.build("Ana", P.Spec(age=28, tone=0.3, skin_mm=4.0), tmp_path_factory.mktemp("people"))
    look = BodyLook(Path(package).parent / "look")
    return kept["src"], look.stores()[0]


@with_a_person
def test_the_store_carries_our_skin(baked):
    _src, st = baked
    assert {"skin_epi", "skin_derm", "roughmetal", "pores", "relief"} <= set(st.tile_channels)
    pores = st.tile_channels["pores"]
    assert pores.scale[1] * 255 + pores.offset[1] == pytest.approx(0.6)  # holes at their real width fit
    assert not len(st.hair_cov[0])  # moles are not taken for stubble


@with_a_person
def test_no_smooth_normals_hide_the_pores(baked):
    """Stored normals are lit in place of the relief's (slang/scene.slang field_normals)."""
    _src, st = baked
    assert "normal" not in st.tile_channels
    assert all("normal" not in level.tiles for level in st.levels)


@with_a_person
@pytest.mark.parametrize(("tone", "more"), [(0.1, 4), (0.95, 2.5)])
def test_lips_are_redder_than_the_face(baked, tone, more):
    src, _st = baked
    c = PS.colours(src, PS.recipe(tone, 28))
    lab = srgb_to_lab(c)
    lips, brow = src.masks["lips"] > 0.9, src.masks["brow"] > 0.8
    assert np.median(lab[lips, 1]) > np.median(lab[brow, 1]) + more


def test_tone_goes_from_pale_to_dark_and_children_have_faint_pores():
    light = [SO.lab(PS.R.layer_skin(PS.recipe(t, 28).base("tone")))[0] for t in (0.0, 0.3, 0.6, 1.0)]
    assert light == sorted(light, reverse=True)
    assert np.interp(6, *PS.PORES) < 0.5 < np.interp(20, *PS.PORES)


@with_a_person
def test_a_childs_skin_is_more_even_and_its_lips_paler(baked):
    src, _st = baked
    lips, brow = src.masks["lips"] > 0.9, src.masks["brow"] > 0.8
    child, grown = (srgb_to_lab(PS.colours(src, PS.recipe(0.25, age))) for age in (10, 28))
    assert child[brow].std(0).max() < 0.7 * grown[brow].std(0).max()
    gap = [np.median(c[lips, 1]) - np.median(c[brow, 1]) for c in (child, grown)]
    assert 2 < gap[0] < gap[1] - 0.5


@with_a_person
def test_each_nail_sits_on_the_artists_nail(baked):
    src, _st = baked
    p = src.mesh_points[src.masks["fingernails"] > 0.5]
    plates = PS.nail_plates(src)
    under = np.array(
        [
            (np.abs(nl.local(p)[:, :2]) <= np.array(nl.half) * 1.3).all(1) & (np.abs(nl.local(p)[:, 2]) < 0.006)
            for nl in plates
        ]
    )
    assert len(plates) == 10 and (under.sum(0) == 1).all()  # every point of the nails lies under one plate


@with_a_person
def test_the_eyelids_skin_is_at_the_eyelids(baked):
    src, _st = baked
    lids = src.mesh_points[src.masks["eyelids"] > 0.5]
    eyes = np.array([src.joint(f"{s}_eye") for s in "lr"])
    assert abs(eyes[:, 2].mean() - lids[:, 2].mean()) < 0.004


@with_a_person
def test_people_have_their_own_marks_and_none_in_the_mouth(baked):
    src, _st = baked
    ref = PS._reference(src, PS.nail_plates(src))
    inside = src.masks["inside-mouth"][src.surface.faces].min(1) > 0.9
    assert inside.any()
    for a, b in zip(PS.recipe(0.1, 28, 1).layers[1:], PS.recipe(0.1, 28, 2).layers[1:], strict=True):
        one, two = PS.R.place(a, ref), PS.R.place(b, ref)
        assert not np.array_equal(one.face[:10], two.face[:10])
        assert not inside[one.face].any()


def test_definition_widens_a_faces_pores_evenly_and_leaves_the_body():
    from orrunfx.character import skin_relief as RL
    from orrunfx.character.regions import REGIONS

    w = {k: np.zeros(3) for k in (*REGIONS, "hand", "upper_trunk", "face", "nail_bed")}
    w["face"][:2] = w["nose"][0] = w["tzone"][0] = w["cheek"][1] = 1.0  # a nose, a cheek, a trunk
    w["upper_trunk"][2] = 1.0
    at = {d: np.stack(RL.pores_of(w, np.zeros(3), 0.0, 1.0, d), 1) for d in (0.0, 0.5, 1.0, 3.0)}
    np.testing.assert_allclose(at[0.5], (at[0.0] + at[1.0]) / 2)
    np.testing.assert_allclose(at[3.0][2], at[0.0][2])
    assert at[1.0][0, 1] == RL.VISIBLE["nose"][1]
    big = [
        np.stack(RL.pores_of(w, np.zeros(3), 0.0, 2.0, d), 1) for d in (0.0, 1e-4)
    ]  # Pores at 2: no jump as it leaves 0
    np.testing.assert_allclose(big[0], big[1], rtol=0.01)


def test_wide_pores_are_shallow_and_each_its_own():
    RC = pytest.importorskip("orrunrender.recipe")

    n = 400
    x, y = np.meshgrid(np.arange(n) * 0.05, np.arange(n) * 0.05)
    p, up = np.stack([x.ravel(), y.ravel(), np.full(n * n, 0.2)], 1), np.tile([0.0, 0.0, 1.0], (n * n, 1))
    old, new = (RC.h_pores(p, up, np.full(n * n, 100.0), np.full(n * n, s)) for s in (0.25, 0.58))
    assert -old.min() == pytest.approx(0.125, abs=0.01)  # as deep as it is wide, as before
    assert -new.min() <= RC.PORE_FLAT_MM + 1e-9  # a dip, not a pin prick
    assert (new < 0.1 * new.min()).sum() > 1.5 * (old < 0.1 * old.min()).sum()  # wider
    bottoms = new.reshape(n, n)[1:-1, 1:-1]
    least = np.min([np.roll(new.reshape(n, n), s, a)[1:-1, 1:-1] for s in (1, -1) for a in (0, 1)], 0)
    deep = -bottoms[(bottoms < least) & (bottoms < -0.01)]
    assert len(deep) > 100 and deep.std() > 0.15 * deep.mean()
    pulled = RC.h_pores(p, up, np.full(n * n, 100.0), np.full(n * n, 0.58), np.tile([1.0, 0.0, 0.0], (n * n, 1)), np.ones(n * n))
    slope = [np.abs(np.diff(pulled.reshape(n, n), axis=k)).mean() for k in (0, 1)]
    assert slope[0] > 1.15 * slope[1]  # longer along the tension
