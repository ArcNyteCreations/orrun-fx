# SPDX-License-Identifier: GPL-3.0-or-later
"""The rock generator against measured rock: fragment shape, broken-surface roughness, types that differ, sound solids."""

from __future__ import annotations

import time

import numpy as np
import pytest
from orrunfx_testing import assert_fast

import orrunfx.core.nodegraph  # noqa: F401  (node modules load in this order)
from orrunfx.core.commands import CommandError, Engine
from orrunfx.rocks import group as RG
from orrunfx.rocks import noise as N
from orrunfx.rocks import presets as RP
from orrunfx.rocks.bricks import RockLook, build
from orrunfx.rocks.shape import FORMS, Rock, RockSpec, fragment, fragment_corners
from orrunfx.rocks.types import TYPES


def _solid(store):
    """The finest level as a filled grid (True: rock), holes between bricks filled from outside in."""
    from scipy import ndimage

    L = store.levels[0]
    b0 = L.coord.min(0) - 1
    n = L.coord.max(0) - b0 + 2
    air = np.zeros(tuple(n * 8), bool)
    known = np.zeros(tuple(n * 8), bool)
    B, K = (a.reshape(n[0], 8, n[1], 8, n[2], 8) for a in (air, known))
    c = L.coord - b0
    B[c[:, 0], :, c[:, 1], :, c[:, 2], :] = (L.sdf >= 128).reshape(-1, 8, 8, 8).transpose(0, 3, 2, 1)
    K[c[:, 0], :, c[:, 1], :, c[:, 2], :] = True
    lab, _ = ndimage.label(~known | air)
    return lab != lab[0, 0, 0]


def open_sides(st, inside=lambda c: True) -> int:
    """Sides of finest bricks the surface runs out of with no brick to go on in."""
    L = st.levels[0]
    have = {tuple(c) for c in L.coord.tolist()}
    q = np.asarray(L.sdf).reshape(-1, 8, 8, 8) < 128
    n = 0
    for ax in range(3):
        for step, end in ((1, 7), (-1, 0)):
            f = np.take(q, end, 3 - ax).reshape(len(q), -1)
            for i in np.nonzero(f.any(1) & ~f.all(1))[0]:
                c = L.coord[i].tolist()
                c[ax] += step
                n += tuple(c) not in have and bool(inside(c))
    return n


def test_fragments_have_the_faces_corners_and_sides_of_real_ones():
    """Domokos et al. 2020: rock fragments average 6.63 faces and 8.93 corners; Fujiwara et al. 1977: 2 : 1.41 : 1."""
    faces, corners, sides = [], [], []
    for seed in range(60):
        n, d = fragment(seed, (2.0, 2**0.5, 1.0), RockSpec().cuts)
        f, p = fragment_corners(n, d)
        faces.append(f)
        corners.append(len(np.unique(p.round(6), axis=0)))
        sides.append(np.ptp(p, axis=0))
    assert 6.0 <= np.mean(faces) <= 7.5
    assert 8.0 <= np.mean(corners) <= 10.5
    np.testing.assert_allclose(np.mean(sides, 0), (2.0, 2**0.5, 1.0), rtol=1e-6)  # the size asked for


@pytest.mark.parametrize("kind", TYPES)
def test_broken_faces_have_the_measured_roughness_exponent(kind):
    """Height differences over a distance l grow as l^H (Ponson et al. 2007: 0.8 granite and basalt, 0.46 sandstone)."""
    t = TYPES[kind]
    r = np.random.default_rng(0)
    p = r.uniform(0, 20, (40_000, 3))
    u = r.normal(size=p.shape)
    u /= np.linalg.norm(u, axis=1)[:, None]
    lags = 2.0 ** -np.arange(6, 11)
    a = N.rough(p, 5, 1.0, 2.0**-13, t.hurst, t.facet)
    s = [np.sqrt(np.mean((N.rough(p + u * d, 5, 1.0, 2.0**-13, t.hurst, t.facet) - a) ** 2)) for d in lags]
    assert np.polyfit(np.log(lags), np.log(s), 1)[0] == pytest.approx(t.hurst, abs=0.1)


def test_every_pair_of_rock_types_differs_in_shape_not_only_colour():
    """Block sides, bed cut, roughness, rounding, pits: each pair is over 15 % of the types' whole range apart in one."""
    keys = [("blocks", 0), ("blocks", 1), ("blocks", 2), "irregular", "crack", "beds", "bed_cut", "bed_wave", "rough", "hurst",
            "facet", "pits", "round", "columns"]
    v = np.array([[float(getattr(t, k[0])[k[1]] if isinstance(k, tuple) else getattr(t, k)) for k in keys] for t in TYPES.values()])
    v = v / np.ptp(v, axis=0)
    # and the built walls differ: the same wall in two types is not the same solid
    p = np.random.default_rng(1).uniform(-1.5, 1.5, (20_000, 3)) * (1.4, 0.5, 0.9)
    inside = [Rock(RockSpec("cliff", k, 3, (4.0, 1.2, 3.0), joints=0.8)).distance(p, 0.05) < 0 for k in TYPES]
    for i in range(len(v)):
        for j in range(i):
            assert np.abs(v[i] - v[j]).max() > 0.15
            assert np.mean(inside[i] != inside[j]) > 0.02, (list(TYPES)[i], list(TYPES)[j])


@pytest.mark.parametrize("name", RP.names())
def test_every_preset_is_one_sound_solid(name):
    from scipy import ndimage

    spec, look, cell = RP.preset(name)
    st = build(spec, look, cell * 3)
    on = _solid(st)
    lab, count = ndimage.label(on)
    size = np.sort(np.bincount(lab.ravel())[1:])[::-1]
    if spec.form != "pile":
        assert size[1:].sum() <= 0.02 * size[0], (count, size[:5])
    assert open_sides(st) == 0  # no hole where the surface leaves a brick
    assert st.lipschitz >= st.measured_slope()  # a ray that trusts the stated slope never steps through
    assert st.ground.layers


@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize("kind", ("granite", "basalt", "slate"))
def test_any_shape_in_any_type_builds(form, kind):
    st = build(RockSpec(form, kind, 5, (2.0, 1.2, 1.6), joints=0.5), RockLook(), 0.08)
    assert len(st.levels[0]) > 10


def test_same_settings_same_rock_and_another_seed_another_rock():
    a, b, c = (build(RockSpec(seed=s), RockLook(), 0.06).levels[0] for s in (4, 4, 5))
    assert np.array_equal(a.coord, b.coord) and np.array_equal(a.sdf, b.sdf)
    assert len(a.sdf) != len(c.sdf) or not np.array_equal(a.sdf, c.sdf)


def test_a_boulder_builds_within_ten_seconds():
    spec, look, cell = RP.preset("granite_boulder")
    t = time.perf_counter()
    st = build(spec, look, cell)
    assert_fast(time.perf_counter() - t, 10.0, "a boulder")
    assert open_sides(st) == 0


def test_a_group_varies_each_side_only_when_asked():
    s = RockSpec(seed=3)
    assert RG.variant(s, 0) == s
    v = np.array([RG.variant(s, k, (1.0, 0.0, 0.0)).size for k in range(40)]) / s.size
    assert np.ptp(np.log2(v[:, 0])) > 1.2 and np.ptp(np.log2(v[:, 2])) < 0.6


def test_every_rock_of_a_group_stands_level():
    s = RockSpec(seed=3)
    tall = [RG.variant(s, k, (1.0, 1.0, 1.0)) for k in range(3)]
    parts = [build(v, RockLook(), 0.12) for v in tall]
    rows = [(k, float(4 * k), 0.0, 0.0, 0.6 + 0.3 * k) for k in range(3)]
    st = RG.assemble(parts, s, rows, 0.12, "g", [v.size[2] for v in tall])
    foot = [M[2, 3] - 0.5 * np.linalg.norm(M[:, 2]) * tall[r].size[2] for M, r in zip(st.inst_xf, st.inst_ref, strict=True)]
    np.testing.assert_allclose(foot, -0.5 * s.size[2], atol=1e-5)


def test_rock_nodes_cook_and_say_what_is_wrong():
    from orrunfx.core import nodegraph as G

    e = Engine()
    e.create_node("rock", "r", {"cell": 0.1})
    e.create_node("rock_preset", "p", {"preset": "slate_scree", "detail": 3.0, "count": 3, "variants": 2})
    for k in ("r", "p"):
        lo, hi = G.Graph(e.scene.graph).evaluate(k)["field"].bounds()
        assert (np.asarray(hi) > np.asarray(lo)).all()
    e.set_node_param("r", "cell", 0.0001)
    e.set_node_param("r", "size", [50.0, 50.0, 50.0])
    with pytest.raises((G.GraphError, CommandError), match="Detail cell"):
        G.Graph(e.scene.graph).evaluate("r")
