# SPDX-License-Identifier: GPL-3.0-or-later
"""The field body: outer surface, organs, surface extraction and shape fitting."""

import copy

import numpy as np
import pytest
from orrunfx_arm_character import anatomy_arm

from orrunfx.character.core.body import BodyField, surface_nets
from orrunfx.character.core.muscles import round_cone_sdf, smin
from orrunfx.character.core.package import publish, read_character


@pytest.fixture(scope="module")
def arm():
    return anatomy_arm()


@pytest.fixture(scope="module")
def body(arm):
    return BodyField(arm).at_pose()


def test_outer_primitives_are_the_inflated_rows(body):
    prim = body.primitives()
    assert np.allclose(prim["ra"] - body.inner.ra, prim["fat"])
    assert set(prim["k"]) == {body.skin_k}
    assert {"density", "softness", "owner"} <= set(prim)
    pts = np.random.default_rng(2).uniform(*body.bounds(), (3000, 3))
    d = np.full(len(pts), np.inf)
    for r in range(len(prim["ra"])):
        di = round_cone_sdf(pts, prim["a"][r], prim["b"][r], prim["ra"][r], prim["rb"][r])
        d = di if r == 0 else smin(d, di, prim["k"][r])
    assert np.abs(d - body.sdf(pts)).max() < 1e-5  # culling changes nothing that matters


def test_fat_sits_between_inner_and_outer(body):
    biceps = [r for r, o in enumerate(body.inner.owner) if o == "biceps_brachii.L"][5]
    a, b = body.inner.a[biceps], body.inner.b[biceps]
    out = np.array([0.0, -1.0, 0.0])  # the biceps faces forward
    p = body.project((0.5 * (a + b) + 0.05 * out)[None])
    assert abs(body.sdf(p)[0]) < 1e-4
    assert 0.003 < (body.inner_sdf(p) - body.sdf(p))[0] < 0.03
    assert body.inner_sdf(p)[0] > 0


def test_surface_is_closed_and_faces_out(body):
    pts, quads = body.mesh(0.012)
    e = np.sort(np.concatenate([quads[:, [0, 1]], quads[:, [1, 2]], quads[:, [2, 3]], quads[:, [3, 0]]]), 1)
    _, counts = np.unique(e, axis=0, return_counts=True)
    assert (counts == 2).mean() > 0.99
    tri = np.concatenate([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])
    p = pts[tri]
    assert np.einsum("ij,ij->i", p[:, 0], np.cross(p[:, 1], p[:, 2])).sum() > 0
    d = np.abs(body.sdf(pts))
    assert np.median(d) < 1e-5 and d.max() < 3e-3  # creases converge slower


def test_surface_nets_on_a_sphere():
    v, q = surface_nets(lambda p: np.linalg.norm(p, axis=1) - 0.1, [-0.15] * 3, [0.15] * 3, 0.01)
    assert np.abs(np.linalg.norm(v, axis=1) - 0.1).max() < 1e-3


def test_samples_cover_the_skin(body):
    x, n = body.sample(400)
    assert np.abs(body.sdf(x)).max() < 2e-4
    assert np.allclose(np.linalg.norm(n, axis=1), 1)


def test_organs_and_fat_round_trip(arm, tmp_path):
    ch = copy.deepcopy(arm)
    ch.fat_layer.by_row["biceps_brachii.L"] = [0.004 + 0.001 * i for i in range(10)]
    back = read_character(publish(ch, tmp_path).path)
    assert [o.name for o in back.organs] == [o.name for o in ch.organs]
    for a, b in zip(ch.organs, back.organs, strict=True):
        assert np.allclose(a.points, b.points, atol=1e-6) and np.allclose(a.radii, b.radii)
        assert (a.kind, a.joint) == (b.kind, b.joint)
    assert back.fat_layer.by_owner == pytest.approx(ch.fat_layer.by_owner)
    assert back.fat_layer.by_row["biceps_brachii.L"] == pytest.approx(ch.fat_layer.by_row["biceps_brachii.L"])
    assert np.allclose(BodyField(back).at_pose().fat, BodyField(ch).at_pose().fat)
