# SPDX-License-Identifier: GPL-3.0-or-later
"""The drawn skin gives way to the cloth over it (cloth/tuck.py), on a round body in a loose tube of cloth."""

import numpy as np
import pytest

from orrunfx.cloth import tuck as T
from orrunfx.cloth.tuck_rays import hits


def tube(radius: float, low: float, high: float, around: int = 96, step: float = 0.01) -> tuple[np.ndarray, np.ndarray]:
    """An upright tube, faces outwards: points and triangles."""
    zs, a = np.arange(low, high + step / 2, step), 2 * np.pi * np.arange(around) / around
    x = np.array([[radius * np.cos(b), radius * np.sin(b), z] for z in zs for b in a])
    i = np.arange(len(zs) - 1)[:, None] * around + np.arange(around)
    j = np.arange(len(zs) - 1)[:, None] * around + (np.arange(around) + 1) % around
    return x, np.concatenate([np.stack([i, j, j + around], -1).reshape(-1, 3), np.stack([i, j + around, i + around], -1).reshape(-1, 3)])


@pytest.fixture(scope="module")
def body():
    return tube(0.10, 0.0, 1.0)


@pytest.fixture(scope="module")
def cloth():
    return tube(0.12, 0.3, 0.7, 48, 0.02)


@pytest.fixture(scope="module")
def tuck(body, cloth):
    return T.Tuck(*body, *cloth)


def test_only_what_lies_under_the_cloth_is_covered(body, tuck):
    z = body[0][tuck.under, 2]
    assert z.min() > 0.29 and z.max() < 0.71 and len(z) > 0.9 * 0.4 * len(body[0])


def test_skin_clear_of_the_cloth_is_left_alone(body, cloth, tuck):
    assert tuck(body[0], *cloth) is body[0]


def test_skin_that_came_through_goes_back_beneath(body, cloth, tuck):
    pressed = cloth[0].copy()  # a hand presses the cloth 3 cm in on one side
    near = np.exp(-(((pressed[:, 2] - 0.5) / 0.06) ** 2) - (np.arctan2(pressed[:, 1], pressed[:, 0]) / 0.6) ** 2)
    pressed[:, :2] *= 1 - (0.05 * near / 0.12)[:, None]
    out = tuck(body[0], pressed, cloth[1])
    n = body[0] * [1, 1, 0] / 0.10
    above = hits(out, n, np.zeros(len(out)), 0.1, pressed, cloth[1])
    under = tuck.under[np.abs(body[0][tuck.under, 2] - 0.5) < 0.15]
    assert (hits(body[0], n, np.zeros(len(out)), 0.1, pressed, cloth[1])[under] < 0).sum() > 50  # it did come through
    assert above[under].min() > 0.5 * T.UNDER
    moved = np.linalg.norm(out - body[0], axis=1)
    assert 0.025 < moved.max() < T.DEEP + 2 * T.UNDER and moved[body[0][:, 0] < -0.05].max() == 0.0
    steps = np.abs(moved[tuck.tris[:, 0]] - moved[tuck.tris[:, 1]])
    assert steps.max() < 0.006  # no steps in the skin


def test_cloth_that_lifts_away_shows_the_skin_as_it_is(body, cloth, tuck):
    assert tuck(body[0], cloth[0] + [0.0, 0.0, 2.0], cloth[1]) is body[0]


def test_a_fitted_outfit_is_what_moves_the_drawn_skin(monkeypatch, body, cloth, tuck):
    from types import SimpleNamespace as O

    r = {"name": "Ann_outfit", "character": "Ann", "pieces": ["coat"], "fit": {}}
    pressed = cloth[0] * [0.75, 0.75, 1.0]
    solver = O(objects={"coat": {}}, positions=lambda n: pressed, triangles=lambda n: cloth[1])
    sim = O(solvers={"cloth": solver}, scene=O(outfits=[r], garments=[O(name="coat")], settings=O(fps=24)))
    made = []
    monkeypatch.setattr(T, "of_outfit", lambda scene, name: made.append(name) or tuck)
    x = body[0].astype(np.float32)
    assert T.drawn(sim, "Ann", x) is x  # not fitted
    r["fit"] = {"key": "k"}
    out = T.drawn(sim, "Ann", x)
    assert out.dtype == np.float32 and np.abs(out - x).max() > 0.01
    T.drawn(sim, "Ann", x)
    assert made == ["Ann"]  # worked out once
    assert T.drawn(sim, "Bob", x) is x and T.drawn(O(solvers=sim.solvers), "Ann", x) is x


def test_the_gate_sees_skin_that_shows(body, cloth, tuck):
    from orrunfx.cloth.costume_gate import showing

    wide = cloth[0] * [1.0, 1.0, 1.0]
    assert showing(tuck, body[0], wide, cloth[1]) < 1e-5
    tight = cloth[0] * [0.7, 0.7, 1.0]  # the cloth lies in the body: all of the covered band shows, 20 cm wide and 40 cm tall
    assert 0.025 < showing(tuck, body[0], tight, cloth[1], pixel=0.004) < 0.05  # (less its outer parts: hands, on a person)


def test_only_cloth_over_a_point_pulls_it_in():
    """Rays from one side of a wrist reach the sleeve that lies in its other side, or cloth beyond it: that side gives way, not this one."""
    a, z = np.meshgrid(np.linspace(0, 2 * np.pi, 40, endpoint=False), np.linspace(0, 0.3, 31))
    x = np.column_stack([0.02 * np.cos(a).ravel(), 0.02 * np.sin(a).ravel(), z.ravel()])
    n = np.column_stack([np.cos(a).ravel(), np.sin(a).ravel(), 0 * a.ravel()])
    k = np.arange(30)[:, None] * 40 + np.arange(40)
    right = np.arange(30)[:, None] * 40 + (np.arange(40) + 1) % 40
    tris = np.concatenate([np.stack([k, right, right + 40], -1).reshape(-1, 3), np.stack([k, right + 40, k + 40], -1).reshape(-1, 3)])
    front = (n[:, 0] > 0.95) & (abs(x[:, 2] - 0.15) < 0.1)

    def kept(deep):
        return T._beneath(x, tris, n, np.where(front, deep + T.UNDER, 0.0)) > 0

    assert not kept(0.036).any()  # met 4 mm under the back
    assert not kept(0.055).any()  # met behind the back: a scarf beneath the jaw
    assert np.array_equal(kept(0.014), front)  # met 14 mm under this side


def test_cloth_under_the_chin_leaves_the_mouth_alone():
    """The floor of the mouth has cloth under it too, on the far side of the chin: drawn towards it, the lips went along."""
    def ball(r, n=24, inward=False):
        up, a = np.meshgrid(np.linspace(0.02, np.pi - 0.02, n), 2 * np.pi * np.arange(2 * n) / (2 * n), indexing="ij")
        p = r * np.column_stack([(np.sin(up) * np.cos(a)).ravel(), (np.sin(up) * np.sin(a)).ravel(), np.cos(up).ravel()])
        i, j = (q.ravel() for q in np.meshgrid(np.arange(n - 1), np.arange(2 * n), indexing="ij"))
        q = np.stack([i * 2 * n + j, (i + 1) * 2 * n + j, (i + 1) * 2 * n + (j + 1) % (2 * n), i * 2 * n + (j + 1) % (2 * n)], 1)
        t = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
        return p, t[:, ::-1] if inward else t

    (head, th), (mouth, tm) = ball(0.1), ball(0.08, inward=True)
    g = np.linspace(-0.3, 0.3, 61)
    x, y = (q.ravel() for q in np.meshgrid(g, g, indexing="ij"))
    i = np.arange(61 * 61).reshape(61, 61)
    q = np.stack([i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, 1:]], -1).reshape(-1, 4)
    sheet = np.column_stack([x, y, np.full(len(x), -0.097)]), np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
    roof = sheet[0] + [0.0, 0.0, 0.3]  # a hood over it all, so that everything counts as covered
    cloth = np.concatenate([sheet[0], roof]), np.concatenate([sheet[1], sheet[1] + len(x)])
    skin = np.concatenate([head, mouth])
    t = T.Tuck(skin, np.concatenate([th, tm + len(head)]), *cloth)
    assert not (t.under >= len(head)).any() and (t.under < len(head)).any()


def test_a_fold_that_dips_into_a_padded_seam_does_not_hang_out_of_it():
    from orrunfx.cloth.costume_gate import CAUGHT, verdict

    good = {"gap_mm": 2.0, "thick_mm": 3.0, "deep_mm": 0.0, "stretch": [0.0, 2.0, 4.0]}
    assert verdict("gambeson", {**good, "caught": {"coat": 3}}) == []
    assert verdict("gambeson", {**good, "caught": {"coat": CAUGHT, "belt": 1}}) == ["coat hangs out of its seams"]
