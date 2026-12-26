"""Skin in a fold moves with the skin around it (flesh/folds.py)."""

import numpy as np
import pytest

from orrunfx.character.core.flesh.folds import FULL, RADIUS, REACH, FoldFill


def patch(step: float, size: float = 0.1):
    """A flat square of skin, its triangles facing up."""
    n = round(size / step) + 1
    x, y = np.meshgrid(np.linspace(0, size, n), np.linspace(0, size, n), indexing="ij")
    at = np.arange(n * n).reshape(n, n)
    a, b, c, d = at[:-1, :-1].ravel(), at[1:, :-1].ravel(), at[1:, 1:].ravel(), at[:-1, 1:].ravel()
    return np.stack([x, y, 0 * x], -1).reshape(-1, 3), np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)])


def bulge(p):
    """A muscle's own bulge, 3 mm high and smooth."""
    return np.outer(0.003 * np.exp(-((p[:, 0] - 0.05) ** 2 + (p[:, 1] - 0.05) ** 2) / 0.04**2), [0, 0, 1.0])


@pytest.mark.parametrize("step", [0.004, 0.001])
def test_a_thrown_spot_follows_its_neighbours_and_the_rest_is_untouched(step):
    p, f = patch(step)
    up = np.tile([0.0, 0.0, 1.0], (len(p), 1))
    r = np.linalg.norm(p[:, :2] - [0.05, 0.05], axis=1)
    move = bulge(p)
    spot = r < 0.006
    move[spot] += np.where(p[spot, :1] < 0.05, -0.03, 0.03) * [1.0, 0.0, 0.0]  # neighbours sent opposite ways
    got, n = FoldFill(p, f, up)(p, p + move, up)
    far = r > 0.006 + REACH * RADIUS + 1e-6
    assert np.array_equal(got[far], (p + move)[far])
    assert np.linalg.norm(got - p - bulge(p), axis=1).max() < 0.0006  # 30 mm before, the bulge itself kept
    assert np.allclose(np.linalg.norm(n, axis=1), 1.0)


def test_muscle_sized_movement_is_left_alone():
    p, f = patch(0.004)
    up = np.tile([0.0, 0.0, 1.0], (len(p), 1))
    q = p + bulge(p) / 0.003 * 0.99 * FULL
    got, n = FoldFill(p, f, up)(p, q, up)
    assert got is q and n is up


def test_a_normal_that_turns_over_is_not_trusted():
    p, f = patch(0.004)
    up = np.tile([0.0, 0.0, 1.0], (len(p), 1))
    flipped, move = up.copy(), bulge(p)
    spot = np.linalg.norm(p[:, :2] - [0.05, 0.05], axis=1) < 0.006
    flipped[spot] *= -1.0
    move[spot] *= -1.0
    got, n = FoldFill(p, f, up)(p, p + move, flipped)
    assert (got[spot, 2] > 0.002).all() and (n[spot, 2] > 0.99).all()


def test_a_body_still_builds_without_scipy(monkeypatch):
    from orrunfx_arm_character import anatomy_arm

    from orrunfx.character.core.flesh import folds
    from orrunfx.character.core.flesh.solver import FleshSettings, FleshSolver

    ch = anatomy_arm(splats=False)
    for there in (True, False):
        monkeypatch.setattr(folds, "available", lambda there=there: there)
        s = FleshSolver(FleshSettings.preset("crowd"))
        s.build(ch, "cpu")
        s.set_pose(ch.skeleton.bind)
        s.step_frame()
        assert (s.folds is not None) == there


def test_a_bent_knee_and_elbow_have_no_thrown_skin():
    """Our own body: the shipped field threw spots over 20 mm in both folds."""
    from orrunfx.character.core.flesh.solver import FleshSettings, FleshSolver
    from orrunfx.character.core.full_body import zanatomy_body
    from orrunfx.character.core.muscles import pose_world

    ch = zanatomy_body(ligaments=False)
    worst = {}
    for fill in (False, True):
        s = FleshSolver(FleshSettings.preset("crowd", fill_folds=fill))
        s.build(ch, "cpu")
        s.set_pose(ch.skeleton.bind)
        s.step_frame()
        assert np.linalg.norm(s.points() - ch.body.points, axis=1).max() < 1e-5  # rest stays rest
        for joint in ("l_lowarm", "l_lowleg"):
            s.set_pose(pose_world(ch, {joint: {"flexion": 80.0}}))
            s.step_frame()
            worst[joint, fill] = 1000 * np.linalg.norm(s.points() - s.anchors(), axis=1).max()
    print(worst)
    for joint in ("l_lowarm", "l_lowleg"):
        assert worst[joint, True] < 10.0 < worst[joint, False]
