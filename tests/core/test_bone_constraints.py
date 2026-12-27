# SPDX-License-Identifier: GPL-3.0-or-later
"""Every bone constraint against Blender's own answer on the same bones (scripts/blender_bone_constraints.py made the answers)."""

import gzip
import json
from pathlib import Path

import numpy as np
import pytest

from orrunfx.anim.curve_path import Path as Curve
from orrunfx.rig import bone_constraints as BC

DATA = json.loads(gzip.decompress((Path(__file__).parents[1] / "data" / "bone_constraints.json.gz").read_bytes()))
NAMES = DATA["bones"]["names"]


def skeleton() -> BC.Bones:
    b = DATA["bones"]
    along = np.tile([0.0, 1.0, 0.0], (len(NAMES), 1))
    return BC.Bones(
        NAMES, [NAMES.index(p) if p else -1 for p in b["parents"]], np.array(b["rest"]), np.array(b["lengths"]), along
    )


def ours(case) -> np.ndarray:
    things = {k: BC.Thing(np.array(case[k])) for k in ("empty", "other")}
    curve = Curve.of(case["curve"]) if "curve" in case else None
    host = BC.Host(
        thing=lambda n, b: things.get(n), curve=lambda n: curve, surface=lambda n: (case["points"], case["tris"])
    )
    c = {
        "type": case["kind"],
        "id": "a",
        "influence": case["influence"],
        **{k: v for k, v in case["settings"].items() if v is not None},
    }
    local = np.array([case["local"][n] for n in NAMES])
    return BC.Pose(skeleton(), local, {NAMES.index("c"): [c]}, np.array(case["space"]), host).matrix


def off(a, b) -> tuple[float, float]:
    """(millimetres, degrees) apart, the size counted as millimetres on a bone of 10 cm."""
    A, B = (m[:, :3, :3] / np.linalg.norm(m[:, :3, :3], axis=1, keepdims=True) for m in (a, b))
    turn = np.degrees(2 * np.arcsin(np.clip(np.linalg.norm(A - B, axis=(1, 2)) / 8**0.5, 0, 1))).max()
    size = np.abs(np.linalg.norm(a[:, :3, :3], axis=1) - np.linalg.norm(b[:, :3, :3], axis=1)).max() * 100
    return max(np.linalg.norm(a[:, :3, 3] - b[:, :3, 3], axis=1).max() * 1000, size), turn


# Blender turns a bone on a path between the turns it keeps at the curve's points; we take the curve's own direction there
LOOSE = {"follow_path": (1.0, 0.05)}


@pytest.mark.parametrize("kind", [k for k in BC.TYPES if k not in ("action", "ik")])
def test_the_same_as_blender(kind):
    far, wide = LOOSE.get(kind, (0.1, 0.01))
    for n, case in enumerate(c for c in DATA["cases"] if c["kind"] == kind):
        mm, deg = off(ours(case), np.array([case["result"][k] for k in NAMES]))
        assert mm < far and deg < wide, (n, mm, deg, case["settings"], case["influence"])


def test_a_limb_reaches_as_blenders_does():
    """Elbow and hand in the same places. How far each bone rolls about itself is a choice: ours keep the pose's."""
    B, b, c = skeleton(), NAMES.index("b"), NAMES.index("c")
    for n, case in enumerate(c for c in DATA["cases"] if c["kind"] == "ik"):
        G, W, space = np.array([case["result"][k] for k in NAMES]), ours(case), np.array(case["space"])
        tip = [m[c, :3, 3] + m[c, :3, 1] * B.lengths[c] for m in (W, G)]
        s = case["settings"]
        goal = np.array(case["empty"]) if "target" in s else space @ G[NAMES.index(s["bone"])]
        far = np.linalg.norm(goal[:3, 3] - (space @ G[b])[:3, 3]) > B.lengths[[b, c]].sum()
        gap = max(np.linalg.norm(W[c, :3, 3] - G[c, :3, 3]), np.linalg.norm(tip[0] - tip[1])) * 1000
        assert gap < (5.0 if far else 0.3), (n, gap, s)  # out of reach Blender stops a little short of straight


def test_a_twist_bone_waits_for_the_chain_that_carries_it():
    """With ``tail`` off one bone more than the chain's length bends; what hangs on that one is placed after it."""
    names = ["root", "up", "twist", "low", "hand"]
    parents = [-1, 0, 1, 1, 3]
    rest = np.tile(np.eye(4), (5, 1, 1))
    rest[:, 1, 3] = [0.0, 0.1, 0.2, 0.4, 0.7]
    rest[3:, 2, 3] = [0.02, 0.0]
    B = BC.Bones(names, parents, rest, np.array([0.1, 0.3, 0.1, 0.3, 0.1]), np.tile([0.0, 1.0, 0.0], (5, 1)))
    local = np.tile(np.eye(4), (5, 1, 1))
    goal = np.eye(4)
    goal[:3, 3] = [0.3, 0.3, 0.1]
    host = BC.Host(thing=lambda n, b: BC.Thing(goal))
    got = BC.Pose(B, local, {4: [{"type": "ik", "id": "a", "target": "x", "chain": 2, "tail": False}]}, np.eye(4), host).matrix
    assert np.linalg.norm(got[4, :3, 3] - goal[:3, 3]) < 1e-3
    assert np.allclose(np.linalg.inv(got[1]) @ got[2], np.linalg.inv(rest[1]) @ rest[2], atol=1e-9)
