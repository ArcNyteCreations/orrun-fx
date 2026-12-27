# SPDX-License-Identifier: GPL-3.0-or-later
"""Bendy bones and what a bone takes from its parent, against Blender's own answers (scripts/blender_bones.py made them)."""

import gzip
import json
from pathlib import Path

import numpy as np

from orrunfx.rig import bendy as BB
from orrunfx.rig import bone_constraints as BC

DATA = json.loads(gzip.decompress((Path(__file__).parents[1] / "data" / "bone_settings.json.gz").read_bytes()))
B = DATA["bones"]
NAMES, REST, LONG = B["names"], np.array(B["rest"]), B["lengths"]


def beside(M: np.ndarray, of: str, name: str, bendy: bool, end: bool) -> BB.Beside:
    b, k = NAMES.index(of), NAMES.index(name)
    m = np.linalg.inv(M[b]) @ M[k]
    return BB.Beside(m[:3, 3] + (m[:3, 1] * LONG[k] if end else 0.0), m[:3, :3], bendy)


def test_bendy_pieces_lie_where_blenders_do():
    for n, case in enumerate(DATA["bendy"]):
        b = case["bone"]
        for M, key, values in ((np.array([case["pose"][k] for k in NAMES]), "at", case["values"]), (REST, "rest", {})):
            before = beside(M, b, "root", False, False) if b == "b" else beside(M, b, "b", True, False)
            after = beside(M, b, "c", case["both"], True) if b == "b" else None
            got = BB.pieces(LONG[NAMES.index(b)], {**values, "segments": case["segments"]}, before, after)
            want = np.array(case[key])
            mm = 1000 * np.linalg.norm(got[:, :3, 3] - want[:, :3, 3], axis=1).max()
            turn = np.degrees(np.linalg.norm(got[:, :3, :3] - want[:, :3, :3], axis=(1, 2))).max()
            assert mm < 0.1 and turn < 0.05, (n, b, key, mm, turn, case["segments"], case["both"], case["values"])


def test_a_bone_takes_from_its_parent_what_blenders_does():
    parents = [NAMES.index(p) if p else -1 for p in B["parents"]]
    for n, case in enumerate(DATA["inherit"]):
        takes = {i: (case["rotation"][k], case["scale"][k].lower()) for i, k in enumerate(NAMES)}
        bones = BC.Bones(NAMES, parents, REST, np.array(LONG), np.tile([0.0, 1.0, 0.0], (len(NAMES), 1)), takes=takes)
        got = BC.Pose(bones, np.array([case["local"][k] for k in NAMES]), {}).matrix
        want = np.array([case["pose"][k] for k in NAMES])
        for i, k in enumerate(NAMES):
            assert np.abs(got[i] - want[i]).max() < 1e-4, (n, k, case["rotation"][k], case["scale"][k], got[i], want[i])
