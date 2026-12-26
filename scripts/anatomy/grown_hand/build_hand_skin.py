# SPDX-License-Identifier: GPL-3.0-or-later
"""Build ``src/orrunfx/character/core/data/grown_hand_skin.npz``: the left hand's skin template that grown hands register to
their bones (docs/characters/grown/README.md, "Skin template").

    python -I scripts/anatomy/grown_hand/build_hand_skin.py <mpfb2 folder> src/orrunfx/character/core/data/grown_hand_skin.npz

``<mpfb2 folder>`` is MakeHuman's MPFB2 asset folder (CC0 1.0), as bundled with NAVER Labs' Anny
(https://github.com/naver/anny, ``src/anny/data/mpfb2``; Anny's code is Apache 2.0, its MPFB2 assets CC0). Only
these CC0 files are read: ``3dobjs/base.obj`` (the base mesh), ``mesh_metadata/basemesh_vertex_groups.json`` (the
joint cubes and the body group) and ``rigs/standard/weights.default.json`` (skin weights). Anny's optional
SMPL-X topology is non-commercial and is never read.

Output (metres, MakeHuman's own frame; the grown hand registers it at run time):

- ``v`` (V, 3), ``f`` (F, 3): the left hand and forearm up to ``REACH`` m from the wrist, quads split, open at the
  forearm cut (``cut`` (C,): its boundary loop, in order);
- ``joints`` (21, 3) in the grown hand's joint order (``JOINTS``), from MakeHuman's joint cubes; ``elbow`` (3,);
- ``w`` (V, 17) float32: skin weights per part (``PARTS``: forearm, palm, then three segments per digit, thumb
  first), each row summing to 1.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

JOINTS = ["wrist"] + [f"{d}{k}" for d in ("index", "middle", "ring", "pinky") for k in ("1", "2", "3", "_null")]
JOINTS += ["thumb1", "thumb2", "thumb3", "thumb_null"]
DIGIT_MH = {"thumb": 1, "index": 2, "middle": 3, "ring": 4, "pinky": 5}  # MakeHuman's finger numbers
PARTS = ["forearm", "palm"] + [f"{d}{s}" for d in DIGIT_MH for s in (1, 2, 3)]
REACH = 0.06  # forearm kept this far up from the wrist (the grown skin is cut at 4.5 cm)
DM = 0.1  # MakeHuman's base mesh is in decimetres


def _joint_names() -> dict:
    m = {"wrist": "joint-l-hand"}
    for d, n in DIGIT_MH.items():
        names = ("1", "2", "3", "_null")
        for k, s in zip(names, range(1, 5), strict=False):
            m[f"{d}{k}"] = f"joint-l-finger-{n}-{s}"
    return m


def _boundary_loop(f: np.ndarray) -> np.ndarray:
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    key = {}
    for a, b in e:
        key[(a, b)] = key.get((a, b), 0) + 1
    border = [(a, b) for a, b in key if (b, a) not in key]
    nxt = dict(border)
    start = border[0][0]
    loop = [start]
    while nxt[loop[-1]] != start:
        loop.append(nxt[loop[-1]])
    if len(loop) != len(border):
        raise ValueError(f"the cut is not one loop ({len(loop)} of {len(border)} edges)")
    return np.array(loop, np.int64)


def build(mpfb2: Path) -> dict:
    v, faces = [], []
    for line in (mpfb2 / "3dobjs" / "base.obj").read_text().splitlines():
        if line.startswith("v "):
            v.append([float(x) for x in line.split()[1:4]])
        elif line.startswith("f "):
            faces.append([int(t.split("/")[0]) - 1 for t in line.split()[1:]])
    v = np.asarray(v) * DM
    groups = json.loads((mpfb2 / "mesh_metadata" / "basemesh_vertex_groups.json").read_text())

    def rng(name):
        return np.concatenate([np.arange(a, b + 1) for a, b in groups[name]])

    nbody = int(rng("body").max()) + 1
    jmap = _joint_names()
    joints = np.array([v[rng(jmap[j])].mean(0) for j in JOINTS])
    elbow = v[rng("joint-l-elbow")].mean(0)
    wrist = joints[0]
    fore = (wrist - elbow) / np.linalg.norm(wrist - elbow)

    weights = json.loads((mpfb2 / "rigs" / "standard" / "weights.default.json").read_text())["weights"]
    w = np.zeros((nbody, len(PARTS)))
    bone_part = {"lowerarm01.L": "forearm", "lowerarm02.L": "forearm", "wrist.L": "palm"}
    bone_part.update({f"metacarpal{k}.L": "palm" for k in range(1, 5)})
    for d, n in DIGIT_MH.items():
        for s in (1, 2, 3):
            bone_part[f"finger{n}-{s}.L"] = f"{d}{s}"
    for bone, part in bone_part.items():
        for i, x in weights.get(bone, []):
            if i < nbody:
                w[i, PARTS.index(part)] += x
    tri = []
    for q in faces:
        if max(q) >= nbody:
            continue
        tri += [[q[0], q[1], q[2]]] + ([[q[0], q[2], q[3]]] if len(q) == 4 else [])
    tri = np.asarray(tri, np.int64)
    # keep the left arm from REACH up the forearm on: a face is kept when all its corners are on the hand's side
    along = (v[:nbody] - wrist) @ fore
    keep_v = (along > -REACH) & (w.sum(1) > 0) & (v[:nbody, 0] > 0)
    tri = tri[keep_v[tri].all(1)]
    used, inv = np.unique(tri, return_inverse=True)
    tri = inv.reshape(-1, 3)
    vv, ww = v[used], w[used]
    ww[ww.sum(1) == 0, 0] = 1.0
    ww /= ww.sum(1, keepdims=True)
    # one connected piece (drop anything the crop left floating)
    lab = np.arange(len(vv))

    def find(i):
        while lab[i] != i:
            lab[i] = lab[lab[i]]
            i = lab[i]
        return i

    for a, b in np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]]]):
        ra, rb = find(a), find(b)
        if ra != rb:
            lab[ra] = rb
    roots = np.array([find(i) for i in range(len(vv))])
    main = np.bincount(roots).argmax()
    tri = tri[roots[tri[:, 0]] == main]
    used, inv = np.unique(tri, return_inverse=True)
    tri = inv.reshape(-1, 3)
    vv, ww = vv[used], ww[used]
    return {
        "v": vv,
        "f": tri,
        "cut": _boundary_loop(tri),
        "joints": joints,
        "elbow": elbow,
        "w": ww.astype(np.float32),
        "parts": np.array(PARTS),
        "joint_names": np.array(JOINTS),
    }


def main(argv: list[str]) -> None:
    out = build(Path(argv[0]))
    np.savez_compressed(argv[1], **out)
    print(f"{argv[1]}: {len(out['v'])} vertices, {len(out['f'])} triangles, cut loop {len(out['cut'])}")


if __name__ == "__main__":
    main(sys.argv[1:])
