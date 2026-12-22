# SPDX-License-Identifier: GPL-3.0-or-later
"""Z-Anatomy's back and abdomen muscles moved into the BodyParts3D atlas.

Both sets show the same person, posed a little differently: each bone is laid on its twin (turned, moved, scaled), and the
muscles follow the bones round them smoothly."""
import numpy as np
import trimesh
from bp3d import load
from scipy.spatial import cKDTree

from orrunfx.flesh.fit import Spline, whole
from orrunfx.flesh.shapes import ORD

TWINS = {"Sacrum": "Sacrum", "Body of sternum": "Body of sternum", **{f"Vertebra T{i + 1}": f"{o} thoracic vertebra" for i, o in enumerate(ORD)},
         **{f"Vertebra L{i + 1}": f"{o} lumbar vertebra" for i, o in enumerate(ORD[:5])}}
for s, side in (("l", "Left"), ("r", "Right")):
    TWINS |= {f"{n}.{s}": f"{side} {n.lower()}" for n in ("Humerus", "Scapula", "Hip bone", "Femur", "Clavicle", *(f"{o} rib" for o in ORD))}


def on_twin_bones(zip_, raw, names):
    """name -> (vertices [mm], faces) of the muscles, in the atlas"""
    d, twins = np.load(raw), load(zip_, list(TWINS.values()))
    pick = lambda v, f, n: trimesh.Trimesh(v, f, process=False).sample(n, seed=0)  # noqa: E731
    at, by = [], []
    for a, b in TWINS.items():
        p, goal = pick(d[a + "|v"].astype(float), d[a + "|f"], 3000), pick(*twins[b], 20000)
        q, tree = p * 1000 + 0.0, cKDTree(goal)
        q += goal.mean(0) - q.mean(0)
        for _ in range(60):
            q = whole(p, goal[tree.query(q)[1]])[0]
        off = tree.query(q)[0]
        if np.quantile(off, 0.9) > 4:
            print(f"{a}: does not lie on its twin ({np.quantile(off, 0.9):.1f} mm), left out")
            continue
        k = trimesh.points.remove_close(p * 1000, 15.0)[1]
        at.append(1000 * p[k])
        by.append(q[k] - 1000 * p[k])
    at, by, data = np.concatenate(at), np.concatenate(by), {}
    print(len(at), "bone points; shift", np.linalg.norm(by, axis=1).round().min(), "to", np.linalg.norm(by, axis=1).round().max(), "mm")
    for n in [k[:-2] for k in d if "muscle" in k and k.endswith("|v")]:
        v = 1000 * d[n + "|v"].astype(float)
        near = np.argsort(cKDTree(v).query(at)[0])[:2500]
        c = by[near].mean(0)
        name = ("Left " if n.endswith(".l") else "Right ") + n[:-2].replace(" muscle", "").lower()
        v, f = v + c + Spline(at[near], by[near] - c)(v), d[n + "|f"]
        if trimesh.Trimesh(v, f, process=False).volume < 0:  # mirrored in Z-Anatomy, so its faces point inwards
            f = f[:, ::-1]
        data[name] = v, f
    return {n: data[n] for n in names}

