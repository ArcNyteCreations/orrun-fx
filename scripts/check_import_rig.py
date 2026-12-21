# SPDX-License-Identifier: GPL-3.0-or-later
"""Rig a body mesh as File > Import Body does and print the pose checks as JSON, numbers only.

    python scripts/check_import_rig.py body.obj [--up auto] [--height 1.70]

Run it with this checkout's orrunfx and splatchar installed, or both ``src`` folders on PYTHONPATH.

For bodies that may not leave a machine (licensed ones): nothing of the mesh is written or printed. Checks: joints
under the skin, volume change and edge stretch at elbow 90, knee 60, shoulder 90 and fist, left and right
(docs/plans/import-body-rig.md, gate B3)."""

from __future__ import annotations

import argparse
import json
import time

import numpy as np

FINGERS = ("index", "middle", "ring", "pinky")


def poses(sk, sd: str) -> dict:
    def to(joint, dof, deg):
        return {joint: {dof: deg - next(d.rest for d in sk.joint(joint).dofs if d.name == dof)}}

    fist = {j: {"flexion": 0.9 * sk.joint(j).dofs[0].max} for f in FINGERS for j in (f"{sd}_{f}{i}" for i in (1, 2, 3))}
    return {"elbow_90": to(f"{sd}_lowarm", "flexion", 90), "knee_60": to(f"{sd}_lowleg", "flexion", 60),
            "shoulder_90": to(f"{sd}_uparm", "abduction", 90), "fist": fist}  # fmt: skip


def main() -> None:
    from orrunfx.character.import_body import read_body, rig_body, upright
    from orrunfx.skeleton import body as B

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mesh")
    ap.add_argument("--up", default="auto")
    ap.add_argument("--height", type=float, default=0.0)
    a = ap.parse_args()
    v, f = read_body(a.mesh)
    v, done = upright(v, f, a.up, a.height)
    before, t0 = v.tobytes(), time.time()
    att, report = rig_body(v, f)
    report.pop("sizes")
    out = {**done, **report, "seconds": round(time.time() - t0, 1), "rest_unchanged": v.tobytes() == before, "poses": {}}
    sk, e = att.skeleton, np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    rest = np.linalg.norm(v[e[:, 0]] - v[e[:, 1]], axis=1)
    ok, V0 = rest > 1e-9, B.mesh_volume(v, f)
    for sd in "lr":
        for name, pose in poses(sk, sd).items():
            q = B.skin_points(sk, v, att.joint_indices, att.joint_weights, sk.world(sk.local_from_dofs(pose)))
            s = np.linalg.norm(q[e[:, 0]] - q[e[:, 1]], axis=1)[ok] / rest[ok]
            out["poses"][f"{sd}_{name}"] = {
                "volume_pct": round(100 * (B.mesh_volume(q, f) / V0 - 1), 3), "stretch_max": round(float(s.max()), 3),
                "stretch_p99_9": round(float(np.percentile(s, 99.9)), 3), "edges_over_3": int((s > 3).sum()),
                "allowed_by_limits": not B.limit_violations(sk, pose),
            }  # fmt: skip
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
