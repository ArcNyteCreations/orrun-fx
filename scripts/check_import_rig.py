# SPDX-License-Identifier: GPL-3.0-or-later
"""Rig a body mesh as File > Import Body does and print the pose checks as JSON, numbers only.

    python scripts/check_import_rig.py body.obj [--up auto] [--height 1.70] [--anatomy]

Run it with this checkout's orrunfx installed, or its ``src`` folder on PYTHONPATH.

For bodies that may not leave a machine (licensed ones): nothing of the mesh is written or printed. Checks: joints
under the skin, volume change and edge stretch at elbow 90, knee 60, shoulder 90 and fist, left and right
(docs/plans/import-body-rig.md, gate B3).

``--anatomy`` also makes the character package (in a temporary folder, removed at the end), poses it with its bones,
muscles and fat under the skin, as the Pose tool does, and edits its muscles as the ``char_body`` commands do."""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import shutil
import sys
import tempfile
import time

import numpy as np

FINGERS = ("index", "middle", "ring", "pinky")


def poses(sk, sd: str) -> dict:
    def to(joint, dof, deg):
        return {joint: {dof: deg - next(d.rest for d in sk.joint(joint).dofs if d.name == dof)}}

    fist = {j: {"flexion": 0.9 * sk.joint(j).dofs[0].max} for f in FINGERS for j in (f"{sd}_{f}{i}" for i in (1, 2, 3))}
    return {"elbow_90": to(f"{sd}_lowarm", "flexion", 90), "knee_60": to(f"{sd}_lowleg", "flexion", 60),
            "shoulder_90": to(f"{sd}_uparm", "abduction", 90), "fist": fist}  # fmt: skip


def surface(q, f, e, rest, V0) -> dict:
    from orrunfx.skeleton import body as B

    ok = rest > 1e-9
    s = np.linalg.norm(q[e[:, 0]] - q[e[:, 1]], axis=1)[ok] / rest[ok]
    return {"volume_pct": round(100 * (B.mesh_volume(q, f) / V0 - 1), 3), "stretch_max": round(float(s.max()), 3),
            "stretch_p99_9": round(float(np.percentile(s, 99.9)), 3), "edges_over_3": int((s > 3).sum())}  # fmt: skip


@contextlib.contextmanager
def private_folder():
    """A temporary folder that is gone afterwards, or said to be left: the body in it may be licensed."""
    tmp = tempfile.mkdtemp(prefix="check-import-rig-")
    try:
        yield tmp
    finally:
        for _ in range(20):  # Windows holds a closed process's files a moment longer
            shutil.rmtree(tmp, ignore_errors=True)
            if not os.path.exists(tmp):
                break
            time.sleep(0.5)
        else:
            print(f"NOT REMOVED, delete it by hand (it holds the body): {tmp}", file=sys.stderr)


def anatomy(mesh: str, up: str, height: float) -> dict:
    """The package's own bones and muscles: how many, what they do to the posed skin, and whether they can be edited."""
    from pathlib import Path

    from orrunfx.character.core.muscles import MuscleField
    from orrunfx.character.core.package import publish, read_character

    from orrunfx.character.import_body import import_package
    from orrunfx.core.liveflesh import FleshProcess
    from orrunfx.skeleton import body as B
    from orrunfx.skeleton import from_character

    with private_folder() as tmp:
        t0 = time.time()
        package, _ = import_package(mesh, "check", Path(tmp), up, height, look=False)
        ch = read_character(package)
        sk, v = from_character(ch), np.asarray(ch.body.points, np.float64)
        f = np.asarray(ch.body.face_indices, np.int64).reshape(-1, 3)
        e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
        rest, V0 = np.linalg.norm(v[e[:, 0]] - v[e[:, 1]], axis=1), B.mesh_volume(v, f)
        out: dict = {"package_seconds": round(time.time() - t0, 1), "muscles": len(ch.muscles),
                     "bones": sum(len(s.bone_chains) + len(s.extra_segments) for s in ch.joint_specs),
                     "ligaments": len(ch.ligaments), "poses": {}}  # fmt: skip
        flesh, build = FleshProcess(), ("check", package, (0.0, 0.0, 0.0), {}, "cpu")
        try:
            t0 = time.time()
            still = flesh.pose(build, {})[0]
            out["flesh_build_seconds"] = round(time.time() - t0, 1)
            out["rest_moved_mm"] = round(1000 * float(np.linalg.norm(still - v, axis=1).max()), 3)
            for sd in "lr":
                for name, pose in poses(sk, sd).items():
                    euler = {k: list(x) for k, x in B.pose_rotations(sk, pose).items()}
                    q, _, ms = flesh.pose(build, euler)
                    q = np.asarray(q, np.float64)
                    skinned = B.skin_points(sk, v, ch.body.joint_indices, ch.body.joint_weights,
                                            sk.world(sk.local_from_dofs(pose)))  # fmt: skip
                    off = 1000 * np.linalg.norm(q - skinned, axis=1)
                    out["poses"][f"{sd}_{name}"] = {
                        **surface(q, f, e, rest, V0), "finite": bool(np.isfinite(q).all()), "ms": round(ms),
                        "moved_by_anatomy_mm": [round(float(np.percentile(off, p)), 2) for p in (50, 99, 100)],
                    }  # fmt: skip
            arm = [m.name for m in ch.muscles if "l_lowarm" in (m.origin_joint, m.insertion_joint)]
            bend = {k: list(x) for k, x in B.pose_rotations(sk, poses(sk, "l")["elbow_90"]).items()}
            a, b = (np.asarray(flesh.pose(build, bend, act)[0]) for act in (None, dict.fromkeys(arm, 1.0)))
            out["arm_muscles_tensed_move_skin_mm"] = round(1000 * float(np.linalg.norm(a - b, axis=1).max()), 2)
        finally:
            flesh.close()
        # what add_muscle and set_muscle do, without their anatomy report: change the list, publish, read it back
        import copy

        extra = copy.deepcopy(next(m for m in ch.muscles if m.name == arm[0]))
        extra.name, volume = "check_extra", MuscleField(ch).rest_volume[arm[0]]
        ch.muscles.append(extra)
        ch.muscles[0].radii, ch.muscles[0].rest_volume = ch.muscles[0].radii * 1.2, None
        again = read_character(publish(ch, Path(tmp), note="check").path)
        out["edited"] = {
            "muscles": len(again.muscles),
            "first_radius_ratio": round(float(np.max(again.muscles[0].radii) / (np.max(ch.muscles[0].radii) / 1.2)), 3),
            "skin_unchanged": bool(np.abs(again.body.points - v).max() < 1e-6),
            "copied_volume_cm3": round(1e6 * volume, 2),
        }
        return out


def main() -> None:
    from orrunfx.character.import_body import read_body, rig_body, upright
    from orrunfx.skeleton import body as B

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mesh")
    ap.add_argument("--up", default="auto")
    ap.add_argument("--height", type=float, default=0.0)
    ap.add_argument("--anatomy", action="store_true")
    a = ap.parse_args()
    v, f = read_body(a.mesh)
    v, done = upright(v, f, a.up, a.height)
    before, t0 = v.tobytes(), time.time()
    att, report = rig_body(v, f)
    report.pop("sizes")
    out = {
        **done,
        **report,
        "seconds": round(time.time() - t0, 1),
        "rest_unchanged": v.tobytes() == before,
        "poses": {},
    }
    sk, e = att.skeleton, np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    rest = np.linalg.norm(v[e[:, 0]] - v[e[:, 1]], axis=1)
    V0 = B.mesh_volume(v, f)
    for sd in "lr":
        for name, pose in poses(sk, sd).items():
            q = B.skin_points(sk, v, att.joint_indices, att.joint_weights, sk.world(sk.local_from_dofs(pose)))
            out["poses"][f"{sd}_{name}"] = {
                **surface(q, f, e, rest, V0),
                "allowed_by_limits": not B.limit_violations(sk, pose),
            }  # fmt: skip
    if a.anatomy:
        out["anatomy"] = anatomy(a.mesh, a.up, a.height)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
