# SPDX-License-Identifier: GPL-3.0-or-later
"""Both free bodies, and one with its arms made straight, at Final quality: every number of the check, each muscle that changes by 2 % or more, and where along the
finger flexors it goes. slang-render cmd=experimental/flesh-body/arm_check.py app=true target=moonhome

    python experimental/flesh-body/arm_check.py [moves, as elbow,lying]"""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "slang-out"
BODIES = ROOT / "tests/data/bodies/makehuman.npz"


def straightened(p, faces):
    """A body with its elbows straightened, as many are made: the free ones all bend theirs by 35 degrees or more."""
    from orrunfx.flesh.check import turned
    from orrunfx.flesh.solver import skinned
    from splatchar.bodyrig import rig_mesh

    r = rig_mesh(p, faces)
    names, W, w = list(r.joints), r.bind.copy(), np.zeros((len(p), len(r.joints)))
    for s in ("l_", "r_"):
        a, b, c = (W[names.index(s + n), :3, 3] for n in ("uparm", "lowarm", "wrist"))
        axis = np.cross(c - b, b - a)
        W = turned(W, r.parents, names.index(s + "lowarm"), axis, np.arctan2(np.linalg.norm(axis), (b - a) @ (c - b)))
    for k in range(r.joint_indices.shape[1]):
        np.add.at(w, (np.arange(len(p)), r.joint_indices[:, k]), r.joint_weights[:, k])
    return skinned(p, w, W @ np.linalg.inv(r.bind))


def one(who: str, moves: str) -> None:
    from orrunfx.character.import_body import build_character
    from orrunfx.flesh.check import arm_bend, pose, run
    from orrunfx.flesh.model import TissueSettings
    from orrunfx.flesh.setup import prepare

    d = np.load(BODIES)
    p = d[f"{who.split('-')[0]}_points"].astype(float)
    ch, _ = build_character("body", straightened(p, d["faces"]) if "-" in who else p, d["faces"])
    keep = OUT / "flesh-keep" / who / "body.usda"
    if not moves:
        prepare(ch, str(keep), TissueSettings())
        return
    from orrunfx.flesh.solver import TissueSolver

    sys.path.insert(0, str(ROOT / "experimental/flesh-body"))
    from arm_line import show
    from where import muscle

    s = TissueSolver(prepare(ch, str(keep), TissueSettings(substeps=24)), ch)
    for m in moves.split(","):
        print("ARM", who, json.dumps(run(s, m)), flush=True)
        posed = pose(ch.skeleton, m, 1.0)
        show(who, m, ch.skeleton, s, posed)
        np.savez_compressed(OUT / f"arm-{who}-{m}.npz", seen=np.float32(s.points()), rig=np.float32(s.anchors()), world=posed, rest=np.float32(s.rest),
                            W=np.float32(s.W), faces=s.faces, bind=ch.skeleton.bind, joints=ch.skeleton.joints)  # to read the bend another way
        told = {f"{u} {f}": (arm_bend(ch.skeleton, s.W, s.rest, s.anchors(), s.points(), u, f), arm_bend(ch.skeleton, s.W, s.rest, None, s.points(), u, f, posed))
                for u in ((0, 1), (0, 0.6), (0.2, 0.8), (0.3, 1), (0.4, 0.8), (0.5, 1)) for f in ((0, 1), (0.2, 0.8), (0.4, 1))}
        print("  bend by part of the arm looked at (against the rig's skin, its bones):", told, flush=True)
        mod, J = s.model, s.model.J(s.nodes) / s.model.wanted
        vol = mod.m.tet_p[:, 9].astype(float)
        size, now = (np.bincount(mod.muscle + 1, k, len(mod.names) + 1)[1:] for k in (vol, vol * J))
        print("  muscles:", "; ".join(f"{n} ({1e6 * a:.0f} ml) {100 * (b / a - 1):+.1f}" for n, a, b in zip(mod.names, size, now, strict=True) if a > 0 and abs(b / a - 1) >= 0.02), flush=True)
        for n in ("Left flexor digitorum superficialis", "Left flexor digitorum profundus"):
            muscle(mod, s.nodes, s.world, n)
    s.close()


def main() -> None:
    if len(sys.argv) > 2:
        return one(*sys.argv[1:])
    moves = sys.argv[1] if len(sys.argv) > 1 else "elbow,lying,side,front,down,squat,back"

    def call(who, moves=""):
        env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(ROOT / "src"), str(ROOT / "packages/splatchar/src")])}
        return subprocess.Popen([sys.executable, __file__, who, moves], env=env)

    who = ("woman-straight", "woman", "heavy")
    for p in [call(w) for w in who]:
        p.wait()
    for w in who:
        call(w, moves).wait()


if __name__ == "__main__":
    main()
