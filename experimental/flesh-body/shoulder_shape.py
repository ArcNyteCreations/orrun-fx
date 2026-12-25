# SPDX-License-Identifier: GPL-3.0-or-later
"""The left shoulder's outline from the front with the arms raised to the side, three ways: as on main before the elbow fix (the
flesh lifts the shoulder, the rig does not), now with the rig's collarbones still, and now with them raised by hand.
slang-render cmd=experimental/flesh-body/shoulder_shape.py app=true target=obelisk gpu=4090"""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "slang-out"
BEFORE = "02497a8"
COLLAR = 14  # [degrees] of the 106 the arm is raised by


def one(tag: str, who: str) -> None:
    from orrunfx.character.import_body import build_character
    from orrunfx.flesh import check
    from orrunfx.flesh.model import TissueSettings
    from orrunfx.flesh.setup import prepare
    from orrunfx.flesh.solver import TissueSolver

    check.MOVES["raised"] = ("Arms and collarbones raised", (("l_clavicle", (0, -1, 0), COLLAR), ("r_clavicle", (0, 1, 0), COLLAR),
                                                             ("l_uparm", (0, -1, 0), 106 - COLLAR), ("r_uparm", (0, 1, 0), 106 - COLLAR)))
    d = np.load(ROOT / "tests/data/bodies/makehuman.npz")
    ch, _ = build_character("body", d[f"{who}_points"].astype(float), d["faces"])
    s = TissueSolver(prepare(ch, str(OUT / "flesh-keep" / tag / who / "body.usda"), TissueSettings(substeps=24)), ch)
    names = list(ch.skeleton.joints)
    for m in ("side",) if tag == "before" else ("side", "raised"):
        print("SHAPE", tag, who, json.dumps(check.run(s, m)), flush=True)
        J, vol = s.model.J(s.nodes) / s.model.wanted, s.model.m.tet_p[:, 9].astype(float)
        size, now = (np.bincount(s.model.muscle + 1, k, len(s.model.names) + 1)[1:] for k in (vol, vol * J))
        print("  muscles:", "; ".join(f"{n} ({1e6 * a:.0f} ml) {100 * (b / a - 1):+.1f}" for n, a, b in zip(s.model.names, size, now, strict=True) if a > 0 and abs(b / a - 1) >= 0.02))
        for what, x in (("sim", s.points()), ("rig", s.anchors())):
            f, line = np.asarray(s.faces), []
            neck = ch.skeleton.bind[names.index("c_neck"), :3, 3]
            tri = x[f][x[f][:, :, 0].min(1) > 0.0]
            for u in np.arange(0.04, 0.34, 0.01):  # where the plane x = u cuts the skin: highest point
                a, b = tri[:, [0, 1, 2]].reshape(-1, 3), tri[:, [1, 2, 0]].reshape(-1, 3)
                hit = (a[:, 0] - u) * (b[:, 0] - u) < 0
                t = (u - a[hit, 0]) / (b[hit, 0] - a[hit, 0])
                z = a[hit, 2] + t * (b[hit, 2] - a[hit, 2])
                z = z[z > neck[2] - 0.25]
                line.append([round(1e3 * u), round(1e3 * float(z.max() - neck[2]), 1)] if len(z) else [round(1e3 * u), None])
            print("OUTLINE", tag, who, m, what, json.dumps(line), flush=True)
    s.close()


def main() -> None:
    if len(sys.argv) > 2:
        return one(*sys.argv[1:])
    old = OUT / "before"
    subprocess.run(["git", "fetch", "origin", "main"], cwd=ROOT, check=True)
    subprocess.run(["git", "worktree", "add", "--detach", str(old), BEFORE], cwd=ROOT, check=True)
    jobs = []
    for tag, tree in (("before", old), ("now", ROOT)):
        env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(tree / "src"), str(tree / "packages/splatchar/src")])}
        jobs += [subprocess.Popen([sys.executable, __file__, tag, who], env=env) for who in ("woman", "heavy")]
    bad = [p.wait() for p in jobs]
    subprocess.run(["git", "worktree", "remove", "--force", str(old)], cwd=ROOT)
    sys.exit(max(bad))


if __name__ == "__main__":
    main()
