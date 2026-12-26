# SPDX-License-Identifier: GPL-3.0-or-later
"""The straight-armed body's left deltoid with the arms to the side: with the rig's collarbones still, as every test move has
them, and raised by hand as a real one rises. slang-render cmd=experimental/flesh-body/deltoid.py app=true target=moonhome"""

import json
import os
import subprocess
import sys

import arm_check
import numpy as np
from scipy.spatial import KDTree

COLLAR = 14  # [degrees] of the 106 the arm is raised by


def one(who: str) -> None:
    from orrunfx.character.import_body import build_character
    from orrunfx.flesh import check
    from orrunfx.flesh.model import TissueSettings
    from orrunfx.flesh.setup import prepare
    from orrunfx.flesh.solver import TissueSolver
    from splatchar.rig import collar

    collar.ON = False  # raised by hand here, not by the rig
    check.MOVES["raised"] = ("Arms and collarbones raised", (("l_clavicle", (0, -1, 0), COLLAR), ("r_clavicle", (0, 1, 0), COLLAR),
                                                             ("l_uparm", (0, -1, 0), 106 - COLLAR), ("r_uparm", (0, 1, 0), 106 - COLLAR)))
    d = np.load(arm_check.BODIES)
    p = d[f"{who.split('-')[0]}_points"].astype(float)
    ch, _ = build_character("body", arm_check.straightened(p, d["faces"]) if "-" in who else p, d["faces"])
    s = TissueSolver(prepare(ch, str(arm_check.OUT / "flesh-keep" / who / "body.usda"), TissueSettings(substeps=24)), ch)
    for m in ("side", "raised"):
        print("DELTOID", who, json.dumps(check.run(s, m)), flush=True)
        mod = s.model
        J, vol = mod.J(s.nodes) / mod.wanted, mod.m.tet_p[:, 9].astype(float)
        size, now = (np.bincount(mod.muscle + 1, k, len(mod.names) + 1)[1:] for k in (vol, vol * J))
        print("  muscles:", "; ".join(f"{n} ({1e6 * a:.0f} ml) {100 * (b / a - 1):+.1f}" for n, a, b in zip(mod.names, size, now, strict=True) if a > 0 and ("deltoid" in n or abs(b / a - 1) >= 0.02)), flush=True)
        for i, n in enumerate(mod.names):
            if n == "Clavicular part of left deltoid":  # where it shrinks: along it, and beside which bone
                w = mod.muscle == i
                share, shapes = vol[w] * (1 - J[w]), bones(ch, who)
                c = mod.x[mod.tet[w]].mean(1)
                for b in ("Left clavicle", "Left scapula", "Left humerus"):
                    q = KDTree(np.asarray(shapes[b][0])).query(c)[0]
                    print("  lost ml by distance to", b, {f"{lo}-{hi} mm": round(1e6 * float(share[(q >= lo * 1e-3) & (q < hi * 1e-3)].sum()), 2) for lo, hi in ((0, 6), (6, 12), (12, 20), (20, 200))}, flush=True)
    s.close()


def bones(ch, who):
    from orrunfx.flesh.setup import fitted, shapes_of

    return shapes_of(fitted(ch, str(arm_check.OUT / "flesh-keep" / who / "body.usda")))


if __name__ == "__main__":
    if len(sys.argv) > 1:
        one(sys.argv[1])
    else:
        env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(arm_check.ROOT / "src"), str(arm_check.ROOT / "packages/splatchar/src")])}
        sys.exit(max(p.wait() for p in [subprocess.Popen([sys.executable, __file__, w], env=env) for w in ("woman-straight", "woman")]))
