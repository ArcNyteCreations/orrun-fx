# SPDX-License-Identifier: GPL-3.0-or-later
"""The left shoulder's shape with the arms raised to the side and forward, with the collarbones still and rising with the
arms (splatchar.rig.collar), on three bodies. slang-render cmd=experimental/flesh-body/shoulder_shape.py app=true target=moonhome"""

import base64
import json
import os
import subprocess
import sys
import zlib

import arm_check
import numpy as np


def one(tag: str, who: str) -> None:
    from orrunfx.character.import_body import build_character
    from orrunfx.flesh import check
    from orrunfx.flesh.model import TissueSettings
    from orrunfx.flesh.setup import prepare
    from orrunfx.flesh.solver import TissueSolver
    from splatchar.rig import collar

    collar.ON = tag == "rises"
    d = np.load(arm_check.BODIES)
    p = d[f"{who.split('-')[0]}_points"].astype(float)
    ch, _ = build_character("body", arm_check.straightened(p, d["faces"]) if "-" in who else p, d["faces"])
    s = TissueSolver(prepare(ch, str(arm_check.OUT / "flesh-keep" / tag / who / "body.usda"), TissueSettings(substeps=24)), ch)
    names = list(ch.skeleton.joints)
    for m in ("side", "front"):
        print("SHAPE", tag, who, json.dumps(check.run(s, m)), flush=True)
        J, vol = s.model.J(s.nodes) / s.model.wanted, s.model.m.tet_p[:, 9].astype(float)
        size, now = (np.bincount(s.model.muscle + 1, k, len(s.model.names) + 1)[1:] for k in (vol, vol * J))
        print("  muscles:", "; ".join(f"{n} ({1e6 * a:.0f} ml) {100 * (b / a - 1):+.1f}" for n, a, b in zip(s.model.names, size, now, strict=True) if a > 0 and abs(b / a - 1) >= 0.02))
        x, neck = s.points(), ch.skeleton.bind[names.index("c_neck"), :3, 3]  # only the shoulder: no more of the body is kept
        f = np.asarray(s.faces)
        c = x[f].mean(1) - neck
        f = f[(c[:, 0] > 0.03) & (c[:, 0] < 0.36) & (c[:, 2] > -0.16)]
        used, f = np.unique(f, return_inverse=True)
        for what, k in (("points", np.round(1e4 * (x[used] - neck)).astype(np.int16)), ("faces", f.reshape(-1, 3).astype(np.uint16))):
            print("SHOULDER", tag, who, m, what, base64.b64encode(zlib.compress(k.tobytes(), 9)).decode(), flush=True)
    s.close()


def main() -> None:
    if len(sys.argv) > 2:
        return one(*sys.argv[1:])
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(arm_check.ROOT / "src"), str(arm_check.ROOT / "packages/splatchar/src")])}
    bad = 0
    for who in ("woman-straight", "woman", "heavy"):
        bad = max(bad, *(p.wait() for p in [subprocess.Popen([sys.executable, __file__, tag, who], env=env) for tag in ("still", "rises")]))
    sys.exit(bad)


if __name__ == "__main__":
    main()
