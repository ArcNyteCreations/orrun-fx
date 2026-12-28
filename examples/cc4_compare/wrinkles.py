# SPDX-License-Identifier: GPL-3.0-or-later
"""The moving wrinkles of a Character Creator 4 head, one expression after the other: with them, without them, and how long
each picture took. Head and neck only, in the lights of ``compare.py`` and at the exposure given there.

    python examples/cc4_compare/wrinkles.py body.fbx out --exposure 1.8"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from compare import VIEWS, build, eyes


def _both(**kw) -> dict:
    return {f"{k}{side}": v for k, v in kw.items() for side in ("Left", "Right")}


FACES = {"rest": {}, "brow_raise": {"browInnerUp": 1.0, **_both(browOuterUp=1.0)}, "frown": _both(browDown=1.0),
         "sneer": _both(noseSneer=1.0), "smile": _both(mouthSmile=1.0, cheekSquint=0.6), "blink": _both(eyeBlink=1.0),
         "pucker": {"mouthPucker": 1.0}, "jaw": {"jawOpen": 1.0}, "left_blink": {"eyeBlinkLeft": 1.0}}  # fmt: skip


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("file", type=Path)
    a.add_argument("out", type=Path)
    a.add_argument("--faces", default=",".join(FACES))
    a.add_argument("--exposure", type=float, default=0.0, help="stops, as compare.py prints it")
    a.add_argument("--spp", type=int, default=128)
    a.add_argument("--scale", type=float, default=0.75)
    a.add_argument("--view", default="face", choices=("face", "cheek"))
    a = a.parse_args()
    from orrunfx.core.commands import Engine

    a.out.mkdir(parents=True, exist_ok=True)
    e = Engine()
    t = time.perf_counter()
    got = e.import_body(str(a.file), "body")
    print(f"import {time.perf_counter() - t:.0f} s", *got["look"]["notes"], got.get("face"), sep="\n", flush=True)
    build(e, eyes(got["package"]))
    e.set_lighting(exposure=a.exposure)
    e.set_render_settings(max_bounces=8)
    names = a.faces.split(",")
    for i, n in enumerate(names):  # ten frames apart, each held
        still = dict.fromkeys({k for f in names for k in FACES[f]}, 0.0)
        for at in (10 * i, 10 * i + 5):
            e.face_shapes("body", {**still, **FACES[n]}, frame=at, seconds=0.0)
    e.save_scene(str(a.out / "wrinkles.orrun"))
    w, h = (round(x * a.scale) for x in VIEWS[a.view][2])
    for strength in (1.0, 0.0):
        if got["look"]["notes"] and any("moving wrinkles" in x for x in got["look"]["notes"]):
            e.character_wrinkles("body", strength=strength)
        for i, n in enumerate(names):
            t = time.perf_counter()
            out = a.out / f"{n}_{'with' if strength else 'without'}.png"
            e.render_final(str(10 * i + 2), str(out.resolve()), spp=a.spp, width=w, height=h, camera=a.view)
            print(f"{out.name}: {time.perf_counter() - t:.1f} s", flush=True)


if __name__ == "__main__":
    main()
