# SPDX-License-Identifier: GPL-3.0-or-later
"""Rendered pictures of stones and marble on skin (docs/plans/stone-hide.md), not collected by pytest:

    python tests/app/stone_hide_shots.py [OUT_FOLDER]

``STONE_SHOTS`` picks what is drawn, by spaces: "face", "side", "head_back-light", "arm" (bent) and "back-light" (a forearm lit from behind); ``STONE_SIZE``
the pictures' height, ``STONE_SPP`` the samples, ``STONE_PATTERN`` whose stones (a ready one unless told otherwise), ``STONE_PINS`` a file with
the places that were pinned in its picture, to copy them onto the face, ``STONE_PACKAGE`` a person already made, ``STONE_HIDE`` a file with
all that ``character_hide`` is told, in place of the pattern, pins, areas and marble."""

from __future__ import annotations

import base64
import faulthandler
import json
import os
import sys
import tempfile
import time
from pathlib import Path

HEAD = {"face": {}, "brows": {}, "crown": {}, "neck": {}}
ARMS = {"forearms": {}, "upper arms": {}, "hands": {}}
SHOTS = {  # areas, turns of joints, the middle of the picture (a joint, metres off it), how high it is, where from, which light
    "face": (HEAD, {}, ("c_head", [0, -0.02, 0.06]), 0.36, [0.32, -1.0, 0.04], "portrait"),
    "side": (HEAD, {}, ("c_head", [0, 0.0, 0.03]), 0.42, [1.0, -0.12, 0.05], "portrait"),
    "arm": (ARMS, {"l_uparm": {"abduction": 45}, "l_lowarm": {"flexion": 70}}, ("l_lowarm", [0.0, -0.07, 0.0]), 0.5, [0.5, -0.8, 1.0], "portrait"),
    "head_back-light": (HEAD, {}, ("c_head", [0, -0.02, 0.05]), 0.36, [-0.75, -1.0, 0.04], "backlit_hero"),
    "back-light": (ARMS, {"l_uparm": {"abduction": 80}}, ("l_wrist", [-0.05, 0.1, -0.06]), 0.36, [0.5, -1.0, 0.1], "backlit_hero"),
}


def main(out: Path) -> int:
    from orrunfx.character import person as P
    from orrunfx.character.core.package import read_character
    from orrunfx.core.commands import Engine

    out.mkdir(parents=True, exist_ok=True)
    if os.environ.get("GITHUB_ACTIONS"):  # a fresh machine has no denoiser
        from orrunfx.components.cli import main as components

        components(["install", "--missing", "oidn"])
    high, spp = int(os.environ.get("STONE_SIZE", 1000)), int(os.environ.get("STONE_SPP", 192))
    who = os.environ.get("STONE_PACKAGE") or P.build("Man", P.Spec(age=34, sex="male", ears=False), Path(tempfile.mkdtemp()))[0]
    ch = read_character(who)
    joints = {n: b[:3, 3] for n, b in zip(ch.skeleton.joints, ch.skeleton.bind, strict=True)}
    pins = os.environ.get("STONE_PINS")
    faulthandler.dump_traceback_later(300, repeat=True)  # says where a slow machine is
    shots = os.environ.get("STONE_SHOTS", " ".join(SHOTS)).split()
    for what, tall_px, passes in [(shots[0], high // 3, max(spp // 8, 8)), *((x, high, spp) for x in shots)]:  # a quick small one first
        areas, turns, (at, off), tall, way, light = SHOTS[what]
        t = time.time()
        e = Engine()
        e.new_scene()
        e.create_object("character", "Man", package=who, tier="far")
        copies = json.loads(Path(pins).read_text()) if pins and "face" in areas else None
        if own := os.environ.get("STONE_HIDE"):
            e.character_hide("Man", **json.loads(Path(own).read_text()))
        else:
            e.character_hide("Man", pattern=os.environ.get("STONE_PATTERN", "pebbles"), areas=areas, marble={"amount": 1.0, "eyes": 1.0, "ember": 1.0}, copies=copies)
        if turns:
            _, limits, _ = e._tools_on("Man")
            posed = limits.vector(e.pose_key("Man", 0, pose=turns)["pose"])
            where = dict(zip(ch.skeleton.joints, limits.world(posed[None])[1][0], strict=True))
        else:
            where = joints
        mid = [float(a + b) for a, b in zip(where[at], off, strict=True)]
        far = tall / 0.3
        size = sum(x * x for x in way) ** 0.5
        eye = [m + far * x / size for m, x in zip(mid, way, strict=True)]
        e.apply_light_preset(light, subject="Man", eye=eye)
        e.set_render_settings(camera={"eye": eye, "target": mid, "up": [0, 0, 1], "fov": 17.0})
        path = out / f"{what}.png"
        got = e.render_final(frames="0", output=str(path), spp=passes, width=round(0.9 * tall_px), height=tall_px)
        print(what, tall_px, passes, round(time.time() - t, 1), "s", got.get("notes"), flush=True)
        if os.environ.get("GITHUB_ACTIONS"):  # the log carries it
            from PIL import Image

            small = path.with_suffix(".jpg")
            Image.open(got["image"]).convert("RGB").save(small, quality=92)
            print(f"VK_SHOT {path.stem}-{tall_px} " + base64.b64encode(small.read_bytes()).decode(), flush=True)
    return 0


if __name__ == "__main__":
    code = main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("stone-hide-out"))
    sys.stdout.flush()
    os._exit(code)
