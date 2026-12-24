# SPDX-License-Identifier: GPL-3.0-or-later
"""A girl of ten stands, looks up and says one line: the whole clip from an empty scene, with the app's own commands
(guide: docs/PEOPLE.md).

    python examples/talking_character/clip.py out            # the scene and the video
    python examples/talking_character/clip.py out --stills 0,70,110

Lip sync needs the ``audio2face`` component (``orrunfx-components install audio2face``). ``line.wav`` is a voice made up from a
description with Qwen3-TTS, nobody's own; ``--speak`` makes a new one from the text instead (the ``qwen3-tts`` component)."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from orrunfx.core.commands import Engine

LINE = "Oh, wow... It's so much bigger than I thought."
VOICE = "A ten year old girl with a clear, soft voice, breathless and full of wonder, speaking quietly to herself."
FRAMES, LOOK, SAY = 180, 30, 62  # at 24 frames a second


EYE = [0.42, -1.75, 1.24]  # the close camera, just under the height of her eyes


def build(speak: bool = False, light: str = "golden_hour", skin_mm: float = 0.0, look: bool = True) -> Engine:
    e = Engine()
    e.set_render_settings(width=1280, height=720)
    e.new_person("Girl", age=10, sex="female", tone=0.25, eyes="hazel", shirt=[0.62, 0.72, 0.76], skin_mm=skin_mm, look=look)
    e.character_outfit("Girl", "jumper and jeans", colours={"top": [0.62, 0.72, 0.76]}, pieces={"top": {"neck": "round"}})
    e.character_hair("Girl", "bob", "light brown", {"wave": 0.35})
    e.character_motion("Girl", "stand", seconds=FRAMES / 24 + 0.5)
    e.face_blink("Girl", 0, FRAMES, at=[12, 84, 134, 171])
    e.character_look_at("Girl", [0.7, -3.0, 3.0], frame=LOOK, seconds=0.9)
    e.face_expression("Girl", "wonder", frame=LOOK + 26, amount=0.8, seconds=0.7)
    if speak:
        e.character_say("Girl", LINE, VOICE, frame=SAY, feeling="wonder")
    else:
        e.character_say("Girl", LINE, sound=str(Path(__file__).with_name("line.wav")), frame=SAY, feeling="wonder")
    e.create_camera("Close", eye=EYE, target=[0.0, -0.02, 1.145], fov=21.0)
    e.direct_camera("Close", [{"do": "move", "move": "push in", "amount": 0.45, "start": 0, "length": FRAMES}])
    e.apply_light_preset(light, subject="Girl", eye=EYE)
    return e


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("out", type=Path)
    a.add_argument("--stills", default="", help="frames to render as pictures instead of the video (0,70,100-102)")
    a.add_argument("--size", default="1280x720")
    a.add_argument("--spp", type=int, default=64)
    a.add_argument("--light", default="golden_hour")
    a.add_argument("--speak", action="store_true")
    a = a.parse_args()
    t = time.time()
    e = build(a.speak, a.light)
    width, height = map(int, a.size.split("x"))
    e.set_render_settings(width=width, height=height)
    a.out.mkdir(parents=True, exist_ok=True)
    e.save_scene(str(a.out / "talking_girl.orrun"))
    print(f"scene {time.time() - t:.0f} s", flush=True)
    if a.stills:
        print(e.render_final(a.stills, str((a.out / f"{a.light}_####.png").resolve()), spp=a.spp), flush=True)
    else:
        print(e.render_final(f"0-{FRAMES - 1}", str((a.out / "talking_girl.mp4").resolve()), spp=a.spp), flush=True)
    print(f"all {time.time() - t:.0f} s", flush=True)


if __name__ == "__main__":
    main()
