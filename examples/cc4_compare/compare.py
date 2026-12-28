# SPDX-License-Identifier: GPL-3.0-or-later
"""A Character Creator 4 body under the same lights and cameras as CC4's own test pictures, to lay side by side: a square
key light and a square fill at 4 to 1, no other light, an 80 mm lens, with bounced light off and on.

    python examples/cc4_compare/compare.py body.fbx out                 # face and cheek
    python examples/cc4_compare/compare.py body.fbx out --views face,cheek,body --spp 256
    python examples/cc4_compare/compare.py person out --sex male --age 40    # someone made in the app instead

CC4's strengths have no unit, so the first picture (the face without bounced light) sets the exposure: its mean skin
lightness is brought to CC4's, and every other picture keeps that exposure. The body stands undressed in the file's own
state: ask for the ``body`` view only where that is fine."""

from __future__ import annotations

import argparse
import math
import re
from pathlib import Path

import numpy as np

EYES_CM = 159.8  # the point midway between the eyes, above the soles: zero of everything below
AIM = (0.0, 0.0, -10.0)
LIGHTS = {"key": ((100.0, -150.0, 45.0), 4.0), "fill": ((-150.0, -150.0, -10.0), 1.0)}  # position cm, strength
LIGHT_CM = 100.0
LENS_MM, FRAME_MM = 80.0, 24.0
VIEWS = {"face": ((0.0, -110.0, -2.0), (0.0, 0.0, -2.0), (1600, 1600)),
         "cheek": ((-25.0, -48.0, -4.0), (-3.0, 0.0, -4.0), (1600, 1600)),
         "body": ((0.0, -660.0, -75.0), (0.0, 0.0, -75.0), (1200, 2000))}  # position, looking at, size  # fmt: skip
FACE_L = 54.1  # CC4's mean skin lightness of the face without bounced light
WATTS = 40.0  # the fill; the exposure takes up the rest
FOV = 2 * math.degrees(math.atan(0.5 * FRAME_MM / LENS_MM))


def place(p, zero) -> list[float]:
    """Centimetres from the eyes as metres in the scene."""
    return [float(z + 0.01 * x) for x, z in zip(p, zero, strict=True)]


def eyes(package: str) -> list[float]:
    """The point midway between the eyes: the middle of the look's eye parts, else CC4's height at the face's front."""
    from orrunfx.character.core.package import read_character

    points = np.asarray(read_character(package).body.points)
    look = Path(package).parent / "look"
    if (look / "look.json").is_file():
        from orrunfx.character.body_look import BodyLook

        got = BodyLook(look)
        balls = [got.rest[got.arrays[f"ids{k}"]] for k, p in enumerate(got.doc["parts"])
                 if re.search("eye", p["name"], re.I) and not re.search("brow|lash", p["name"], re.I)]  # fmt: skip
        if balls:
            p = np.concatenate(balls)
            return (0.5 * (p.min(0) + p.max(0))).tolist()
    z = points[:, 2].min() + 0.01 * EYES_CM
    head = points[np.abs(points[:, 2] - z) < 0.01]
    return [float(0.5 * (head[:, 0].min() + head[:, 0].max())), float(head[:, 1].min() + 0.02), float(z)]


def build(engine, zero) -> None:
    """The lights and cameras, round the point ``zero``."""
    engine.set_lighting(exposure=0.0, world={"kind": "const", "color": [0.0, 0.0, 0.0], "strength": 0.0}, no_backdrop=True, no_floor=True,
                        no_atmosphere=True, no_night=True)  # fmt: skip
    for li in engine.get_lighting()["lights"]:
        engine.remove_light(li["name"])
    for name, (at, strength) in LIGHTS.items():
        engine.add_light("area", name, place(at, zero), place(AIM, zero), WATTS * strength, size=0.01 * LIGHT_CM, shape="square")
    for name, (at, to, _size) in VIEWS.items():
        engine.create_camera(name, eye=place(at, zero), target=place(to, zero), fov=FOV, use=False)
    engine.set_render_settings(view="Standard", transparent=True)


def lightness(png: Path, stops: float = 0.0) -> float:
    """Mean L* of what the picture shows, as if exposed ``stops`` more."""
    from orrunfx.character.look_read import _to_linear, read_rgba

    im = read_rgba(png)
    c = np.clip(_to_linear(im[im[..., 3] > 250][:, :3] / 255.0) * 2.0**stops, 0.0, 1.0)
    y = c @ np.array([0.2126, 0.7152, 0.0722])
    return float(np.where(y > 0.008856, 116 * np.cbrt(y) - 16, 903.3 * y).mean())


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("file", type=Path, help='the body, or "person" for one made in the app')
    a.add_argument("--sex", default="female", choices=("female", "male"))
    a.add_argument("--age", type=float, default=30.0)
    a.add_argument("out", type=Path)
    a.add_argument("--views", default="face,cheek")
    a.add_argument("--spp", type=int, default=256)
    a.add_argument("--scale", type=float, default=1.0, help="of CC4's picture size")
    a.add_argument("--height", type=float, default=0.0, help="metres (0: the file's own)")
    a.add_argument("--bump", type=float, default=1.0)
    a.add_argument("--micro-bump", type=float, default=1.0)
    a.add_argument("--roughness", type=float, default=0.0)
    a = a.parse_args()
    from orrunfx.core.commands import Engine

    a.out.mkdir(parents=True, exist_ok=True)
    e = Engine()
    if str(a.file) == "person":
        e.new_person("body", age=a.age, sex=a.sex, height_m=a.height)
    else:
        got = e.import_body(str(a.file), "body", height_m=a.height, bump=a.bump, micro_bump=a.micro_bump, skin_roughness=a.roughness)
        print(*got["look"]["notes"], sep="\n", flush=True)
    build(e, eyes(e.scene.characters[0].package))
    e.save_scene(str(a.out / "compare.orrun"))

    def shot(view: str, bounced: bool, scale: float, spp: int, name: str) -> Path:
        e.set_render_settings(max_bounces=8 if bounced else 0)
        w, h = (max(16, round(x * scale)) for x in VIEWS[view][2])
        return Path(e.render_final("0", str((a.out / name).resolve()), spp=spp, width=w, height=h, camera=view)["image"])

    stops = 0.0
    for k in range(3):  # small pictures: what clips at one exposure is seen at the next
        e.set_lighting(exposure=stops)
        small = shot("face", False, 0.2, 64, f"exposure{k}.png")
        lo, hi = -12.0, 12.0
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if lightness(small, mid) < FACE_L else (lo, mid)
        stops += lo
        small.unlink()
    e.set_lighting(exposure=stops)
    print(f"exposure {stops:.2f} stops", flush=True)
    for view in a.views.split(","):
        for bounced in (False, True):
            p = shot(view, bounced, a.scale, a.spp, f"{view}_gi_{'on' if bounced else 'off'}.png")
            print(p, f"mean L* {lightness(p):.1f}", flush=True)


if __name__ == "__main__":
    main()
