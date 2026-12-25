# SPDX-License-Identifier: GPL-3.0-or-later
"""Close pictures of grown people's faces in a soft studio light, to judge their skin by: run it on a project PC's graphics
card with the slang-render workflow (``cmd=examples/talking_character/faces.py``, ``app=true``). Leaves ``slang-out/*.png``; by hand,
names make only some of them and ``cheek`` adds a close-up of each."""

import base64
import io
import sys
import time
from pathlib import Path

from orrunfx.components import manifest, store
from orrunfx.core.commands import Engine
from orrunfx.render import orrun as O

PEOPLE = {  # the first is done even if the run is cut short
    "ife": ({"age": 24, "sex": "female", "tone": 0.85, "eyes": "dark", "face": {"african": 1.0}}, ("short", "black")),
    "sam": ({"age": 45, "sex": "male", "tone": 0.45, "eyes": "brown"}, ("short", "black")),
    "ana": ({"age": 28, "sex": "female", "tone": 0.2, "eyes": "green"}, ("bob", "brown")),
}
START, SPP = time.time(), 48


def show(path: Path, most: int = 720) -> None:
    """A small copy of the picture in the run's log."""
    from PIL import Image

    im = Image.open(path).convert("RGB")
    im.thumbnail((most, most))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=85)
    print(f"JPEG {path.stem} {base64.b64encode(buf.getvalue()).decode()}", flush=True)


def main() -> None:
    for c in manifest.load():
        if c.id == "oidn":
            store.install(c)
    store.activate()
    out = Path("slang-out").resolve()
    out.mkdir(exist_ok=True)
    with O.one_card():
        for name in [a for a in sys.argv[1:] if a in PEOPLE] or PEOPLE:
            who, hair = PEOPLE[name]
            e = Engine()
            e.set_render_settings(width=800, height=800)
            r = e.new_person(name, **who)
            print(f"[{time.time() - START:6.0f} s] {name} made", flush=True)
            e.character_hair(name, *hair)
            z = 0.936 * r["height_m"]  # the eyes
            head = {"lo": [-0.2, -0.15, z - 0.3], "hi": [0.2, 0.09, z + 0.15]}  # the lamps stand round head and shoulders
            for shot, eye, target, fov in (("face", [0.45, -1.7, z], [0.0, -0.05, z - 0.01], 12.0),
                                           ("cheek", [0.45, -1.0, z], [0.03, -0.12, z - 0.04], 5.0)):  # fmt: skip
                if shot == "cheek" and "cheek" not in sys.argv:  # skin from edge to edge: slow, and it lost MoonHome's card once
                    continue
                e.create_camera(shot, eye=eye, target=target, fov=fov)
                e.apply_light_preset("portrait", eye=eye, **head)
                e.set_lighting(world={"color": [0.05, 0.05, 0.055]}, no_backdrop=True)  # its floor would cut the body
                e.render_final("0", str(out / f"{name}_{shot}_####.png"), spp=SPP)
                print(f"[{time.time() - START:6.0f} s] {name} {shot}", flush=True)
                show(next(out.glob(f"{name}_{shot}_*.png")))


if __name__ == "__main__":
    main()
