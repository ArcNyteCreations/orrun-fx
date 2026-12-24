# SPDX-License-Identifier: GPL-3.0-or-later
"""Close pictures of three grown people's faces in a soft studio light, to judge their skin by: run it on a project PC's graphics
card with the slang-render workflow (``cmd=examples/talking_character/faces.py``, ``app=true``). Leaves ``slang-out/*.png``."""

import base64
import io
import time
from pathlib import Path

from orrunfx.components import manifest, store
from orrunfx.core.commands import Engine
from orrunfx.render import orrun as O

PEOPLE = {
    "ana": ({"age": 28, "sex": "female", "tone": 0.2, "eyes": "green"}, ("bob", "brown")),
    "sam": ({"age": 45, "sex": "male", "tone": 0.45, "eyes": "brown"}, ("short", "black")),
    "ife": ({"age": 24, "sex": "female", "tone": 0.85, "eyes": "dark", "face": {"african": 1.0}}, ("short", "black")),
}
START = time.time()


def show(path: Path) -> None:
    """A small copy of the picture in the run's log."""
    from PIL import Image

    im = Image.open(path).convert("RGB")
    im.thumbnail((720, 720))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=85)
    print(f"JPEG {path.stem} {base64.b64encode(buf.getvalue()).decode()}", flush=True)


for c in manifest.load():
    if c.id == "oidn":
        store.install(c)
store.activate()
out = Path("slang-out").resolve()
out.mkdir(exist_ok=True)
with O.one_card():
    for name, (who, hair) in PEOPLE.items():
        e = Engine()
        e.set_render_settings(width=900, height=900)
        r = e.new_person(name, **who)
        e.character_hair(name, *hair)
        z = 0.936 * r["height_m"]  # the eyes
        head = {"lo": [-0.1, -0.15, z - 0.14], "hi": [0.1, 0.09, z + 0.12]}  # the lamps stand round the head
        for shot, eye, target, fov in (("face", [0.45, -1.7, z], [0.0, -0.05, z - 0.01], 12.0),
                                       ("cheek", [0.45, -1.0, z], [0.03, -0.12, z - 0.04], 5.0)):  # fmt: skip
            e.create_camera(shot, eye=eye, target=target, fov=fov)
            e.apply_light_preset("portrait", eye=eye, **head)
            e.render_final("0", str(out / f"{name}_{shot}_####.png"), spp=128)
            print(f"[{time.time() - START:6.0f} s] {name} {shot}", flush=True)
            show(next(out.glob(f"{name}_{shot}_*.png")))
