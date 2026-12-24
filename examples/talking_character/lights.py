# SPDX-License-Identifier: GPL-3.0-or-later
"""One moment of the clip, close on the face, under several of the app's light presets: which of them suits her skin. Run it with
the slang-render workflow (``cmd=examples/talking_character/lights.py``, ``app=true``); the pictures are left in ``slang-out/``."""

import sys
import time
from pathlib import Path

from orrunfx.audio.voice import lipsync
from orrunfx.components import manifest, store
from orrunfx.render import orrun as O

for c in manifest.load():
    if (c.id == "audio2face" and not lipsync.available()) or c.id == "oidn":
        store.install(c)
store.activate()
sys.path.insert(0, str(Path(__file__).parent))
import clip

FRAME, EYE = 70, [0.42, -1.75, 1.10]
out = Path("slang-out").resolve()
out.mkdir(exist_ok=True)
t = time.time()
e = clip.build()
e.create_camera("Face", eye=EYE, target=[0.0, -0.02, 1.27], fov=11.0)
with O.one_card():
    for light in ("golden_hour", "portrait", "window", "overcast", "book_light"):
        e.apply_light_preset(light, subject="Girl", eye=EYE)
        got = e.render_final(str(FRAME), str(out / f"face_{light}.png"), spp=64, camera="Face")
        print(f"[{time.time() - t:5.0f} s] {light}: {got['seconds']} s {got['notes']}", flush=True)
