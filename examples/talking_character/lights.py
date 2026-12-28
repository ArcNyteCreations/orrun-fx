# SPDX-License-Identifier: GPL-3.0-or-later
"""Two moments of the clip (at rest and looking up), close on the face, under several of the app's light presets: which of them suits her skin. Run it with
the slang-render workflow (``cmd=examples/talking_character/lights.py``, ``app=true``); the pictures are left in ``slang-out/``."""

import sys
import time
from pathlib import Path

from orrunfx.audio.voice import lipsync
from orrunfx.components import manifest, store
from orrunfx.render import orrun as O

for c in manifest.load():
    if (c.id == "audio2face" and not lipsync.available()) or c.id in ("oidn", "hdri-overcast", "hdri-set"):
        store.install(c)
store.activate()
sys.path.insert(0, str(Path(__file__).parent))
import clip

out = Path("slang-out").resolve()
out.mkdir(exist_ok=True)
t = time.time()
e = clip.build()
e.create_camera("Face", eye=clip.EYE, target=[0.0, -0.02, 1.28], fov=11.0)
with O.one_card():  # (frames in order: a scene plays forwards)
    for light, frame in (("overcast", 8), ("window", 8), ("portrait", 8), ("golden_hour", 8), ("book_light", 8), ("overcast", 60)):
        e.apply_light_preset(light, subject="Girl", eye=clip.EYE)
        got = e.render_final(str(frame), str(out / f"face_{light}_{frame}.png"), spp=64, camera="Face")
        print(f"[{time.time() - t:5.0f} s] {light} {frame}: {got['seconds']} s {got['notes']}", flush=True)
