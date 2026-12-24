# SPDX-License-Identifier: GPL-3.0-or-later
"""The whole clip on a project PC's graphics card: run it with the slang-render workflow
(``cmd=examples/talking_character/on_card.py``, ``app=true``). A run may last two hours and the clip can take longer, so the
pictures wait in the user's cache folder and the next run goes on from there. The run that makes the last one leaves the video
and every tenth picture in ``slang-out/`` and empties the folder."""

import shutil
import sys
import time
from pathlib import Path

START, BUDGET, STEP = time.time(), 105 * 60, 6  # seconds a run goes on for, pictures at a time

from orrunfx.audio.voice import lipsync
from orrunfx.audio.voice.onto_video import lines_of
from orrunfx.components import manifest, store
from orrunfx.core import render_options as RO
from orrunfx.render import orrun as O

for c in manifest.load():
    if (c.id == "audio2face" and not lipsync.available()) or c.id in ("oidn", "hdri-overcast", "hdri-set"):
        store.install(c)
store.activate()
sys.path.insert(0, str(Path(__file__).parent))
import clip

out = Path("slang-out").resolve()
out.mkdir(exist_ok=True)
kept = Path.home() / ".cache" / "orrunfx" / "talking_clip"
kept.mkdir(parents=True, exist_ok=True)
files = [kept / f"f_{f:04d}.png" for f in range(clip.FRAMES)]
e = clip.build()
e.save_scene(str(out / "talking_girl.orrun"))
with O.one_card():
    for a in range(0, clip.FRAMES, STEP):
        part = [f for f in range(a, min(a + STEP, clip.FRAMES)) if not files[f].exists()]
        if part and time.time() - START < BUDGET:
            e.render_final(",".join(map(str, part)), str(kept / "f_####.png"), spp=32)
            print(f"[{time.time() - START:6.0f} s] pictures to {part[-1]}", flush=True)
done = [p for p in files if p.exists()]
for p in done[::10]:
    shutil.copy(p, out)
print(f"{len(done)} of {clip.FRAMES} pictures", flush=True)
if len(done) == clip.FRAMES:
    lines = lines_of(e.scene, list(range(clip.FRAMES)))
    print(O.join_video(str(out / "talking_girl.mp4"), [str(p) for p in files], float(e.scene.settings.fps), RO.of(e.scene.render), lines=lines))
    shutil.rmtree(kept)
