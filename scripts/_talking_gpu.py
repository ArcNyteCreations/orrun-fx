"""Temporary: the clip on the 4090 (removed before the PR merges)."""
import cProfile
import io
import os
import pstats
import shutil
import sys
import time
from pathlib import Path

root = Path(__file__).resolve().parents[1]
out = root / "slang-out"
out.mkdir(exist_ok=True)
os.environ.setdefault("ORRUNFX_CHARACTER_DIR", str(out / "chars"))
from orrunfx.audio.voice import lipsync
from orrunfx.components import manifest, store

for c in manifest.load():
    if c.id == "audio2face" and not lipsync.available() or c.id == "oidn":
        store.install(c)
store.activate()
sys.path.insert(0, str(root / "examples" / "talking_character"))
import clip

t0 = time.time()


def say(*a):
    print(f"[{time.time() - t0:6.1f}]", *a, flush=True)


e = clip.build()
say("built")
for f, spp in ((100, 8), (101, 8), (102, 64)):
    p = cProfile.Profile()
    p.enable()
    got = e.render_final(str(f), str((out / f"f{f}_{spp}.png").resolve()), spp=spp)
    p.disable()
    say(f, spp, got["seconds"], got["notes"])
    if f > 100:
        s = io.StringIO()
        pstats.Stats(p, stream=s).sort_stats("tottime").print_stats(14)
        pstats.Stats(p, stream=s).sort_stats("cumtime").print_stats(45)
        print("\n".join(x[:170] for x in s.getvalue().splitlines() if x.strip()), flush=True)
e.character_hair("Girl", "none")
got = e.render_final("103", str((out / "bald103.png").resolve()), spp=8)
say("no hair 8", got["seconds"])
for f, light in ((0, None), (70, None), (110, "overcast"), (120, "portrait")):
    if light:
        e.apply_light_preset(light, subject="Girl", eye=[0.42, -1.75, 1.10])
    e.character_hair("Girl", "bob", "light brown", {"wave": 0.35})
    got = e.render_final(str(f), str((out / f"{light}_{f}.png").resolve()), spp=64)
    say(f, light, got["seconds"])
shutil.rmtree(out / "chars", ignore_errors=True)
