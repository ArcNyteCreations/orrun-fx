"""Temporary: the clip on the 4090 (removed before the PR)."""
import os, subprocess, sys, time
from pathlib import Path
root = Path(__file__).resolve().parents[1]
out = root / "slang-out"
out.mkdir(exist_ok=True)
os.environ.setdefault("ORRUNFX_CHARACTER_DIR", str(out / "chars"))
from orrunfx.components import manifest, store
from orrunfx.audio.voice import lipsync
if not lipsync.available():
    c = next(x for x in manifest.load() if x.id == "audio2face")
    t = time.time(); store.install(c); print("audio2face installed", time.time() - t, flush=True)
subprocess.run([sys.executable, "-m", "orrunfx.components.cli", "install", "--missing", "oidn"])
clip = str(root / "examples" / "talking_character" / "clip.py")
code = 0
for args in (["--stills", "0,70,110"], ["--stills", "110", "--light", "overcast"], ["--stills", "110", "--light", "portrait"]):
    t = time.time()
    code |= subprocess.run([sys.executable, clip, str(out), "--spp", "128", *args]).returncode
    print(args, time.time() - t, flush=True)
import shutil
shutil.rmtree(out / "chars", ignore_errors=True)
sys.exit(code)
