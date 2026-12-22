"""One-off probe (never merged): which kernel dies with CUDA error 700 in the cloth gate's preview (nightly 2026-12-22)."""
import os
import subprocess
import sys
import time

BODY = """
import faulthandler, sys
faulthandler.enable()
import warp as wp
mode, checked = sys.argv[1], sys.argv[2] == "1"
wp.config.mode = mode
wp.config.verify_cuda = checked
if checked:
    orig = wp.launch
    def launch(kernel, *a, **k):
        r = orig(kernel, *a, **k)
        try:
            wp.synchronize_device("cuda:0"); wp.get_device("cuda:0").runtime.verify_cuda_device("cuda:0")
        except Exception as e:
            print("DIES IN", getattr(kernel, "key", kernel), e, flush=True); raise
        return r
    wp.launch = launch
from orrunfx.core.commands import Engine
from orrunfx.scene.presets import cloth_gate
e = Engine(cloth_gate(device="cuda:0")); e.preview = True
for f in range(int(sys.argv[3])):
    e.step(1); print("frame", f, "ok", flush=True)
print("backend", e.get_scene_stats()["cloth"]["backend"], flush=True)
"""
for name, args, limit in (("plain", ("release", "0", "3"), 300), ("each launch checked", ("release", "1", "2"), 500),
                          ("bounds checked", ("debug", "1", "1"), 900)):
    t = time.time()
    try:
        r = subprocess.run([sys.executable, "-c", BODY, *args], capture_output=True, text=True, errors="replace",
                           timeout=limit, env={**os.environ, "CUDA_LAUNCH_BLOCKING": "1" if args[1] == "1" else "0"})
        out, rc = r.stdout + r.stderr, r.returncode
    except subprocess.TimeoutExpired as e:
        out, rc = str(e.stdout) + str(e.stderr), "timeout"
    lines = [s for s in out.splitlines() if "Wconstant" not in s and "load on device" not in s and s.strip()]
    seen = list(dict.fromkeys(lines))
    print(f"=== {name}: exit {rc}, {time.time() - t:.0f} s", *seen[-45:], sep="\n", flush=True)
