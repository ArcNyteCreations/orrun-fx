"""Issue 665: does hiding CUDA (CUDA_VISIBLE_DEVICES=-1) crash opening a Vulkan device? One new process per try.
No windows, no rendering, nothing changed on the PC."""
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CHILD = """
import slangpy as spy
print("adapters", [a.name for a in spy.Device.enumerate_adapters(spy.DeviceType.vulkan)], flush=True)
from orrunfx.simkit.device import make_device
d = make_device()
print("opened", d.info.adapter_name, flush=True)
"""
CASES = {
    "as is": {},
    "CUDA hidden (-1), as tests.yml does on the PC": {"CUDA_VISIBLE_DEVICES": "-1"},
    "CUDA empty": {"CUDA_VISIBLE_DEVICES": ""},
    "CUDA hidden and no Vulkan driver": {"CUDA_VISIBLE_DEVICES": "-1", "VK_DRIVER_FILES": str(ROOT / "none.json"),
                                         "VK_ICD_FILENAMES": str(ROOT / "none.json")},
}
print("runner", os.environ.get("RUNNER_NAME"), "CUDA_VISIBLE_DEVICES here:", os.environ.get("CUDA_VISIBLE_DEVICES"))
for name, extra in CASES.items():
    env = {k: v for k, v in os.environ.items() if k not in ("CUDA_VISIBLE_DEVICES", "VK_DRIVER_FILES", "VK_ICD_FILENAMES")}
    env.update(extra, PYTHONPATH=str(ROOT / "src"))
    for i in range(3):
        try:
            p = subprocess.run([sys.executable, "-X", "faulthandler", "-c", CHILD], env=env, capture_output=True,
                               text=True, errors="replace", timeout=60)
            last = (p.stderr.strip().splitlines() or [""])
            print(f"[{name}] try {i + 1}: exit {p.returncode & 0xFFFFFFFF:#x} | {' | '.join(p.stdout.splitlines())} | "
                  f"{last[0][:160]} ... {last[-1][:200]}", flush=True)
        except subprocess.TimeoutExpired:
            print(f"[{name}] try {i + 1}: no answer in 60 s", flush=True)
