"""Issue 684 on a real card: the changed tests with the fixes, then the same checks on the code before them.
No windows; nothing changed outside this checkout."""
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FILES = ["src/orrunfx/simkit/shaders", "src/orrunfx/flip/core.py", "src/orrunfx/core/determinism.py",
         "tests/coupling/test_material_in_water.py", "tests/gas/test_vk_twin.py", "tests/solid/test_solid_physics.py",
         "tests/core/test_values_reference.py"]
TESTS = ["tests/coupling/test_material_in_water.py", "tests/gas/test_vk_twin.py", "tests/solid/test_solid_physics.py",
         "tests/simkit/test_hashgrid.py", "tests/core/test_values_reference.py"]
OLD = """
import sys; sys.path[:0] = ["tests/coupling", "tests"]
import numpy as np, test_sims_together as S
from orrunfx.simkit import device
print("RES card", device.sim_device().info.adapter_name)
for _ in range(2):
    e = S.load(False); e.step(12)
    for k in ("mpm", "liquid"):
        x = e.sim.solvers[k].c.read("x").astype(np.float64)
        print("RES old scene", k, "mean", x.mean(0).round(6).tolist(), "std", x.std(0).round(6).tolist())
"""
HOOD = """
import sys; sys.path[:0] = ["tests/hair", "tests"]
import numpy as np, test_hair_cloth as T
def run(rep):
    e = T._hood(True, "lagged", 600.0); e.set_settings(repeatable=rep, device="cuda:0"); e.step(12)
    return e.sim.solvers["hair"].points("mane"), e.sim.solvers["cloth"].surface()[0]
run(False)
a = [run(True) for _ in range(4)]
print("RES hood after a fast scene: repeats the first run bit for bit:", [all(np.array_equal(p, q) for p, q in zip(a[0], b)) for b in a[1:]])
"""
env = dict(os.environ, PYTHONPATH=os.pathsep.join(str(ROOT / p) for p in ("src", "packages/splatchar/src")), QT_QPA_PLATFORM="offscreen")


def go(name, args, minutes):
    print(f"== {name}", flush=True)
    try:
        p = subprocess.run([sys.executable, *args], cwd=ROOT, env=env, capture_output=True, text=True, errors="replace",
                           timeout=60 * minutes)
    except subprocess.TimeoutExpired:
        return print(f"no answer in {minutes} min", flush=True)
    out = (p.stdout + "\n" + p.stderr).splitlines()
    keep = [q[:300] for q in out if q.startswith(("RES", "E  ", "FAILED", "ERROR")) or " passed" in q or " failed" in q]
    print("\n".join(keep or out[-25:]), f"\nexit {p.returncode}", flush=True)


subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-e", ".[dev]"], cwd=ROOT, check=False)
print("runner", os.environ.get("RUNNER_NAME"))
pytest = ["-m", "pytest", "-q", "--gpu", "-p", "no:cacheprovider", "--timeout=600"]
for label in ("with the fixes", "before them"):
    if label == "before them":
        subprocess.run(["git", "fetch", "-q", "--depth", "1", "origin", "dd42f8f0ed6a80d3549234abd96af76dd6c3d831"], cwd=ROOT, check=True)
        subprocess.run(["git", "checkout", "FETCH_HEAD", "--", *FILES], cwd=ROOT, check=True)
    go(f"{label}: tests", [*pytest, *TESTS], 20)
    go(f"{label}: hood", ["-c", HOOD], 12)
    if label == "with the fixes":
        go("old scene", ["-c", OLD], 5)
