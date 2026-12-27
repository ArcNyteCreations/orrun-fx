"""The costume gate on a graphics card, for the ``cmd`` input of slang-render.yml (it takes a script and no arguments).

``cases.txt`` beside this file holds the gate's arguments, one run a line. ``on_gpu_2.py`` runs ``cases_2.txt``, for a second computer.
"""

import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
out = ROOT / "slang-out"
out.mkdir(exist_ok=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-e", f"{ROOT}[zozo]"], check=True)
if sys.platform == "linux":  # a rented computer has no window libraries, and the pictures are of the app's window
    root = [] if os.geteuid() == 0 else ["sudo"]
    for what in (["update", "-qq"], ["install", "-y", "-qq", "libegl1", "libgl1", "libxkbcommon0", "libfontconfig1", "libdbus-1-3", "fonts-dejavu-core"]):
        subprocess.run([*root, "apt-get", "-o", "Acquire::Retries=3", *what], check=False, stdout=subprocess.DEVNULL)
for left in (2, 1, 0):  # the download fails now and then
    got = subprocess.run([sys.executable, "-m", "orrunfx.solvers.cloth_zozo", "install", "--dest", str(Path(os.environ.get("RUNNER_TEMP", str(ROOT))) / "zozo")],
                         check=False, capture_output=True, text=True)  # fmt: skip
    if got.returncode == 0:
        break
    print("ZOZO was not installed:", got.stdout[-1500:], got.stderr[-3000:], flush=True)
    if not left:
        raise SystemExit(1)
    time.sleep(20)
where = got.stdout.strip().splitlines()[-1]
env = {**os.environ, "ORRUNFX_ZOZO_ROOT": where, "PYTHONUTF8": "1"}
code = 0
shown: set = set()
for line in (x for x in (HERE / os.environ.get("ORRUNFX_COSTUME_CASES", "cases.txt")).read_text(encoding="utf-8").splitlines() if x.strip()):
    code |= subprocess.run([sys.executable, "-m", "orrunfx.cloth.costume_gate", "--out", str(out), *line.split()], env=env, check=False).returncode
    fresh = [f for f in sorted(out.glob("*.orrun")) if f not in shown]  # pictures after every line: a run that is cut short still brings them back
    shown.update(fresh)
    fresh = [f for f in fresh if "could not fit" not in f.with_suffix(".json").read_text(encoding="utf-8")]
    code |= subprocess.run([sys.executable, str(HERE / "pictures.py"), *map(str, fresh)], env={**env, "ORRUNFX_SHOT_DIR": str(out)}, check=False).returncode
raise SystemExit(code)
