"""The costume gate on a graphics card, for the ``cmd`` input of slang-render.yml (it takes a script and no arguments).

``cases.txt`` beside this file holds the gate's arguments, one run a line.
"""

import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
out = ROOT / "slang-out"
out.mkdir(exist_ok=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-e", str(ROOT / "packages" / "splatchar"), "-e", f"{ROOT}[zozo]"], check=True)
where = subprocess.run([sys.executable, "-m", "orrunfx.solvers.cloth_zozo", "install", "--dest", str(Path(os.environ.get("RUNNER_TEMP", str(ROOT))) / "zozo")],
                       check=True, capture_output=True, text=True).stdout.strip().splitlines()[-1]  # fmt: skip
env = {**os.environ, "ORRUNFX_ZOZO_ROOT": where, "PYTHONUTF8": "1"}
code = 0
for i, line in enumerate(x for x in (HERE / "cases.txt").read_text(encoding="utf-8").splitlines() if x.strip()):
    code |= subprocess.run([sys.executable, "-m", "orrunfx.cloth.costume_gate", "--out", str(out), *line.split()], env=env, check=False).returncode
    if i == 0:  # pictures before the other people: a run that is cut short still brings them back
        show = [out / f"{c}-woman.orrun" for c in ("coat", "gambeson", "tabard", "cloak", "layers", "mail", "knight")]
        code |= subprocess.run([sys.executable, str(HERE / "pictures.py"), *(str(f) for f in show if f.exists())], env={**env, "ORRUNFX_SHOT_DIR": str(out)}, check=False).returncode
raise SystemExit(code)
