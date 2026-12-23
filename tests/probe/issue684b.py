import os, subprocess, sys
from pathlib import Path
R = Path(__file__).resolve().parents[2]
env = dict(os.environ, PYTHONPATH=os.pathsep.join(str(R / p) for p in ("src", "packages/splatchar/src")), QT_QPA_PLATFORM="offscreen")
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-e", ".[dev]"], cwd=R, check=False)
for a in (["tests/probe/wet684.py", "10"], ["tests/probe/fire684.py"]):
    p = subprocess.run([sys.executable, *a], cwd=R, env=env, capture_output=True, text=True, errors="replace", timeout=900)
    o = (p.stdout + "\n" + p.stderr).splitlines()
    print("\n".join([q[:260] for q in o if q.startswith("RES")] + ([] if p.returncode == 0 else o[-12:])), "\nexit", p.returncode, flush=True)
