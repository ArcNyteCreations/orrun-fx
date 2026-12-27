"""The heavy costumes of the costume gate, sewn with the cloth solver on a graphics card, three at a time (pleats need four times the points:
without a card the kilt and the box skirt take many hours; the light ones run in cloth-checks.yml): for the ``cmd`` input of
slang-render.yml (it takes a script and no arguments). Prints each fit's measures as it ends; scenes and measures land in slang-out."""

import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "slang-out" / "costumes"
CASES = [("knight", "man"), ("knight", "woman"), ("mail", "woman"), *(("layers", w) for w in ("woman", "man", "child", "elder"))]
CASES += [("kilt", "woman"), ("box_skirt", "woman")]  # the slowest ones last


def fit(costume: str, who: str) -> tuple[str, float, int, str]:
    t = time.time()
    cmd = [sys.executable, "-m", "orrunfx.cloth.costume_gate", "--only", costume, "--who", who, "--minutes", "60",
           "--out", str(OUT / f"{costume}_{who}")]  # fmt: skip
    r = subprocess.run(cmd, cwd=ROOT, env={**os.environ, "PYTHONUTF8": "1"}, check=False, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
    return f"{costume} on {who}", time.time() - t, r.returncode, r.stdout


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    missed = 0
    with ThreadPoolExecutor(3) as pool:
        for job in as_completed([pool.submit(fit, *c) for c in CASES]):
            name, took, code, said = job.result()
            missed += code != 0
            print(f"COSTUME {name}: {'ok' if code == 0 else 'MISS'} in {took:.0f} s\n{said[-2500:]}", flush=True)
    print(f"END {len(CASES)} costumes, {missed} missed", flush=True)
    raise SystemExit(missed > 0)
