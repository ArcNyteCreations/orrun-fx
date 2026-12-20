"""FR7 finger_grown alone on a PC GPU (slang-render.yml cmd=this file, gpu=any, checkout_ref=<sha>): the posed grown
hand against the reference photos (orrunrender.bench.fr7_grown), without the hero props and the Cycles / Mitsuba
references, so a thread can check its change with one short GPU run. Writes slang-out/fr7/ (report.json, the
shots, the A/B pairs) and slang-out/fr7-blind-ab.html; prints the gate lines. The nightly FR7 run (only=fr7) runs
the same part with the rest."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "slang-out"


def main() -> int:
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "scipy", "warp-lang==1.20.1"], check=True)
    r = subprocess.run([sys.executable, "-m", "orrunfx.components.cli", "install", "oidn"], env=env, check=False)
    print("oidn install exit", r.returncode, flush=True)
    sys.path[:0] = [
        str(ROOT / "src"),
        str(ROOT / "packages/splatchar/src"),
        str(ROOT / "experimental/orrun-render/src"),
    ]
    os.environ["PYTHONPATH"] = os.pathsep.join(sys.path[:3] + [os.environ.get("PYTHONPATH", "")])
    from orrunrender.bench import fr7, fr7_ab

    rep = fr7.run(OUT / "fr7", ["finger_grown"], log=lambda s: print(s, flush=True), isolate=True)
    print("FR7_GROWN_JSON " + json.dumps(rep.get("finger_grown"), default=str), flush=True)
    try:
        (OUT / "fr7-blind-ab.html").write_text(fr7_ab.build(OUT / "fr7"), "utf-8")
    except Exception as e:  # noqa: BLE001 - the numbers still stand
        print("A/B page failed:", type(e).__name__, e, flush=True)
    for line in fr7.gate({"finger_grown": rep.get("finger_grown")}):
        if line.startswith("finger grown"):
            print("FR7 FAIL:", line, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
