# SPDX-License-Identifier: GPL-3.0-or-later
"""Which test crashes the 4090? Runs the tests that compile the film shaders (motion blur, OCIO colour, the app's
render paths), one file at a time; a file that dies (crash, hang, failure) is run again test by test, so the log
names the test. Prints one ``MOTION_GPU <json>`` line per step and a summary. Run through slang-render.yml
(cmd=experimental/orrun-render/tools/slang/motion_gpu_check.py, app=true)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
FILES = [  # (file, extra pytest args, working directory)
    ("experimental/orrun-render/tests/test_ocio.py", [], "experimental/orrun-render"),
    ("experimental/orrun-render/tests/test_motion_blur.py", [], "experimental/orrun-render"),
    ("tests/render/test_orrun.py", ["--gpu"], "."),
    ("tests/app/test_final_render.py", ["--gpu"], "."),
    ("tests/app/test_rendered_no_freeze.py", ["--gpu"], "."),
]
TIMEOUT = 900.0


def run(args: list[str], cwd: Path, timeout: float) -> tuple[int | str, float, str]:
    env = dict(os.environ, QT_QPA_PLATFORM="offscreen", PYTHONFAULTHANDLER="1")
    t0 = time.perf_counter()
    try:
        p = subprocess.run([sys.executable, "-m", "pytest", "-p", "no:cacheprovider", *args], cwd=cwd, env=env,
                           capture_output=True, text=True, timeout=timeout)
        return p.returncode, time.perf_counter() - t0, (p.stdout + p.stderr)[-1500:]
    except subprocess.TimeoutExpired as e:
        out = (e.stdout or b"") if isinstance(e.stdout, bytes) else (e.stdout or "")
        return "timeout", time.perf_counter() - t0, str(out)[-800:]


def collect(file: str, extra: list[str], cwd: Path) -> list[str]:
    code, _, out = run(["--collect-only", "-q", *extra, str(ROOT / file)], cwd, 300.0)
    return [ln.strip() for ln in out.splitlines() if "::" in ln]


def main() -> int:
    bad: list[str] = []
    for file, extra, wd in FILES:
        cwd = ROOT / wd
        code, secs, tail = run(["-q", "-x", *extra, str(ROOT / file)], cwd, TIMEOUT)
        print("MOTION_GPU " + json.dumps({"file": file, "code": code, "s": round(secs, 1)}), flush=True)
        if code == 0:
            continue
        print(tail, flush=True)
        ids = collect(file, extra, cwd)
        for tid in ids:
            c, s, t = run(["-q", *extra, str(ROOT / file) + "::" + tid.split("::", 1)[1]], cwd, TIMEOUT)
            print("MOTION_GPU " + json.dumps({"test": tid, "code": c, "s": round(s, 1)}), flush=True)
            if c != 0:
                bad.append(f"{tid} -> {c}")
                print(t, flush=True)
    print("MOTION_GPU_SUMMARY " + json.dumps({"bad": bad}), flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
