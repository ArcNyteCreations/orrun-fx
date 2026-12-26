# SPDX-License-Identifier: GPL-3.0-or-later
"""The tests written for the older cloth solvers (VBD, NeDO, ZOZO), run on the unified one: what it still has to learn before
they go.

    slang-render cmd=experimental/unified-solver/old_tests.py app=true target=moonhome
    python experimental/unified-solver/old_tests.py tests/cloth/test_snaps.py -k ring     (anything after the name goes to pytest)

Every solver the app would start is swapped for the unified one, whatever the test asks for. Tests that look inside an older
solver fail here for that reason alone. One line per test that failed (MISS) or passed (DONE). A test over its time ends its process
on Windows, so the rest go on in a new one. The names in passed.txt (what an earlier run got to) come last."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WHERE = ["tests/cloth", "tests/solvers/test_cloth_vbd.py", "tests/solvers/test_cloth_zozo.py", "tests/solvers/test_cloth_nedo.py",
         "tests/solvers/test_cloth_sleep.py", "tests/hair/test_hair_cloth.py", "tests/hair/test_hood_nedo.py",
         "tests/character/test_character_colliders.py", "tests/core/test_field_collider.py"]  # fmt: skip
# the others that have cloth in them: old_tests.py elsewhere
ELSEWHERE = ["tests/core/test_checkpoint.py", "tests/core/test_composition.py", "tests/coupling", "tests/flip/test_cloth_in_water.py",
             "tests/gas", "tests/fuzz/test_fuzz_cloth.py", "tests/physics/test_long_run_drift.py", "tests/solvers/test_activity_policies.py",
             "tests/destruction/test_real_shape_colliders.py", "tests/character/test_armor.py", "tests/library/test_library.py",
             "-k", "cloth or garment or drape or strap or curtain or armor or hood or wind or presets or together"]  # fmt: skip


PASSED = Path(__file__).with_name("passed.txt")
SECONDS = 1200  # a test


class Swap:
    """The pytest plugin. ``log``: a line per test as it starts, so that a new process knows what is behind it."""

    def __init__(self, log: Path):
        self.log = log

    def pytest_collection_modifyitems(self, items) -> None:
        begun = set(self.log.read_text("utf-8").splitlines()) if self.log.exists() else set()
        old = set(PASSED.read_text("utf-8").splitlines()) if PASSED.exists() else set()
        items[:] = sorted((i for i in items if i.nodeid not in begun), key=lambda i: i.nodeid in old)

    def pytest_runtest_logstart(self, nodeid) -> None:
        with self.log.open("a", encoding="utf-8") as f:
            f.write(nodeid + "\n")

    def pytest_configure(self, config) -> None:
        from orrunfx.core import simulation
        from orrunfx.solvers import cloth_zozo

        real = simulation._cloth_solver
        simulation._cloth_solver = lambda backend, substeps: real("unified", substeps)
        cloth_zozo.available = lambda *a, **k: (True, "swapped for the unified solver")
        cloth_zozo.has_buckling = lambda: True
        os.environ.setdefault("ORRUNFX_ZOZO_ROOT", str(ROOT))  # what these tests ask before they run at all

    def pytest_runtest_logreport(self, report) -> None:
        if report.failed:
            last = str(report.longrepr).strip().splitlines()
            why = next((x for x in last if x.startswith("E ")), last[-1] if last else "")
            print(f"\nMISS {report.nodeid} | {why[2:].strip()[:220]}", flush=True)
        elif report.when == "call":
            print(f"\nDONE {report.nodeid} {report.duration:.0f} s", flush=True)


def one() -> int:
    import pytest

    sys.path[:0] = [str(ROOT / "tests"), str(ROOT / "tests" / "cloth")]
    args = sys.argv[1:] or [*WHERE, "-m", "not bench"]
    if args == ["elsewhere"]:
        args = [*ELSEWHERE, "-m", "not bench"]
    return int(pytest.main(["-q", "-s", "-p", "no:cacheprovider", "--tb=short", f"--timeout={SECONDS}", *args],
                           plugins=[Swap(Path(os.environ["OLD_TESTS_LOG"]))]))  # fmt: skip


def main() -> None:
    with tempfile.TemporaryDirectory() as d:
        log = Path(d) / "begun.txt"
        behind = -1
        while True:
            code = subprocess.run([sys.executable, __file__, *sys.argv[1:]], env={**os.environ, "OLD_TESTS_LOG": str(log)}).returncode
            begun = log.read_text("utf-8").splitlines() if log.exists() else []
            if code in (0, 1, 5) or len(begun) == behind:  # it came to its end, or can't even start
                print(f"\nEND {len(begun)} tests, pytest said {code}", flush=True)
                return
            behind = len(begun)
            if begun:
                print(f"\nMISS {begun[-1]} | its process ended ({code}): over {SECONDS} s, or a crash", flush=True)


if __name__ == "__main__":
    if "OLD_TESTS_LOG" in os.environ:
        sys.exit(one())
    if sys.argv[1:] in ([], ["elsewhere"]):  # the PC's own environment has the app, not its test tools
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-e", f"{ROOT}[dev]"], check=True)
    main()  # what fails is the answer, not an error
