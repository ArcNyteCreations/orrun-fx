# SPDX-License-Identifier: GPL-3.0-or-later
"""UI tests wait through orrunfx_testing.wait_until, not a copied `time.time() < end` loop (backlog B35).

A copied loop has its own hard limit, which a loaded runner can miss; wait_until scales with ORRUNFX_WAIT_SCALE
and names what it waited for."""

import re
from pathlib import Path

TESTS = Path(__file__).resolve().parent
# a clock compared with a deadline, either way round: `time.time() < end`, `deadline > time.monotonic()`,
# `time.perf_counter() - t0 < 30`
_CLOCK = r"time\.(time|monotonic|perf_counter)\(\)"
_LOOP = re.compile(rf"{_CLOCK}\s*(-\s*\w+\s*)?[<>]=?|[<>]=?\s*{_CLOCK}")
# a poll timeout is that comparison inside an assert or next to another condition (`while busy and ...`); a loop
# on the clock alone (`while time.time() - t0 < 0.1:`) pumps events for a set time, which is fine
_TIMEOUT = re.compile(r"^\s*assert\b|\band\b|\bor\b")


def test_ui_tests_use_wait_until():
    for loop in ("assert time.time() < end", "while busy and time.monotonic() < deadline:",
                 "while not done() and deadline > time.monotonic():", "while w.pending and time.time() - t < 60:"):
        assert _LOOP.search(loop) and _TIMEOUT.search(loop), loop
    pump_for_a_while = "while time.time() - t0 < 0.1:"
    assert not _TIMEOUT.search(pump_for_a_while)
    hits = []
    for d in ("app", "stress", "gl"):
        for f in sorted((TESTS / d).rglob("test_*.py")) if (TESTS / d).is_dir() else ():
            for i, line in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
                code = line.split("#")[0]
                if _LOOP.search(code) and _TIMEOUT.search(code):
                    hits.append(f"{f.relative_to(TESTS)}:{i}: {line.strip()}")
    assert not hits, "wait with orrunfx_testing.wait_until(cond, timeout, pump=app.processEvents):\n" + "\n".join(hits)
