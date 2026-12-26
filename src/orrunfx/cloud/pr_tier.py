"""The pull-request test tier: what a PR leaves to main and the nightly (docs/TESTING.md "What runs where").

A PR's job is to catch a broken change in minutes, not to prove the release. So pull requests run the quick tier:

* tests whose measured time on main is over ``LIMIT_S`` seconds (the call), and whole modules whose module or
  class fixture alone takes that long (deselecting only the first test there would hand its setup to the next),
* the UI stress sessions, soak and huge-scene tests (``STATIC_PREFIXES``; ``ui-stress.yml`` runs 30 seeds on
  every merge),
* never ``NEVER_DESELECT`` (the tests that guard CI and the installer list).

Every merge to main and the nightly run the whole suite on both Pythons and both systems, so whatever a PR
leaves out is caught within one main run, and the release job only tags a commit whose full run passed
(``orrunfx.cloud.full_runs``).

Times come from main's Python 3.13 jobs, one map for Linux and one for Windows (some tests take three times as long
there, so Linux times split the Windows parts badly): ``tests/orrunfx_tier.py`` writes every test's setup, call and
teardown seconds when ``ORRUNFX_DURATIONS_OUT`` names a folder; ``build`` merges the workers' files into one map, saved
in the Actions cache like the impact map. A missing map leaves only the static rules.

CLI::

    python -m orrunfx.cloud.pr_tier build --inputs <folder> --out durations.json
    python -m orrunfx.cloud.pr_tier heavy --map durations.json [--limit 8]   # ids, one per line

An id ending in ``::`` is a whole module.

**Shards.** With ``ORRUNFX_SHARD=k/n`` (and ``ORRUNFX_DURATIONS_MAP`` naming the map) the plugin keeps only the
modules of shard ``k``: whole modules, balanced by their measured time (``shards``), so CI runs one suite on
``n`` runners at once. Every shard job of a system must read the same map (tests.yml passes the exact cache key).
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from collections.abc import Collection
from pathlib import Path

PHASES = ("setup", "call", "teardown")
LIMIT_S = 8.0  # owner 2026-12-14: "be aggressive"; the quick tier is about 10 minutes of a 4-core runner
STATIC_PREFIXES = ("tests/stress/test_ui_monkey.py::", "tests/soak/", "tests/huge/")
NEVER_DESELECT = ("tests/cloud/", "tests/components/", "tests/stress/test_monkey_coverage.py::")


def module_of(nodeid: str) -> str:
    return nodeid.split("::", 1)[0] + "::"


# the slowest tests' times from the merge queue's logs (2026-12-22): what the map falls back to when the Actions cache
# has lost it, so the parts stay balanced until main's next run. Not kept up to date: main's times go over it.
SEED = Path(__file__).resolve().parents[3] / "tests" / "test-times-seed.json"


def read_map(path: Path | None, seed: Path = SEED) -> dict:
    """The map at ``path`` over the ``seed``; a file that is missing or damaged counts as empty."""
    tests: dict = {}
    for f in (seed, path):
        try:
            tests.update(json.loads(f.read_text(encoding="utf-8"))["tests"] if f else {})
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return {"version": 1, "tests": tests}


def at_least(durations: dict, floor: dict) -> dict:
    """``durations`` with no test under its time in ``floor``. Windows' own map holds next to nothing for tests that
    were skipped there when it was made (the graphics ones, until its machines had a Vulkan driver, 2026-12-25)."""
    tests = dict(durations["tests"])
    for n, t in floor["tests"].items():
        own = tests.get(n, {})
        tests[n] = {w: max(own.get(w, 0.0), t.get(w, 0.0)) for w in PHASES}
    return {"version": 1, "tests": tests}


def build(inputs: Path, base: dict | None = None) -> dict:
    """Merge the per-worker files ({nodeid: {"setup": s, "call": s, "teardown": s}}) into one map; the larger time wins. A test
    this run did not time keeps its time from ``base`` (the map before), so a cancelled run never empties the map."""
    tests: dict[str, dict[str, float]] = defaultdict(lambda: dict.fromkeys(PHASES, 0.0))
    for f in sorted(inputs.glob("*.json")):
        for nodeid, t in json.loads(f.read_text(encoding="utf-8")).items():
            row = tests[nodeid]
            for when in PHASES:
                row[when] = max(row[when], float(t.get(when, 0.0)))
    new = {k: {w: round(v, 3) for w, v in t.items()} for k, t in tests.items()}
    return {"version": 1, "tests": dict(sorted({**(base or {}).get("tests", {}), **new}.items()))}


def heavy(durations: dict, limit: float = LIMIT_S) -> list[str]:
    """Test ids (and ``module::`` prefixes) a PR leaves to main: call over ``limit``, or a module whose
    fixture setup is over ``limit`` (that cost moves to whichever test of the module runs first)."""
    out: set[str] = set()
    modules: set[str] = set()
    for nodeid, t in durations.get("tests", {}).items():
        if nodeid.startswith(NEVER_DESELECT):
            continue
        if t.get("setup", 0.0) > limit:
            modules.add(module_of(nodeid))
        elif t.get("call", 0.0) > limit:
            out.add(nodeid)
    out = {n for n in out if module_of(n) not in modules}
    return sorted(modules) + sorted(out)


def deselected(nodeid: str, skip: set[str]) -> bool:
    """True when a PR run leaves this test to main (static rules, then the measured list)."""
    if nodeid.startswith(NEVER_DESELECT):
        return False
    if nodeid.startswith(STATIC_PREFIXES):
        return True
    if nodeid in skip or module_of(nodeid) in skip:
        return True
    base = nodeid.split("[", 1)[0]  # a parametrised test listed without its parameters
    return base in skip


UNKNOWN_TEST_S = 2.0  # a test the map has never timed (new, or no map yet)
UNKNOWN_SLOW_S = 60.0  # ... and marked `slow`: PRs never time those, so new ones all landed in one part (2026-12-25)


def module_seconds(nodeids: list[str], durations: dict, slow: Collection[str] = ()) -> dict[str, float]:
    """Estimated seconds per test module: its tests' call and teardown times plus its slowest setup (a module
    fixture). ``slow``: the ids marked slow, which count more until they are timed."""
    tests = durations.get("tests", {})
    calls: dict[str, float] = defaultdict(float)
    setup: dict[str, float] = defaultdict(float)
    for n in nodeids:
        m = module_of(n)
        t = tests.get(n) or tests.get(n.split("[", 1)[0])
        calls[m] += t.get("call", 0.0) + t.get("teardown", 0.0) if t else UNKNOWN_SLOW_S if n in slow else UNKNOWN_TEST_S
        setup[m] = max(setup[m], t.get("setup", 0.0) if t else 0.0)
    return {m: calls[m] + setup[m] for m in calls}


def shards(seconds: dict[str, float], total: int) -> dict[str, int]:
    """Module -> shard (1..total): whole modules, longest first onto the least loaded shard (LPT).
    Deterministic for the same modules and map, so every shard job computes the same split."""
    load = [0.0] * total
    out = {}
    for m, sec in sorted(seconds.items(), key=lambda kv: (-kv[1], kv[0])):
        i = min(range(total), key=lambda k: (load[k], k))
        load[i] += sec
        out[m] = i + 1
    return out


def longest_first(nodeids: list[str], seconds: dict[str, float]) -> list[int]:
    """Order (indices into ``nodeids``) that starts the longest modules first, each module's tests kept together and
    in their own order: a long test picked up last would hold the whole shard while the other workers sit idle."""
    return sorted(range(len(nodeids)), key=lambda i: (-seconds.get(module_of(nodeids[i]), 0.0), module_of(nodeids[i]), i))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m orrunfx.cloud.pr_tier")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--inputs", type=Path, required=True)
    b.add_argument("--out", type=Path, required=True)
    b.add_argument("--base", type=Path, help="the map before: its times stay for tests this run did not time")
    h = sub.add_parser("heavy")
    h.add_argument("--map", type=Path, required=True)
    h.add_argument("--limit", type=float, default=LIMIT_S)
    a = ap.parse_args(argv)
    if a.cmd == "build":
        timed = len(build(a.inputs)["tests"])
        data = build(a.inputs, read_map(a.base))
        print(f"{timed} tests timed, {len(data['tests'])} in the map -> {a.out}")
        if data["tests"]:
            a.out.write_text(json.dumps(data, indent=0), encoding="utf-8")
        return 0
    for nodeid in heavy(read_map(a.map), a.limit):  # no map yet: only the static rules apply
        print(nodeid)
    return 0


if __name__ == "__main__":
    sys.exit(main())
