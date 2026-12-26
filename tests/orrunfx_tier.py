"""pytest plugin for the pull-request tier (orrunfx.cloud.pr_tier; registered in conftest.pytest_configure).

* ``ORRUNFX_PR_TIER=1``: deselect what a PR leaves to main and the nightly. ``ORRUNFX_PR_MAP=<map>``: the
  measured times that say which tests are heavy (pr_tier.heavy); ``ORRUNFX_PR_SKIP`` adds ids by hand (one per line,
  ``module::`` for a whole module).
* ``ORRUNFX_SHARD=k/n`` with ``ORRUNFX_DURATIONS_MAP=<map>``: keep only shard ``k``'s modules.
  A map alone also puts the longest modules first (CI passes xdist ``--no-loadscope-reorder`` to keep that order).
* ``ORRUNFX_DURATIONS_OUT=<folder>``: write each test's setup, call and teardown seconds there (one file
  per xdist worker), for main's durations maps.
* ``ORRUNFX_PASSED_OUT=<file>``: write the ids of the tests that passed at their first try (PR parts).
* ``ORRUNFX_REUSE=1`` with ``ORRUNFX_PASSED_IN=<folder>``: the merge queue leaves out the tests in the folder's lists,
  which passed on the same code (orrunfx.cloud.queue_reuse). The split over parts never depends on the lists: a part
  whose download failed runs all its tests, and every test still has exactly one part.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import pytest

from orrunfx.cloud.pr_tier import PHASES, at_least, deselected, heavy, longest_first, module_of, module_seconds, read_map, shards


def _on(name: str) -> bool:
    return os.environ.get(name, "") not in ("", "0")


def _ids(item) -> set[str]:
    """The ids a report can give this test: xdist's loadgroup adds "@<group>" to the id of a grouped one."""
    groups = [m.args[0] if m.args else m.kwargs.get("name", "default") for m in item.iter_markers("xdist_group")]
    return {item.nodeid, *(f"{item.nodeid}@{g}" for g in groups)}


SAVE_EVERY_S = 60.0  # a run cancelled at its time limit keeps the times it has (2026-12-21: two kept none)


class TierPlugin:
    def __init__(self) -> None:
        self.config: pytest.Config | None = None
        self.left: list[str] = []
        self.shard = ""
        self.passed: set[str] = set()
        self.not_clean: set[str] = set()  # failed, skipped or rerun at any phase
        self.reused = 0
        self.times: dict[str, dict[str, float]] = {}
        self.failed: set[str] = set()
        self.saved = time.monotonic()

    @pytest.hookimpl(trylast=True)
    def pytest_collection_modifyitems(self, config, items):
        self.config = config
        self._tier(config, items)
        self._shard(config, items)
        self._reuse(config, items)

    def _reuse(self, config, items):
        folder = os.environ.get("ORRUNFX_PASSED_IN", "")
        if not _on("ORRUNFX_REUSE") or not folder:
            return
        done: set[str] = set()
        for f in sorted(Path(folder).rglob("*.json")):
            try:
                done |= set(json.loads(f.read_text(encoding="utf-8"))["passed"])
            except (OSError, ValueError, KeyError, TypeError):
                continue  # its tests run again
        drop = [i for i in items if done.intersection(_ids(i))]
        if drop:
            gone = {id(i) for i in drop}
            config.hook.pytest_deselected(items=drop)
            items[:] = [i for i in items if id(i) not in gone]
            self.reused = len(drop)

    def _shard(self, config, items):
        """Keep this shard's modules and start the longest first. Without a map (a run by hand) the order stays."""
        spec, path = os.environ.get("ORRUNFX_SHARD", ""), os.environ.get("ORRUNFX_DURATIONS_MAP", "")
        if not spec and not path:
            return
        durations = read_map(Path(path) if path else None)
        if floor := os.environ.get("ORRUNFX_DURATIONS_FLOOR", ""):
            durations = at_least(durations, read_map(Path(floor)))
        slow = {i.nodeid for i in items if "slow" in i.keywords}
        seconds = module_seconds([i.nodeid for i in items], durations, slow)
        if _on("ORRUNFX_REUSE"):  # balance what the PR left out; the rest mostly passed there and counts a little
            skip = set(heavy(durations))
            left = module_seconds([i.nodeid for i in items if i.nodeid in slow or deselected(i.nodeid, skip)], durations, slow)
            seconds = {m: left.get(m, 0.0) + 0.02 * s for m, s in seconds.items()}
        if spec:
            k, n = (int(x) for x in spec.split("/"))
            plan = shards(seconds, n)
            drop = [i for i in items if plan.get(module_of(i.nodeid)) != k]
            if drop:
                config.hook.pytest_deselected(items=drop)
                items[:] = [i for i in items if plan.get(module_of(i.nodeid)) == k]
            self.shard = f"shard {k}/{n}: {len(items)} tests"
        if durations["tests"]:
            items[:] = [items[i] for i in longest_first([i.nodeid for i in items], seconds)]

    def _tier(self, config, items):
        if not _on("ORRUNFX_PR_TIER"):
            return
        skip = {s.strip() for s in os.environ.get("ORRUNFX_PR_SKIP", "").splitlines() if s.strip()}
        if path := os.environ.get("ORRUNFX_PR_MAP"):
            skip |= set(heavy(read_map(Path(path))))
        keep, drop = [], []
        for item in items:
            (drop if deselected(item.nodeid, skip) else keep).append(item)
        if drop:
            config.hook.pytest_deselected(items=drop)
            items[:] = keep
            self.left = [i.nodeid for i in drop]

    def pytest_runtest_logreport(self, report):
        if report.outcome != "passed" or hasattr(report, "wasxfail"):
            self.not_clean.add(report.nodeid)
        elif report.when == "call":
            self.passed.add(report.nodeid)
        if report.failed:  # stopped early: its time says nothing, so the map keeps the one before (2026-12-22: one
            self.failed.add(report.nodeid)  # broken run put 7,200 tests in the map at 0 s and the parts lost balance)
            self.times.pop(report.nodeid, None)
        elif report.when in PHASES and report.outcome != "rerun" and report.nodeid not in self.failed:
            self.times.setdefault(report.nodeid, {})[report.when] = round(report.duration, 3)
            if self.config is not None and time.monotonic() - self.saved > SAVE_EVERY_S:
                self._save_times(self.config)

    def pytest_sessionfinish(self, session):
        self._save_times(session.config)
        out = os.environ.get("ORRUNFX_PASSED_OUT")
        if out and not hasattr(session.config, "workerinput"):  # with xdist the main process hears of every test
            Path(out).parent.mkdir(parents=True, exist_ok=True)
            Path(out).write_text(json.dumps({"passed": sorted(self.passed - self.not_clean)}), encoding="utf-8")

    def _save_times(self, config):
        out = os.environ.get("ORRUNFX_DURATIONS_OUT")
        if not out or not self.times:
            return
        self.saved = time.monotonic()
        worker = getattr(config, "workerinput", {}).get("workerid", "main")
        Path(out).mkdir(parents=True, exist_ok=True)
        file = Path(out) / f"{worker}-{os.getpid()}.json"
        part = file.with_suffix(".part")
        part.write_text(json.dumps(self.times), encoding="utf-8")
        part.replace(file)  # whole or not at all: the run can be cancelled at any moment

    def pytest_terminal_summary(self, terminalreporter):
        if self.shard:
            terminalreporter.write_line(self.shard)
        if self.reused:
            terminalreporter.write_line(f"{self.reused} tests left out: they passed on the PR with the same code")
        if self.left:
            terminalreporter.write_line(
                f"PR tier: {len(self.left)} heavy tests left to main and the nightly (docs/TESTING.md)")
