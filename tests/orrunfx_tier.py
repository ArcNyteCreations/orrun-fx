"""pytest plugin for the pull-request tier (orrunfx.cloud.pr_tier; registered in conftest.pytest_configure).

* ``ORRUNFX_PR_TIER=1``: deselect what a PR leaves to main and the nightly. ``ORRUNFX_PR_SKIP`` holds the
  measured list (newline-separated ids, ``module::`` for a whole module), from the ``where`` job.
* ``ORRUNFX_DURATIONS_OUT=<folder>``: write each test's setup and call seconds there (one file per xdist
  worker), for main's durations map.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from orrunfx.cloud.pr_tier import deselected


def _on(name: str) -> bool:
    return os.environ.get(name, "") not in ("", "0")


class TierPlugin:
    def __init__(self) -> None:
        self.left: list[str] = []
        self.times: dict[str, dict[str, float]] = {}

    @pytest.hookimpl(trylast=True)
    def pytest_collection_modifyitems(self, config, items):
        if not _on("ORRUNFX_PR_TIER"):
            return
        skip = {s.strip() for s in os.environ.get("ORRUNFX_PR_SKIP", "").splitlines() if s.strip()}
        keep, drop = [], []
        for item in items:
            (drop if deselected(item.nodeid, skip) else keep).append(item)
        if drop:
            config.hook.pytest_deselected(items=drop)
            items[:] = keep
            self.left = [i.nodeid for i in drop]

    def pytest_runtest_logreport(self, report):
        if report.when in ("setup", "call") and report.outcome != "rerun":
            self.times.setdefault(report.nodeid, {})[report.when] = round(report.duration, 3)

    def pytest_sessionfinish(self, session):
        out = os.environ.get("ORRUNFX_DURATIONS_OUT")
        if not out or not self.times:
            return
        worker = getattr(session.config, "workerinput", {}).get("workerid", "main")
        Path(out).mkdir(parents=True, exist_ok=True)
        (Path(out) / f"{worker}-{os.getpid()}.json").write_text(json.dumps(self.times), encoding="utf-8")

    def pytest_terminal_summary(self, terminalreporter):
        if self.left:
            terminalreporter.write_line(
                f"PR tier: {len(self.left)} heavy tests left to main and the nightly (docs/TESTING.md)")
