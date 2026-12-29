"""The nightly runs, all inside 03:00 to 09:00 Pacific (owner 2026-12-22: Arc uses the PC the rest of the day).

GitHub starts a cron line here 5 to 10 hours late, so the nightly workflows have no ``schedule`` of their own.
``.github/workflows/nightly.yml`` has a few early cron lines instead; whichever arrives first waits on one of
GitHub's runners until 03:00 Pacific (``wait``), then starts every nightly workflow (``run``):

- the ones on GitHub's runners all at once;
- the ones on Obelisk one after another, each only if its usual time still fits
  before the end, and none while an open issue has the label ``pc-in-use`` (orrunfx.cloud.pc_hold);
- at 08:50 whatever is still going or queued is cancelled, so the PC is free by 09:00.

A workflow that already had its run tonight is not started again, so a late cron line, or the CI doctor (which
starts nightly.yml when no cron line arrived), never repeats work. Tests: tests/cloud/test_nightly.py.

Usage::

    python -m orrunfx.cloud.nightly wait|run --repo OWNER/NAME
"""
from __future__ import annotations

import argparse
import datetime as _dt
import os
import time
from typing import Any, Callable, NamedTuple

from . import pc_hold

UTC = _dt.timezone.utc
OPEN = _dt.time(3, 0)
STOP = _dt.time(8, 50)  # cancelling and cleaning up takes a few minutes; everything is over by 09:00
MAX_WAIT_MIN = 335.0  # a job on GitHub's runners lasts 6 hours at most
MIN_USEFUL_MIN = 45.0  # with less than this left, tonight is over
POLL_S = 180.0
BOT = "github-actions[bot]"  # who starts a run that nightly.yml dispatched
WORKFLOW = "nightly.yml"


class Suite(NamedTuple):
    name: str  # the workflow's name
    inputs: dict[str, str] = {}
    minutes: float = 0.0  # usual time (measured December 2026)

    @property
    def file(self) -> str:
        return f"{self.name}.yml"


HOSTED = (Suite("tests", minutes=140), Suite("ui-stress", minutes=200), Suite("mutation", minutes=5),
          Suite("ui-freezes", minutes=30))
CLOTH = Suite("cloth-checks", {"what": "tests"}, 45)  # the cloth tests that take minutes on a processor
CLOTH_SUNDAY = CLOTH._replace(inputs={"what": "all"}, minutes=300)  # and every costume, sewn and measured
MONDAY = tuple(Suite(s, minutes=30) for s in ("supply-chain", "components", "components-clean-install", "gpu-image"))
VIEWPORT = Suite("vk-viewport", minutes=10)
GPU_TESTS = Suite("gpu-tests", {"nightly": "true", "target": "obelisk"}, 150)
GPU_TESTS_SUNDAY = GPU_TESTS._replace(minutes=320)  # the 2-hour soaks and fuzz x100
RENDER = Suite("slang-render", {"nightly": "true", "target": "obelisk"}, 145)
POD_CRASH = Suite("pod-crash-gate", {"render_minutes": "999"}, 35)  # 999: wait for the PC, never a pod
BY_NAME = {s.name: s for s in (*HOSTED, CLOTH, *MONDAY, VIEWPORT, GPU_TESTS, RENDER, POD_CRASH)}


def hosted(day: _dt.date) -> list[Suite]:
    return [*HOSTED, CLOTH_SUNDAY if day.weekday() == 6 else CLOTH, *(MONDAY if day.weekday() == 0 else ())]


def on_obelisk(day: _dt.date) -> list[Suite]:
    """Tonight's Obelisk order, most important first. What no longer fits is left out
    (``run`` says so)."""
    return [VIEWPORT, GPU_TESTS_SUNDAY if day.weekday() == 6 else GPU_TESTS, RENDER, POD_CRASH]


# ------------------------------------------------------------------------------------------------- the clock
def pacific_offset(day: _dt.date) -> _dt.timedelta:
    """UTC offset at 03:00 Pacific on ``day``: -7 h from the second Sunday of March to the first Sunday of
    November, else -8 h. (Written out: Windows Python has no time zone data without an extra package.)"""
    def sunday(month: int, nth: int) -> _dt.date:
        first = _dt.date(day.year, month, 1)
        return first + _dt.timedelta(days=(6 - first.weekday()) % 7 + 7 * (nth - 1))
    return _dt.timedelta(hours=-7 if sunday(3, 2) <= day < sunday(11, 1) else -8)


def window(now: _dt.datetime) -> tuple[_dt.datetime, _dt.datetime]:
    """(start, stop) in UTC of the window that is open now, or else of the next one."""
    day = (now.astimezone(UTC) - _dt.timedelta(hours=8)).date()
    while True:
        tz = _dt.timezone(pacific_offset(day))
        start, stop = (_dt.datetime.combine(day, t, tz).astimezone(UTC) for t in (OPEN, STOP))
        if now < stop:
            return start, stop
        day += _dt.timedelta(days=1)


def pacific_day(start: _dt.datetime) -> _dt.date:
    return (start - _dt.timedelta(hours=8)).date()  # 03:00 Pacific minus at most an hour: the same day


def _minutes(a: _dt.datetime, b: _dt.datetime) -> float:
    return (b - a).total_seconds() / 60


def _parse(t: str) -> _dt.datetime:
    return _dt.datetime.fromisoformat(t.replace("Z", "+00:00"))


# ------------------------------------------------------------------------------------------------- the runs
def started_by_nightly(run: dict) -> bool:
    """A nightly run on main that nightly.yml started (not a thread's own hand-started check)."""
    return (run.get("event") == "workflow_dispatch" and run.get("head_branch") == "main"
            and run.get("name") in BY_NAME and (run.get("actor") or {}).get("login") == BOT)


def planned_minutes(run: dict) -> float:
    """The usual time of a nightly suite someone started by hand on main (a release's full run), else 0. Its green
    runs may be too few to tell, and the watchdog would take a long suite for a stuck one."""
    by_hand = run.get("event") == "workflow_dispatch" and run.get("head_branch") == "main"
    return BY_NAME[run["name"]].minutes if by_hand and run.get("name") in BY_NAME else 0.0


def may_rerun(run: dict, now: _dt.datetime) -> bool:
    """False for a nightly run that would not finish inside the window when started again now."""
    if not started_by_nightly(run):
        return True
    start, stop = window(now)
    return start <= now and BY_NAME[run["name"]].minutes <= _minutes(now, stop)


def _runs(gh: Any, file: str) -> list[dict]:
    return gh.call("GET", f"actions/workflows/{file}/runs?branch=main&per_page=30").get("workflow_runs", [])


def tonight(gh: Any, suite: Suite, start: _dt.datetime) -> dict | None:
    """The newest run of ``suite`` that nightly.yml started since ``start``."""
    got = [r for r in _runs(gh, suite.file) if started_by_nightly(r) and _parse(r["created_at"]) >= start]
    return max(got, key=lambda r: r["created_at"], default=None)


def needs_start(gh: Any, now: _dt.datetime) -> bool:
    """For the CI doctor: the window is open, there is time left, and no nightly.yml run is going, finished or
    cancelled tonight (a person who cancels it wants the PC). A failed one is started again."""
    start, stop = window(now)
    if now < start or _minutes(now, stop) < MIN_USEFUL_MIN:
        return False
    return not any(r["status"] != "completed"
                   or (r.get("conclusion") in ("success", "cancelled") and _parse(r["updated_at"]) >= start)
                   for r in _runs(gh, WORKFLOW))


def wait_minutes(now: _dt.datetime) -> float | None:
    """Minutes until tonight's work may start; None when this run has nothing to do (too early or too late)."""
    start, stop = window(now)
    left = max(0.0, _minutes(now, start))
    return None if left > MAX_WAIT_MIN or _minutes(now, stop) < MIN_USEFUL_MIN else left


class Night:
    """One night's runs. ``clock`` and ``sleep`` are replaced in tests."""

    def __init__(self, gh: Any, clock: Callable[[], _dt.datetime] = lambda: _dt.datetime.now(UTC),
                 sleep: Callable[[float], None] = time.sleep, say: Callable[[str], None] = print,
                 held: Callable[[], bool] = lambda: False):
        self.held = held  # asked before each run on Obelisk
        self.gh, self.clock, self.sleep, self.say = gh, clock, sleep, say
        self.start, self.stop = window(clock())
        self.going: dict[str, int] = {}  # workflow name -> run id
        self.failed: list[Suite] = []  # could not be started

    def begin(self, suite: Suite) -> None:
        """Start ``suite`` unless it already had its run tonight, and remember the run."""
        run = tonight(self.gh, suite, self.start)
        if run is None:
            self.gh.call("POST", f"actions/workflows/{suite.file}/dispatches", {"ref": "main", "inputs": suite.inputs})
            for _ in range(12):  # the new run shows up a few seconds later
                self.sleep(10)
                run = tonight(self.gh, suite, self.start)
                if run is not None:
                    break
            else:
                raise RuntimeError("started, but its run never showed up")
        self.going[suite.name] = run["id"]
        self.say(f"{suite.name}: {run.get('html_url', run['id'])}")

    def try_begin(self, suite: Suite) -> bool:
        try:
            self.begin(suite)
            return True
        except (RuntimeError, OSError) as exc:  # one broken workflow must not cost the others their night
            self.say(f"::warning title=nightly::{suite.name} could not be started: {exc}")
            self.failed.append(suite)
            return False

    def finished(self, name: str) -> bool:
        try:
            run = self.gh.call("GET", f"actions/runs/{self.going[name]}")
        except (RuntimeError, OSError):  # a hiccup: ask again next time
            return False
        if run["status"] != "completed":
            return False
        self.say(f"{name}: {run.get('conclusion')}")
        del self.going[name]
        return True

    def wait_for(self, name: str) -> None:
        while name in self.going and not self.finished(name) and self.clock() < self.stop:
            self.sleep(min(POLL_S, max(1.0, _minutes(self.clock(), self.stop) * 60)))

    def run(self) -> None:
        if self.clock() < self.start:
            raise RuntimeError(f"the nightly window opens at {self.start:%H:%M} UTC")
        day = pacific_day(self.start)
        for suite in hosted(day):
            self.try_begin(suite)
        for suite in on_obelisk(day):
            self.one_on_obelisk(suite)
        again, self.failed = self.failed, []
        for suite in again:  # one more try each, hours later
            self.one_on_obelisk(suite)
        for name in list(self.going):
            self.wait_for(name)
        self.close(day)
        if self.failed:
            raise RuntimeError(f"never started: {', '.join(s.name for s in self.failed)}")

    def one_on_obelisk(self, suite: Suite) -> None:
        """Start ``suite`` if it still fits and wait for it. One that is already going (this night's job died and
        was started again) is waited for whatever time is left."""
        left = _minutes(self.clock(), self.stop)
        if self.held():
            self.say(f"::notice title=nightly::{suite.name} left out: the PC is in use (label {pc_hold.LABEL})")
        elif suite.minutes > left and not self.already(suite):
            self.say(f"::notice title=nightly::{suite.name} left out tonight: it takes about "
                     f"{suite.minutes:.0f} min and {max(left, 0):.0f} are left")
        elif self.try_begin(suite):
            self.wait_for(suite.name)

    def already(self, suite: Suite) -> bool:
        try:
            return tonight(self.gh, suite, self.start) is not None
        except (RuntimeError, OSError):
            return False

    def close(self, day: _dt.date) -> None:
        """At the end of the window, cancel everything of tonight's that is still going, re-runs included."""
        for suite in (*hosted(day), *on_obelisk(day)):
            try:
                run = tonight(self.gh, suite, self.start)
                if run is not None and run["status"] != "completed":
                    self.gh.call("POST", f"actions/runs/{run['id']}/cancel")
                    self.say(f"::warning title=nightly::{suite.name} was still going at the end; cancelled")
            except (RuntimeError, OSError) as exc:
                self.say(f"::warning title=nightly::{suite.name} could not be checked or cancelled: {exc}")


def main(argv: list[str] | None = None) -> int:
    from .ci_doctor import GitHub
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("wait", "run"))
    ap.add_argument("--repo", required=True)
    a = ap.parse_args(argv)
    if a.what == "run":
        Night(GitHub(a.repo), say=lambda s: print(s, flush=True),
              held=lambda: pc_hold.on_hold(a.repo, os.environ.get("GITHUB_TOKEN", ""))).run()
        return 0
    now = _dt.datetime.now(UTC)
    start, stop = window(now)
    left = wait_minutes(now)
    print(f"window {start:%Y-%m-%d %H:%M} to {stop:%H:%M} UTC; "
          + ("nothing to do now" if left is None else f"starting in {left:.0f} min"), flush=True)
    if left is not None:
        time.sleep(left * 60 + 1)
    if out := os.environ.get("GITHUB_OUTPUT"):
        with open(out, "a", encoding="utf-8") as f:
            f.write(f"go={'false' if left is None else 'true'}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
