"""Nightly runs stay between 03:00 and 09:00 Pacific (src/orrunfx/cloud/nightly.py)."""
import datetime as dt
import json
from pathlib import Path

import pytest
import yaml

from orrunfx.cloud import ci_doctor, nightly as n

FOLDER = Path(__file__).resolve().parents[2] / ".github" / "workflows"
UTC = dt.timezone.utc


def _utc(*a):
    return dt.datetime(*a, tzinfo=UTC)


def _workflow(name):
    wf = yaml.safe_load((FOLDER / name).read_text(encoding="utf-8"))
    return wf, wf.get("on", wf.get(True))


def test_only_the_nightly_workflow_and_the_doctor_have_a_schedule():
    assert {p.name for p in FOLDER.glob("*.yml") if "schedule" in _workflow(p.name)[1]} == {"nightly.yml", "ci-doctor.yml"}


@pytest.mark.parametrize("suite", [*n.HOSTED, n.CLOTH, *n.MONDAY, n.VIEWPORT, n.GPU_TESTS, n.RENDER, *n.LOOKS], ids=lambda s: s.name)
def test_every_listed_workflow_can_be_started_with_its_inputs(suite):
    wf, on = _workflow(suite.file)
    assert wf["name"] == suite.name
    assert set(suite.inputs) <= set((on["workflow_dispatch"] or {}).get("inputs") or {})


def test_the_ones_started_all_at_once_do_not_use_the_4090():
    for suite in (*n.HOSTED, n.CLOTH, *n.MONDAY):
        for job in _workflow(suite.file)[0]["jobs"].values():
            assert "self-hosted" not in str(job["runs-on"]) and "local-gpu" not in str(job["runs-on"]), suite.name


def test_window_follows_daylight_saving():
    assert n.window(_utc(2026, 12, 22, 4)) == (_utc(2026, 12, 22, 11), _utc(2026, 12, 22, 16, 50))
    assert n.window(_utc(2026, 7, 1, 9, 30)) == (_utc(2026, 7, 1, 10), _utc(2026, 7, 1, 15, 50))
    assert n.window(_utc(2026, 7, 1, 12))[0] == _utc(2026, 7, 1, 10)  # open now
    assert n.window(_utc(2026, 7, 1, 15, 50))[0] == _utc(2026, 7, 2, 10)  # just over: tomorrow's
    # the nights the clocks change (2 AM, so 3 AM already has the new time)
    assert n.window(_utc(2027, 3, 13, 5))[0].hour == 11 and n.window(_utc(2027, 3, 14, 5))[0].hour == 10
    assert n.window(_utc(2027, 11, 6, 5))[0].hour == 10 and n.window(_utc(2027, 11, 7, 5))[0].hour == 11


def test_window_agrees_with_the_time_zone_database():
    zoneinfo = pytest.importorskip("zoneinfo")
    try:
        tz = zoneinfo.ZoneInfo("America/Los_Angeles")
    except zoneinfo.ZoneInfoNotFoundError:
        pytest.skip("no time zone data on this machine")
    for k in range(3 * 366):
        start, stop = n.window(_utc(2026, 1, 1, 0) + dt.timedelta(days=k))
        assert [t.astimezone(tz).strftime("%H:%M") for t in (start, stop)] == ["03:00", "08:50"]
        assert n.pacific_day(start) == start.astimezone(tz).date()


def test_a_cron_line_reaches_the_window_early_or_late():
    """Measured December 2026: GitHub starts them 5 to 9.5 hours late. Also fine: a day when it is on time."""
    crons = [c["cron"].split() for c in _workflow("nightly.yml")[1]["schedule"]]
    for month in (1, 7):
        for delay in [0.0, 0.5, *(5 + 0.25 * i for i in range(19))]:
            at = [_utc(2026, month, 5, int(c[1]), int(c[0])) + dt.timedelta(hours=delay) for c in crons]
            start = n.window(_utc(2026, month, 5, 9))[0]
            begins = [t + dt.timedelta(minutes=w) for t in at if (w := n.wait_minutes(t)) is not None]
            assert start <= min(begins) <= start + dt.timedelta(minutes=30), (month, delay)
    assert n.wait_minutes(_utc(2026, 1, 5, 4)) is None  # 7 hours early: a job can't wait that long
    assert n.wait_minutes(_utc(2026, 1, 5, 12)) == 0  # late, but there is time left
    assert n.wait_minutes(_utc(2026, 1, 5, 16, 30)) is None


def test_the_important_obelisk_runs_fit_every_night():
    for k in range(14):
        day = dt.date(2026, 12, 21) + dt.timedelta(days=k)
        plan = n.on_obelisk(day)
        need = 2 if day.weekday() == 6 else 4  # Sundays: the long soak takes the night
        assert sum(s.minutes for s in plan[:need]) <= 350, day
        assert len({s.name for s in plan}) == 5
    looks = {n.on_obelisk(dt.date(2026, 12, 22) + dt.timedelta(days=k))[3].name for k in (0, 1)}
    assert looks == {s.name for s in n.LOOKS}


class FakeActions:
    """GitHub Actions with a clock: a dispatched run takes ``takes[name]`` minutes."""

    def __init__(self, now, takes=None, broken=()):
        self.now, self.takes, self.broken = now, takes or {}, broken
        self.runs, self.log = [], []

    def clock(self):
        return self.now

    def sleep(self, s):
        self.now += dt.timedelta(seconds=s)

    def _view(self, r):
        over = r["cancelled"] or self.now >= r["end"]
        return {**{k: r[k] for k in ("id", "name", "event", "head_branch", "actor", "created_at")},
                "status": "completed" if over else "in_progress",
                "conclusion": ("cancelled" if r["cancelled"] else "success") if over else None}

    def start(self, name, actor=n.BOT):
        self.runs.append({"id": len(self.runs) + 1, "name": name, "event": "workflow_dispatch", "head_branch": "main",
                          "actor": {"login": actor}, "created_at": self.now.isoformat(), "cancelled": False,
                          "end": self.now + dt.timedelta(minutes=self.takes.get(name, 20))})

    def call(self, method, path, data=None):
        name = path.split("/")[2].removesuffix(".yml")
        if path.endswith("/dispatches"):
            if name in self.broken:
                raise RuntimeError("HTTP 422")
            self.log.append((name, self.now, data["inputs"]))
            return self.start(name) or {}
        if path.endswith("/cancel"):
            self.runs[int(name) - 1]["cancelled"] = True
            return {}
        if path.startswith("actions/workflows/"):
            return {"workflow_runs": [self._view(r) for r in self.runs if r["name"] == name]}
        return self._view(self.runs[int(name) - 1])


def _night(gh):
    said = []
    n.Night(gh, gh.clock, gh.sleep, said.append).run()
    return said


def test_a_night_runs_obelisk_one_at_a_time_and_ends_in_time():
    gh = FakeActions(_utc(2026, 12, 22, 11), {"tests": 200, "gpu-tests": 150, "slang-render": 143, "vk-viewport": 5})
    said = _night(gh)
    names = [x[0] for x in gh.log]
    assert names[:6] == [*(s.name for s in n.HOSTED), "cloth-checks"] and names[6:9] == ["vk-viewport", "gpu-tests", "slang-render"]
    pc = [r for r in gh.runs if r["name"] not in {s.name for s in (*n.HOSTED, n.CLOTH)}]
    for a, b in zip(pc, pc[1:]):
        assert dt.datetime.fromisoformat(b["created_at"]) >= a["end"]
    assert gh.now <= _utc(2026, 12, 22, 16, 51) and not any(r["cancelled"] for r in gh.runs)
    assert any("left out tonight" in s for s in said)  # one of the two look gates


def test_what_is_still_going_at_the_end_is_cancelled():
    gh = FakeActions(_utc(2026, 12, 22, 11), {"gpu-tests": 900, "tests": 900})
    _night(gh)
    assert {r["name"] for r in gh.runs if r["cancelled"]} == {"gpu-tests", "tests"}
    assert "slang-render" not in [x[0] for x in gh.log] and gh.now <= _utc(2026, 12, 22, 16, 52)


def test_sunday_gives_obelisk_to_the_long_soak_and_monday_adds_the_weeklies():
    sunday, monday = FakeActions(_utc(2026, 12, 27, 11), {"gpu-tests": 325, "vk-viewport": 5}), FakeActions(_utc(2026, 12, 28, 11))
    _night(sunday)
    _night(monday)
    assert [x[0] for x in sunday.log][5:] == ["cloth-checks", "vk-viewport", "gpu-tests"] and n.CLOTH_SUNDAY.inputs == {"what": "all"}
    assert {s.name for s in n.MONDAY} <= {x[0] for x in monday.log}
    assert not any(r["cancelled"] for r in sunday.runs)


def test_a_second_start_repeats_nothing_and_a_broken_workflow_costs_only_itself():
    gh = FakeActions(_utc(2026, 12, 22, 11), broken=("mutation",))
    gh.start("slang-render", actor="someone")  # a thread's own check is not tonight's run
    with pytest.raises(RuntimeError, match="never started: mutation"):  # red, so the doctor tries again
        _night(gh)
    first = [x[0] for x in gh.log]
    assert "slang-render" in first and "mutation" not in first and len(first) == 10
    with pytest.raises(RuntimeError):
        _night(gh)
    assert [x[0] for x in gh.log] == first


def test_a_restarted_night_looks_after_the_run_already_on_obelisk():
    gh = FakeActions(_utc(2026, 12, 22, 14, 30), {"gpu-tests": 900})
    gh.start("gpu-tests")  # started by the night's first job, which then died
    gh.now += dt.timedelta(minutes=30)
    _night(gh)  # 110 minutes left: less than gpu-tests needs, but it is already going
    assert [r["cancelled"] for r in gh.runs if r["name"] == "gpu-tests"] == [True]
    assert not any(x[0] == "slang-render" for x in gh.log)


def test_a_nightly_is_run_again_only_if_it_still_fits():
    run = {"event": "workflow_dispatch", "head_branch": "main", "name": "gpu-tests", "actor": {"login": n.BOT}}
    assert n.may_rerun(run, _utc(2026, 12, 22, 12)) and not n.may_rerun(run, _utc(2026, 12, 22, 15))
    assert not n.may_rerun(run, _utc(2026, 12, 22, 20))
    assert n.may_rerun({**run, "actor": {"login": "someone"}}, _utc(2026, 12, 22, 20))  # not a nightly


def test_while_the_pc_is_in_use_only_the_runs_on_githubs_machines_start():
    gh = FakeActions(_utc(2026, 12, 22, 11))
    n.Night(gh, gh.clock, gh.sleep, lambda s: None, held=lambda: True).run()
    assert {x[0] for x in gh.log} == {s.name for s in n.hosted(dt.date(2026, 12, 22))}
    gh, answers = FakeActions(_utc(2026, 12, 22, 11)), iter([False, True])  # taken after the first run on it
    n.Night(gh, gh.clock, gh.sleep, lambda s: None, held=lambda: next(answers, True)).run()
    on_pc = [s.name for s in n.on_obelisk(dt.date(2026, 12, 22))]
    assert [x[0] for x in gh.log if x[0] in on_pc] == on_pc[:1]


def test_nothing_starts_outside_the_window():
    gh = FakeActions(_utc(2026, 12, 22, 5))
    with pytest.raises(RuntimeError, match="opens at 11:00"):
        _night(gh)
    assert gh.log == []


@pytest.mark.parametrize("now, run, want", [
    (_utc(2026, 12, 22, 5), None, False),  # 9 PM Pacific
    (_utc(2026, 12, 22, 12), None, True),
    (_utc(2026, 12, 22, 16, 30), None, False),  # too little time left
    (_utc(2026, 12, 22, 12), {"status": "in_progress"}, False),
    (_utc(2026, 12, 22, 12), {"status": "completed", "conclusion": "success", "updated_at": "2026-12-22T11:40:00Z"}, False),
    (_utc(2026, 12, 22, 12), {"status": "completed", "conclusion": "cancelled", "updated_at": "2026-12-22T11:40:00Z"}, False),
    (_utc(2026, 12, 22, 12), {"status": "completed", "conclusion": "failure", "updated_at": "2026-12-22T11:40:00Z"}, True),
    (_utc(2026, 12, 22, 12), {"status": "completed", "conclusion": "success", "updated_at": "2026-12-22T05:00:00Z"}, True),
])
def test_the_doctor_starts_the_nightly_only_when_none_came(now, run, want):
    body = json.dumps({"workflow_runs": [run] if run else []}).encode()
    gh = ci_doctor.GitHub("o/r", token="t", transport=lambda *a: (200, body))
    assert n.needs_start(gh, now) is want
