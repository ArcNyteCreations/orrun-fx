# SPDX-License-Identifier: GPL-3.0-or-later
"""gpu-tests: PRs run only the GPU tests their change reaches, split over parallel pods (orrunfx.cloud.gpu_plan)."""

from pathlib import Path

import yaml

from orrunfx.cloud import gpu_plan as g

WF = Path(__file__).resolve().parents[2] / ".github" / "workflows" / "gpu-tests.yml"


def test_parts_follow_the_selection():
    assert g.parts("none") == 0  # the change reaches no tests: no GPU run at all
    assert g.parts("all") == g.PARTS_FULL
    assert g.parts("") == g.PARTS_FULL
    assert g.parts("all", nightly=True) == 1  # nightly steps run one after another in one job
    few = " ".join(f"tests/a/test_{i}.py" for i in range(g.SPLIT_MIN_FILES - 1))
    some = " ".join(f"tests/a/test_{i}.py" for i in range(g.SPLIT_MIN_FILES))
    many = " ".join(f"tests/a/test_{i}.py" for i in range(g.FULL_MIN_FILES))
    assert g.parts(few) == 1 and g.parts(some) == g.PARTS_SOME and g.parts(many) == g.PARTS_FULL
    assert g.shards(3) == [1, 2, 3] and g.shards(0) == [1]


def test_cli(capsys):
    g.main(["parts", "--tests", "tests/x.py"])
    g.main(["shards", "--parts", "2"])
    assert capsys.readouterr().out.split() == ["1", "[1,", "2]"]


def test_gpu_tests_select_split_and_stop_every_pod():
    wf = yaml.safe_load(WF.read_text(encoding="utf-8"))
    start, test, cleanup = wf["jobs"]["start"], wf["jobs"]["test"], wf["jobs"]["cleanup"]
    steps = {s.get("id"): s for s in start["steps"] if s.get("id")}
    # PRs and merges to main: only the GPU tests the change reaches (one 4090, owner 2026-12-17); nightly, by
    # hand: everything
    assert steps["sel"]["if"] == "github.event_name == 'pull_request' || github.event_name == 'push'"
    assert "orrunfx.cloud.impact select" in steps["sel"]["run"]
    assert "/compare/$BEFORE...$AFTER" in steps["sel"]["run"]  # a merge's files: the pushed range
    assert "gpu_plan parts" in steps["pick"]["run"] and "[ \"$target\" = cloud ] || parts=1" in steps["pick"]["run"]
    assert '--label "${RUNNER_LABEL}p$k"' in steps["pod"]["run"]  # one runner per part
    assert test["strategy"]["matrix"]["shard"] == "${{ fromJSON(needs.start.outputs.shards) }}"
    assert test["strategy"]["fail-fast"] is False
    assert "matrix.shard" in test["runs-on"][1] and test["env"]["ORRUNFX_SHARD"].count("matrix.shard") == 1
    run = next(s for s in test["steps"] if s.get("name") == "Full test suite, with the tests that need a graphics card")["run"]
    assert run.count("$SELECTED || [ $? = 5 ]") == 2  # an empty part or selection is not a failure
    assert "for pod in $POD_IDS" in cleanup["steps"][-1]["run"]
    assert wf["permissions"]["pull-requests"] == "read"


def test_pr_gpu_runs_need_the_gpu_label():
    """One 4090 on the PC: renderer and viewport GPU runs on a pull request only when it has the gpu label."""
    for name, job in (("slang-render.yml", "pick"), ("vk-viewport.yml", "gate")):
        wf = yaml.safe_load((WF.parent / name).read_text(encoding="utf-8"))
        assert "labeled" in wf[True]["pull_request"]["types"], name
        cond = wf["jobs"][job]["if"]
        assert "contains(github.event.pull_request.labels.*.name, 'gpu')" in cond, name
        assert "github.event.label.name == 'gpu'" in cond, name  # another label doesn't start a second run
