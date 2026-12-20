# SPDX-License-Identifier: GPL-3.0-or-later
"""GPU checks stamp their result, card and driver on the commit they tested (orrunfx.cloud.gpu_stamp)."""

from pathlib import Path

import yaml

from orrunfx.cloud import gpu_stamp

WF = Path(__file__).resolve().parents[2] / ".github" / "workflows"


def test_describe_names_the_card_driver_and_machine():
    smi = "NVIDIA GeForce RTX 4090, 591.44\n"
    assert gpu_stamp.describe(smi, "Windows", "obelisk") == "RTX 4090, driver 591.44, Windows (obelisk)"
    assert gpu_stamp.describe("NVIDIA RTX A5000, 580.95\nNVIDIA RTX A5000, 580.95", "Linux") == \
        "RTX A5000, driver 580.95, Linux"
    assert gpu_stamp.describe("", "") == "unknown GPU"
    assert len(gpu_stamp.describe("x" * 300 + ", 1")) <= gpu_stamp.MAX_DESCRIPTION


def test_status_body_maps_job_states():
    b = gpu_stamp.status_body("slang-render", "success", "RTX 4090", "u")
    assert b == {"state": "success", "context": "gpu / slang-render", "description": "RTX 4090", "target_url": "u"}
    assert gpu_stamp.status_body("x", "cancelled", "", "")["state"] == "error"
    assert gpu_stamp.status_body("x", "weird", "", "")["state"] == "error"


def test_a_bad_sha_or_no_token_never_fails_the_job(capsys, monkeypatch):
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    assert gpu_stamp.main(["--repo", "o/r", "--sha", "main", "--check", "x", "--state", "success"]) == 0
    assert gpu_stamp.main(["--repo", "o/r", "--sha", "a" * 40, "--check", "x", "--state", "failure"]) == 0
    assert "gpu / x: failure" in capsys.readouterr().out


def test_every_gpu_gate_stamps_its_result():
    for name, job in (("gpu-tests", "test"), ("slang-render", "measure"), ("vk-viewport", "gate")):
        data = yaml.safe_load((WF / f"{name}.yml").read_text())
        assert data["permissions"].get("statuses") == "write", name
        steps = data["jobs"][job]["steps"]
        stamp = [s for s in steps if "gpu_stamp" in s.get("run", "")]
        assert len(stamp) == 1 and stamp[0]["if"] == "${{ !cancelled() }}", name
        assert "|| true" in stamp[0]["run"] and "${PR_HEAD:-$(git rev-parse HEAD)}" in stamp[0]["run"], name
        assert stamp[0]["env"]["PR_HEAD"] == "${{ github.event.pull_request.head.sha }}", name


def test_slang_render_picks_obelisk_or_a_pod():
    data = yaml.safe_load((WF / "slang-render.yml").read_text())
    target = data[True]["workflow_dispatch"]["inputs"]["target"]  # yaml reads the key `on` as True
    assert target["default"] == "auto" and target["options"] == ["auto", "obelisk", "moonhome", "runpod"]
    jobs = data["jobs"]
    assert jobs["start"]["needs"] == "pick" and "needs.pick.outputs.target == 'runpod'" in jobs["start"]["if"]
    assert "(obelisk only)" in jobs["measure"]["name"]  # the doctor leaves these waiting for Obelisk
    pick_env = [st for st in jobs["pick"]["steps"] if "PC_LABEL" in str(st.get("env", {}))][0]["env"]["PC_LABEL"]
    assert "inputs.target == 'moonhome'" in pick_env and "'moonhome'" in pick_env  # target=moonhome pins MoonHome, no pod
