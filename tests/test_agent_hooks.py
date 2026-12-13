# SPDX-License-Identifier: GPL-3.0-or-later
"""The repo's agent hooks (.claude/hooks): long output is trimmed without losing failures or exit codes."""

import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

HOOKS = Path(__file__).resolve().parents[1] / ".claude" / "hooks"


def load(name):
    spec = importlib.util.spec_from_file_location(name, HOOKS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_noisy_commands_are_wrapped_and_others_left_alone():
    wrap = load("trim_bash").wrap
    assert "trim_output.py" in wrap("pytest -q tests/core 2>&1", "/x/trim_output.py")
    assert wrap("cargo test -p core", "t") and wrap("gh run view 1 --log-failed", "t")
    for cmd in ("git status", "ls -la", "pytest -q | tail -5", "pytest -q > out.txt", "pytest -q #full",
                "grep -rn pytest src"):
        assert wrap(cmd, "t") is None, cmd


def test_long_output_keeps_failures_head_and_tail(tmp_path):
    trim = load("trim_output").trim
    lines = [f"line {i}" for i in range(1000)]
    lines[500] = "FAILED tests/test_x.py::test_y - AssertionError"
    out, cut = trim(lines)
    assert cut > 800 and lines[500] in out and out[0] == "line 0" and out[-1] == "line 999"
    short = [f"l{i}" for i in range(20)]
    assert trim(short) == (short, 0)


# On Windows runners "bash" on PATH is WSL's launcher with no distro (not Git Bash), so it can't run the check.
@pytest.mark.skipif(shutil.which("bash") is None or sys.platform == "win32", reason="needs a real bash")
def test_wrapped_command_keeps_its_exit_code():
    trimmer = HOOKS / "trim_output.py"
    cmd = load("trim_bash").wrap("make 2>/dev/null; seq 1 400; exit 3", str(trimmer))
    cmd = cmd.replace(" python ", f" {sys.executable} ")
    res = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True, check=False)
    assert res.returncode == 3 and "full log:" in res.stdout and res.stdout.count("\n") < 120


def test_ledger_counts_each_reply_once(tmp_path):
    led = load("ledger")
    rows = [
        {"type": "assistant", "message": {"id": "a", "model": "m", "usage": {"input_tokens": 10, "output_tokens": 5,
                                                                         "cache_read_input_tokens": 100}}},
        {"type": "assistant", "message": {"id": "a", "model": "m", "usage": {"input_tokens": 10, "output_tokens": 5,
                                                                         "cache_read_input_tokens": 100}}},
        {"type": "user", "message": {"content": [{"type": "tool_result", "content": [{"type": "image"}]}]}},
    ]
    t = tmp_path / "t.jsonl"
    t.write_text("\n".join(json.dumps(r) for r in rows))
    got = led.tally(t)
    assert got["total_tokens"] == 115 and got["api_calls"] == 1 and got["images"] == 1
