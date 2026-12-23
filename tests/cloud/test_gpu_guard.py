# SPDX-License-Identifier: GPL-3.0-or-later
"""A test that kills the CUDA context fails by name and does not take the tests after it along (nightly 2026-12-22)."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
CONFTEST = """
import orrunfx_gpu_guard as G
broken = []
G.gpu_error = lambda: "CUDA error 700 on cuda:0" if broken else None
def pytest_configure(config):
    config.pluginmanager.register(G.GpuGuard(), "gpu-guard")
"""
TESTS = """
import conftest
def test_a(): pass
def test_breaks_the_gpu(): conftest.broken.append(1)
def test_after_1(): assert not conftest.broken
def test_after_2(): assert not conftest.broken
"""


def _run(tmp_path, *args):
    (tmp_path / "conftest.py").write_text(CONFTEST)
    (tmp_path / "test_x.py").write_text(TESTS)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("ORRUNFX_", "PYTEST_"))}
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT / "tests"), str(tmp_path)])
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-p", "no:randomly", *args],
                       capture_output=True, text=True, cwd=tmp_path, env=env)
    return r.returncode, r.stdout


@pytest.mark.parametrize("extra", [(), ("--reruns", "1")], ids=["plain", "reruns"])
def test_a_new_worker_runs_the_tests_after_it(tmp_path, extra):
    rc, out = _run(tmp_path, "-n", "1", *extra)
    assert rc == 1 and "CUDA error 700 on cuda:0 after test_x.py::test_breaks_the_gpu" in out, out
    failed = {line.split(" ")[1] for line in out.splitlines() if line.startswith(("FAILED", "ERROR"))}
    assert failed == {"test_x.py::test_breaks_the_gpu"}, out


def test_one_process_stops_there(tmp_path):
    rc, out = _run(tmp_path)
    assert rc != 0 and "the GPU context is gone" in out and "test_after_1" not in out, out
