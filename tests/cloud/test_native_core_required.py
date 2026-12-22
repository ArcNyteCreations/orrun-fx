# SPDX-License-Identifier: GPL-3.0-or-later
"""CI and render jobs never fall back to numpy by accident (docs/plans/native-core-in-ci.md).

A job that installs the app and runs it on a GPU or renders must build the compiled core with the
``native-core`` action, and ``ORRUNFX_REQUIRE_NATIVE=1`` must turn a missing wheel into an error."""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = ROOT / ".github/workflows"

# Jobs that run the numpy twins on purpose: the test shards (twins stay tested; `Compiled core` job covers the
# wheel), UI sessions, the standalone renderer package, the installer build (builds its own wheel), the doctor
# and component installs. A new workflow that installs the app is NOT on this list until someone decides so.
TWINS_ON_PURPOSE = {
    "tests.yml", "ui-shots.yml", "ui-stress.yml", "renderer-tests.yml", "renderer-bench.yml", "windows-app.yml",
    "components.yml", "components-clean-install.yml", "mutation.yml", "sim-kernels.yml", "simkit-tests.yml",
    "char-ci.yml", "sound-reference.yml", "zozo-release.yml", "gpu-image.yml",
    "node-editor-scale.yml",
}
INSTALLS_APP = re.compile(r"pip install\b[^\n]*(-e \.|-e \"\.\[|-e \./packages|\.\[zozo\])")


def test_every_app_job_on_a_gpu_or_render_runner_builds_the_compiled_core():
    missing = []
    for wf in sorted(WORKFLOWS.glob("*.yml")):
        if wf.name in TWINS_ON_PURPOSE:
            continue
        text = wf.read_text(encoding="utf-8")
        if INSTALLS_APP.search(text) and "./.github/actions/native-core" not in text:
            missing.append(wf.name)
    assert not missing, (
        f"{missing} install the app but do not use ./.github/actions/native-core (numpy twins run 2-30x slower and "
        "mostly single-core). Add the action after the install step, or list the workflow in TWINS_ON_PURPOSE with a reason."
    )


def test_the_action_requires_the_core_after_building_it():
    text = (ROOT / ".github/actions/native-core/action.yml").read_text(encoding="utf-8")
    assert "maturin" in text and "--locked" in text
    assert "ORRUNFX_REQUIRE_NATIVE=1" in text and "GITHUB_ENV" in text


def test_windows_wheel_is_published_under_the_tag_the_action_downloads():
    """Obelisk has no Rust: the action's tag (core-wheel-<tree hash>) must be the one the Windows workflow publishes."""
    action = (ROOT / ".github/actions/native-core/action.yml").read_text(encoding="utf-8")
    wf = (WORKFLOWS / "core-wheel-windows.yml").read_text(encoding="utf-8")
    tag = 'core-wheel-$(git rev-parse HEAD:native/orrunfx-core)'
    assert tag in action and tag in wf
    assert "windows-latest" in wf and "contents: write" in wf
    assert "win_amd64" in action


def _import_native(env_extra: dict[str, str], hide_core: bool = True) -> subprocess.CompletedProcess:
    env = {k: v for k, v in os.environ.items() if not k.startswith(("ORRUNFX_", "PYTEST_ADDOPTS"))}
    env.update(env_extra)
    # a finder that refuses orrunfx_core stands in for a job where the wheel was never built
    code = (
        f"import sys\nsys.path.insert(0, {str(ROOT / 'src')!r})\n"
        + ("sys.modules['orrunfx_core'] = None\n" if hide_core else "")
        + "from orrunfx.core import native\nprint('available', native.available())\n"
    )
    return subprocess.run([sys.executable, "-I", "-c", code], env=env, capture_output=True, text=True, timeout=120, cwd=ROOT)


def test_require_flag_turns_a_missing_core_into_an_error():
    r = _import_native({"ORRUNFX_REQUIRE_NATIVE": "1"})
    assert r.returncode != 0
    assert "ORRUNFX_REQUIRE_NATIVE=1" in r.stderr and "orrunfx_core" in r.stderr


def test_explicit_opt_out_still_gets_the_twins():
    r = _import_native({"ORRUNFX_REQUIRE_NATIVE": "1", "ORRUNFX_NATIVE": "0"})
    assert r.returncode == 0, r.stderr
    assert "available False" in r.stdout


def test_without_the_flag_a_missing_core_falls_back_as_before():
    r = _import_native({})
    assert r.returncode == 0, r.stderr
    assert "available False" in r.stdout


def _run_kernel(env_extra: dict[str, str]) -> subprocess.CompletedProcess:
    """A process that is not a test (no pytest) runs one wrapper with the compiled core hidden."""
    env = {k: v for k, v in os.environ.items() if not k.startswith(("ORRUNFX_", "PYTEST_ADDOPTS"))}
    env.update(env_extra)
    code = (
        f"import sys\nsys.path.insert(0, {str(ROOT / 'src')!r})\nsys.modules['orrunfx_core'] = None\n"
        "import numpy as np\nfrom orrunfx.core import native\n"
        "print('rows', native.unit_rows(np.array([[3.0, 0.0, 4.0]]))[0].tolist())\n"
    )
    return subprocess.run([sys.executable, "-I", "-c", code], env=env, capture_output=True, text=True, timeout=120, cwd=ROOT)


def test_outside_tests_a_missing_core_refuses_the_slow_twins():
    r = _run_kernel({})
    assert r.returncode != 0
    assert "NativeCoreMissing" in r.stderr and "unit_rows" in r.stderr and "prebuilt wheel" in r.stderr


def test_twins_run_when_asked_by_name_or_under_tests():
    for env in ({"ORRUNFX_NATIVE": "0"}, {"ORRUNFX_ALLOW_TWINS": "1"}):
        r = _run_kernel(env)
        assert r.returncode == 0, r.stderr
        assert "rows [0.6, 0.0, 0.8]" in r.stdout
