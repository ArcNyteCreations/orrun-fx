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


def test_a_missing_core_is_an_error_at_its_first_use():
    """Tools that need no kernel still import; the first kernel says how to install the core. No way round it."""
    code = (
        f"import sys\nsys.path.insert(0, {str(ROOT / 'src')!r})\nsys.modules['orrunfx_core'] = None\n"
        "import numpy as np\nfrom orrunfx.core import native\nprint('imported')\n"
        "native.unit_rows(np.array([[3.0, 0.0, 4.0]]))\n"
    )
    env = {**os.environ, "ORRUNFX_NATIVE": "0", "ORRUNFX_ALLOW_TWINS": "1"}  # the switches older versions had
    r = subprocess.run([sys.executable, "-I", "-c", code], env=env, capture_output=True, text=True, timeout=120, cwd=ROOT)
    assert r.returncode != 0 and "imported" in r.stdout
    assert "NativeCoreMissing" in r.stderr and "unit_rows" in r.stderr and "prebuilt wheel" in r.stderr
