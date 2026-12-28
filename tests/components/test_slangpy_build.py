# SPDX-License-Identifier: GPL-3.0-or-later
"""The app and the renderer ask for our own SlangPy build (packaging/slangpy), the one its patch makes."""

import re
import runpy
import tomllib
from pathlib import Path

import pytest
from packaging.markers import default_environment
from packaging.requirements import Requirement

ROOT = Path(__file__).parents[2]
BUILD = runpy.run_path(str(ROOT / "packaging/slangpy/version.py"))
PC = {"Windows": {"sys_platform": "win32", "platform_machine": "AMD64"}, "Linux": {"sys_platform": "linux", "platform_machine": "x86_64"},
      "Mac": {"sys_platform": "darwin", "platform_machine": "arm64"}}


def _asked(where: str) -> list[Requirement]:
    data = tomllib.loads((ROOT / where / "pyproject.toml").read_text(encoding="utf-8"))
    return [r for r in map(Requirement, data["project"]["dependencies"]) if r.name == "slangpy"]


def test_the_app_and_the_renderer_ask_for_the_same():
    assert [str(r) for r in _asked(".")] == [str(r) for r in _asked("experimental/orrun-render")]


@pytest.mark.parametrize("python", ["3.11", "3.12", "3.13", "3.14"])
@pytest.mark.parametrize("system", PC)
def test_every_machine_gets_one_build_and_ours_where_there_is_one(system, python):
    env = {**default_environment(), **PC[system], "python_version": python, "python_full_version": python + ".0"}
    (r,) = [r for r in _asked(".") if r.marker.evaluate(env)]
    if system == "Mac" or python not in ("3.12", "3.13"):
        assert str(r.specifier) == f"=={BUILD['UPSTREAM']}"
    else:
        name = r.url.rsplit("/", 1)[1].replace("%2B", "+")
        assert name.startswith(f"slangpy-{BUILD['version']()}-cp{python.replace('.', '')}-"), "the patch changed: publish it, then point at it"
        assert f"/{BUILD['tag']()}/" in r.url and ("win_amd64" in name) == (system == "Windows")


def test_the_lock_file_holds_these_builds():
    lock = (ROOT / "uv.lock").read_text(encoding="utf-8")
    for r in _asked("."):
        assert not r.url or re.search(re.escape(r.url) + r'", hash = "sha256:[0-9a-f]{64}"', lock), r.url
