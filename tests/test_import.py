# SPDX-License-Identifier: GPL-3.0-or-later
"""One version everywhere (PRE_RELEASE.md 2.3): the package, its metadata, --version, the scene writer."""

import importlib.metadata
import json

import orrunfx
from orrunfx.updates import Version


def test_version_is_semver():
    v = Version.parse(orrunfx.__version__)
    assert str(v) == orrunfx.__version__


def test_metadata_agrees():
    # pyproject takes the version from orrunfx/__init__.py; the wheel's metadata spells it the PEP 440 way
    from packaging.version import Version as Pep440  # pytest's own dependency

    meta = importlib.metadata.version("orrunfx")
    assert Pep440(meta) == Pep440(orrunfx.__version__), (meta, orrunfx.__version__)


def test_cli_and_scene_writer_say_the_same(capsys, tmp_path):
    from orrunfx.app.__main__ import main
    from orrunfx.scene import fileformat

    assert main(["--version"]) == 0
    assert capsys.readouterr().out.strip() == f"orrun-fx {orrunfx.__version__}"
    assert fileformat.header(orrunfx.__version__)["app"] == orrunfx.__version__
    from orrunfx.scene.scene import Scene

    path = tmp_path / "v.orrun"
    Scene().save(path)
    assert json.loads(path.read_text(encoding="utf-8"))["format"]["app"] == orrunfx.__version__
