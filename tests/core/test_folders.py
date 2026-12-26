# SPDX-License-Identifier: GPL-3.0-or-later
"""The app's folders after its new name (orrunfx/folders.py): new installs use it, an updated one keeps its files."""
import os
import sys
from pathlib import Path

import pytest

from orrunfx import folders
from orrunfx.app import errors, prefs
from orrunfx.components import store
from orrunfx.core import assets, nodecache, spill
from orrunfx.library import store as library
from orrunfx.mcp import live

VARS = ("LOCALAPPDATA", "APPDATA", "XDG_DATA_HOME", "XDG_CONFIG_HOME", "XDG_STATE_HOME", "XDG_CACHE_HOME")
OURS = ("ORRUNFX_LOG_DIR", "ORRUNFX_PREFS", "ORRUNFX_COMPONENTS_HOME", "ORRUNFX_ASSET_DIR", "ORRUNFX_NODE_CACHE_DIR",
        "ORRUNFX_SPILL_DIR", "ORRUNFX_LIBRARY_DIR", "ORRUNFX_LIVE_FILE")


@pytest.fixture
def base(tmp_path, monkeypatch):
    for v in VARS:
        monkeypatch.setenv(v, str(tmp_path))
    for v in OURS:
        monkeypatch.delenv(v, raising=False)
    return tmp_path


def _all():
    return {"logs": errors.log_dir(), "prefs.json": prefs.default_path(), "components": store.components_home(),
            "assets": assets.library_dir(), "library": library.user_root(), "live.json": live.discovery_path(),
            **({} if sys.platform == "darwin" else {"nodes": nodecache.default_dir(), "spill": spill.spill_dir()})}


def test_a_new_install_uses_the_new_name(base):
    new = base / ("Orrastra" if sys.platform == "win32" else "orrastra")
    assert _all() == {k: new / k for k in _all()}


def test_an_updated_install_keeps_its_old_folder(base):
    (base / "orrun-fx").mkdir()
    (base / folders.folder_name()).mkdir()  # Qt may make this one for its own caches: the person's files are in the old one
    assert _all() == {k: base / "orrun-fx" / k for k in _all()}


def test_an_older_version_run_later_does_not_hide_the_new_folder(base):
    new = base / folders.folder_name()
    (new / "library").mkdir(parents=True)
    (base / "orrun-fx" / "logs").mkdir(parents=True)
    assert _all() == {k: new / k for k in _all()}


def test_window_layouts_carry_over(tmp_path):
    from PySide6.QtCore import QSettings

    QSettings.setPath(QSettings.NativeFormat, QSettings.UserScope, str(tmp_path))
    if sys.platform != "linux":
        pytest.skip("the registry can't be pointed at a test folder")
    try:
        assert folders.qt_settings().organizationName() == "orrastra"
        old = QSettings("orrun-fx", "orrun-fx")
        old.setValue("recent", "a.orrun")
        old.sync()
        assert folders.qt_settings().value("recent") == "a.orrun"
        new = QSettings("orrastra", "orrastra")
        new.setValue("recent", "b.orrun")
        new.sync()
        assert folders.qt_settings().value("recent") == "b.orrun"
    finally:
        QSettings.setPath(QSettings.NativeFormat, QSettings.UserScope, os.environ.get("XDG_CONFIG_HOME") or str(Path.home() / ".config"))


def test_exports_stay_where_they_were_but_a_source_checkout_is_not_ours(tmp_path, monkeypatch):
    monkeypatch.setattr(folders.Path, "home", lambda: tmp_path)
    (tmp_path / "orrun-fx" / "src").mkdir(parents=True)  # git clone in the home folder
    assert folders.home_dir("wedges", "orrun-fx/wedges") == tmp_path / "Orrastra" / "wedges"
    (tmp_path / "orrun-fx" / "wedges").mkdir()
    assert folders.home_dir("wedges", "orrun-fx/wedges") == tmp_path / "orrun-fx" / "wedges"
