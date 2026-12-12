# SPDX-License-Identifier: GPL-3.0-or-later
"""The app depends on PySide6-Essentials (about 85 MB) rather than full PySide6 (about 670 MB with
QtWebEngine). Using a Qt module that only the add-ons wheel ships would break clean installs."""

import re
from pathlib import Path

ESSENTIALS = {"QtConcurrent", "QtCore", "QtDBus", "QtDesigner", "QtGui", "QtHelp", "QtNetwork", "QtOpenGL",
              "QtOpenGLWidgets", "QtPrintSupport", "QtQml", "QtQuick", "QtQuickControls2", "QtQuickTest",
              "QtQuickWidgets", "QtSql", "QtSvg", "QtSvgWidgets", "QtTest", "QtUiTools", "QtWidgets", "QtXml"}
SRC = Path(__file__).resolve().parents[2] / "src"


def test_only_essentials_qt_modules():
    used = {}
    for f in SRC.rglob("*.py"):
        text = f.read_text(encoding="utf-8")
        for m in re.findall(r"PySide6\.(Qt\w+)", text):
            used.setdefault(m, f.relative_to(SRC).as_posix())
        for names in re.findall(r"from PySide6 import ([\w, ()]+)", text):
            for m in re.findall(r"Qt\w+", names):
                used.setdefault(m, f.relative_to(SRC).as_posix())
    extra = {m: f for m, f in used.items() if m not in ESSENTIALS}
    assert not extra, f"needs full PySide6 (Addons), not in PySide6-Essentials: {extra}"
