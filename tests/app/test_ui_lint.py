# SPDX-License-Identifier: GPL-3.0-or-later
"""Consistency lint (app/ui_lint.py): new UI code uses theme tokens, the 4 px grid, the type scale and Title
Case menus. Old debt is in ui_lint_baseline.json; a change may lower a count, never raise it."""

import json
from pathlib import Path

from orrunfx.app import ui_lint as L

BASELINE = Path(__file__).with_name("ui_lint_baseline.json")


def test_no_new_design_system_debt():
    base = json.loads(BASELINE.read_text(encoding="utf-8"))
    found = L.scan()
    worse = []
    for name, rules in found.items():
        for rule, items in rules.items():
            allowed = base.get(name, {}).get(rule, 0)
            if len(items) > allowed:
                worse.append(f"{name} {rule}: {len(items)} (allowed {allowed})\n    " + "\n    ".join(items))
    assert not worse, "new design-system debt (fix it, see docs/UI_DESIGN.md):\n" + "\n".join(worse)


def test_baseline_only_goes_down():
    """When you fix debt, lower the baseline too so it can't creep back: python -m orrunfx.app.ui_lint."""
    base = json.loads(BASELINE.read_text(encoding="utf-8"))
    now = L.counts()
    stale = [f"{n} {r}: baseline {v}, now {now.get(n, {}).get(r, 0)}" for n, rules in base.items()
             for r, v in rules.items() if now.get(n, {}).get(r, 0) < v]  # fmt: skip
    assert not stale, "lower these in tests/app/ui_lint_baseline.json:\n" + "\n".join(stale)


def test_the_lint_catches_each_rule(tmp_path):
    bad = tmp_path / "bad.py"
    bad.write_text(
        "from PySide6.QtGui import QColor\n"
        "c = QColor(10, 20, 30)\n"
        "s = 'color: #ff00ff; font-size: 16px'\n"
        "lay.setSpacing(6)\n"
        "f.setPixelSize(9)\n"
        "A('open scene...', None)\n"
    )
    r = L.scan_file(bad)
    assert len(r["colour"]) == 2 and len(r["spacing"]) == 1 and len(r["type"]) == 2 and len(r["wording"]) == 1
    assert L._title_case_problem("Save Scene As…") is None and L._title_case_problem("About Orrastra") is None
