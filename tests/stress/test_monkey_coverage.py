# SPDX-License-Identifier: GPL-3.0-or-later
"""Every UI action the app defines is driven by the UI monkey test, or listed on purpose (backlog B35).

CLAUDE.md: "UI actions added to the app also go into the UI monkey test". This makes that mechanical. An action
is an attribute the app assigns as ``self.act_<x> = ...``, ``self.<x>_btn = ...`` or ``self.<x>_buttons = ...``
in ``src/orrunfx/app``. It counts as covered when ``test_ui_monkey.py`` names it (``.<attr>``, or ``"<attr>"``
in a list it picks from). Otherwise it must be in ``monkey_exempt.json``: under ``exempt`` with a reason (an
action the monkey must not press, such as Quit), or under ``baseline``, the actions that predate this check,
which may only shrink.

New action: add a step to test_ui_monkey.py that presses it (preferred), or an ``exempt`` entry saying why not.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
APP = ROOT / "src" / "orrunfx" / "app"
MONKEY = Path(__file__).with_name("test_ui_monkey.py")
EXEMPT = Path(__file__).with_name("monkey_exempt.json")
_ASSIGN = re.compile(r"\bself\.(act_\w+|\w+_btn|\w+_buttons)\s*(?::[^=]+)?=(?!=)")


def app_actions() -> set[str]:
    """``module:attr`` for every action attribute the app assigns (module relative to orrunfx/app, no .py)."""
    out = set()
    for f in sorted(APP.rglob("*.py")):
        mod = f.relative_to(APP).with_suffix("").as_posix()
        for m in _ASSIGN.finditer(f.read_text(encoding="utf-8")):
            out.add(f"{mod}:{m.group(1)}")
    return out


def covered(actions: set[str]) -> set[str]:
    src = MONKEY.read_text(encoding="utf-8")

    def named(attr):  # w.attr, or "attr" in a list the monkey picks from with getattr
        return re.search(r"\." + re.escape(attr) + r"\b|[\"']" + re.escape(attr) + r"[\"']", src)
    return {a for a in actions if named(a.split(":")[1])}


def _lists() -> tuple[set[str], dict[str, str]]:
    doc = json.loads(EXEMPT.read_text(encoding="utf-8"))
    return set(doc["baseline"]), dict(doc["exempt"])


def test_the_pattern_finds_the_known_actions():
    acts = app_actions()
    assert "main_window:act_save_quick" in acts and "main_window:bake_btn" in acts, "the action pattern broke"


def test_every_new_action_is_in_the_monkey_test():
    acts = app_actions()
    baseline, exempt = _lists()
    missing = sorted(acts - covered(acts) - baseline - set(exempt))
    assert not missing, ("these UI actions are not driven by tests/stress/test_ui_monkey.py; add a monkey step, or "
                         f"an 'exempt' entry with a reason in {EXEMPT.name}:\n  " + "\n  ".join(missing))


def test_exempt_entries_have_reasons():
    _, exempt = _lists()
    assert all(isinstance(r, str) and len(r.strip()) > 8 for r in exempt.values()), "every exemption needs a reason"


def test_baseline_only_shrinks():
    acts = app_actions()
    baseline, exempt = _lists()
    stale = sorted((baseline | set(exempt)) - (acts - covered(acts)))
    assert not stale, (f"these are now covered by the monkey test or gone from the app; delete them from "
                       f"{EXEMPT.name}:\n  " + "\n  ".join(stale))
