"""Consistency lint for the app's UI code (docs/UI_DESIGN.md, "Design system").

Counts, per file, the things the design system forbids: colours written into code instead of theme tokens,
spacing off the 4 px grid, type sizes off the type scale, and menu wording that breaks the house style.
tests/app/test_ui_lint.py compares the counts with tests/app/ui_lint_baseline.json, so old debt is allowed
but a change may only lower a count, never raise it. Run ``python -m orrunfx.app.ui_lint`` to see each finding.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

from .theme import SPACING, TYPE_SCALE

APP = Path(__file__).resolve().parent
GRID = {0, *SPACING}
SMALL_WORDS = {"a", "an", "and", "at", "by", "for", "from", "in", "into", "of", "on", "or", "per", "the",
               "to", "vs", "with"}  # fmt: skip
BRANDS = {"orrun-fx", "orrunfx"}  # written in lower case on purpose
HEX = re.compile(r"(?<![\w&])#(?:[0-9a-fA-F]{6}|[0-9a-fA-F]{3})\b")
FONT_CSS = re.compile(r"font-size:\s*(\d+)px")
SPACING_CALLS = {"setSpacing", "setContentsMargins", "setHorizontalSpacing", "setVerticalSpacing"}
FONT_CALLS = {"setPixelSize"}
SKIP = {"theme.py", "ui_lint.py", "keymap.py", "icons.py"}


def _ints(call: ast.Call) -> list[int]:
    return [a.value for a in call.args if isinstance(a, ast.Constant) and isinstance(a.value, int)]


def _title_case_problem(text: str) -> str | None:
    t = text.replace("&", "").strip()
    if not t or t.startswith(("Ctrl", "Shift")):
        return None
    if t.endswith("...") and not t.endswith("…"):
        return "use … (one character), not ..."
    words = re.findall(r"[A-Za-z][A-Za-z'\-]*", t)
    for i, w in enumerate(words):
        if w.isupper() or any(c.isdigit() for c in w) or w.lower() in BRANDS:
            continue  # acronyms (GPU, USD), names with digits
        if i and w.lower() in SMALL_WORDS:
            if w[0].isupper() and w.lower() != w:
                return f"small word {w!r} in lower case (Title Case)"
            continue
        if w[0].islower():
            return f"{w!r} needs a capital (menu items are Title Case)"
    return None


def scan_file(path: Path) -> dict[str, list[str]]:
    """Findings by rule for one source file: colour, spacing, type, wording."""
    src = path.read_text(encoding="utf-8")
    out: dict[str, list[str]] = {"colour": [], "spacing": [], "type": [], "wording": []}
    tree = ast.parse(src)
    for node in ast.walk(tree):  # colours and font sizes inside string literals (stylesheets, HTML)
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            for m in HEX.finditer(node.value):
                out["colour"].append(f"{path.name}:{node.lineno} {m.group(0)}: use a theme token")
            for m in FONT_CSS.finditer(node.value):
                if int(m.group(1)) not in TYPE_SCALE:
                    out["type"].append(f"{path.name}:{node.lineno} font-size {m.group(1)}px: use the type scale "
                                       f"{TYPE_SCALE}")  # fmt: skip
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        f = node.func
        name = f.attr if isinstance(f, ast.Attribute) else f.id if isinstance(f, ast.Name) else ""
        if name == "QColor" and _ints(node):
            out["colour"].append(f"{path.name}:{node.lineno} QColor(numbers): use a theme token")
        elif name in SPACING_CALLS:
            bad = [v for v in _ints(node) if v not in GRID]
            if bad:
                out["spacing"].append(f"{path.name}:{node.lineno} {name}{tuple(_ints(node))}: off the 4 px grid {sorted(GRID)}")
        elif name in FONT_CALLS:
            bad = [v for v in _ints(node) if v not in TYPE_SCALE]
            if bad:
                out["type"].append(f"{path.name}:{node.lineno} {name}({bad[0]}): use the type scale {TYPE_SCALE}")
        elif name in ("QAction", "A", "_act", "addAction", "addMenu", "QMenu") and node.args:
            a0 = node.args[0]
            if isinstance(a0, ast.Constant) and isinstance(a0.value, str):
                why = _title_case_problem(a0.value)
                if why:
                    out["wording"].append(f"{path.name}:{node.lineno} {a0.value!r}: {why}")
    return out


def scan(root: Path = APP) -> dict[str, dict[str, list[str]]]:
    return {p.name: scan_file(p) for p in sorted(root.glob("*.py")) if p.name not in SKIP}


def counts(root: Path = APP) -> dict[str, dict[str, int]]:
    out = {}
    for name, rules in scan(root).items():
        c = {k: len(v) for k, v in rules.items() if v}
        if c:
            out[name] = c
    return out


if __name__ == "__main__":  # pragma: no cover
    for rules in scan().values():
        for items in rules.values():
            for s in items:
                print(s)
