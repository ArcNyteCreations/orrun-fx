# SPDX-License-Identifier: GPL-3.0-or-later
"""A call put off to the next turn of the event loop must die with the widget it belongs to (#377).

``QTimer.singleShot(0, self.method)`` still fires after ``self`` (and the viewport it reads) was deleted: on a
loaded runner that raised "Internal C++ object (Viewport) already deleted" in the next test and killed the worker.
Passing ``self`` as the context object cancels the call when ``self`` goes."""

from __future__ import annotations

import re
from pathlib import Path

SRC = Path(__file__).resolve().parents[2] / "src" / "orrunfx"
# the two-argument form: singleShot(ms, obj.method) or singleShot(ms, lambda: ...), with no context object
BARE = re.compile(r"QTimer\.singleShot\(\s*[^,()]+,\s*(lambda\b|partial\(|[A-Za-z_][\w.]*\s*\))")


def test_deferred_method_calls_carry_their_object_as_context():
    found = [f"{p.relative_to(SRC.parent)}:{n}" for p in SRC.rglob("*.py")
             for n, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1) if BARE.search(line)]
    assert not found, "pass the object the call belongs to, QTimer.singleShot(ms, obj, fn), so the call dies with it: " + ", ".join(found)
