# SPDX-License-Identifier: GPL-3.0-or-later
"""A call put off to the next turn of the event loop must die with the widget it belongs to (#377).

``QTimer.singleShot(0, self.method)`` still fires after ``self`` (and the viewport it reads) was deleted: on a
loaded runner that raised "Internal C++ object (Viewport) already deleted" in the next test and killed the worker.
Passing ``self`` as the context object cancels the call when ``self`` goes."""

from __future__ import annotations

import re
from pathlib import Path

SRC = Path(__file__).resolve().parents[2] / "src" / "orrunfx"
BARE = re.compile(r"QTimer\.singleShot\(\s*[^,()]+,\s*self\.[A-Za-z_][A-Za-z0-9_]*\s*\)")


def test_deferred_method_calls_carry_their_object_as_context():
    found = [f"{p.relative_to(SRC.parent)}:{n}" for p in SRC.rglob("*.py")
             for n, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1) if BARE.search(line)]
    assert not found, "use QTimer.singleShot(ms, self, self.method) so the call dies with self: " + ", ".join(found)
