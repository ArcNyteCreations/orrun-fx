# SPDX-License-Identifier: GPL-3.0-or-later
"""Two reference field models for measurements and tests of the brick store (docs/UNIFIED_FIELD.md)."""

from __future__ import annotations

import time

OBJECTS = ("hard", "smooth")


def reference_field(name: str = "hard"):
    """A field model about 1 m across: ``hard`` is a chamfered box with a bore (hard surface), ``smooth`` two
    blended balls (organic)."""
    from ..fields.model import FieldModel

    if name == "hard":
        a = FieldModel.build("a", {"kind": "box", "size": [1.0, 0.6, 0.4], "transform": {"rotate": [0, 0, 17]}})
        c = FieldModel.build("c", {"kind": "cylinder", "radius": 0.12, "height": 1.0,
                                   "transform": {"rotate": [90, 0, 0]}})
        return FieldModel.build("f", {"kind": "subtract", "children": ["a", "c"], "blend": "chamfer",
                                      "radius": 0.03}, [a, c])
    if name == "smooth":
        a = FieldModel.build("a", {"kind": "sphere", "radius": 0.35, "transform": {"translate": [-0.15, 0, 0]}})
        b = FieldModel.build("b", {"kind": "sphere", "radius": 0.25, "transform": {"translate": [0.3, 0.05, 0]}})
        return FieldModel.build("f", {"kind": "union", "children": ["a", "b"], "blend": "smooth",
                                      "radius": 0.08}, [a, b])
    raise ValueError(f"unknown reference object {name!r}; one of {', '.join(OBJECTS)}")


def _timed(fn, *a, **kw):
    t = time.perf_counter()
    out = fn(*a, **kw)
    return out, time.perf_counter() - t
