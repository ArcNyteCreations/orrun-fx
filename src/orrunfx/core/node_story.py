# SPDX-License-Identifier: GPL-3.0-or-later
"""What a node says about itself: the sentence on the node and the counts in its footer (node networks N1).

Display only. Nothing here changes how a node cooks or what a scene file holds.

**The sentence.** Every ``@node`` declaration carries a ``summary`` template, written from its own settings:

* ``{name}`` is a parameter's value with its unit: ``0.48 × 0.3 × 0.4 m`` for a size, ``2 200 kg/m³``.
* ``{name*2}`` scales a number or vector first (a half size shown as the full size).
* ``{name:pos}`` writes a vector as a place, ``(0, 0, 0.5) m``.
* ``[ ... ]`` is dropped when a value inside it is empty, zero or off; ``{?name}`` tests a value without
  writing it (``[, denser near the impact{?impact_focus}]``); ``{?name!=1}`` counts 1 as empty too (a scale left
  at 1 says nothing), ``{?name==word}`` everything but that choice.

Values come out marked (``parts``: ``[text, is_value]``), so the node editor can set them in bold.

**The counts.** ``output_counts`` reads what came out of each output: points and faces of geometry, pieces
when the geometry has a ``piece`` attribute, objects in an objects wire or a solver, solvers into the Output.
Fields wait on
the unified field (U1): they get no counts yet.
"""

from __future__ import annotations

import math
import re
from typing import Any

_FIELD = re.compile(r"\{(\?)?([A-Za-z_]\w*)(?:\*([0-9.]+))?(?::(\w+))?(?:!=(-?[0-9.]+))?(?:==(\w+))?\}")


def number(v: float, decimals: int = 3) -> str:
    """A number the way the node shows it: whole numbers grouped in thousands with a thin space (2 200), others
    with up to three significant digits (0.15, 1.25, 0.0005)."""
    if isinstance(v, bool):
        return "on" if v else "off"
    f = float(v)
    if not math.isfinite(f):
        return str(f)
    if f == int(f) and abs(f) < 1e15:
        i = int(f)
        s = f"{abs(i):,}".replace(",", " ")
        return ("-" if i < 0 else "") + s
    a = abs(f)
    if a >= 999.5:  # three significant digits leave no decimals here: group it like a whole number
        return number(float(round(f)), decimals)
    s = f"{f:.{max(0, min(decimals + 3, 2 - int(math.floor(math.log10(a)))))}f}" if a >= 1e-6 else f"{f:.2g}"
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return s


def _value(v: Any, unit: str, scale: float | None, fmt: str | None) -> str:
    if isinstance(v, str):
        return v
    if isinstance(v, bool):
        return "on" if v else "off"
    if isinstance(v, (list, tuple)):
        nums = [float(x) * (scale or 1.0) for x in v]
    elif isinstance(v, (int, float)):
        nums = [float(v) * (scale or 1.0)]
    else:
        return str(v)
    if unit == "m" and any(nums) and max(abs(x) for x in nums) < 0.1:  # small lengths read better in mm
        nums, unit = [x * 1000.0 for x in nums], "mm"
    tail = "" if not unit else unit if unit in ("°", "%", "×") else f" {unit}"
    if isinstance(v, (list, tuple)):
        if fmt == "pos":
            return "(" + ", ".join(number(x) for x in nums) + ")" + tail
        return " × ".join(number(x) for x in nums) + tail
    return number(nums[0]) + tail


def _empty(v: Any) -> bool:
    if v is None or v is False:
        return True
    if isinstance(v, str):
        return not v.strip() or v.strip() == "[]"
    if isinstance(v, (int, float)):
        return float(v) == 0.0
    if isinstance(v, (list, tuple)):
        return all(_empty(x) for x in v)
    return False


def _equals(v: Any, x: float) -> bool:
    try:
        nums = [float(a) for a in v] if isinstance(v, (list, tuple)) else [float(v)]
    except (TypeError, ValueError):
        return False
    return bool(nums) and all(n == x for n in nums)


def _render(template: str, params: dict, specs: dict) -> tuple[list[list], bool]:
    """Parts of one stretch of template text (no brackets) and whether any value in it is empty."""
    parts: list[list] = []
    empty = False
    pos = 0
    for m in _FIELD.finditer(template):
        if m.start() > pos:
            parts.append([template[pos:m.start()], False])
        pos = m.end()
        test, name, scale, fmt, neq, eq = m.groups()
        if name not in params:
            continue
        v = params[name]
        empty = empty or _empty(v) or (neq is not None and _equals(v, float(neq))) or (eq is not None and str(v) != eq)
        if test:
            continue
        unit = getattr(specs.get(name), "unit", "") or ""
        parts.append([_value(v, unit, float(scale) if scale else None, fmt), True])
    if pos < len(template):
        parts.append([template[pos:], False])
    return parts, empty


def summary_parts(template: str, params: dict, specs: dict | None = None) -> list[list]:
    """The sentence as ``[[text, is_value], ...]``: plain words and the values written into them."""
    specs = specs or {}
    out: list[list] = []
    for chunk in re.split(r"(\[[^\[\]]*\])", template or ""):
        if not chunk:
            continue
        optional = chunk.startswith("[") and chunk.endswith("]")
        parts, empty = _render(chunk[1:-1] if optional else chunk, params, specs)
        if optional and empty:
            continue
        out += parts
    merged: list[list] = []
    for text, val in out:  # join neighbours of the same kind, so the text reads in as few runs as possible
        if merged and merged[-1][1] == val and not val:
            merged[-1][0] += text
        elif text:
            merged.append([text, val])
    if merged:
        merged[0][0] = merged[0][0][:1].upper() + merged[0][0][1:]
    return merged


def summary(template: str, params: dict, specs: dict | None = None) -> str:
    """The sentence as plain text."""
    return "".join(t for t, _ in summary_parts(template, params, specs))


def bypassed_parts(inputs: list[str]) -> list[list]:
    """What a bypassed node says instead: its input passes through unchanged."""
    if not inputs:
        return [["Bypassed: its outputs are empty", False]]
    return [["Bypassed: ", False], [inputs[0], True], [" passes through unchanged", False]]


def output_counts(value: Any) -> dict[str, int]:
    """What one output carries, as counts: points, faces and pieces of geometry, objects in a bundle, solvers."""
    from .geometry import Geometry

    if isinstance(value, Geometry):
        out = {"points": value.count("point"), "faces": value.count("prim")}
        for cls in ("prim", "point"):
            a = value.attribs[cls]
            if "piece" in a:
                try:
                    import numpy as np

                    out = {"pieces": int(len(np.unique(value.read(cls, "piece")))), **out}
                except Exception:  # noqa: BLE001 - counts are display only
                    pass
                break
        return out
    from .nodegraph import Bundle

    if isinstance(value, Bundle):
        n = sum(len(getattr(value, f)) for f in ("rigid_boxes", "fluids", "tanks", "breakables", "gas_domains",
                                                  "gas_sources", "hair", "mpm_domains", "mpm_bodies",
                                                  "liquid_bodies", "weathers", "forces"))
        pieces = sum(int(getattr(b, "pieces", 0) or 0) for b in value.breakables)
        out = {"objects": n}
        if pieces:
            out = {"pieces": pieces, **out}
        return out
    if isinstance(value, list):  # the Output's solvers
        return {"solvers": len(value)}
    if isinstance(value, dict) and "solver" in value:  # a solver's state: what it simulates
        return output_counts(value.get("bundle")) if value.get("bundle") is not None else {"objects": 0}
    return {}


def element_count(counts: dict[str, int]) -> int:
    """The one number that sizes a wire: the largest count an output carries."""
    return max(counts.values(), default=0)
