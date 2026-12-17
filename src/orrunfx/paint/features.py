# SPDX-License-Identifier: GPL-3.0-or-later
"""Named-feature masks: Edit mode's feature names (``fields.features``: ``hull.+z``, ``hull.+z|hull.-y``,
``hull.+x+y+z``, ``hull``) as paint masks, resolved on the field each cook (so they follow upstream changes the way
Edit ops do). Flat faces, straight edges, rims and corners become exact primitives paint.slang measures against;
a part, and a curved face (a part where the normal is off its axis), is the part's own surface, found by which
shape the recipe says owns each sample (``Recipe.evaluate``).

Mask params: ``{"name": feature name, "width": metres}``: an edge or corner reaches ``width`` out (a smooth rim
over its outer half); a face's rim fades over ``width`` past its outline."""

from __future__ import annotations

import numpy as np


def resolver(field, positions: np.ndarray, cell: float):
    """A function mask params -> paint.slang feature instruction (and a membership array for parts), for
    feature masks on samples at ``positions`` of ``field`` (a FieldModel). Raises StackError with the reason."""
    from ..fields import features as F
    from .stack import StackError

    owner = {}

    def owned(shape: str) -> np.ndarray:
        if shape not in owner:
            rec = field.recipe()
            ids = rec.shape_ids()
            if shape not in ids:
                raise StackError(f"feature mask: no shape {shape!r} in this field")
            own = rec.evaluate(positions)[1] if len(positions) else np.zeros(0, np.int64)
            owner[shape] = (np.asarray(own) == ids.index(shape)).astype(np.float64)
        return owner[shape]

    def spec(p: dict) -> dict:
        name = str(p.get("name", ""))
        width = float(p.get("width", 2.0 * cell))
        if not name:
            raise StackError("feature mask: give the feature's name (hull.+z, hull.+z|hull.-y, hull)")
        try:
            ft = F.resolve(field.recipe(), name)
        except Exception as e:  # noqa: BLE001 - FeatureError and recipe errors: the mask can't apply
            raise StackError(f"feature mask {name!r}: {e}") from None
        i = ft.info
        if ft.kind == "part":
            return {"q": [5, width, 0], "slot": owned(ft.owner)}
        if ft.kind == "face":
            if i.get("flat", True) and "u" in i and ft.point is not None and ft.normal is not None:
                return {"q": [0, width, *ft.point, *ft.normal, *i["u"], *i["v"], 1.5 * cell]}
            return {"q": [4, width, 0, *i.get("axis", (0.0, 0.0, 1.0)), 0.7], "slot": owned(ft.owner)}
        if ft.kind == "edge":
            if i.get("rim"):
                return {"q": [2, width, *i["centre"], *i["axis"], float(i["radius"])]}
            return {"q": [1, width, *i["E"], *i["d"], float(i["s0"]), float(i["s1"])]}
        return {"q": [3, width, *ft.point]}

    return spec
