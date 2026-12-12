# SPDX-License-Identifier: GPL-3.0-or-later
"""Hair commands of the command API (MCP group ``hair``): add and clear groom strokes.

The viewport's Groom brush sends exactly these, so a person and an agent groom the same way, and every
stroke is one undo step. Strokes live on a Groom Strokes node as data (brush, radius, strength, points),
so a groom stays editable and is saved as its recipe.
"""

from __future__ import annotations

import json

import numpy as np

HAIR_COMMANDS = ("groom_stroke", "groom_clear")


def _err(msg: str):
    from ..core.commands import CommandError

    return CommandError(msg)


class HairCommands:
    def _strokes_node(self, node: str) -> list:
        g = self.scene.graph
        if node not in g["nodes"]:
            raise _err(f"no node {node!r}")
        if g["nodes"][node]["type"] != "groom_strokes":
            raise _err(f"{node!r} is not a Groom Strokes node")
        try:
            return list(json.loads(g["nodes"][node]["params"].get("strokes", "[]") or "[]"))
        except ValueError:
            raise _err(f"{node!r} holds strokes that are not valid JSON; clear them with groom_clear") from None

    def groom_stroke(self, node: str, points: list, brush: str | None = None, radius: float | None = None,
                     strength: float | None = None, invert: bool = False) -> dict:
        """Add one stroke to a Groom Strokes node: points [[x, y, z], ...] along the skin (metres, at least 2).
        brush: comb (fibres point along it), part (away from it), length (longer, or shorter with strength
        below 0), density (thins), puff (lifts off the skin) or clump (gathers locks; below 0 loosens); radius (m) and strength default to the node's
        brush settings; invert flips the strength (the viewport's Ctrl: shorten, thin back, unclump). One undo
        step."""
        from .nodes import BRUSHES, MAX_STROKE_POINTS, MAX_STROKES

        strokes = self._strokes_node(node)
        params = self.scene.graph["nodes"][node]["params"]
        brush = brush or params.get("brush", "comb")
        if brush not in BRUSHES:
            raise _err(f"brush must be one of {', '.join(BRUSHES)}; got {brush!r}")
        radius = float(params.get("radius", 0.03) if radius is None else radius)
        strength = float(params.get("strength", 1.0) if strength is None else strength)
        if invert:
            strength = -strength
        if not 0.001 <= radius <= 1.0:
            raise _err(f"radius = {radius} is outside its limits [0.001, 1] m")
        if not -1.0 <= strength <= 1.0:
            raise _err(f"strength = {strength} is outside its limits [-1, 1]")
        try:
            P = np.asarray(points, np.float64).reshape(-1, 3)
        except (TypeError, ValueError):
            raise _err("points must be a list of [x, y, z]") from None
        if len(P) < 2 or not np.isfinite(P).all():
            raise _err("a stroke needs at least 2 finite points")
        if len(P) > MAX_STROKE_POINTS:
            raise _err(f"a stroke may have at most {MAX_STROKE_POINTS} points; got {len(P)}")
        if len(strokes) >= MAX_STROKES:
            raise _err(f"{node!r} already has {MAX_STROKES} strokes; clear some first")
        strokes.append({"brush": brush, "radius": round(radius, 5), "strength": round(strength, 4),
                        "points": np.round(P, 5).tolist()})
        self.set_node_param(node, "strokes", json.dumps(strokes, separators=(",", ":")))
        return {"node": node, "strokes": len(strokes), "brush": brush, "points": len(P)}

    def groom_clear(self, node: str) -> dict:
        """Remove every stroke from a Groom Strokes node (one undo step)."""
        self._strokes_node(node)
        self.set_node_param(node, "strokes", "[]")
        return {"node": node, "strokes": 0}
