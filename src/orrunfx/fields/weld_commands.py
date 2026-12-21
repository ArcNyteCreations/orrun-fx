# SPDX-License-Identifier: GPL-3.0-or-later
"""Welding commands: heat tint paint on a seam. docs/WELDING.md."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

WELD_COMMANDS = ("weld_heat_tint",)


class WeldCommands:
    if TYPE_CHECKING:
        scene: Any

        def field(self, node: str, frame: float = 0.0, graph: dict | None = None) -> Any: ...
        def geometry(self, node: str, frame: float = 0.0) -> Any: ...
        def _edit(self, label: str, change: Callable) -> Any: ...
        def _set_paint_stack(self, *a: Any, **k: Any) -> Any: ...

    def weld_heat_tint(self, node: str, seam: str, width: float = 0.025, opacity: float = 0.85) -> dict:
        """Paint a stainless heat tint beside a weld: five fill layers in the British Stainless Steel Association
        order (light yellow 290 C, brown 390, magenta 450, blue 540, dark blue 600), each masked by the seam's named
        edge (``seam``, e.g. "floor.+z|wall.+x" from field_features) reaching out a shrinking share of ``width``
        metres, so the hottest colours sit nearest the seam. The RGB values are estimates (no measured colours were
        found). One undo step."""
        from ..core.commands import CommandError
        from .weld import heat_tint_layers

        if not seam:
            raise CommandError("seam: the edge between the welded faces, from field_features")
        if not 0 < float(width) <= 1.0:
            raise CommandError("width must be in (0, 1] metres")
        layers = heat_tint_layers(seam, float(width), float(opacity))

        def edit(stack):
            stack.extend(layers)
            return {"layers": len(layers)}

        return self._set_paint_stack(node, "weld heat tint", edit)
