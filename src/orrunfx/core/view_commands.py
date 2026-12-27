# SPDX-License-Identifier: GPL-3.0-or-later
"""Saved views (docs/plans/everyday-interface.md, C2): places to look from, kept with the scene (``scene.views``) and
picked again by name or number. They are for working: a camera in the scene is what a shot is rendered through."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

VIEW_COMMANDS = ("list_views", "save_view", "rename_view", "remove_view")
VIEW_READS = ("list_views",)
MAX_VIEWS = 64
LIMITS = {"yaw": (-1e4, 1e4), "pitch": (-1.6, 1.6), "distance": (1e-5, 1e7), "fov": (0.01, 3.1)}  # radians and metres


def check_views(views) -> None:
    """Raise ValueError when stored views are not ones the app can show (validate_scene)."""
    if not isinstance(views, list) or len(views) > MAX_VIEWS:
        raise ValueError(f"views is a list of {MAX_VIEWS} at most")
    names = set()
    for v in views:
        if not isinstance(v, dict) or not isinstance(v.get("name"), str) or not 0 < len(v["name"].strip()) <= 64:
            raise ValueError("a saved view has a name of 1 to 64 characters")
        if v["name"] in names:
            raise ValueError(f"two saved views are called {v['name']!r}")
        names.add(v["name"])
        for k, (lo, hi) in LIMITS.items():
            x = v.get(k)
            if isinstance(x, bool) or not isinstance(x, int | float) or not lo <= x <= hi:
                raise ValueError(f"saved view {v['name']!r}: {k} is a number from {lo:g} to {hi:g}")
        if not isinstance(v.get("ortho", False), bool):
            raise ValueError(f"saved view {v['name']!r}: ortho is true or false")
        t = v.get("target")
        if not isinstance(t, list | tuple) or len(t) != 3 or not all(
                isinstance(x, int | float) and not isinstance(x, bool) and math.isfinite(x) and abs(x) <= 1e7 for x in t):
            raise ValueError(f"saved view {v['name']!r}: target is three numbers [m]")


class ViewCommands:
    """Mixed into Engine (core/commands.py)."""

    if TYPE_CHECKING:
        scene: Any

        def _checkpoint(self, label: str) -> None: ...

    def list_views(self) -> list[dict]:
        """The scene's saved views, in the order of their keys: name, target [m], distance [m], yaw, pitch and fov [radians]."""
        return [{**v, "target": list(v["target"])} for v in self.scene.views]

    def _store_views(self, views: list[dict], label: str) -> list[dict]:
        from .commands import CommandError

        try:
            check_views(views)
        except ValueError as e:
            raise CommandError(str(e)) from None
        self._checkpoint(label)
        self.scene.views = views
        return self.list_views()

    def save_view(self, name: str, target: list[float], distance: float, yaw: float, pitch: float, fov: float = 0.6981317,
                  ortho: bool = False) -> list[dict]:
        """Save a view under ``name`` (one of that name is replaced): looking at ``target`` [m] from ``distance`` [m], turned
        ``yaw`` and tilted ``pitch`` (radians; a positive pitch looks down), ``fov`` radians high; ``ortho``: without
        perspective, showing what ``fov`` shows at ``target``."""
        v = {"name": name.strip(), "target": [float(x) for x in target], "distance": float(distance), "yaw": float(yaw),
             "pitch": float(pitch), "fov": float(fov), **({"ortho": True} if ortho else {})}
        views = [v if q["name"] == v["name"] else q for q in self.list_views()]
        return self._store_views(views if v in views else [*views, v], f"save view {v['name']}")

    def _view_named(self, name: str) -> None:
        from .commands import CommandError

        if all(v["name"] != name for v in self.scene.views):
            raise CommandError(f"no saved view {name!r}; list_views shows them")

    def rename_view(self, name: str, to: str) -> list[dict]:
        """Give a saved view another name."""
        self._view_named(name)
        return self._store_views([{**v, "name": to.strip()} if v["name"] == name else v for v in self.list_views()], f"rename view {name}")

    def remove_view(self, name: str) -> list[dict]:
        """Forget a saved view."""
        self._view_named(name)
        return self._store_views([v for v in self.list_views() if v["name"] != name], f"remove view {name}")
