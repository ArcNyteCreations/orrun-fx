# SPDX-License-Identifier: GPL-3.0-or-later
"""Which terrain the scene shows, and its map preview made off the UI thread (docs/TERRAIN.md "Terrain board").

``TerrainWatch(graph_of).current()`` is cheap enough to call on every map poll: it hashes only the terrain nodes
and their links, cooks the chosen node's recipe (recipes are plain data: nothing is solved), and starts one worker
thread for ``preview.preview`` when the terrain changed. Until the worker is done it returns the last preview of
that same terrain, or None.
"""

from __future__ import annotations

import hashlib
import json
import threading
from typing import Callable

from .core import Terrain


def terrain_nodes(graph: dict) -> dict:
    nodes = (graph or {}).get("nodes", {})
    return {k: n for k, n in nodes.items() if str(n.get("type", "")).startswith("terrain_")}


def shown_node(graph: dict) -> str | None:
    """The node whose terrain the board shows: what feeds a To Field Model node, else the last terrain node no
    other terrain node reads (the end of a chain). None without terrain nodes."""
    nodes = terrain_nodes(graph)
    if not nodes:
        return None
    links = [ln for ln in (graph or {}).get("links", []) if ln.get("from") in nodes and ln.get("to") in nodes]
    feeds_field = [ln["from"] for ln in links if nodes[ln["to"]]["type"] == "terrain_to_field" and ln["in"] == "terrain"]
    if feeds_field:
        return feeds_field[-1]
    read = {ln["from"] for ln in links if ln.get("out") == "terrain"}
    ends = [k for k, n in nodes.items() if n["type"] not in ("terrain_to_field",) and k not in read
            and n["type"] not in ("terrain_shape", "terrain_spline", "terrain_mask")]
    return ends[-1] if ends else None


def signature(graph: dict) -> str:
    nodes = terrain_nodes(graph)
    links = [ln for ln in (graph or {}).get("links", []) if ln.get("to") in nodes or ln.get("from") in nodes]
    blob = json.dumps([{k: (n["type"], n.get("params")) for k, n in nodes.items()}, links], sort_keys=True,
                      default=str)
    return hashlib.sha1(blob.encode()).hexdigest()


class TerrainWatch:
    """``graph_of()`` returns the scene graph dict; ``cook(graph, node)`` returns the node's outputs."""

    def __init__(self, graph_of: Callable[[], dict], cook: Callable[[dict, str], dict] | None = None,
                 make: Callable | None = None):
        from .preview import preview

        self.graph_of = graph_of
        self.cook = cook or _cook
        self.make = make or preview
        self._sig: str | None = None
        self._key: str | None = None  # the terrain recipe the preview is for
        self.terrain: Terrain | None = None
        self.preview = None
        self.error: str | None = None
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()

    def current(self):
        """The current terrain's Preview (None while there is none, or the first one is still being made)."""
        g = self.graph_of()
        sig = signature(g)
        if sig != self._sig:
            self._sig = sig
            self._retarget(g)
        with self._lock:
            pv = self.preview
        return pv if pv is not None and self.terrain is not None and pv.key == self._key else None

    def busy(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def wait(self, timeout: float | None = None) -> None:
        if self._thread is not None:
            self._thread.join(timeout)

    def _retarget(self, g: dict) -> None:
        node = shown_node(g)
        t = None
        self.error = None
        if node is not None:
            try:
                t = self.cook(g, node).get("terrain")
            except Exception as exc:  # a half-wired graph: no terrain yet, say why
                self.error = str(exc)
        self.terrain = t if isinstance(t, Terrain) else None
        self._key = None if self.terrain is None else self.terrain.key()
        if self.terrain is not None and (self.preview is None or self.preview.key != self._key):
            self._start(self.terrain)

    def _start(self, t: Terrain) -> None:
        def run():
            try:
                pv = self.make(t)
            except Exception as exc:
                self.error = str(exc)
                return
            with self._lock:
                if t.key() == self._key:
                    self.preview = pv

        self._thread = threading.Thread(target=run, name="terrain-preview", daemon=True)
        self._thread.start()


def _cook(graph: dict, node: str) -> dict:
    from ..core import nodegraph as G

    return G.Graph(graph).evaluate(node)
