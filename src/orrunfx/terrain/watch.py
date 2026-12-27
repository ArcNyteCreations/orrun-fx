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
import time
from typing import Callable

from ..core import progress
from .core import Terrain
from .places import without_waiting


def terrain_nodes(graph: dict) -> dict:
    nodes = (graph or {}).get("nodes", {})
    on_land = {ln.get("to") for ln in (graph or {}).get("links", []) if ln.get("in") == "terrain"}
    return {k: n for k, n in nodes.items() if str(n.get("type", "")).startswith("terrain_") or n.get("type") == "village_layout" and k in on_land}  # (a village levels it)


def shown_node(graph: dict) -> str | None:
    """The node whose terrain the board shows: what feeds a To Field Model node, else the last terrain node no
    other terrain node reads (the end of a chain). None without terrain nodes."""
    nodes = {k: n for k, n in terrain_nodes(graph).items() if n["type"] != "terrain_water"}  # (what lies on a land is not one)
    if not nodes:
        return None
    links = [ln for ln in (graph or {}).get("links", []) if ln.get("from") in nodes and ln.get("to") in nodes]
    feeds_field = [ln["from"] for ln in links if nodes[ln["to"]]["type"] == "terrain_to_field" and ln["in"] == "terrain"]
    if feeds_field:
        return feeds_field[-1]
    read = {ln["from"] for ln in links if ln.get("out") in ("terrain", "land")}
    ends = [k for k, n in nodes.items() if n["type"] not in ("terrain_to_field",) and k not in read
            and n["type"] not in ("terrain_shape", "terrain_spline", "terrain_mask")]
    return ends[-1] if ends else None


def signature(graph: dict) -> str:
    nodes = terrain_nodes(graph)
    links = [ln for ln in (graph or {}).get("links", []) if ln.get("to") in nodes or ln.get("from") in nodes]
    blob = json.dumps([{k: (n["type"], n.get("version"), n.get("params"), n.get("flags")) for k, n in nodes.items()},
                       links, (graph or {}).get("display")], sort_keys=True,
                      default=str)
    return hashlib.sha1(blob.encode()).hexdigest()


class TerrainWatch:
    """``graph_of()`` returns the scene graph dict; ``cook(graph, node)`` returns the node's outputs."""

    def __init__(self, graph_of: Callable[[], dict], cook: Callable[[dict, str], dict] | None = None,
                 make: Callable | None = None, waits: Callable[[bool], bool] = lambda rough: False, held: Callable[[], bool] = lambda: False):
        from .preview import preview

        self.graph_of = graph_of
        self.cook = cook or _cook
        self.make = make or preview
        self.waits, self.held = waits, held  # whether a look (coarse: True) has to wait for its turn; whether the work was cancelled
        self._sig: str | None = None
        self._key: str | None = None  # the terrain recipe the preview is for
        self.terrain: Terrain | None = None
        self.preview = None
        self.error: str | None = None
        self._thread: threading.Thread | None = None
        self._pending: Terrain | None = None  # the newest terrain to preview; the worker takes it when free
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
        done = pv is not None and pv.key == self._key and not pv.rough
        if not done and self.terrain is not None and self.error is None and not self.busy() and not self.held():
            self._start(self.terrain)  # it was stopped (a cancel, or another land picked) before it was done
        return pv if pv is not None and self.terrain is not None and pv.key == self._key else None

    def busy(self) -> bool:
        th = self._thread
        return th is not None and th.is_alive()

    def wait(self, timeout: float | None = None) -> None:
        th = self._thread
        if th is not None:
            th.join(timeout)

    def _retarget(self, g: dict) -> None:
        node = shown_node(g)
        t = None
        self.error = None
        if node is not None:
            try:
                with without_waiting() as missing:
                    got = self.cook(g, node)
                t = got.get("terrain") or got.get("land")
            except Exception as exc:  # a half-wired graph: no terrain yet, say why
                self.error = None if missing else str(exc)
                if missing:  # a real place that the land's own work is fetching now: ask again
                    self._sig = None
        self.terrain = t if isinstance(t, Terrain) else None
        self._key = None if self.terrain is None else self.terrain.key()
        if self.terrain is not None and (self.preview is None or self.preview.key != self._key):
            self._start(self.terrain)

    def _start(self, t: Terrain) -> None:
        """One worker at a time: a change while it works replaces what it does next (scrubbing a value queues one
        solve, not one per tick)."""
        with self._lock:
            self._pending = t
            if self._thread is not None and self._thread.is_alive():
                return
            self._thread = threading.Thread(target=self._run, name="terrain-preview", daemon=True)
            self._thread.start()

    def _run(self) -> None:
        while True:
            with self._lock:
                t, self._pending = self._pending, None
                if t is None:
                    self._thread = None  # under the lock: a _start from now on starts a new worker
                    return
                if t.key() != self._key:
                    continue  # superseded before it started
            try:
                with progress.reporting(None, lambda t=t: t.key() != self._key or self.held()):
                    pv = self._look(t)
            except progress.Stopped:
                continue
            except Exception as exc:  # shown on the Terrain page
                self.error = str(exc)
                continue
            with self._lock:
                if t.key() == self._key:
                    self.preview = pv

    def _look(self, t: Terrain):
        """The map's preview of ``t``; while the land is being worked out, a first look at it."""
        if not t.solved():
            self._turn(True)
            q = self.make(t.draft())
            q.key, q.rough = t.key(), True
            with self._lock:
                if q.key == self._key:
                    self.preview = q
            progress.check()
            self._turn(False)
        return self.make(t)

    def _turn(self, rough: bool) -> None:
        while self.waits(rough):
            progress.check()
            time.sleep(0.05)
        progress.check()


def _cook(graph: dict, node: str) -> dict:
    from ..core import nodegraph as G

    return G.Graph(graph).evaluate(node)
