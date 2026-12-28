# SPDX-License-Identifier: GPL-3.0-or-later
"""Commands for zones and Bake (node networks N4, core/zones.py).

``create_zone`` adds a zone's start and end, already paired; the nodes wired between them are its body.
``bake_node`` cooks what feeds a Bake node over its frame range and writes the frames to disk, then the node
reads them back (nothing upstream cooks at those frames); ``clear_node_bake`` goes back to live.
"""

from __future__ import annotations

import time
import uuid
from typing import Any

from . import nets as N
from . import nodegraph as G
from . import validate as V
from . import zones as Z

ZONE_COMMANDS = ("create_zone", "describe_zone", "bake_node", "clear_node_bake")
ZONE_READS = ("describe_zone",)


def _err():
    from .commands import CommandError

    return CommandError


def _graph(self) -> dict:
    if self.scene.graph is None:
        raise _err()("this scene has no node graph yet")
    return self.scene.graph


def _bake_node(data: dict, node: Any) -> dict:
    n = data["nodes"].get(node) if isinstance(node, str) else None
    if n is None or n["type"] != "bake":
        raise _err()(f"{node!r} is not a Bake node; bakes are {sorted(k for k, v in data['nodes'].items() if v['type'] == 'bake')}")
    return n


class ZoneCommands:
    """Mixed into Engine (core/commands.py)."""

    scene: Any
    _edit: Any
    _cook_cache: Any
    view_net: str | None = None

    def create_zone(self, kind: str = "foreach", pos: list | None = None, net: str | None = None,
                    name: str | None = None) -> dict:
        """Add a zone: its start and end, paired by a zone wire. ``kind`` is foreach (once per piece, point,
        primitive, object or copy), repeat (N passes, each on the last result) or simulation (frame to frame).
        Wire what goes in into the start, the nodes to run between start and end, and take the result from the
        end. In expressions inside it, I is the pass. ``net``: the subnet it goes in (default: the top level)."""
        if kind not in Z.KINDS:
            raise _err()(f"kind is one of {', '.join(Z.KINDS)}; got {kind!r}")
        if pos is not None and (not isinstance(pos, list) or len(pos) != 2 or not all(V.is_number(v) for v in pos)):
            raise _err()("pos is [x, y]")
        data = _graph(self)
        if net is not None and net not in N.nets(data):
            raise _err()(f"no subnet {net!r}")
        bt, et, label = Z.KINDS[kind]
        base = name or {"foreach": "for_each", "repeat": "repeat", "simulation": "simulation"}[kind]
        at = [float(v) for v in pos] if pos is not None else None
        made: dict[str, str] = {}

        def change(g):
            b = g.unique_id(base, numbered=True)
            g.add_node(bt, b, pos=at)
            e = g.add_node(et, g.unique_id(f"{b}_end"), pos=None if at is None else [at[0] + 360.0, at[1]])
            g.connect(b, "zone", e, "zone")
            for k in (b, e):
                if net is not None:
                    g.edit_node(k)[N.KEY] = net
            made.update(start=b, end=e)

        self._edit(f"add {label} zone", change)
        return {"kind": kind, **made}

    def describe_zone(self, node: str) -> dict:
        """A zone by its start or end: kind, start, end, the nodes in its body, and its last cook's passes."""
        data = _graph(self)
        if node not in data["nodes"]:
            raise _err()(f"no node {node!r}")
        ends = Z.pairs(data)
        end = node if node in ends else next((e for e, b in ends.items() if b == node), None)
        if end is None:
            raise _err()(f"{node!r} is not the start or end of a zone")
        stats = Z.LAST.get(end, {})
        return {"kind": Z.END[data["nodes"][end]["type"]], "start": ends[end], "end": end,
                "body": sorted(Z.body_of(data, end)), "passes": stats.get("passes"),
                "ms": None if "seconds" not in stats else round(stats["seconds"] * 1000.0, 3)}

    def bake_node(self, node: str, start: int | None = None, end: int | None = None) -> dict:
        """Cook what feeds Bake node ``node`` at every frame from ``start`` to ``end`` (default: its own range)
        and write the frames to disk; then the node reads them back and nothing upstream cooks at those frames.
        One undo step (the files stay until the bake is replaced or deleted)."""
        data = _graph(self)
        n = _bake_node(data, node)
        p = n["params"]
        for v in (start, end):
            if v is not None and (not isinstance(v, int) or isinstance(v, bool)):
                raise _err()("start and end are whole frame numbers")
        s = int(p["start"] if start is None else start)
        e = int(p["end"] if end is None else end)
        if e < s:
            raise _err()(f"bake frames {s} to {e}: the end must not come before the start")
        if e - s + 1 > Z.MAX_BAKE_FRAMES:
            raise _err()(f"a bake holds at most {Z.MAX_BAKE_FRAMES} frames")
        live = G.Graph.fork(data)
        if p.get("baked"):
            live.edit_node(node)["params"]["baked"] = ""
        bid = uuid.uuid4().hex[:16]
        fps = self.scene.settings.fps
        t0, total = time.perf_counter(), 0
        cache: dict = {}
        try:
            for f in range(s, e + 1):
                out = live.evaluate(node, cache, frame=float(f), fps=fps)
                total += Z.write_frame(p["folder"], bid, f, out)
        except OSError as err:
            Z.delete_bake(p["folder"], bid)
            raise _err()(f"bake could not write to {Z.bake_dir(p['folder'])}: {err}") from None
        except Exception as err:  # noqa: BLE001 - a frame that does not cook or write: nothing is left behind
            Z.delete_bake(p["folder"], bid)
            raise _err()(f"bake stopped: {err}") from None
        old = Z._bake_range(p)

        def change(g):
            q = g.edit_node(node)["params"]
            q.update(start=s, end=e, baked=f"{bid}:{s}:{e}")

        self._edit(f"bake {node}", change)
        if old is not None:
            Z.delete_bake(p["folder"], old[0])
        return {"node": node, "frames": e - s + 1, "start": s, "end": e,
                "folder": str(Z.bake_dir(p["folder"]) / bid), "bytes": total,
                "seconds": round(time.perf_counter() - t0, 3)}

    def clear_node_bake(self, node: str) -> dict:
        """Delete a Bake node's frames on disk: it cooks what feeds it again. One undo step (an undo brings the
        setting back, not the files: the node then cooks live until baked again)."""
        data = _graph(self)
        n = _bake_node(data, node)
        old = Z._bake_range(n["params"])
        if old is None:
            return {"node": node, "deleted": False}
        self._edit(f"delete bake of {node}", lambda g: g.edit_node(node)["params"].update(baked=""))
        return {"node": node, "deleted": Z.delete_bake(n["params"]["folder"], old[0])}
