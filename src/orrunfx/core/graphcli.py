# SPDX-License-Identifier: GPL-3.0-or-later
"""``orrunfx-graph``: cook a scene's node graph headless, with no window, for scripts, farms and agents.

    orrunfx-graph cook scene.orrun --node scatter1 --frames 1-240 --out cooked/ --workers 8
    orrunfx-graph profile scene.orrun --node merge1

``cook`` writes each node's geometry per frame to ``OUT/<node>/<node>.<frame>.npz`` (``to_npz``) and a line per
frame to ``OUT/cook.jsonl``. Every file is written to a temporary name and renamed when complete, so a crash or
a kill never leaves a half file; ``--resume`` skips the frames already in ``cook.jsonl``. Slow geometry nodes are
kept in the disk node cache (core/nodecache.py; ``--node-cache DIR``, ``--no-node-cache``), so a second run, or
a run after a crash, reuses them instead of cooking again. Nothing here imports Qt.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from . import nodegraph as G
from . import scene_view
from .evaluator import CookCancelled, Evaluator


def load_graph(path: str | Path) -> tuple[G.Graph, float]:
    """The node graph of a saved scene (migrated like load_scene does) and the scene's fps."""
    from .commands import scene_from_data

    data = json.loads(Path(path).read_text("utf-8"))
    scene = scene_from_data(data)
    if scene.graph is None:
        scene.graph = G.graph_from_scene(scene)
    scene_view.sync(scene.graph, scene)
    g = G.Graph(scene.graph)
    g.validate()
    return g, float(scene.settings.fps)


def frames_of(text: str) -> list[float]:
    """``"12"``, ``"1-240"`` or ``"1-240:2"`` (every 2nd frame)."""
    step = 1.0
    if ":" in text:
        text, s = text.split(":", 1)
        step = float(s)
    cut = text.find("-", 1)  # a leading "-" is a negative frame, not a range
    if cut > 0:
        lo, hi = float(text[:cut]), float(text[cut + 1:])
        if hi < lo or step <= 0:
            raise ValueError(f"bad frame range {text!r}")
        n = int(np.floor((hi - lo) / step + 1e-9)) + 1
        return [lo + i * step for i in range(n)]
    return [float(text)]


def to_geometry(value):
    """A wire value as geometry to save, or None (fields and solver states have no points to save)."""
    from .geo_nodes import bundle_to_geometry
    from .geometry import Geometry

    if isinstance(value, Geometry):
        return value
    if isinstance(value, G.Bundle):
        return bundle_to_geometry(value)
    return None


def to_npz(geo, path: Path) -> None:
    """Geometry as a plain .npz (no pickles): ``attrib/<class>/<name>``, ``group/<class>/<name>`` and topology.
    Written to ``path.tmp`` and renamed, so the file is whole or absent."""
    arrays = {"vertex_point": geo.vertex_point, "prim_start": geo.prim_start, "prim_closed": geo.prim_closed}
    for cls, d in geo.attribs.items():
        for name in d:
            a = geo.read(cls, name)
            arrays[f"attrib/{cls}/{name}"] = a.astype(str) if a.dtype == object else a
    for cls, d in geo.groups.items():
        for name in d:
            arrays[f"group/{cls}/{name}"] = geo._read_group(cls, name)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        np.savez(f, **arrays)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _frame_name(frame: float) -> str:
    return f"{int(frame):04d}" if float(frame).is_integer() else format(frame, ".12g")  # no rounding: no overwrites


def cook(graph: G.Graph, nodes: list[str], frames: list[float], fps: float = 24.0, workers: int | None = None,
         out: Path | None = None, resume: bool = False, retain: str = "all", log=None, disk=None) -> list[dict]:
    """Cook ``nodes`` (default: the Output) at each frame; the cache carries unchanged nodes from frame to frame.
    ``retain="targets"`` keeps only the named nodes' values (least memory; nodes upstream of a changing node then
    recook every frame). ``disk``: a ``nodecache.NodeCache`` to read slow nodes from and write them to.
    Returns one summary per frame (also appended to ``out/cook.jsonl`` when ``out`` is given)."""
    nodes = nodes or graph.of_type("output")[:1]
    if not nodes:
        raise G.GraphError("the graph has no Output node; name the nodes to cook with --node")
    done: dict[float, set[str]] = {}  # frame -> nodes already written for it
    journal = None
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        journal = out / "cook.jsonl"
        if resume and journal.exists():
            for line in journal.read_text("utf-8").splitlines():
                try:
                    row = json.loads(line)
                    done.setdefault(float(row["frame"]), set()).update(row["nodes"])
                except (ValueError, KeyError, TypeError):
                    continue  # a line cut by a crash: that frame cooks again
        elif journal.exists():
            journal.unlink()
    cache: dict = {}
    summaries = []
    try:
        _cook_frames(graph, nodes, frames, fps, workers, out, retain, log, disk, done, journal, cache, summaries)
    finally:
        if disk is not None:
            disk.flush()  # also after an error: what cooked before it is on disk for the next run
    return summaries


def _cook_frames(graph, nodes, frames, fps, workers, out, retain, log, disk, done, journal, cache, summaries):
    for f in frames:
        if set(nodes) <= done.get(f, set()):  # every node asked for is on disk for this frame
            continue
        ev = Evaluator(graph, cache, f, fps, workers=workers, retain=retain, disk=disk)
        values = ev.run(nodes)
        live = set(ev.keys.values())
        for k in [k for k in cache if k not in live]:  # what this frame did not use is stale
            del cache[k]
        ev.store()
        row = {"frame": f, "wall_s": round(ev.wall, 6), "cooked": len(ev.res.cooked), "reused": len(ev.res.reused),
               "from_disk": len(ev.from_disk), "nodes": {}}
        for k in nodes:
            info = {}
            for name, v in values[k].items():
                geo = to_geometry(v)
                if geo is None:
                    continue
                info[name] = geo.counts()
                if out is not None:
                    d = out / k
                    d.mkdir(exist_ok=True)
                    stem = k if len(values[k]) == 1 else f"{k}.{name}"
                    to_npz(geo, d / f"{stem}.{_frame_name(f)}.npz")
            row["nodes"][k] = info
        if journal is not None:  # the frame counts as done only once its files are complete
            with open(journal, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(row) + "\n")
                fh.flush()
                os.fsync(fh.fileno())
        if log is not None:
            log(row)
        summaries.append(row)


def profile(graph: G.Graph, nodes: list[str], frame: float = 0.0, fps: float = 24.0,
            workers: int | None = None, top: int = 30) -> dict:
    """Cook from an empty cache and report seconds per node (slowest first) and the critical path."""
    nodes = nodes or graph.of_type("output")[:1]
    if not nodes:
        raise G.GraphError("the graph has no Output node; name the nodes to profile")
    ev = Evaluator(graph, {}, frame, fps, workers=workers, retain="targets")
    ev.run(nodes)
    p = ev.profile()
    p["nodes"] = p["nodes"][:top]
    return p


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="orrunfx-graph", description="Cook a scene's node graph headless.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("cook", "profile"):
        p = sub.add_parser(name)
        p.add_argument("scene", help="a scene file saved by Orrun FX (.orrun / .json)")
        p.add_argument("--node", action="append", default=[], help="node to cook (repeat; default: the Output)")
        p.add_argument("--workers", type=int, default=None, help="threads (default ORRUNFX_GRAPH_WORKERS or up to 8)")
        if name == "cook":
            p.add_argument("--frames", default="0", help='"12", "1-240" or "1-240:2"')
            p.add_argument("--out", type=Path, default=None, help="write geometry .npz per node per frame here")
            p.add_argument("--resume", action="store_true", help="skip frames already in OUT/cook.jsonl")
            p.add_argument("--low-memory", action="store_true",
                           help="keep only the named nodes' values between frames (huge geometry)")
            p.add_argument("--node-cache", type=Path, default=None,
                           help="disk node cache folder (default ORRUNFX_NODE_CACHE_DIR or the user cache folder)")
            p.add_argument("--no-node-cache", action="store_true", help="neither read nor write the disk node cache")
        else:
            p.add_argument("--frame", type=float, default=0.0)
            p.add_argument("--top", type=int, default=30)
    a = ap.parse_args(argv)
    try:
        g, fps = load_graph(a.scene)
        for k in a.node:
            g._node(k)
        if a.cmd == "cook":
            from . import nodecache

            t = time.perf_counter()
            try:
                disk = None if a.no_node_cache else (nodecache.NodeCache(a.node_cache) if a.node_cache
                                                     else nodecache.shared())
            except OSError as e:  # an unusable cache folder: cook without it
                print(f"orrunfx-graph: node cache off ({e})", file=sys.stderr)
                disk = None
            rows = cook(g, a.node, frames_of(a.frames), fps, a.workers, a.out, a.resume,
                        "targets" if a.low_memory else "all", log=lambda r: print(json.dumps(r), flush=True),
                        disk=disk)
            print(json.dumps({"frames": len(rows), "wall_s": round(time.perf_counter() - t, 3)}), flush=True)
        else:
            print(json.dumps(profile(g, a.node, a.frame, fps, a.workers, a.top), indent=1))
    except (OSError, ValueError, G.GraphError, CookCancelled) as e:  # GraphError is a ValueError
        print(f"orrunfx-graph: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
