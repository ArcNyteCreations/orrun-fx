# SPDX-License-Identifier: GPL-3.0-or-later
"""Re-simulate only from the frame an edit changes (docs/plans/sims-cache-boxless.md).

A frame cache (core/framecache.py) holds the frames a run cooked and, every few frames, a checkpoint of the whole
sim (core/checkpoint.py). When the scene changes, ``first_changed_frame`` says from which frame on the cooked
frames may differ: an edit of a key at 2 s leaves everything before it as it was. ``truncate_after`` then cuts
the file after the newest checkpoint before that frame, and the sim carries on from that checkpoint instead of
frame 0. Every solver shares the one clock (coupling/scheduler.py) and the one file, so one cut serves them all.

How the frame is found: two scenes are compared field by field (render settings, lights, node positions and
markers never change a simulation). A difference in something that varies over time is evaluated at every frame
on both sides, and the first frame whose inputs differ wins:

* graph keyframes and expressions (``anim``/``expr`` on a node, in frames): each animated node's parameters, old
  and new, at every frame (expressions that read other channels through ``ch()`` are evaluated too);
* key lists in seconds (``keys`` of animated boxes, hardware, characters, field colliders; a character's
  ``muscles`` channels; a pin's ``path``): from the key two before the first one that changed, since smooth curves
  reach that far back;
* animation channels (scene format 21: a character's ``channels``, a Rig Pose node's, the scene's own ``anim`` store;
  frames): from the first frame their curves can differ (anim/store.py ``dirty_range``). A character's ``keys`` and
  ``muscles`` are only a view of its channels, so they do not count again;
* start/release times (``release``, ``release_time``, ``engage_time``, ``start`` in seconds; a gas source's
  ``start``/``end`` in frames): the earlier of the two.

Any other difference, and a character whose effort is solved over its whole key range (``activation`` "motion"),
changes the sim from frame 0. The state at frame ``f`` comes from stepping (f-1, f], so a change of the inputs at
time ``t`` shows first at frame ``floor(t * fps) + 1``; frames before ``first_changed_frame`` stay valid (it rounds
down, one frame early rather than late).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, Protocol

import numpy as np

# Never change a simulation: the final render, the lights, where nodes sit, markers on the timeline, saved views.
SIM_IGNORED = ("render", "lighting", "matches", "node_layout", "markers", "sounds", "views")
NODE_IGNORED = ("pos", "label", "comment", "color", "collapsed", "flags_ui")
SECONDS_KEYS = ("keys",)  # lists of {"time": s, ...}
SECONDS_TIMES = ("release", "release_time", "engage_time", "start")  # one time in seconds (None: never)
FRAME_TIMES = {"gas_sources": ("start", "end"), "gas_source": ("start", "end")}  # times in frames (list, node type)
MAX_EVALS = 400_000  # graph channel evaluations (frames x animated channels) before giving up: frame 0


def undrawn(d: dict) -> dict:
    """A scene dict without what only says how garments are drawn, and without body guides (they only place patterns)."""
    from ..cloth.worn import DRAWN

    d = {k: v for k, v in d.items() if k != "body_guides"}
    if d.get("garments"):
        d["garments"] = [{k: v for k, v in g.items() if k not in DRAWN} for g in d["garments"]]
    return d


def sim_dict(scene) -> dict:
    """The parts of a scene (or its dict) a simulation reads."""
    from . import attach, constraints

    graph = scene.get("graph") if isinstance(scene, dict) else getattr(scene, "graph", None)
    paths = {}
    if attach.carried_names(graph):  # what hangs on something, or follows a path, acts from where that carries it
        if isinstance(scene, dict):
            from ..scene.scene import Scene

            scene = Scene.from_dict(json.loads(json.dumps(scene, default=_plain)))
        scene = attach.for_sim(scene)
        paths = attach.gas_paths(scene)
    d = scene.to_dict() if hasattr(scene, "to_dict") else dict(scene)
    if paths:
        d["gas_paths"] = paths
    d = json.loads(json.dumps(d, default=_plain))  # tuples -> lists, the same as after a save and load
    for k in SIM_IGNORED:
        d.pop(k, None)
    d = undrawn(d)
    if d.get("anim"):  # the render camera's keys move no sim
        from .render_camera import without

        d["anim"] = constraints.without(without(d["anim"]))  # (what follows from a constraint's keys is in the paths above)
    if d.get("graph"):  # nor do camera nodes
        from ..camera.nodes import without as no_cameras

        d["graph"] = no_cameras(d["graph"])
    return d


def _plain(v):
    if hasattr(v, "tolist"):
        return v.tolist()
    if hasattr(v, "__dict__"):
        return vars(v)
    return str(v)


def sim_key(scene, backend: str = "") -> str:
    """A hash of everything a cache's frames depend on: the scene's sim part, this build and the backend."""
    from .. import __version__

    blob = json.dumps([sim_dict(scene), __version__, backend], sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()[:32]


# -- which frame an edit changes --------------------------------------------------------------------------------
def first_changed_frame(old, new, fps: float, end: int = 0) -> int | None:
    """The first frame whose simulated state may differ between the scenes ``old`` and ``new`` (Scene objects or
    their dicts); None when the simulation is the same. ``end``: the last frame that matters (cooked frames)."""
    a, b = sim_dict(old), sim_dict(new)
    if a == b:
        return None
    fps = float(fps)
    if (a.get("settings") or {}) != (b.get("settings") or {}):
        return 0
    first = math.inf
    for k in sorted(set(a) | set(b)):
        x, y = a.get(k), b.get(k)
        if x == y:
            continue
        if k in _DIRTY:
            t = _dirty_frame(_DIRTY[k](x, y, fps))
        elif k == "graph":
            t = _graph_frame(x, y, fps, end)
        elif isinstance(x, list) and isinstance(y, list):
            t = _list_frame(k, x, y, fps)
        else:
            t = 0
        first = min(first, t)
        if first <= 0:
            return 0
    return None if first == math.inf else int(first)  # inf: only things no sim reads differ


# -- the hook animation plugs into ----------------------------------------------------------------------------------
# A rig, a clip or a layer stack that drives a sim implements ``Clip``; the scene part it lives in registers a dirty
# source, which tells this module which frames an edit changed, per channel (orrun-fx/rigging/RESEARCH.md addendum
# E.2-E.3). Times are frames on the one shared clock (coupling/scheduler.py), sub-frame times included: solvers
# substep and sample in between.


class Clip(Protocol):
    """Animation that drives a sim. ``evaluate(t)`` and ``velocity(t)`` at any frame time ``t`` (float, sub-frame
    times too) return channel -> value arrays; both must be pure functions of ``t`` (the same bits on every call,
    no hidden state) and ``velocity`` the analytic time derivative of ``evaluate`` per frame (cloth and flesh read
    position and velocity of every skin vertex every substep). ``verify_clip`` checks both."""

    def evaluate(self, t: float) -> Mapping[str, np.ndarray]: ...

    def velocity(self, t: float) -> Mapping[str, np.ndarray]: ...


DirtyRanges = Mapping[str, tuple[float, float]]  # channel -> (first, last) frame an edit changed
DirtySource = Callable[[Any, Any, float], "DirtyRanges | None"]  # (old part, new part, fps) -> ranges; None: none
_DIRTY: dict[str, DirtySource] = {}


def register_dirty_source(key: str, source: DirtySource) -> None:
    """Let ``source`` say which frames an edit of the scene part ``key`` (a top-level key of the scene dict, such as
    the rigs' list) changed, instead of the field-by-field comparison. It gets the old and new part and the fps and
    returns channel -> (first, last) frame, an empty mapping when nothing a sim reads changed. Register again to
    replace it; ``None`` removes it."""
    if source is None:
        _DIRTY.pop(key, None)
    else:
        _DIRTY[key] = source


def _dirty_frame(ranges: DirtyRanges | None) -> float:
    if not ranges:
        return math.inf
    first = min(float(r[0]) for r in ranges.values())
    if not math.isfinite(first):
        return 0 if first < 0 else math.inf
    return max(0, math.floor(first + 1e-9))


def verify_clip(clip: Clip, start: float, end: float, samples: int = 64, rel: float = 1e-3) -> list[str]:
    """Problems with ``clip`` as a sim input over frames ``start``..``end`` (empty when there are none): the same
    time twice must give the same bits, and ``velocity`` must match a central difference of ``evaluate`` to ``rel``
    of the largest speed (h = 1e-3 frame)."""
    bad = []
    h = 1e-3
    for t in np.linspace(start, end, samples):
        a, b = clip.evaluate(t), clip.evaluate(t)
        for ch in a:
            if not np.array_equal(np.asarray(a[ch]), np.asarray(b[ch])):
                bad.append(f"{ch}: evaluate({t:.4f}) differs between two calls")
        v = clip.velocity(t)
        hi, lo = clip.evaluate(t + h), clip.evaluate(t - h)
        for ch in a:
            fd = (np.asarray(hi[ch], np.float64) - np.asarray(lo[ch], np.float64)) / (2 * h)
            got = np.asarray(v[ch], np.float64)
            scale = max(float(np.abs(fd).max(initial=0.0)), 1e-9)
            if float(np.abs(got - fd).max(initial=0.0)) > rel * scale + 1e-6:
                bad.append(f"{ch}: velocity({t:.4f}) is not the time derivative of evaluate")
    return bad


def _seconds_to_frame(t, fps: float) -> float:
    """The last frame a change of the inputs at time ``t`` [s] cannot reach (rounded down; inf for None)."""
    if t is None:
        return math.inf
    return max(0, math.floor(float(t) * fps + 1e-6))


def _list_frame(kind: str, xs: list, ys: list, fps: float) -> float:
    """Object lists (rigid_boxes, characters, ...): the objects must be the same ones in the same order; then
    each pair is compared field by field."""
    if len(xs) != len(ys):
        return 0
    first = math.inf
    for x, y in zip(xs, ys, strict=True):
        if x == y:
            continue
        if not (isinstance(x, dict) and isinstance(y, dict)) or set(x) != set(y) or x.get("name") != y.get("name"):
            return 0
        if kind == "characters" and ("motion" in (x.get("activation"), y.get("activation"))):
            return 0  # effort is solved over the whole key range: one key changes it everywhere
        seen: tuple = ()
        if kind == "characters" and x.get("channels") and y.get("channels") and x["channels"] != y["channels"]:
            if x.get("fps") != y.get("fps") or not x.get("fps"):
                return 0
            seen = ("channels", "keys", "muscles")
            scale = fps / float(x["fps"])
            same = _channels_frame(x["channels"], y["channels"], scale)
            # live in-betweens are worked out from the keys round them: a span the change touches changes from its start
            spans = [s for s in [*(x.get("live") or []), *(y.get("live") or [])] if s["start"] * scale < same <= s["end"] * scale + 1e-6]
            first = min(first, same, *(max(0, math.floor(s["start"] * scale + 1e-6)) for s in spans))
            if first <= 0:
                return 0
        for f in x:
            if x[f] != y[f] and f not in seen:
                first = min(first, _field_frame(kind, f, x[f], y[f], fps))
                if first <= 0:
                    return 0
    return first


def _channels_frame(u: dict, v: dict, scale: float = 1.0) -> float:
    """Two sets of animation channels ({path: keys, in frames}): the last frame that is the same for sure, times
    ``scale`` (scene frames per channel frame)."""
    from ..anim.store import dirty_range

    try:
        r = dirty_range({"channels": u}, {"channels": v})
    except (TypeError, ValueError, KeyError, IndexError):
        return 0
    if r is None:
        return math.inf
    return max(0, math.floor(r[0] * scale + 1e-6)) if math.isfinite(r[0]) else (0 if r[0] < 0 else math.inf)


def _rig_pose_frame(u, v) -> float:
    """A Rig Pose node's ``channels`` text ({joint: {"keys": ..., ...}})."""
    try:
        a, b = json.loads(u or "{}"), json.loads(v or "{}")
        if set(a) != set(b) or any(_sans(a[j], ("keys",)) != _sans(b[j], ("keys",)) for j in a):
            return 0
        if any(bool(a[j].get("keys")) != bool(b[j].get("keys")) for j in a):
            return 0  # a still joint starts to move, or the other way round
        return _channels_frame({j: c["keys"] for j, c in a.items() if c.get("keys")},
                               {j: c["keys"] for j, c in b.items() if c.get("keys")})
    except (TypeError, ValueError, AttributeError):
        return 0


def _scene_anim(old, new, fps: float) -> DirtyRanges | None:
    """The scene's own animation store (layers and free channels), in scene frames."""
    from ..anim.store import dirty_channels

    return dirty_channels(old or {}, new or {})


def _field_frame(kind: str, f: str, u, v, fps: float) -> float:
    """One field of an object (or one parameter of a graph node of type ``kind``) changed from u to v."""
    if kind == "rig_pose" and f == "channels":
        return _rig_pose_frame(u, v)
    if f in SECONDS_KEYS and isinstance(u, list) and isinstance(v, list):
        return _keys_frame(u, v, fps, lambda k: k.get("time") if isinstance(k, dict) else None)
    if f == "path" and (u is None or isinstance(u, list)) and (v is None or isinstance(v, list)):
        return _keys_frame(u or [], v or [], fps, lambda k: k[0] if isinstance(k, (list, tuple)) and k else None)
    if f == "muscles" and isinstance(u, dict) and isinstance(v, dict):
        return min((_keys_frame(u.get(c) or [], v.get(c) or [], fps,
                                lambda k: k[0] if isinstance(k, (list, tuple)) and k else None)
                    for c in set(u) | set(v) if u.get(c) != v.get(c)), default=math.inf)
    if f in FRAME_TIMES.get(kind, ()):
        return _frame_times(u, v)
    if f in SECONDS_TIMES and _num_or_none(u) and _num_or_none(v):
        return min(_seconds_to_frame(u, fps), _seconds_to_frame(v, fps))
    return 0


def _num_or_none(v) -> bool:
    return v is None or (isinstance(v, (int, float)) and not isinstance(v, bool))


def _frame_times(u, v) -> float:
    """A start or end frame moved from u to v (-1: never ends)."""
    vals = [w for w in (u, v) if isinstance(w, (int, float)) and not isinstance(w, bool) and w >= 0]
    return max(0, math.floor(min(vals)) - 1) if vals else 0


def _keys_frame(u: list, v: list, fps: float, time_of) -> float:
    """Two key lists (times in seconds): the frame up to which both curves are the same for sure. A key change
    reaches back to the key two before it (smooth tangents use the neighbours)."""
    try:
        su = sorted(u, key=lambda k: float(time_of(k)))
        sv = sorted(v, key=lambda k: float(time_of(k)))
    except (TypeError, ValueError):
        return 0
    i = 0
    while i < len(su) and i < len(sv) and su[i] == sv[i]:
        i += 1
    if i == len(su) and i == len(sv):
        return math.inf
    back = i - 2
    if back < 0:
        return 0  # the first keys hold the value from time 0 on
    t = min(float(time_of(su[back])), float(time_of(sv[back])))
    return _seconds_to_frame(t, fps)


def _graph_frame(x, y, fps: float, end: int) -> float:
    """Graphs that differ only in keyframes and expressions: the first frame any animated node's parameters
    differ, evaluated frame by frame (expressions with ch() included). Anything else: frame 0."""
    if not (isinstance(x, dict) and isinstance(y, dict)):
        return 0
    if {k: v for k, v in x.items() if k != "nodes"} != {k: v for k, v in y.items() if k != "nodes"}:
        return 0  # links, boxes, subnets
    nx, ny = x.get("nodes") or {}, y.get("nodes") or {}
    if set(nx) != set(ny):
        return 0
    animated, first = [], math.inf
    for nid in sorted(nx):
        a, b = _sans(nx[nid], NODE_IGNORED), _sans(ny[nid], NODE_IGNORED)
        if a != b and (_sans(a, ("anim", "expr", "curves", "params")) != _sans(b, ("anim", "expr", "curves", "params"))):
            return 0  # the type, version, a flag changed
        pa, pb = a.get("params") or {}, b.get("params") or {}
        if pa != pb:  # a parameter: times and key lists like an object's fields, anything else from frame 0
            if set(pa) != set(pb):
                return 0
            for k in pa:
                if pa[k] != pb[k]:
                    first = min(first, _field_frame(str(a.get("type")), k, pa[k], pb[k], fps))
                    if first <= 0:
                        return 0
        chans = sorted(set(a.get("anim") or {}) | set(a.get("expr") or {}) | set(b.get("anim") or {})
                       | set(b.get("expr") or {}))
        animated += [(nid, c) for c in chans]
    curves_same = all(nx[n].get(k) == ny[n].get(k) for n in nx for k in ("anim", "expr", "curves"))
    reads = first < math.inf and any(nx[n].get("expr") or ny[n].get("expr") for n in nx)
    if not animated or (curves_same and not reads):
        return first  # no curve changed, and no expression could read the plain value that did
    end = max(int(end), 0)
    if (end + 1) * len(animated) > MAX_EVALS:
        return 0
    from .nodegraph import Graph, GraphError

    ga, gb = Graph(x), Graph(y)
    try:
        for f in range(int(min(end + 2, first))):  # one past the end: a change there still invalidates nothing cooked
            for nid, chan in animated:
                if ga.channel_value(nid, chan, float(f), fps) != gb.channel_value(nid, chan, float(f), fps):
                    return max(0, f - 1)
    except (GraphError, KeyError, ValueError, TypeError, ZeroDivisionError, OverflowError):
        return 0
    return first


def _sans(d: dict, keys) -> dict:
    return {k: v for k, v in d.items() if k not in keys} if isinstance(d, dict) else d


_DIRTY["anim"] = _scene_anim


# -- cutting a frame cache ----------------------------------------------------------------------------------------
def truncate_after(path, frame: int) -> int | None:
    """Cut the frame cache at ``path`` right after the committed checkpoint at ``frame`` (the last one, when a resume
    after a crash committed that frame twice); every later record (frames, checkpoints, topology) is dropped. No
    writer may have the file open. Returns the new size, or None when the file holds no such checkpoint."""
    from .framecache import KIND_COMMIT, KIND_META, _scan

    p = Path(path)
    with open(p, "rb") as f:
        found, keep = _scan(f)
    cut, ck = None, False
    for kind, h, _, _, end in found:
        if end > keep:
            break
        if kind == KIND_META and h.get("checkpoint") == frame:
            ck = True
        elif kind == KIND_COMMIT:
            if ck and h.get("frame") == frame:
                cut = end
            ck = False
    if cut is None:
        return None
    os.truncate(p, cut)
    return cut


def made_on_old_rigid(scene_file) -> bool:
    """Whether the bake beside ``scene_file`` (its scene as it was baked) was set to the old Newton engine, which
    scene format 47 took away. A run must not carry on from those frames on today's solver. (A shot without rigid
    bodies starts over too: nodes can make bodies in too many ways to tell from the file.)"""
    try:
        d = json.loads(Path(scene_file).read_text(encoding="utf-8"))
        if (d.get("format") or {}).get("version", 0) >= 47:
            return False
        return (d.get("settings") or {}).get("rigid_engine", "newton") == "newton"  # (before the setting: Newton)
    except (OSError, ValueError, AttributeError, TypeError):
        return False


def prepare_resume(cache, old_scene, new_scene, fps: float) -> int | None:
    """Get the frame cache ``cache``, made from ``old_scene`` (a Scene, its dict, or None when unknown), ready for a
    run of ``new_scene``: cut after the newest checkpoint before the first frame the edit changes and return that
    checkpoint's frame (the run carries on from it), or delete the file and return None (the run starts at frame 0).
    The same scene keeps every frame (returns the newest checkpoint, or None when there is none)."""
    from .checkpoint import checkpoints
    from .framecache import open_reader

    p = Path(cache)
    if not p.exists() or not p.stat().st_size or old_scene is None:
        p.unlink(missing_ok=True)
        return None
    try:
        r = open_reader(p)
        frames = [f for f in r.frames() if f >= 0]
        ckpts = checkpoints(r)
        built = next((m for m in reversed(r.metas()) if "scene_key" in m), None)
    except (OSError, ValueError):
        p.unlink(missing_ok=True)
        return None
    first = first_changed_frame(old_scene, new_scene, fps, end=max(frames, default=0))
    if first is None:
        return ckpts[-1] if ckpts else None
    keep = [c for c in ckpts if c < first]
    if not keep or not (built and built.get("build")):  # nothing valid to carry on from, or no record of the build
        p.unlink(missing_ok=True)
        return None
    if truncate_after(p, keep[-1]) is None:
        p.unlink(missing_ok=True)
        return None
    return keep[-1]
