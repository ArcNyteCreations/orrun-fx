# SPDX-License-Identifier: GPL-3.0-or-later
"""Every animated thing of a scene as ONE animation store (docs/plans/rig-foundation.md D4-D6).

Owners keep their channels where their data lives (a node's ``anim``, a Rig Pose node's ``channels``, a character's
``channels``, the scene's own ``anim`` for layers and free channels); this module reads them all into one store, in
frames at the scene's fps, so the dope sheet, the Curves editor, the sims' cache (``dirty_range``) and agents see
one thing. Paths: ``<node>/<param>`` (node keys), ``<rig pose node>/<joint>`` (rig channels), ``<character>/<target>``
(``<joint>.rx``, ``root.x``, ``muscle:<name>``).
"""

from __future__ import annotations

import json

from ..anim import store as AS


def rig_channels(node: dict) -> dict:
    """A Rig Pose node's keyed channels ({joint: keys, or a channel dict}) from its ``channels`` JSON text."""
    try:
        ch = json.loads((node.get("params") or {}).get("channels") or "{}")
    except (TypeError, ValueError):
        return {}
    more = ("extrapolation", "modifiers")
    return {j: {k: c[k] for k in ("keys", *more) if c.get(k)} if any(c.get(k) for k in more) else c["keys"]
            for j, c in ch.items() if isinstance(c, dict) and c.get("keys")}


def node_channel(n: dict, chan: str):
    """A node's channel: its keys, or a channel dict when it goes on past them or has modifiers; None without keys."""
    keys, more = (n.get("anim") or {}).get(chan), (n.get("curves") or {}).get(chan)
    return {"keys": keys, **more} if keys and more else keys


def scene_store(scene, owners: set[str] | None = None) -> dict:
    """The scene's animation as one store (a fresh dict; the scene is not changed)."""
    fps = float(scene.settings.fps)
    out = AS.empty()
    chans = out["channels"]
    played: list[dict] = []  # the characters' own layers

    def want(o):
        return owners is None or o in owners

    for c in getattr(scene, "characters", []) or []:
        layers = getattr(c, "layers", None) or []
        if not want(c.name) or not (c.channels or layers):
            continue
        st: dict = {"channels": {f"{c.name}/{p}": ch for p, ch in c.channels.items()},
              "layers": [dict(ly, name=f"{c.name}: {ly['name']}",
                              channels={f"{c.name}/{p}": ch for p, ch in ly["channels"].items()}) for ly in layers]}
        if float(c.fps) != fps:  # channels are frames at the character's own fps: rescale, seconds kept
            st = AS.rescale_fps(st, float(c.fps), fps)
        chans.update(st["channels"])
        played += st["layers"]
    g = getattr(scene, "graph", None) or {}
    for nid, n in (g.get("nodes") or {}).items():
        if not want(nid):
            continue
        for chan, keys in (n.get("anim") or {}).items():
            if keys:
                chans[f"{nid}/{chan}"] = node_channel(n, chan)
        if n.get("type") == "rig_pose":
            for j, keys in rig_channels(n).items():
                chans[f"{nid}/{j}"] = keys
    own = getattr(scene, "anim", None) or {}
    for p, ch in (own.get("channels") or {}).items():
        if want(p.split("/", 1)[0]):
            chans.setdefault(p, ch)
    out["layers"] = played + [dict(ly, channels={p: c for p, c in (ly.get("channels") or {}).items() if want(p.split("/", 1)[0])})
                     for ly in own.get("layers") or []]  # fmt: skip
    return out


def scene_dirty_range(before, after) -> tuple[float, float] | None:
    """Frames that can differ between two versions of a scene's animation (the sim cache re-runs from the first)."""
    r = AS.dirty_range(scene_store(before), scene_store(after))
    ranges = [] if r is None else [r]
    old = {c.name: c for c in getattr(before, "characters", []) or []}
    for c in getattr(after, "characters", []) or []:
        b, s = old.get(c.name), float(after.settings.fps) / float(c.fps)
        if b is None:
            continue
        spans, was = getattr(c, "live", None) or [], getattr(b, "live", None) or []
        held = (getattr(c, "contacts", None) or []) != (getattr(b, "contacts", None) or [])
        for x in [*spans, *was]:
            lo, hi = x["start"] * s, x["end"] * s
            # a live span is worked out as a whole: any change inside it, to its feet or to the span itself redoes it
            if held or (x in spans) != (x in was) or any(a <= hi and z >= lo for a, z in ranges[:1]):
                ranges.append((lo, hi))
    return (min(a for a, _ in ranges), max(z for _, z in ranges)) if ranges else None
