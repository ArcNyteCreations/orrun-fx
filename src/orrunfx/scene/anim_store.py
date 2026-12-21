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
    """A Rig Pose node's keyed channels ({joint: keys}) from its ``channels`` JSON text."""
    try:
        ch = json.loads((node.get("params") or {}).get("channels") or "{}")
    except (TypeError, ValueError):
        return {}
    return {j: c["keys"] for j, c in ch.items() if isinstance(c, dict) and c.get("keys")}


def scene_store(scene, owners: set[str] | None = None) -> dict:
    """The scene's animation as one store (a fresh dict; the scene is not changed)."""
    fps = float(scene.settings.fps)
    out = AS.empty()
    chans = out["channels"]

    def want(o):
        return owners is None or o in owners

    for c in getattr(scene, "characters", []) or []:
        if not want(c.name) or not c.channels:
            continue
        st = {"channels": {f"{c.name}/{p}": ch for p, ch in c.channels.items()}}
        if float(c.fps) != fps:  # channels are frames at the character's own fps: rescale, seconds kept
            st = AS.rescale_fps(st, float(c.fps), fps)
        chans.update(st["channels"])
    g = getattr(scene, "graph", None) or {}
    for nid, n in (g.get("nodes") or {}).items():
        if not want(nid):
            continue
        for chan, keys in (n.get("anim") or {}).items():
            if keys:
                chans[f"{nid}/{chan}"] = keys
        if n.get("type") == "rig_pose":
            for j, keys in rig_channels(n).items():
                chans[f"{nid}/{j}"] = keys
    own = getattr(scene, "anim", None) or {}
    for p, ch in (own.get("channels") or {}).items():
        if want(p.split("/", 1)[0]):
            chans.setdefault(p, ch)
    out["layers"] = [dict(ly, channels={p: c for p, c in (ly.get("channels") or {}).items() if want(p.split("/", 1)[0])})
                     for ly in own.get("layers") or []]  # fmt: skip
    return out


def scene_dirty_range(before, after) -> tuple[float, float] | None:
    """Frames that can differ between two versions of a scene's animation (the sim cache re-runs from the first)."""
    return AS.dirty_range(scene_store(before), scene_store(after))
