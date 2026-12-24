# SPDX-License-Identifier: GPL-3.0-or-later
"""Follow Camera: keeps the fine ground of a terrain under the shot's camera (docs/TERRAIN.md).

The node's Path holds the camera's way as text. ``refresh`` writes it whenever the scene's render camera changed (the
engine calls it after every command), so the node cooks from its own settings alone: the same scene file gives the
same ground anywhere, and nothing is rebuilt while the camera stands still."""

from __future__ import annotations

from ..terrain import focus as F
from .nodegraph import GraphError, Socket, node
from .params import ParamSpec

FOCUS_IN = Socket("focus", "terrain_focus")
FOCUS_OUT = Socket("focus", "terrain_focus")
KIND = "follow_camera"


@node(KIND, "Follow Camera", "terrain", "terrain", outputs=[FOCUS_OUT],
      params={"follow": ParamSpec("Follow", choices=("camera", "points"),
                                  help="camera: the shot's camera, kept up to date by itself; points: the Path you type"),
              "path": ParamSpec("Path", text=True, max_len=4_000_000,
                                help="Filled in from the camera. With Follow at points: 'x y; x y; ...' in metres, | between separate paths"),
              "until": ParamSpec("Last frame", "frames", 0, 1_000_000, 0, 1000, 1, 0, integer=True,
                                 help=f"How far ahead the camera is read. 0: to its last key or cut, or {F.LONG} frames for a "
                                      "camera that moves by itself (an orbit, a rig)"),
              "look_at": ParamSpec("Also where it looks", toggle=True,
                                   help="Fine ground at the spot in the middle of the picture too, as fine as it shows from there"),
              "live": ParamSpec("Also where you fly", toggle=True,
                                help="In the app: a second after you stop moving the view, the ground there is built fine too"),
              "spot": ParamSpec("View spot", text=True, max_len=1000, help="Where the view last stopped; filled in by the app"),
              "stretch": ParamSpec("Build in stretches of", "frames", 0, 100000, 0, 500, 1, 0, integer=True,
                                   help="0: the whole shot at once, nothing changes while it plays. For very long moves: only "
                                        "this many frames of the way (and some more on both sides) are held at a time"),
              "ahead": ParamSpec("Overlap", "m", 0.0, 1e4, 5.0, 200.0, 1.0, 0, help="With stretches: at least this much of "
                                 "the way before and behind is built too, so the ground changes only this far from the camera")},
      defaults={"follow": "camera", "path": "", "until": 0, "look_at": True, "live": False, "spot": "", "stretch": 0, "ahead": 60.0},
      timed=lambda p: int(p.get("stretch") or 0) > 0,
      summary="Fine ground along the camera's way")  # fmt: skip
def _follow_camera(ctx, inputs, p):
    """Keeps the finest ground of a Terrain To Field Model under the shot's camera: wire it into Focus. The whole move is
    read ahead, so detail is there before the camera arrives and nothing pops. Cuts are found by themselves."""
    try:
        runs = F.parse(p["path"])
        n = int(p["stretch"])
        if n > 0 and runs:
            runs = F.stretch(runs, float(ctx.frame), n, float(p["ahead"]))
        if p["live"]:
            runs = [*runs, *F.parse(p["spot"])]
    except F.FocusError as e:
        raise GraphError(f"node {ctx.node_id!r}: {e}") from None
    return {"focus": {"kind": "focus", "path": F.dump(runs), "look_at": bool(p["look_at"])}}


def stale(scene) -> dict[str, str]:
    """{Follow Camera node: the path it should hold} for those that differ from the scene's camera."""
    nodes = ((getattr(scene, "graph", None) or {}).get("nodes") or {}).items()
    mine = [(k, n) for k, n in nodes if n.get("type") == KIND and n.get("params", {}).get("follow", "camera") == "camera"]
    if not mine:
        return {}
    ways: dict[int, str] = {}
    for _k, n in mine:
        until = int(n["params"].get("until") or 0)
        if until not in ways:
            try:
                ways[until] = F.dump(F.camera_way(scene, until))
            except GraphError:  # the camera's nodes can't work right now: the ground stays where it was
                ways[until] = ""
    want = {k: ways[int(n["params"].get("until") or 0)] for k, n in mine}
    return {k: want[k] for k, n in mine if want[k] and n["params"].get("path", "") != want[k]}


def live(scene) -> dict[str, str]:
    """{Follow Camera node that keeps up with the app's view: the spot it holds}."""
    nodes = ((getattr(scene, "graph", None) or {}).get("nodes") or {}).items()
    return {k: n["params"].get("spot", "") for k, n in nodes if n.get("type") == KIND and n.get("params", {}).get("live")}


def spot(eye, target, fov: float) -> str:
    """The View spot of a view, rounded to centimetres so that a still one stays the same."""
    d = [float(b) - float(a) for a, b in zip(eye, target, strict=True)]
    n = max(sum(v * v for v in d) ** 0.5, 1e-9)
    return " ".join(f"{v:.6g}" for v in (0, *(round(float(v), 2) for v in eye), *(round(v / n, 3) for v in d), round(float(fov), 1)))
