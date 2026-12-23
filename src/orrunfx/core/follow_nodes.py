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
              "look_at": ParamSpec("Also where it looks", toggle=True,
                                   help="Fine ground at the spot in the middle of the picture too, as fine as it shows from there"),
              "stretch": ParamSpec("Build in stretches of", "frames", 0, 100000, 0, 500, 1, 0, integer=True,
                                   help="0: the whole shot at once, nothing changes while it plays. For very long moves: only "
                                        "this many frames of the way (and a quarter more on both sides) are held at a time")},
      defaults={"follow": "camera", "path": "", "look_at": True, "stretch": 0},
      timed=lambda p: int(p.get("stretch") or 0) > 0,
      summary="Fine ground along the camera's way")  # fmt: skip
def _follow_camera(ctx, inputs, p):
    """Keeps the finest ground of a Terrain To Field Model under the shot's camera: wire it into Focus. The whole move is
    read ahead, so detail is there before the camera arrives and nothing pops. Cuts are found by themselves."""
    try:
        runs = F.parse(p["path"])
        n = int(p["stretch"])
        if n > 0 and runs:
            runs = F.stretch(runs, float(ctx.frame), n)
    except F.FocusError as e:
        raise GraphError(f"node {ctx.node_id!r}: {e}") from None
    return {"focus": {"kind": "focus", "path": F.dump(runs), "look_at": bool(p["look_at"])}}


def stale(scene) -> dict[str, str]:
    """{Follow Camera node: the path it should hold} for those that differ from the scene's camera."""
    nodes = ((getattr(scene, "graph", None) or {}).get("nodes") or {}).items()
    mine = [(k, n) for k, n in nodes if n.get("type") == KIND and n.get("params", {}).get("follow", "camera") == "camera"]
    if not mine:
        return {}
    way = F.dump(F.camera_way(scene))
    return {k: way for k, n in mine if n["params"].get("path", "") != way} if way else {}
