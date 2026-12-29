# SPDX-License-Identifier: GPL-3.0-or-later
"""Commands that let an agent see: the scene, a run of frames, before/after and the node graph.

Each returns the image convention ``{"image": path to a PNG, "width", "height", "caption", ...}``; the MCP
server attaches the picture so the agent looks at it, and the caption says in words what is shown (frame,
counts, what changed) for models that read text better than pixels. They draw off-screen, so they work the
same headless and in the app (where ``capture_view`` also grabs the artist's own viewport).
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

VISION_COMMANDS = ("scene_image", "contact_sheet", "compare_images", "graph_image", "capture_view", "dump_ui")


class VisionCommands:
    """Mixed into Engine. Reads only: no command here changes the scene or the undo history."""

    body_hook = None  # set likewise: an import's body, as soon as it has its skeleton (points, triangles)
    frame_hook = None  # set by the app's worker so frames stepped by contact_sheet play in the viewport

    if TYPE_CHECKING:
        scene: Any

    def scene_image(self, view: str = "persp", width: int = 1024, path: str | None = None,
                    labels: bool = True, detail: int = 0, focus: str = "", frame: float | None = None,
                    camera: str = "", paint: bool = False) -> dict:
        """Look at the scene now: a picture of the current frame (simulated state once built), with every object
        named next to it. view: persp, front, side or top. width: pixels on the long edge (at most 1568).
        detail: cells across each field model, 96 to 768 (0: a quick 96, which rounds off bevels and hides thin
        gaps; 400 shows them). focus: the name of a shown model to fill the picture with.
        frame: field models as they are at that frame (default: now); simulated objects stay as they are.
        camera: look through this camera (its node or name) in place of view and focus. paint: every model in its real colour,
        paint layers included (baking them takes a while the first time); no picture here shows lights: render_final does.
        path: where to save the PNG (default: a temp file). Returns {image, width, height, caption, frame}."""
        from ..render import preview
        from . import scene_objects as SO
        from . import validate as V
        from .commands import CommandError

        if frame is not None and (isinstance(frame, bool) or not isinstance(frame, (int, float)) or not math.isfinite(frame)):
            raise CommandError("frame is a number")
        if detail:
            try:
                V.check_int(detail, "detail", 96, 768)
            except ValueError as e:
                raise CommandError(str(e)) from None
        if self.scene.object_names():  # a scene of only field models and brick objects has no simulation
            self._ensure_sim()
        elif not (self.scene.bricks or (self.scene.graph or {}).get("display") or SO.shown(self.scene.graph or {"nodes": {}})):
            raise CommandError("scene is empty: nothing to look at (add objects, or set_node_flag display on a "
                               "field node to see it)")
        return preview.render_scene(self, view=view, width=width, path=path, labels=labels, detail=detail, focus=focus,
                                    frame=frame, camera=camera, paint=paint)

    def contact_sheet(self, frames: int = 24, shots: int = 6, view: str = "persp", width: int = 1536,
                      path: str | None = None) -> dict:
        """Run the simulation forward and see how it moves: steps `frames` frames from the current one and
        returns one picture of `shots` evenly spaced frames in a grid, each labelled with its frame number.
        The simulation is left at the last frame, as after step(frames). Returns {image, ..., frames_shown}."""
        from ..render import preview
        from . import validate as V
        from .commands import CommandError

        try:
            V.check_int(frames, "frames", 1, V.MAX_STEP_FRAMES)
            V.check_int(shots, "shots", 1, 16)
        except ValueError as e:
            raise CommandError(str(e)) from None
        if view not in preview.VIEWS:
            raise CommandError(f"view must be one of {', '.join(preview.VIEWS)}, not {view!r}")
        sim = self._ensure_sim()
        start = sim.frame
        shots = min(shots, frames + 1)
        marks = sorted({start + round(i * frames / max(shots - 1, 1)) for i in range(shots)} if shots > 1
                       else {start + frames})  # fmt: skip
        n = len(marks)
        cols = n if n <= 3 else 2 if n == 4 else 3 if n in (5, 6, 9) else 4
        cell = max(preview.MIN_EDGE, min(width // cols, preview.MAX_EDGE))
        from . import progress

        paths, labels = [], []
        tell = progress.current()
        try:
            while True:
                f = self.sim.frame if self.sim is not None else start
                if f in marks:
                    paths.append(preview.render_scene(self, view=view, width=cell, labels=len(marks) <= 6)["image"])
                    labels.append(f"frame {f}")
                if f >= start + frames:
                    break
                with progress.reporting(None):  # one report per frame of the whole sheet, not per step call
                    self.step(1)
                if tell is not None:
                    tell(f + 1 - start, frames, f"contact sheet: frame {f + 1}")
                if self.frame_hook is not None:
                    self.frame_hook()
            out = preview.tile(paths, labels, cols, width, path, "contact",
                               f"frames {start} to {start + frames}, {view} view: " + ", ".join(labels))
        finally:
            for p in paths:
                try:
                    __import__("os").unlink(p)
                except OSError:
                    pass
        out["frames_shown"] = [int(x.split()[1]) for x in labels]
        out["stats"] = self.get_scene_stats()
        out["health"] = self.sim_health()
        return out

    def compare_images(self, before: str, after: str, width: int = 1536, path: str | None = None,
                       labels: list[str] | None = None) -> dict:
        """Before and after side by side, plus a third panel with every changed pixel lit up in orange. Use it to
        check what an edit did: take scene_image (or any image tool) before and after, then compare their paths.
        Returns {image, ..., changed_fraction} and a caption saying how much changed and where."""
        from ..render import preview
        from .commands import CommandError

        names = tuple(labels or ("before", "after"))
        if len(names) != 2:
            raise CommandError("labels takes two names, for the before and after pictures")
        return preview.compare(before, after, names, width=width, path=path)

    def graph_image(self, width: int = 1536, path: str | None = None, net: str | None = None) -> dict:
        """See the node graph as the node editor draws it: each node with what it does in a sentence, its sockets,
        what came out (counts) and its cook time; wires as thick as what they carry, coupling wires dashed; nodes
        with problems outlined in red with the reason on the node and in the caption. A graph with subnets shows
        one level: the top, or subnet ``net`` (each subnet in it as one node)."""
        from ..render import preview
        from . import nets as N

        graph = getattr(self, "scene").graph or {}  # Engine's (this is its mixin)  # noqa: B009
        if net is not None and net not in N.nets(graph):
            from .commands import CommandError

            raise CommandError(f"no subnet {net!r}; subnets are {sorted(N.nets(graph))}")

        g = self.describe_graph()
        status = self.graph_status()
        g = {**g, "warnings": list(g.get("warnings", [])) + list(status.get("warnings", []) if isinstance(status, dict)
                                                                 else []),
             "errors": list(status.get("errors", [])) if isinstance(status, dict) else []}  # fmt: skip
        try:
            status = getattr(self, "node_status")()["nodes"]  # Engine's (this is its mixin)  # noqa: B009
        except Exception:  # noqa: BLE001 - the picture still shows the graph without counts
            status = {}
        if N.nets(graph):
            level = N.view(g, graph, net, status)
            g = {**g, "nodes": level["nodes"], "edges": level["edges"]}
            status = {**status, **{n["id"]: n["status"] for n in level["nodes"] if n.get("status")}}
        return preview.render_graph(g, width=width, path=path, status=status)

    def capture_view(self, width: int = 1024, path: str | None = None) -> dict:
        """See exactly what the artist sees: their viewport, from their camera, at the frame on their timeline.
        In the app this grabs the real viewport; with no app open it falls back to scene_image (persp view) and
        says so in the caption."""
        out: dict[str, Any] = self.scene_image(width=width, path=path)
        out["caption"] = "no app open, drawn off-screen: " + out["caption"]
        out["source"] = "offscreen"
        return out

    def dump_ui(self, max_lines: int = 400, at: bool = False) -> dict:
        """Read the app's screen as text, far cheaper than a picture: every visible panel, button (with
        on/disabled/FOCUS), label, field, choice, slider and tab, plus any open menu or dialog and the focused
        widget. Use it every step; take capture_view only when the look itself matters. Needs the running app
        (live link); with no app open it says so. Returns {text, widgets, truncated, source}."""
        return {"text": "no app open: dump_ui reads the running app's screen (start the app and its live link)",
                "widgets": 0, "truncated": False, "source": "offscreen"}
