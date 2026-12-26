# SPDX-License-Identifier: GPL-3.0-or-later
"""Hair commands of the command API (MCP group ``hair``): add and clear groom strokes, export fibres as USD.

The viewport's Groom brush sends exactly these, so a person and an agent groom the same way, and every
stroke is one undo step. Strokes live on a Groom Strokes node as data (brush, radius, strength, points),
so a groom stays editable and is saved as its recipe.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np

HAIR_COMMANDS = ("groom_stroke", "groom_clear", "export_hair", "export_hair_splats", "bake_hair_hull")


def _err(msg: str):
    from ..core.commands import CommandError

    return CommandError(msg)


class HairCommands:
    """Mixed into Engine (core/commands.py)."""

    scene: Any
    set_node_param: Any
    geometry: Any

    def _strokes_node(self, node: str) -> list:
        g = self.scene.graph
        if node not in g["nodes"]:
            raise _err(f"no node {node!r}")
        if g["nodes"][node]["type"] not in ("groom_strokes", "curves_brush", "feather_paint"):
            raise _err(f"{node!r} is not a Groom Strokes node (or a Curve Brush or Feather Paint)")
        try:
            return list(json.loads(g["nodes"][node]["params"].get("strokes", "[]") or "[]"))
        except ValueError:
            raise _err(f"{node!r} holds strokes that are not valid JSON; clear them with groom_clear") from None

    def groom_stroke(self, node: str, points: list, brush: str | None = None, radius: float | None = None,
                     strength: float | None = None, invert: bool = False) -> dict:
        """Add one stroke to a Groom Strokes node: points [[x, y, z], ...] along the skin (metres, at least 2).
        brush: comb (fibres point along it), part (away from it), length (longer, or shorter with strength
        below 0), density (thins), puff (lifts off the skin), clump (gathers locks; below 0 loosens) or smooth
        (evens out neighbouring fibre shapes); radius (m) and strength default to the node's
        brush settings; invert flips the strength (the viewport's Ctrl: shorten, thin back, unclump). One undo
        step. A Curve Brush node takes strokes too, with its own brushes (hook, pinch, grow, slide, add...), and so does Feather
        Paint: there brush is the name of a feather type, or none to clear feathers away (as invert does)."""
        from .feather_nodes import NAME
        from .nodes import BRUSHES, MAX_STROKE_POINTS, MAX_STROKES

        strokes = self._strokes_node(node)
        curves = self.scene.graph["nodes"][node]["type"] == "curves_brush"
        if curves:
            from ..core.strand_ops import BRUSHES
        params = self.scene.graph["nodes"][node]["params"]
        brush = brush or params.get("brush", "comb")
        if self.scene.graph["nodes"][node]["type"] == "feather_paint":
            if invert:
                brush, invert = "none", False
            if not NAME.match(str(brush)):
                raise _err(f"brush is the name of a feather type, or none; got {brush!r}")
            strength = abs(float(params.get("strength", 1.0) if strength is None else strength))
        elif brush not in BRUSHES:
            raise _err(f"brush must be one of {', '.join(BRUSHES)}; got {brush!r}")
        radius = float(params.get("radius", 0.03) if radius is None else radius)
        strength = float(params.get("strength", 1.0) if strength is None else strength)
        if invert and curves and brush in ("grow", "shrink"):
            brush = "shrink" if brush == "grow" else "grow"
        elif invert:
            strength = -strength
        if not 0.001 <= radius <= 1.0:
            raise _err(f"radius = {radius} is outside its limits [0.001, 1] m")
        if not -1.0 <= strength <= 1.0:
            raise _err(f"strength = {strength} is outside its limits [-1, 1]")
        try:
            P = np.asarray(points, np.float64).reshape(-1, 3)
        except (TypeError, ValueError):
            raise _err("points must be a list of [x, y, z]") from None
        if len(P) < 2 or not np.isfinite(P).all():
            raise _err("a stroke needs at least 2 finite points")
        if len(P) > MAX_STROKE_POINTS:
            raise _err(f"a stroke may have at most {MAX_STROKE_POINTS} points; got {len(P)}")
        if len(strokes) >= MAX_STROKES:
            raise _err(f"{node!r} already has {MAX_STROKES} strokes; clear some first")
        strokes.append({"brush": brush, "radius": round(radius, 5), "strength": round(strength, 4),
                        "points": np.round(P, 5).tolist()})
        self.set_node_param(node, "strokes", json.dumps(strokes, separators=(",", ":")))
        return {"node": node, "strokes": len(strokes), "brush": brush, "points": len(P)}

    def groom_clear(self, node: str) -> dict:
        """Remove every stroke from a Groom Strokes, Curve Brush or Feather Paint node (one undo step)."""
        self._strokes_node(node)
        self.set_node_param(node, "strokes", "[]")
        return {"node": node, "strokes": 0}

    def _fibre_frames(self, node: str, start: int | None, end: int | None) -> list:
        from .strands import Strands

        g = self.scene.graph
        if node not in g["nodes"]:
            raise _err(f"no node {node!r}")
        if (start is None) != (end is None):
            raise _err("give both start and end, or neither")
        frames = [0] if start is None else list(range(int(start), int(end) + 1))
        if not frames:
            raise _err(f"end ({end}) is before start ({start})")
        if len(frames) > 10_000:
            raise _err("at most 10,000 frames per export")
        out = []
        fur = g["nodes"][node]["type"] == "hair_fur"  # fur: make every fibre, not only the shown ones
        for f in frames:
            try:
                st = self._all_fur(node, float(f)) if fur else Strands.from_geometry(self.geometry(node, frame=float(f)))
            except (KeyError, ValueError) as e:
                raise _err(f"node {node!r} does not output fibres ({e})") from None
            if not len(st):
                raise _err(f"node {node!r} has no fibres at frame {f}")
            out.append((float(f), st))
        return out

    def _all_fur(self, node: str, frame: float):
        """Every fibre of a Fur node at a frame (the wire carries only the shown ones)."""
        from ..core.nodegraph import Graph
        from .nodes import _FUR_CACHE, fur_maker
        from .strands import Strands

        graph = self.scene.graph
        src = {e["in"]: e for e in graph["links"] if e["to"] == node}
        if "guides" not in src or "skin" not in src:
            raise _err(f"Fur node {node!r} needs its guides and skin wired")
        self.geometry(node, frame=frame)  # cooks it: checks the inputs and binds the fur
        gd = self.geometry(src["guides"]["from"], output=src["guides"]["out"], frame=frame)
        skin = self.geometry(src["skin"]["from"], output=src["skin"]["out"], frame=frame)
        st = Strands.from_geometry(gd)
        gr = Graph(graph)
        p = {**gr.type_of(node).defaults, **gr.params_at(node, frame, float(self.scene.settings.fps))}
        if node not in _FUR_CACHE:
            raise _err(f"Fur node {node!r} made no fur")
        maker = fur_maker(node, skin, skin.triangles()[0], st, p)
        fr = maker.make(skin.P, st.grid())
        return fr.to_strands(maker.b, st)

    def export_hair_splats(self, node: str, path: str, start: int | None = None, end: int | None = None) -> dict:
        """Deprecated (core/api.py DEPRECATED): Orrastra Render reads hair as strands now, from the USD curves
        export_hair writes, and splats are import/export only. A .usda or .usdc path writes those curves (the
        same as export_hair); a .npz path is refused, since nothing reads hair splats any more."""
        from ..core.commands import _path

        if _path(path).suffix not in (".usda", ".usdc"):
            raise _err("hair splats are retired: Orrastra Render renders hair as strands from USD curves; "
                       "use export_hair(node, path.usda)")
        return self.export_hair(node, path, start, end)

    def export_hair(self, node: str, path: str, start: int | None = None, end: int | None = None) -> dict:
        """Write a node's fibres (Groom Fibres, Fibre Solver...) to USD for Cycles: round fibres as BasisCurves
        with melanin per curve (Principled Hair), feathers and scales as ribbon meshes. path ends in .usda (or
        .usdc with usd-core). A still groom writes one frame; give start and end (frames) to write a simulated
        one as time samples. Render it with orrunfx-blender."""
        from ..core.commands import _path
        from .usd import write_hair_usda

        out = self._fibre_frames(node, start, end)
        p = _path(path)
        if p.suffix not in (".usda", ".usdc"):
            raise _err(f"path must end in .usda or .usdc, got {p.name!r}")
        try:
            return write_hair_usda(p, out, name=node, fps=float(self.scene.settings.fps))
        except ValueError as e:
            raise _err(str(e)) from None
        except OSError as e:
            raise _err(f"could not write {p}: {e.strerror or e}") from None

    def bake_hair_hull(self, object: str, path: str, frames: int = 24, subdiv: int = 3) -> dict:
        """Run the shot from the start for ``frames`` frames and write a Hair Object's volume as a closed mesh
        with one topology and points per frame (.npz: triangles, times, points (frames + 1, V, 3)): the hair
        as an animated collider for a cloth solver that needs its colliders up front (ZOZO's second pass, so a
        hood rests on the hair; docs/HAIR.md H7c-2). The shell is star-shaped about the body's centre."""
        import numpy as np

        from ..core.commands import _path
        from .hull import hair_hull, hull_centre

        names = [h.name for h in self.scene.hair]
        if object not in names:
            raise _err(f"no Hair Object {object!r}; hair objects: {names}")
        p = _path(path)
        if p.suffix != ".npz":
            raise _err(f"path must end in .npz, got {p.name!r}")
        frames = int(frames)
        if not 1 <= frames <= 10_000:
            raise _err("frames must be 1..10,000")
        self.reset()
        sim = self._ensure_sim()
        hair = sim.solvers.get("hair")
        if hair is None or object not in hair.solvers:
            raise _err(f"Hair Object {object!r} is not in a Hair Solver")
        fs = hair.solvers[object]
        fps = float(self.scene.settings.fps)
        recs = [(0.0, hair.points(object))]
        for f in range(frames):
            self.step(1)
            recs.append(((f + 1) / fps, hair.points(object)))
        centre, body_r = hull_centre(fs._P0[:, 0], fs.body)
        tri, out = hair_hull(recs, centre, body_r, subdiv=int(subdiv))
        try:
            from ..scene.scene import atomic_savez

            atomic_savez(p, {"triangles": tri, "times": np.array([t for t, _ in out]),
                             "points": np.stack([x for _, x in out])}, compressed=True)
        except OSError as e:
            raise _err(f"could not write {p}: {e.strerror or e}") from None
        return {"path": str(p), "frames": len(out), "vertices": int(out[0][1].shape[0]), "triangles": len(tri),
                "centre": [float(c) for c in centre]}

