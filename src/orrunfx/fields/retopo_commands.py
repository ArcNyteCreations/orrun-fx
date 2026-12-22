# SPDX-License-Identifier: GPL-3.0-or-later
"""Retopo mode and UV bench commands: draw quads on a field, mark UV seams, check the packing. docs/UV_RETOPO.md."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import json

RETOPO_COMMANDS = ("retopo_new", "retopo_edit", "retopo_export", "uv_seam_add", "uv_seams_clear", "uv_report")
RETOPO_READS = ("retopo_export", "uv_report")
RETOPO_OPS = ("quad", "extend", "move", "delete", "relax", "merge", "mirror", "radial", "clear")


def _err(msg: str):
    from ..core.commands import CommandError

    return CommandError(msg)


class RetopoCommands:
    if TYPE_CHECKING:
        scene: Any

        def field(self, node: str, frame: float = 0.0, graph: dict | None = None) -> Any: ...
        def geometry(self, node: str, frame: float = 0.0) -> Any: ...
        def _edit(self, label: str, change: Callable) -> Any: ...
        def _set_paint_stack(self, *a: Any, **k: Any) -> Any: ...

    def _input_of(self, node: str, socket: str) -> str | None:
        for ln in self.scene.graph.get("links", []):
            if ln["to"] == node and ln["in"] == socket:
                return ln["from"]
        return None

    def _typed(self, node: str, kind: str) -> dict:
        n = self.scene.graph["nodes"].get(node)
        if n is None or n["type"] != kind:
            raise _err(f"{node!r} is not a {kind.replace('_', ' ').title()} node")
        return n

    def retopo_new(self, source: str, name: str = "retopo", show: bool = True) -> dict:
        """Add a Field Retopo node on field node ``source`` to draw quads on; ``show`` shows the cage in the viewport
        (Retopo mode keeps the field shown and draws the cage over it). One undo step."""
        if self.field(source) is None:
            raise _err(f"{source!r} gives no field")
        out: dict = {}

        def change(g):
            nid = g.add_node("field_retopo", g.unique_id(name, numbered=False), {})
            g.connect(source, "field", nid, "field")
            if show:
                g.set_flag(nid, "display", True)
            out["node"] = nid

        self._edit(f"new retopo on {source}", change)
        return out

    def retopo_edit(self, node: str, op: str, points: list | None = None, edge: list | None = None,
                    index: int = -1, co: list | None = None, faces: list | None = None, iters: int = 5,
                    distance: float = 0.0, axis: str = "none", snap: float = 0.0,
                    count: int = 1) -> dict:
        """One Retopo mode edit of a Field Retopo (one undo step; points are put on the surface). ``op``: quad (a
        face through 3 or 4 ``points``, reusing vertices within ``snap`` m), extend (pull ``edge`` [i, j] out to the
        two ``points``), move (vertex ``index`` to ``co``), delete (``faces``), relax (``iters`` passes), merge
        (weld vertices closer than ``distance``), mirror (``axis`` none, x, y or z), radial (``count``
        copies round ``axis`` x, y or z through the origin, 1: off), clear."""
        from ..core.retopo_nodes import cage_of
        from ..unified import retopo as RT

        if op not in RETOPO_OPS:
            raise _err(f"op must be one of {', '.join(RETOPO_OPS)}")
        n = self._typed(node, "field_retopo")
        prm = dict(n.get("params", {}))
        cage = cage_of(node, prm.get("cage", ""))
        src = self._input_of(node, "field")
        f = self.field(src) if src else None
        sets: dict = {}
        try:
            if op == "quad":
                cage = RT.quad(cage, points or [], f, float(snap))
            elif op == "extend":
                if not edge or len(edge) != 2:
                    raise _err("extend needs edge [i, j] and two points")
                cage = RT.extend(cage, edge, points or [], f)
            elif op == "move":
                if not 0 <= int(index) < len(cage["verts"]) or co is None:
                    raise _err("move needs a vertex index and co [x, y, z]")
                cage = RT.move(cage, index, co, f)
            elif op == "delete":
                cage = RT.delete(cage, faces or [])
            elif op == "relax":
                cage = RT.relax(cage, f, int(iters))
            elif op == "merge":
                cage = RT.merge(cage, float(distance))
            elif op == "mirror":
                if axis not in ("none", "x", "y", "z"):
                    raise _err("axis must be none, x, y or z")
                sets["mirror"] = axis
            elif op == "radial":
                if axis not in ("x", "y", "z") or not 1 <= int(count) <= 64:
                    raise _err("radial needs axis x, y or z and a count of 1 to 64")
                sets.update(radial=int(count), radial_axis=axis)
            else:
                cage = RT.empty()
            RT.check(cage)
        except (ValueError, IndexError) as e:
            raise _err(str(e)) from None
        text = json.dumps(cage, separators=(",", ":"))

        def change(g):
            g.set_param(node, "cage", text)
            for k, v in sets.items():
                g.set_param(node, k, v)

        self._edit(f"Retopo: {op}", change)
        return {"node": node, "verts": len(cage["verts"]), "faces": len(cage["faces"]), **sets}

    def retopo_export(self, node: str, path: str) -> dict:
        """Write a Field Retopo's cage (mirror included, on the surface) as OBJ (quads kept) or glTF (``.gltf``,
        triangles)."""
        from ..core.retopo_nodes import cage_of
        from ..unified import retopo as RT

        n = self._typed(node, "field_retopo")
        prm = dict(n.get("params", {}))
        src = self._input_of(node, "field")
        f = self.field(src) if src else None
        tol = 1e-4
        if f is not None:
            lo, hi = f.bounds()
            tol *= float(max(b - a for a, b in zip(lo, hi, strict=True)))
        V, F = RT.build(cage_of(node, prm.get("cage", "")), f, prm.get("mirror", "none"), tol,
                        int(prm.get("radial", 1)), prm.get("radial_axis", "z"))  # fmt: skip
        if not F:
            raise _err("the cage has no faces yet")
        low = str(path).lower()
        if low.endswith(".obj"):
            out = RT.write_obj(path, V, F)
        elif low.endswith(".gltf"):
            out = RT.write_gltf(path, V, F)
        else:
            raise _err("path must end in .obj or .gltf")
        return {"path": str(out), "verts": len(V), "faces": len(F)}

    # -- UV seams -------------------------------------------------------------------------------------------------
    def uv_seam_add(self, node: str, points: list) -> dict:
        """Mark a UV seam on a Field Quad Remesh's surface: a line through ``points`` ([[x, y, z], ...], two or
        more) that the unwrap cuts along. One undo step."""
        n = self._typed(node, "field_quad_remesh")
        if not points or len(points) < 2:
            raise _err("a seam needs two or more points")
        text = str(n.get("params", {}).get("seams", "") or "")
        lines = json.loads(text) if text.strip() else []
        lines.append([[float(v) for v in p] for p in points])
        new = json.dumps(lines, separators=(",", ":"))
        self._edit(f"UV seam on {node}", lambda g: g.set_param(node, "seams", new))
        return {"node": node, "seams": len(lines)}

    def uv_seams_clear(self, node: str) -> dict:
        """Remove every seam you marked on a Field Quad Remesh (the sharp-edge seams stay). One undo step."""
        self._typed(node, "field_quad_remesh")
        self._edit(f"clear UV seams on {node}", lambda g: g.set_param(node, "seams", ""))
        return {"node": node, "seams": 0}

    def uv_report(self, node: str, res: int = 512) -> dict:
        """How good a Field Quad Remesh's UVs are: share of the area within the stretch limit, chart count, fill
        of the unit square, and the overlap (share of texels two charts both cover; must be 0)."""
        from ..unified import uv as UV

        self._typed(node, "field_quad_remesh")
        g = self.geometry(node)
        qm = UV.from_geometry(g) if g is not None else None
        if qm is None:
            raise _err("no UVs: turn UVs on in the Field Quad Remesh")
        return UV.report(qm, int(res))
