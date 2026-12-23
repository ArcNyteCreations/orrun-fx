# SPDX-License-Identifier: GPL-3.0-or-later
"""Scene files of other tools as commands: ``describe_file``, ``import_scene`` and ``export_scene``
(docs/INTERCHANGE.md)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

FILE_COMMANDS = ("describe_file", "import_scene", "export_scene")
KINDS = ("auto", "geometry", "field", "camera")


def _err(msg: str):
    from ..core.commands import CommandError

    return CommandError(msg)


def _file(path: Any) -> Path:
    if not isinstance(path, str) or not path.strip() or "\x00" in path:
        raise _err(f"path must be a file path, got {path!r}")
    return Path(os.path.abspath(os.path.expanduser(path.strip())))


def _read(path: Path, fps: float, clip: str | None = None):
    from . import InterchangeError, read

    try:
        return read(path, fps=fps, clip=clip)
    except InterchangeError as e:
        raise _err(str(e)) from None
    except OSError as e:
        raise _err(f"cannot read {path}: {e.strerror or e}") from None


def describe(d) -> dict:
    """What a Doc holds, in plain numbers."""
    from . import model as M

    kinds = {M.Mesh: "mesh", M.MeshFrames: "mesh", M.Points: "points", M.Curves: "curves", M.Camera: "camera",
             M.Skeleton: "skeleton"}
    rows, lo, hi = [], np.full(3, np.inf), np.full(3, -np.inf)
    first = d.at(float(d.frames[0]))
    for i, n in enumerate(d.nodes):
        x = n.data
        row: dict = {"name": n.name, "kind": kinds.get(type(x), "group")}
        if isinstance(x, M.MeshFrames):
            row |= {"faces": len(x.frames[0].counts) if x.frames else 0, "changes_faces": True}
        elif isinstance(x, M.Mesh):
            row |= {"faces": len(x.counts), "points": int(np.shape(x.points)[-2])}
            if x.skin is not None:
                row["skeleton"] = d.nodes[x.skin.skeleton].name
        elif isinstance(x, M.Curves):
            row["curves"] = len(x.counts)
        elif isinstance(x, M.Skeleton):
            row["joints"] = len(x.names)
        elif isinstance(x, M.Camera):
            row["lens_mm"] = round(float(np.atleast_1d(x.focal)[0]), 3)
        if x is None:
            continue
        s = first.nodes[i].data
        if isinstance(s, (M.Mesh, M.Points, M.Curves)) and np.size(s.points):
            p = first.world_points(i)
            lo, hi = np.minimum(lo, p.min(0)), np.maximum(hi, p.max(0))
        rows.append(row)
    return {"start": float(d.frames[0]), "end": float(d.frames[-1]), "fps": d.fps, "moves": d.moves(), "objects": rows,
            "materials": [m.name for m in d.materials],
            "bounds": [lo.tolist(), hi.tolist()] if np.isfinite(lo).all() else None, "notes": list(d.notes)}


class FileCommands:
    """Mixed into Engine."""

    if TYPE_CHECKING:
        scene: Any

        def _checkpoint(self, label: str) -> None: ...
        def _edit(self, label: str, change, verify=None) -> Any: ...
        def field_import(self, path: str, name: str = "", scale: float = 1.0, detail: float = 0.75) -> dict: ...

    def describe_file(self, path: str) -> dict:
        """What a USD, Alembic, glTF or FBX file holds, without bringing it in: its objects (kind, faces, joints, lens),
        materials, frame range, whether anything moves, its size in metres (bounds) and what could not be read
        (notes). Frames are at the scene's fps."""
        return describe(_read(_file(path), float(self.scene.settings.fps)))

    def import_scene(self, path: str, kind: str = "auto", name: str = "", scale: float = 1.0, offset: float = 0.0,
                     camera: bool = True) -> dict:
        """Bring a USD, Alembic, glTF or FBX file in as one undo step. ``kind``: "geometry" makes a File Geometry node
        that moves as the file does (caches, animated characters, sets), "field" makes a Field Import of a still prop to
        model with, "camera" takes only the camera, and "auto" picks geometry for what moves and a field for what
        stands still. ``camera``: also make the file's first camera, with its movement, the render camera. ``scale``:
        on top of the file's units (an Alembic file names none and is read as metres: 0.01 for centimetres).
        ``offset``: frames to move its motion along the timeline. Characters to pose or simulate come in with
        import_body, motion for them with char_rig_import_motion. Returns {node, kind, camera, start, end, notes}."""
        from . import model as M

        p = _file(path)
        if kind not in KINDS:
            raise _err(f"kind must be one of {', '.join(KINDS)}; got {kind!r}")
        if not 1e-6 <= scale <= 1e6:
            raise _err("scale must be from 0.000001 to 1000000")
        d = _read(p, float(self.scene.settings.fps))
        shapes = [n for n in d.nodes if isinstance(n.data, (M.Mesh, M.MeshFrames, M.Points, M.Curves))]
        cams = [i for i, n in enumerate(d.nodes) if isinstance(n.data, M.Camera)]
        if kind == "auto":
            solid = shapes and all(isinstance(n.data, M.Mesh) and n.data.skin is None for n in shapes)
            kind = "camera" if not shapes else "field" if solid and not d.moves() else "geometry"
        if kind == "camera" and not cams:
            raise _err(f"{p.name} holds no camera" + ("" if shapes else ", and nothing else that can come in"))
        if kind != "camera" and not shapes:
            raise _err(f"{p.name} holds no shapes")
        notes = list(d.notes)
        out: dict = {"kind": kind, "node": None, "camera": None, "start": float(d.frames[0]) + offset,
                     "end": float(d.frames[-1]) + offset, "notes": notes}
        nid = name or p.stem.replace(" ", "_").replace(".", "_") or "file"
        if kind == "field":
            if not 1e-4 <= scale <= 1e4:
                raise _err("scale for a field must be from 0.0001 to 10000")
            from . import images

            notes += [line for m in d.materials for line in images.for_web(m.images)[1]]
            out["node"] = self.field_import(str(p), nid, float(scale))["node"]
        elif kind == "geometry":
            def change(g):
                n = g.add_node("file_geometry", g.unique_id(nid, numbered=False),
                               {"path": str(p), "scale": float(scale), "offset": float(offset)})
                g.data["display"] = n
                out["node"] = n

            self._edit(f"import {p.name}", change)
            if any(m.images for m in d.materials):
                notes.append("its textures stay with it for an export but do not show in renders; "
                             "kind \"field\" brings a still object in with them")
            if any(isinstance(n.data, (M.Points, M.Curves)) for n in shapes):
                notes.append("its loose points and curves show in the view but not in renders")
        if cams and (camera or kind == "camera"):
            if out["node"] is None:  # with a node the edit above is already this command's undo step
                self._checkpoint(f"import the camera of {p.name}")
            out["camera"] = d.nodes[cams[0]].name
            self._take_camera(d, cams[0], float(scale), float(offset))
            if len(cams) > 1:
                notes.append("the file has more cameras: " + ", ".join(d.nodes[i].name for i in cams[1:]))
        return out

    def _take_camera(self, d, i: int, scale: float, offset: float) -> None:
        """Node ``i``'s camera as the render camera, keyed on every frame when it moves."""
        from ..core.render_camera import key_camera, of_matrix
        from .model import rigid

        c = d.nodes[i].data
        m = rigid(d.world(i)).reshape(-1, 4, 4).copy()
        m[:, :3, 3] *= scale
        rs = self.scene.render
        # the same width of view at the render's own shape of picture (the settings hold the vertical angle)
        fov = np.atleast_1d(2.0 * np.arctan(0.5 * c.width / np.asarray(c.focal, float) * rs.height / rs.width))
        n = max(len(m), len(fov))
        cams = [of_matrix(m[min(k, len(m) - 1)], float(fov[min(k, len(fov) - 1)])) for k in range(n)]
        key_camera(self.scene, d.frames[:n] + offset, cams)

    def export_scene(self, path: str, start: int | None = None, end: int | None = None, skeletons: str = "auto") -> dict:
        """Write the shot for another tool, by the file's ending: .usd/.usda/.usdc, .abc (Alembic), .gltf/.glb or .fbx.
        In it: every recorded frame of the simulation (or ``start`` to ``end``; without a recording, the frame it is
        on), the displayed node, characters and the render camera. ``skeletons``: "on" writes a character as its mesh
        bound to a moving skeleton, "off" writes its simulated skin frame by frame, "auto" is on for glTF and FBX.
        Metres and Z up, turned to each format's own habit. Changes nothing in the scene.
        Returns {path, start, end, objects, bytes, notes (what the format cannot hold)}."""
        from ..core import progress
        from . import WRITES, InterchangeError, write
        from .gather import gather

        p = _file(path)
        ext = p.suffix.lower()
        if ext not in WRITES:
            raise _err(f"path must end in {', '.join(WRITES)}; got {p.name!r}")
        if skeletons not in ("auto", "on", "off"):
            raise _err("skeletons must be auto, on or off")
        if start is not None and end is not None and end < start:
            raise _err("end must not be before start")
        bones = skeletons == "on" or (skeletons == "auto" and ext in (".gltf", ".glb", ".fbx"))
        try:
            progress.report(0, 3, "reading the recorded frames")
            d = gather(self, start, end, bones and ext != ".abc", progress.report)
            if not any(n.data is not None for n in d.nodes):
                raise _err("nothing to export: the scene is empty")
            p.parent.mkdir(parents=True, exist_ok=True)
            shapes = [n.name for n in d.nodes if n.data is not None]
            notes = write(d, p)
            progress.report(3, 3, "")
        except InterchangeError as e:
            raise _err(str(e)) from None
        except OSError as e:
            raise _err(f"could not write {p}: {e.strerror or e}") from None
        return {"path": str(p), "start": int(d.frames[0]), "end": int(d.frames[-1]),
                "objects": [n for n in shapes if not any(x.startswith(f"{n}: ") and "left out (" in x for x in notes)], "bytes": p.stat().st_size, "notes": notes}


__all__ = ["FILE_COMMANDS", "FileCommands", "describe"]
