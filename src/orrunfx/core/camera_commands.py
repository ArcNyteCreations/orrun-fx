# SPDX-License-Identifier: GPL-3.0-or-later
"""Camera commands (docs/CAMERAS.md): the scene's cameras, ready shots, which one is in use, cuts, focus, what the view through
a camera shows, and rendering takes. A camera is a chain of ordinary nodes ending in a Camera node, so every setting is also a
node setting. Each change is one undo step and never touches the simulation."""

from __future__ import annotations

import math
import re
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from . import view_options as VO

CAMERA_COMMANDS = ("list_cameras", "list_shots", "create_camera", "use_camera", "aim_camera", "focus_camera", "direct_camera", "cut_to_camera",
                   "get_view_settings", "set_view_settings", "render_takes")  # fmt: skip
CAMERA_READS = ("list_cameras", "list_shots", "get_view_settings", "render_takes")
_AXES = ("x", "y", "z")


def chain_of(graph: dict, camera: str) -> list[str]:
    """The nodes a Camera node hangs on, from Camera Body to it, along the camera wire."""
    up = {e["to"]: e["from"] for e in graph.get("links", ()) if e["in"] == "camera"}
    out = [camera]
    while (k := up.get(out[-1])) is not None and k not in out:
        out.append(k)
    return out[::-1]


def of_type(graph: dict, camera: str, kind: str) -> str | None:
    return next((k for k in chain_of(graph, camera) if graph["nodes"][k]["type"] == kind), None)


def put(g, node: str, param: str, value, frame: float | None) -> None:
    """Set a node's setting, or key it at ``frame`` where it already moves."""
    anim = g.nodes[node].get("anim") or {}
    parts = [f"{param}.{a}" for a in _AXES] if isinstance(value, (list, tuple)) else [param]
    if frame is not None and any(p in anim for p in parts):
        for p, v in zip(parts, value if isinstance(value, (list, tuple)) else [value], strict=True):
            g.set_keyframe(node, p, float(frame), float(v))
        return
    g.set_param(node, param, [float(v) for v in value] if isinstance(value, (list, tuple)) else value)


class CameraCommands:
    """Mixed into Engine (core/commands.py)."""

    if TYPE_CHECKING:
        scene: Any
        _edit: Any
        _checkpoint: Any
        _render_shot: Any
        shape_boxes: Any

    def _camera(self, camera: str) -> str:
        from ..camera.solve import cameras
        from .commands import CommandError

        found = cameras(self.scene)
        use = camera if camera in found else next((k for k, p in found.items() if p.get("name") == camera), None)
        if use is None:
            raise CommandError(f"no camera {camera!r}; cameras are {[p.get('name') or k for k, p in found.items()] or 'none yet (create_camera)'}")
        return use

    def list_cameras(self, frame: float = 0.0) -> dict:
        """The scene's cameras: {in_use, cuts, cameras: [{camera, name, take, size, nodes, at}]}. ``at`` is where it is at ``frame``
        {eye, target, up, fov (vertical degrees), lens, size}; in_use is the camera renders look through at that frame ("" = the
        render settings' own camera or the viewport's view). cuts are the frames where a marker named after a camera cuts to it."""
        from ..camera.solve import cameras
        from .nodegraph import GraphError
        from .render_camera import camera_at, camera_of, cut_frames

        out = []
        for k, p in cameras(self.scene).items():
            row = {"camera": k, "name": p.get("name", ""), "take": bool(p.get("take", True)), "size": [p.get("width", 0), p.get("height", 0)],
                   "nodes": chain_of(self.scene.graph, k)}
            try:
                row["at"] = camera_at(self.scene, float(frame), k, getattr(self, "motion", None))
            except GraphError as e:
                row["error"] = str(e)
            out.append(row)
        return {"in_use": camera_of(self.scene, float(frame)), "cuts": cut_frames(self.scene), "cameras": out}

    def list_shots(self) -> dict:
        """The ready shots create_camera can place: {name: {label, help, nodes}}."""
        from ..camera.shots import SHOTS

        return {k: {"label": s.label, "help": s.help, "nodes": ["camera_body", "camera_lens", *(t for t, _ in s.chain if t != "camera_lens"), "camera_output"]}
                for k, s in SHOTS.items()}

    def create_camera(self, name: str = "Camera", shot: str = "plain", subject: str = "", eye: list | None = None, target: list | None = None,
                      fov: float | None = None, use: bool = True) -> dict:
        """Add a camera as a chain of nodes (one undo step) and, with ``use``, look through it. ``shot`` is a ready shot
        (list_shots) placed round ``subject`` (an object's name; "" = everything in the scene). ``eye`` and ``target`` [m] put it
        exactly there instead, ``fov`` (vertical degrees) sets the lens. Returns {camera, name, nodes: {type: node}}."""
        from ..camera import optics as O
        from ..camera import shots as SH
        from ..scene.scene_map import proxies
        from . import validate as V
        from .commands import CommandError, _check

        _check(V.check_choice, shot, tuple(SH.SHOTS), "shot")
        rs = self.scene.render
        boxes = {p.name: (np.asarray(p.corners, float).min(0), np.asarray(p.corners, float).max(0)) for p in proxies(self.scene)}
        if not subject:
            boxes |= self.shape_boxes()
        if subject and subject.partition("/")[0] not in self.scene.object_names():
            raise CommandError(f"no object {subject!r}; objects are {self.scene.object_names()}")
        if subject and (b := boxes.get(subject.partition("/")[0])) is not None:
            lo, hi = b
        elif boxes:
            lo, hi = np.min([b[0] for b in boxes.values()], 0), np.max([b[1] for b in boxes.values()], 0)
        else:
            lo, hi = np.array([-0.5, -0.5, 0.0]), np.array([0.5, 0.5, 1.0])
        stages, size = SH.build(shot, subject, 0.5 * (lo + hi), hi - lo, rs.width / rs.height)
        body, lens = stages[0][1], stages[1][1]
        for k, v in (("position", eye), ("target", target)):
            if v is not None:
                if not isinstance(v, (list, tuple)) or len(v) != 3:
                    raise CommandError(f"{'eye' if k == 'position' else k} is [x, y, z]")
                for x in v:
                    _check(V.check_number, x, k, -1e6, 1e6)
                body[k] = [float(x) for x in v]
        if math.dist(body["position"], body["target"]) < 1e-6:
            raise CommandError("the camera's eye and target must be different points")
        if fov is not None:
            _check(V.check_number, fov, "fov", 1.0, 170.0)
            aspect = size[0] / size[1] if size[0] else rs.width / rs.height
            lens["focal"] = round(O.focal_for({k: v for k, v in {**body, **lens}.items() if k in O.PLAIN}, aspect, float(fov)), 3)
        from ..camera.solve import cameras

        taken = {p.get("name") for p in cameras(self.scene).values()}
        base, i = name.strip() or "Camera", 2
        name = base
        while name in taken:
            name, i = f"{base} {i}", i + 1
        made: dict[str, str] = {}
        slug = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_") or "camera"

        def change(g) -> None:
            y = max((n["pos"][1] for n in g.nodes.values()), default=-160.0) + 160.0
            last = None
            for j, (kind, p) in enumerate([*stages, ("camera_output", {"name": name, "width": size[0], "height": size[1]})]):
                stem = slug if kind == "camera_output" else f"{slug}_{kind.removeprefix('camera_')}"
                node = g.add_node(kind, g.unique_id(stem), p, [260.0 * j, y])
                made[kind] = node
                if last is not None:
                    g.connect(last, "camera", node, "camera")
                last = node

        self._edit(f"add camera {name}", change)
        if use:  # part of the same undo step
            self.scene.render = replace(self.scene.render, active_camera=made["camera_output"])
        return {"camera": made["camera_output"], "name": name, "nodes": made}

    def use_camera(self, camera: str = "") -> dict:
        """Look through a camera (its node or its name) for renders, exports and the view; "" goes back to the render settings'
        own camera or the viewport's view. Returns {in_use}."""
        use = self._camera(camera) if camera else ""
        if use != self.scene.render.active_camera:
            self._checkpoint(f"use camera {camera}" if camera else "use the view as the camera")
            self.scene.render = replace(self.scene.render, active_camera=use)
        return {"in_use": use}

    def aim_camera(self, camera: str, eye: list | None = None, target: list | None = None, fov: float | None = None, roll: float | None = None,
                   frame: float | None = None) -> dict:
        """Move a camera's body to ``eye``, point it at ``target`` [m], set its lens to ``fov`` (vertical degrees) or lean it by
        ``roll`` degrees: what is left out stays. Where a setting already has keys, a key at ``frame`` is set instead. Rig,
        operator and shake still play on top. Returns where the camera is then."""
        from ..camera import optics as O
        from . import validate as V
        from .commands import CommandError, _check
        from .render_camera import camera_at

        cam = self._camera(camera)
        graph = self.scene.graph
        body, lens = of_type(graph, cam, "camera_body"), of_type(graph, cam, "camera_lens")
        if body is None:
            raise CommandError(f"camera {camera!r} has no Camera Body to move")
        for k, v in (("eye", eye), ("target", target)):
            if v is not None:
                if not isinstance(v, (list, tuple)) or len(v) != 3:
                    raise CommandError(f"{k} is [x, y, z]")
                for x in v:
                    _check(V.check_number, x, k, -1e6, 1e6)
        if fov is not None:
            _check(V.check_number, fov, "fov", 1.0, 170.0)
        rs = self.scene.render
        out = graph["nodes"][cam]["params"]
        aspect = (out["width"] / out["height"]) if out.get("width") and out.get("height") else rs.width / rs.height

        def change(g) -> None:
            if eye is not None:
                put(g, body, "position", eye, frame)
            if target is not None:
                g.set_param(body, "aim", "at a point")
                put(g, body, "target", target, frame)
            if roll is not None:
                put(g, body, "roll", float(roll), frame)
            if fov is not None:
                node = lens
                if node is None:  # a body wired straight on: a lens goes in after it
                    link = next(e for e in g.links if e["from"] == body)
                    node = g.add_node("camera_lens", g.unique_id(f"{cam}_lens"))
                    to = link["to"]
                    g.connect(body, "camera", node, "camera")
                    g.connect(node, "camera", to, "camera")
                p = {**g.params_at(body, frame or 0.0, self.scene.settings.fps), **g.params_at(node, frame or 0.0, self.scene.settings.fps)}
                g.set_param(node, "lens_unit", "millimetres")
                put(g, node, "focal", round(O.focal_for({k: v for k, v in p.items() if k in O.PLAIN}, aspect, float(fov)), 3), frame)

        self._edit(f"aim {graph['nodes'][cam]['params'].get('name') or cam}", change)
        return {"camera": cam, "at": camera_at(self.scene, float(frame or 0.0), cam, getattr(self, "motion", None))}

    def focus_camera(self, camera: str, on: Any, fstop: float | None = None, frame: float | None = None, pull_from: float | None = None,
                     pull_over: float = 18.0) -> dict:
        """What a camera is sharp on: ``on`` is a point [x, y, z], a distance [m], an object's name or name/joint ("hero/head").
        A Focus node is added when the camera has none. ``fstop`` sets how fast the rest blurs. With ``pull_from`` (a frame) the
        focus goes over to ``on`` from what it is on now, over ``pull_over`` frames. Returns the Focus node's settings."""
        from . import validate as V
        from .commands import CommandError, _check

        cam = self._camera(camera)
        if isinstance(on, str):
            if on.partition("/")[0] not in self.scene.object_names():
                raise CommandError(f"no object {on!r} to focus on; objects are {self.scene.object_names()}")
            kind, value = "object", on
        elif isinstance(on, (list, tuple)) and len(on) == 3:
            for x in on:
                _check(V.check_number, x, "on", -1e6, 1e6)
            kind, value = "point", [float(x) for x in on]
        elif isinstance(on, (int, float)) and not isinstance(on, bool) and on > 0.0:
            kind, value = "distance", float(on)
        else:
            raise CommandError("on is a point [x, y, z], a distance above 0 or an object's name")
        if fstop is not None:
            _check(V.check_number, fstop, "fstop", 0.0, 256.0)
        made = {}

        def change(g) -> None:
            node = of_type(g.data, cam, "camera_focus")
            if node is None:
                after = of_type(g.data, cam, "camera_lens") or of_type(g.data, cam, "camera_body")
                link = next(e for e in g.links if e["from"] == after and e["in"] == "camera" and e["to"] in chain_of(g.data, cam))
                node, to = g.add_node("camera_focus", g.unique_id(f"{cam}_focus")), link["to"]
                g.connect(after, "camera", node, "camera")
                g.connect(node, "camera", to, "camera")
            pull, now = pull_from is not None, g.nodes[node]["params"]
            if pull and now.get("pull"):  # it is on what the last pull went to
                for a, b in (("on", "to_on"), ("object", "to_object"), ("point", "to_point"), ("focus", "to_distance")):
                    g.set_param(node, a, now[b])
            elif not pull:
                g.set_param(node, "pull", False)
            g.set_param(node, "to_on" if pull else "on", kind)
            where = {"object": "to_object", "point": "to_point", "distance": "to_distance"}[kind] if pull else {"object": "object", "point": "point", "distance": "focus"}[kind]
            put(g, node, where, value, None if pull or isinstance(value, str) else frame)
            if pull_from is not None:
                g.set_param(node, "pull", True)
                g.set_param(node, "start", float(pull_from))
                g.set_param(node, "length", float(pull_over))
            if fstop is not None:
                put(g, node, "fstop", float(fstop), frame)
            made["node"] = node

        self._edit(f"focus {cam}", change)
        return {"node": made["node"], **self.scene.graph["nodes"][made["node"]]["params"]}

    def direct_camera(self, camera: str, shot: list) -> dict:
        """Tell a camera what to do, as a director would: ``shot`` is a list of steps, each a camera node's settings with ``do``
        naming it: {"do": "move", "move": "push in", "amount": 2, "start": 0, "length": 72}, {"do": "rig", "rig": "steadicam",
        "follow": "hero"}, {"do": "operator", "follow": "hero"}, {"do": "shake", "shake": "walking"}, {"do": "impact"}, {"do": "focus",
        "on": "object", "object": "hero"}, {"do": "lens", "focal": 85}, {"do": "body", ...} or {"do": "stereo", ...}. Each step adds its
        node before the Camera node; body, lens, focus, rig, operator, impact and stereo change the one that is there already.
        describe_node_types lists each node's settings. One undo step. Returns {camera, nodes} in the order they work."""
        from .commands import CommandError
        from .nodegraph import NODE_TYPES

        cam = self._camera(camera)
        if not isinstance(shot, list) or not shot or not all(isinstance(s, dict) and isinstance(s.get("do"), str) for s in shot):
            raise CommandError('shot is a list of steps like {"do": "move", "move": "push in"}')
        for s in shot:
            if f"camera_{s['do']}" not in NODE_TYPES or s["do"] == "output":
                raise CommandError(f"a camera can't {s['do']!r}; it can body, lens, focus, rig, operator, move, shake, impact or stereo")

        def change(g) -> None:
            for s in shot:
                kind = f"camera_{s['do']}"
                p = {k: v for k, v in s.items() if k != "do"}
                there = of_type(g.data, cam, kind) if s["do"] not in ("move", "shake") else None
                if there is not None:
                    for k, v in p.items():
                        g.set_param(there, k, v)
                    continue
                last = chain_of(g.data, cam)[-2]
                x, y = g.nodes[cam]["pos"]
                node = g.add_node(kind, g.unique_id(f"{cam}_{s['do']}"), p, [x, y])
                g.edit_node(cam)["pos"] = [x + 260.0, y]
                g.connect(last, "camera", node, "camera")
                g.connect(node, "camera", cam, "camera")

        self._edit(f"settings of {cam}", change)
        return {"camera": cam, "nodes": chain_of(self.scene.graph, cam)}

    def cut_to_camera(self, camera: str, frame: int) -> dict:
        """Cut to a camera at a frame: a marker with its name. Before the first cut the camera in use (use_camera) counts.
        Remove a cut with remove_marker. Returns {cuts}."""
        from . import validate as V
        from .commands import _check
        from .render_camera import cut_frames

        cam = self._camera(camera)
        name = own_names(self.scene)[cam]
        _check(V.check_int, frame, "frame", 0, 10**9)
        self._checkpoint(f"cut to {name} at {frame}")
        kept = [m for m in self.scene.markers if m["frame"] != frame]
        self.scene.markers = sorted([*kept, {"frame": frame, "name": name, "note": ""}], key=lambda m: m["frame"])
        if not self.scene.render.active_camera:
            self.scene.render = replace(self.scene.render, active_camera=cam)
        return {"cuts": cut_frames(self.scene)}

    # -- the view through a camera ------------------------------------------------------------------------------------
    def get_view_settings(self) -> dict:
        """What the view through a camera shows (docs/CAMERAS.md "The view"): shaded surround, guides, safe areas, an action crop,
        the sensor, focus highlight, camera bodies, a background picture and the cameras beside the view. Never changes a render."""
        return VO.of(self.scene)

    def set_view_settings(self, settings: dict) -> dict:
        """Change any of get_view_settings, e.g. {"thirds": true, "crop": "2.39", "sharp": "highlight"} (one undo step)."""
        from .commands import CommandError

        if not isinstance(settings, dict):
            raise CommandError("settings is a dict of view settings")
        new = {**self.scene.render.viewing, **settings}
        try:
            VO.check(new)
        except ValueError as e:
            raise CommandError(str(e)) from None
        new = VO.slim(new)
        if new != self.scene.render.viewing:
            self._checkpoint("view settings")
            self.scene.render = replace(self.scene.render, viewing=new)
        return self.get_view_settings()

    # -- takes ----------------------------------------------------------------------------------------------------------
    def render_takes(self, frames: str = "", cameras: list | None = None, spp: int = 0) -> dict:
        """Render the shot once through each camera, from one simulation: every camera with Include in Render All Cameras on, or those in
        ``cameras``. Files take the output's name with the camera's added, so shot_####.exr gives shot_Wide_0001.exr. ``frames`` as in
        render_final. Returns {takes: {name: render_final's answer}}."""
        from ..camera.solve import cameras as known
        from .commands import CommandError

        found = known(self.scene)
        use = [self._camera(c) for c in cameras] if cameras else [k for k, p in found.items() if p.get("take", True)]
        if not use:
            raise CommandError("no camera is set to render as its own take")
        names = own_names(self.scene)
        got = self._render_shot(frames, spp, 0, 0, [(k, take_output(self.scene.render.output, names[k])) for k in use])
        return {"takes": {names[k]: r for k, r in zip(use, got, strict=True)}}


def own_names(scene) -> dict[str, str]:
    """Camera node -> a name no other camera has, in a file's name either: its own, or its node's when that is taken."""
    from ..camera.solve import cameras

    known = cameras(scene)
    plain = {k: re.sub(r"[^\w-]+", "_", p.get("name") or k).strip("_").lower() for k, p in known.items()}
    count = list(plain.values())
    ids = {k.lower() for k in known}
    return {k: (p.get("name") or k) if count.count(plain[k]) == 1 and plain[k] not in ids - {k.lower()} else k for k, p in known.items()}


def take_output(output: str, name: str) -> str:
    """The output pattern of one camera's take: its name before the frame number."""
    p = Path(output)
    safe = re.sub(r"[^\w-]+", "_", name).strip("_") or "camera"
    stem = p.stem
    i = stem.find("#")
    head, tail = (stem, "") if i < 0 else (stem[:i], stem[i:])
    return str(p.with_name(f"{head.rstrip('_-. ')}_{safe}{'_' + tail if tail else ''}{p.suffix}")).replace("\\", "/")
