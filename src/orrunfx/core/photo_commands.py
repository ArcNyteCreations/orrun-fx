# SPDX-License-Identifier: GPL-3.0-or-later
"""Photo commands (docs/PHOTO.md): match a camera to a photo, trace things in the photo, and lay what was traced on the land.

What is known about a photo lives in a Photo Match node beside its camera, so it saves with the scene. Places in the photo are pixels
from its top left corner, places in the scene metres. Every change is one undo step. The two networks (clicking a thing, depth) are an
optional download and run on this computer; the photo never leaves it."""

from __future__ import annotations

import copy
import json
import math
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from .camera_commands import of_type

PHOTO_COMMANDS = ("photo_match", "photo_info", "photo_known", "photo_solve", "photo_outline", "photo_remove_outline", "photo_paint", "photo_picture")
PHOTO_READS = ("photo_info", "photo_picture")
NODE = "photo_match"
MOVERS = ("camera_rig", "camera_operator", "camera_move", "camera_shake", "camera_impact")
LENS_PLAIN = ("k3", "uneven_x", "uneven_y", "decentre_x", "decentre_y", "distortion_map", "breathing")  # what a photo's fit has no words for
PICTURES = ("outlines", "depth", "land")
FLAT = 5000.0  # metres each way: the ground z = 0 of a scene without a terrain
COLOURS = ((255, 60, 150), (0, 210, 255), (255, 200, 0), (120, 255, 80), (190, 120, 255), (255, 120, 40))


def _refuse(msg: str) -> Exception:
    from .commands import CommandError

    return CommandError(msg)


def _numbers(v, n: int, what: str) -> list[float]:
    if not isinstance(v, (list, tuple)) or len(v) != n or any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) or abs(x) > 1e7 for x in v):
        raise _refuse(f"{what} is {n} numbers, not {v!r}")
    return [float(x) for x in v]


def _number(v, what: str, lo: float, hi: float) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not lo <= v <= hi:
        raise _refuse(f"{what} is a number from {lo:g} to {hi:g}, not {v!r}")
    return float(v)


def data_of(node: dict) -> dict:
    try:
        d = json.loads(node["params"].get("data") or "{}")
    except json.JSONDecodeError:
        d = {}
    return d if isinstance(d, dict) else {}


class PhotoCommands:
    """Mixed into Engine (core/commands.py)."""

    if TYPE_CHECKING:
        scene: Any
        _edit: Any
        _checkpoint: Any
        _camera: Any
        _terrain: Any
        create_camera: Any
        own_map_add: Any
        own_maps: Any
        land_draw: Any
        _as_one: Any

    # -- what is there --------------------------------------------------------------------------------------------------
    def _photo(self, photo: str) -> tuple[str, dict, dict]:
        """(node id, node, its data)."""
        nodes = (self.scene.graph or {}).get("nodes", {})
        there = [k for k, n in nodes.items() if n["type"] == NODE]
        if not photo and len(there) == 1:
            photo = there[0]
        if photo not in there:
            raise _refuse(f"no photo {photo!r}; photos are {there}" if there else "the scene has no photo yet (photo_match)")
        return photo, nodes[photo], data_of(nodes[photo])

    def _photo_file(self, node: dict) -> str:
        path = node["params"].get("picture", "")
        if not Path(path).is_file():
            raise _refuse(f"the photo {path!r} isn't there any more: photo_match with its new place keeps what is known about it")
        return path

    def _photo_camera(self, nid: str) -> str:
        got = next((e["from"] for e in self.scene.graph["links"] if e["to"] == nid and e["in"] == "camera"), None)
        if got is None or self.scene.graph["nodes"][got]["type"] != "camera_output":
            raise _refuse("wire a Camera node into the Photo Match node: that is the camera it matches")
        return got

    def _photo_view(self, nid: str, data: dict):
        """The matched camera as it is now, as a PhotoCamera."""
        from ..photo.lens import of_view
        from .render_camera import camera_at

        cam = self._photo_camera(nid)
        at = camera_at(self.scene, 0.0, cam)
        if at is None:
            raise _refuse("this photo's camera is gone: open the photo again")
        lens = at.get("lens") or {}
        if lens.get("kind", "perspective") != "perspective" or lens.get("squeeze", 1.0) != 1.0 or any(lens.get(k) for k in LENS_PLAIN):
            raise _refuse("a photo is matched with a plain perspective lens: set its other distortions and its squeeze back first")
        return of_view(at, tuple(data["size"]))

    def _photo_land(self, needed: bool = False):
        """(the land the photo shows, a key that changes with it)."""
        from ..photo import land as L
        from ..terrain.watch import shown_node

        if self.scene.graph and shown_node(self.scene.graph) is not None:
            _nid, t = self._terrain(None)
            return L.of_terrain(t), t.key()
        if needed:
            raise _refuse("this needs a terrain: the scene has none")
        return L.Land(lambda x, y: np.zeros(np.shape(x)), (-FLAT, -FLAT, FLAT, FLAT)), "flat"

    def _photo_put(self, nid: str, data: dict, label: str, also=None) -> None:
        text = json.dumps(data, separators=(",", ":"))

        def change(g) -> None:
            g.set_param(nid, "data", text)
            if also is not None:
                also(g)

        self._edit(label, change)

    @staticmethod
    def _outline_in(data: dict, name: str) -> dict:
        got = next((o for o in data.get("outlines", ()) if o["name"].lower() == str(name).strip().lower()), None)
        if got is None:
            raise _refuse(f"no outline {name!r}; outlines are {[o['name'] for o in data.get('outlines', ())]}")
        return got

    # -- commands -------------------------------------------------------------------------------------------------------
    def photo_match(self, picture: str, camera: str = "", photo: str = "") -> dict:
        """Bring in a photo to match a camera to. ``camera``: the camera to match ("" adds one); its picture takes the photo's size.
        The photo then shows behind the view through that camera. ``photo``: an earlier photo's node, to point it at the file's new
        place or a better scan and keep what is known. Returns {photo, camera, size, models}: models says whether clicking things and
        depth are installed (orrunfx-components install photo-models)."""
        from ..photo import models, work

        try:
            rgb = work.picture(str(picture))
        except (OSError, ValueError) as e:
            raise _refuse(f"can't read the photo: {e}") from None
        size = [rgb.shape[1], rgb.shape[0]]
        if min(size) < 16 or max(size) > 16384:
            raise _refuse(f"the photo is {size[0]} x {size[1]} pixels; 16 to 16384 a side can be matched")
        path = str(Path(picture).resolve()).replace("\\", "/")
        if photo:
            nid, _node, data = self._photo(photo)
            cam = self._photo_camera(nid) if not camera else self._camera(camera)
            if data.get("size") and data["size"] != size:
                data = _resized(data, size)
        else:
            nid, data = "", {}
            if camera:
                cam = self._camera(camera)
                taken = next((e["to"] for e in self.scene.graph["links"] if e["from"] == cam and self.scene.graph["nodes"][e["to"]]["type"] == NODE), None)
                if taken is not None:
                    raise _refuse(f"that camera is matched to another photo: {taken}")
            else:
                cam = ""
        data["size"] = size
        with self._as_one(f"photo {Path(picture).name}"):
            if not cam:
                cam = self.create_camera(Path(picture).stem[:40].strip() or "Photo")["camera"]
            nid = self._photo_wire(nid, cam, path, data)
        view = {k: v for k, v in self.scene.render.viewing.items() if not k.startswith("picture")}
        self.scene.render = replace(self.scene.render, active_camera=cam, viewing={**view, "picture": path})
        return {"photo": nid, "camera": cam, "size": size, "models": models.available()}

    def _photo_wire(self, nid: str, cam: str, path: str, data: dict) -> str:
        size, made = data["size"], {"photo": nid}

        def change(g) -> None:
            if not made["photo"]:
                x, y = g.nodes[cam]["pos"]
                made["photo"] = g.add_node(NODE, g.unique_id("photo"), {}, [x + 260.0, y])
            g.connect(cam, "camera", made["photo"], "camera")
            g.set_param(made["photo"], "picture", path)
            g.set_param(made["photo"], "data", json.dumps(data, separators=(",", ":")))
            g.set_param(cam, "width", size[0])
            g.set_param(cam, "height", size[1])

        self._edit("photo", change)
        return made["photo"]

    def photo_info(self, photo: str = "") -> dict:
        """What is known about a photo: {photo, picture, camera, size, points, lines, origin, length, outlines: [{name, rings, points,
        how}], found: what the last photo_solve said, at: where the camera is, models}. Points and lines carry their error in pixels
        for the camera as it is now."""
        from ..photo import models, solve, work

        nid, node, data = self._photo(photo)
        out = {"photo": nid, "picture": node["params"].get("picture", ""), "camera": self._photo_camera(nid), "size": data["size"], "models": models.available(),
               "origin": data.get("origin"), "length": data.get("length"), "found": data.get("found"),
               "outlines": [{"name": o["name"], "rings": len(o["rings"]), "points": sum(map(len, o["rings"])), "how": o.get("how", {})} for o in data.get("outlines", ())]}
        cam = self._photo_view(nid, data)
        k = work.known_of(data)
        off = np.linalg.norm(cam.project(k.at)[0] - k.px, axis=1) if len(k.px) else []
        out["points"] = [{**p, "error": round(float(e), 3)} for p, e in zip(data.get("points", ()), off, strict=True)]
        out["lines"] = [{**p, "error": round(abs(float(e)), 3)} for p, e in zip(data.get("lines", ()), solve.line_error(cam, k.lines), strict=True)]
        out["at"] = {**cam.pose(), "fov": cam.fov()}
        return out

    def photo_known(self, photo: str = "", points: list | None = None, lines: list | None = None, zero: list | None = None, length: dict | None = None) -> dict:
        """Say what is known about the photo; what is left out stays, [] or {} clears it. ``points``: [{"px": [x, y] in the photo, "at":
        [x, y, z] in the scene, "weight": 1}]. ``lines``: [{"axis": "x", "from": [x, y], "to": [x, y]}] drawn in the photo along
        something that runs along the scene's x, y or z ("-x" for the other way), two or more for each of two axes. ``zero``: the
        pixel of the scene's origin, and ``length``: {"axis", "from", "to", "metres"} something of known size along an axis through
        it; both only count without points. Returns photo_info."""
        from ..photo.solve import AXES

        nid, _node, data = self._photo(photo)
        data = copy.deepcopy(data)
        w, h = data["size"]

        def px(v, what):
            x, y = _numbers(v, 2, what)
            if not (-w <= x <= 2 * w and -h <= y <= 2 * h):
                raise _refuse(f"{what} {v} is far outside the photo of {w} x {h} pixels")
            return [x, y]

        def along(d, what):
            if not isinstance(d, dict) or d.get("axis") not in AXES:
                raise _refuse(f'{what} is {{"axis": one of {", ".join(AXES)}, "from": [x, y], "to": [x, y]}}')
            a, b = px(d.get("from"), "from"), px(d.get("to"), "to")
            if math.dist(a, b) < 2.0:
                raise _refuse(f"{what} is shorter than 2 pixels")
            return {"axis": d["axis"], "from": a, "to": b}

        if points is not None:
            if not isinstance(points, list) or len(points) > 1000 or not all(isinstance(p, dict) for p in points):
                raise _refuse('points is a list of {"px": [x, y], "at": [x, y, z]}')
            data["points"] = [{"px": px(p.get("px"), "px"), "at": _numbers(p.get("at"), 3, "at"), "weight": _number(p.get("weight", 1.0), "weight", 0.0, 100.0)} for p in points]
        if lines is not None:
            if not isinstance(lines, list) or len(lines) > 200:
                raise _refuse("lines is a list of lines")
            data["lines"] = [along(d, "a line") for d in lines]
        if zero is not None:
            data["origin"] = px(zero, "zero") if zero else None
        if length is not None:
            data["length"] = {**along(length, "length"), "metres": _number(length.get("metres"), "metres", 1e-4, 1e6)} if length else None
        self._photo_put(nid, data, "photo points")
        return self.photo_info(nid)

    def photo_solve(self, photo: str = "", refine: list | None = None, move: bool = True, skyline: bool = False, sky: str = "", shoreline: str = "",
                    water: list | None = None, near: float = 30.0, any_direction: bool = False) -> dict:
        """Find the camera that took the photo and set it (one undo step). It goes by the points and lines of photo_known and, with
        ``skyline``, by where the scene's terrain ends against the sky; the sky is found by itself, or ``sky`` names an outline of it.
        ``shoreline`` names the outline of level water (a lake, the sea), matched to the edge of the terrain's level ground or water;
        ``water`` [x, y] is a place in that water when it picks the wrong one. The camera starts from where it is, so stand it roughly
        at the right place first; it stays within about ``near`` metres of it and at its height over the ground, and without ``move``
        exactly there. ``any_direction`` tries every heading. ``refine``: what of the lens may change, of "focal length", "optical
        center", "distortion" (the first alone when left out). Returns {error (pixels), each, lines, skyline, shoreline (pixels, the
        middle one), moved (metres), place_unsure (metres), at, notes}."""
        nid, _node, data = self._photo(photo)
        job = self._photo_solve_job(nid, refine, move, skyline, sky, shoreline, water, near, any_direction)
        start, got = self._photo_view(nid, data), job()
        cam = got.camera
        notes = list(got.notes)
        camera = self._photo_camera(nid)
        graph = self.scene.graph
        body, lens = of_type(graph, camera, "camera_body"), of_type(graph, camera, "camera_lens")
        if body is None:
            raise _refuse("the matched camera has no Camera Body to move")
        if any(k.partition(".")[0] in ("position", "target", "roll", "shift_x", "shift_y", "focal", "k1", "k2") for n in (body, lens) if n for k in graph["nodes"][n].get("anim") or {}):
            raise _refuse("this camera has keys: match a still camera, then key it")
        if any(of_type(graph, camera, k) for k in MOVERS):
            notes.append("this camera's rig, moves or shake still play on top")
        reach = max(1.0, float(np.median(np.linalg.norm(np.array([p["at"] for p in data["points"]]) - cam.eye, axis=1))) if data.get("points") else 10.0)
        pose = cam.pose(reach)
        moved = float(np.linalg.norm(cam.eye - start.eye))

        def finite(v, digits=3):
            return None if v is None or not math.isfinite(v) else round(float(v), digits)

        found = {"error": finite(got.error), "each": [finite(e) for e in got.each], "lines": [finite(e) for e in got.each_line], "skyline": finite(got.sky),
                 "shoreline": finite(got.shore), "same_water": finite(got.water), "place_unsure": finite(got.place_unsure), "refined": list(got.free), "notes": notes}
        data = {**data, "found": found}
        from ..camera import optics as O

        def also(g) -> None:
            node = lens
            if node is None:  # a body wired straight on: a lens goes in after it
                link = next(e for e in g.links if e["from"] == body and e["in"] == "camera")
                node, to = g.add_node("camera_lens", g.unique_id(f"{camera}_lens")), link["to"]
                g.connect(body, "camera", node, "camera")
                g.connect(node, "camera", to, "camera")
            for k, v in (("aim", "at a point"), ("position", pose["eye"]), ("target", pose["target"]), ("roll", pose["roll"]),
                         ("shift_x", float(cam.shift[0])), ("shift_y", float(cam.shift[1]))):
                g.set_param(body, k, v)
            p = {**g.nodes[body]["params"], **g.nodes[node]["params"]}
            focal = O.focal_for({k: v for k, v in p.items() if k in O.PLAIN}, cam.size[0] / cam.size[1], cam.fov())
            for k, v in (("lens_unit", "millimetres"), ("focal", focal), ("k1", float(cam.bend[0])), ("k2", float(cam.bend[1]))):
                g.set_param(node, k, v)
            g.set_param(camera, "width", cam.size[0])
            g.set_param(camera, "height", cam.size[1])

        try:
            self._photo_put(nid, data, "match the camera to the photo", also)
        except ValueError as e:
            raise _refuse(f"the camera found can't be set: {e}") from None
        return {**found, "camera": camera, "moved": round(moved, 3), "at": {**pose, "fov": cam.fov()}}

    def _photo_solve_job(self, photo, refine=None, move=True, skyline=False, sky="", shoreline="", water=None, near=30.0, any_direction=False):
        """The slow part of photo_solve as a function to call, from any thread; its answer is kept, so the command is quick after it."""
        from ..photo import models, work
        from ..photo.solve import SolveError

        nid, node, data = self._photo(photo)
        words = {"focal length": ("focal",), "optical center": ("shift",), "distortion": ("k1", "k2")}
        refine = ["focal length"] if refine is None else refine
        if not isinstance(refine, list) or any(k not in words for k in refine):
            raise _refuse(f"refine is a list of {', '.join(words)}")
        free = [f for k in words if k in refine for f in words[k]]
        near = _number(near, "near", 0.01, 1e5)
        path = self._photo_file(node)
        if sky:
            sky, skyline = self._outline_in(data, sky)["name"], True
        elif skyline and not models.available():
            raise _refuse(f"finding the sky by itself needs the photo models: {models.MISSING}. Or outline the sky and name it in sky")
        if shoreline:
            shoreline = self._outline_in(data, shoreline)["name"]
        if water is not None:
            water = _numbers(water, 2, "water")
        land, key = self._photo_land(needed=True) if skyline or shoreline else (None, "")
        start = self._photo_view(nid, data)

        def job():
            try:
                return work.find(path, data, start, free, bool(move), land, key, bool(skyline), sky, shoreline, water, near, bool(any_direction))
            except (SolveError, models.ModelsMissing, OSError) as e:
                raise _refuse(str(e)) from None

        return job

    def photo_outline(self, name: str, clicks: list | None = None, box: list | None = None, size: str = "auto", same_colour: bool = False, reach: float = 0.12,
                      smallest: float = 0.0, without: list | None = None, rings: list | None = None, photo: str = "") -> dict:
        """Trace something in the photo and keep it under ``name`` (an outline of that name is replaced). ``clicks``: [[x, y]] on the
        thing, [x, y, false] on what doesn't belong; and or in place of them ``box`` [x0, y0, x1, y1] round it. ``size`` picks between a
        part and the whole: "auto", "small", "medium", "large". With ``same_colour`` everything that looks like the clicked places is
        taken, all over the photo (snow patches, water); ``reach`` 0.02 to 0.5 is how unlike them it may look. ``smallest``: patches
        under this many pixels are left out. ``without``: names of outlines to cut out (nearby bushes with white
        flowers, out of the snow). ``rings``: draw it yourself, closed outlines
        [[[x, y], ...], ...]; one inside another is a hole. Returns {name, rings, points, share (of the photo), score}."""
        nid, node, data = self._photo(photo)
        name = str(name).strip()
        if not name or len(name) > 60:
            raise _refuse("an outline needs a name of 1 to 60 letters")
        if rings is not None:
            if clicks or box or same_colour:
                raise _refuse("give rings, or something to trace by")
            if not isinstance(rings, list) or not rings or any(not isinstance(r, list) or len(r) < 3 for r in rings):
                raise _refuse("rings is a list of outlines, each 3 points or more")
            got, score, how = [[_numbers(p, 2, "a point of a ring") for p in r] for r in rings], None, {"drawn": True}
        else:
            how, job = self._photo_outline_job(nid, clicks, box, size, same_colour, reach, smallest, without)
            got, score = job()
        if not got:
            raise _refuse("nothing was found there: click in the middle of the thing, or raise reach")
        from ..photo import work

        old = [o for o in data.get("outlines", ()) if o["name"].lower() != name.lower()]
        at = next((i for i, o in enumerate(data.get("outlines", ())) if o["name"].lower() == name.lower()), len(old))
        self._photo_put(nid, {**data, "outlines": [*old[:at], {"name": name, "rings": got, "how": how}, *old[at:]]}, f"outline {name}")
        return {"name": name, "rings": len(got), "points": sum(map(len, got)), "share": round(float(work.mask_of(got, tuple(data["size"])).mean()), 5),
                "score": None if score is None else round(score, 3)}

    def _photo_outline_job(self, photo, clicks=None, box=None, size="auto", same_colour=False, reach=0.12, smallest=0.0, without=None):
        """(how it is traced, the slow part of photo_outline as a function to call from any thread)."""
        from ..photo import models, work

        _nid, node, data = self._photo(photo)
        w, h = data["size"]
        marks = []
        for c in clicks or []:
            if not isinstance(c, (list, tuple)) or len(c) not in (2, 3):
                raise _refuse(f"a click is [x, y] or [x, y, false], not {c!r}")
            x, y = _numbers(c[:2], 2, "a click")
            if not (0 <= x <= w and 0 <= y <= h):
                raise _refuse(f"the click {c} is outside the photo of {w} x {h} pixels")
            marks.append([x, y, bool(c[2]) if len(c) == 3 else True])
        how: dict = {"clicks": marks, "smallest": _number(smallest, "smallest", 0.0, 1e9)}
        if same_colour:
            how |= {"like": True, "reach": _number(reach, "reach", 0.02, 0.5)}
            if not any(c[2] for c in marks):
                raise _refuse("click at least one place that has the colour")
        else:
            if size not in models.SIZES:
                raise _refuse(f"size is one of {', '.join(models.SIZES)}")
            if box is not None:
                x0, y0, x1, y1 = _numbers(box, 4, "box")
                how["box"] = [min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)]
                if how["box"][2] - how["box"][0] < 2 or how["box"][3] - how["box"][1] < 2:
                    raise _refuse("the box is smaller than 2 pixels")
            if box is None and not any(c[2] for c in marks):
                raise _refuse("click the thing, or draw a box round it")
            if not models.available():
                raise _refuse(models.MISSING + ". Same colour and drawn outlines work without them")
            how["size"] = size
        path = self._photo_file(node)
        cut = [self._outline_in(data, n) for n in without or []]
        do = {**how, "without": [o["rings"] for o in cut]}
        if cut:
            how["without"] = [o["name"] for o in cut]

        def job():
            try:
                return work.trace(path, do)
            except (ValueError, OSError, models.ModelsMissing) as e:
                raise _refuse(str(e)) from None

        return how, job

    def photo_remove_outline(self, name: str, photo: str = "") -> dict:
        """Forget an outline. What was already laid on the land stays. Returns {outlines: the names left}."""
        nid, _node, data = self._photo(photo)
        gone = self._outline_in(data, name)
        left = [o for o in data["outlines"] if o is not gone]
        self._photo_put(nid, {**data, "outlines": left}, f"remove outline {gone['name']}")
        return {"outlines": [o["name"] for o in left]}

    def photo_paint(self, outline: str, map: str = "", soft: float = 0.0, close: float = 3.0, smallest: float = 0.0, cell: float = 0.0,
                    leave_front: bool = False, photo: str = "") -> dict:
        """Lay an outline on the land as the matched camera sees it, as an area of one of your maps (one undo step). ``map``: its name;
        a new one is made when there is none ("" takes the outline's name). Laying the same outline again replaces what it laid. ``soft``:
        metres over which the edge fades inwards. ``close``: gaps up to this many metres wide that the photo can't see into are filled.
        ``smallest``: patches under this many square metres are left out. ``cell``: metres between the places looked at, 0 picks it.
        ``leave_front``: leave out things that stand in front of the land, told by the depth. Ground the photo doesn't show gets nothing.
        Returns {map, node, rings, square_metres, cell, on_land (the share of the outline that lies on land, 0..1)}."""
        nid, _node, data = self._photo(photo)
        o = self._outline_in(data, outline)
        name = str(map).strip() or o["name"]
        soft = _number(soft, "soft", 0.0, 1000.0)
        got = self._photo_paint_job(nid, outline, close, smallest, cell, leave_front)()
        if not got.rings:
            raise _refuse("nothing of this outline lies on the land the camera sees: match the camera first" if got.seen < 0.05 else "too little of this outline lies on the land to keep: lower smallest")
        mark = {"kind": "area", "rings": [np.round(r, 3).tolist() for r in got.rings], "strength": 1.0, "soft": soft, "erase": False, "from": f"{nid}/{o['name']}"}
        there = next((k for k in self.own_maps()["maps"] if name.lower() in (k["name"].lower(), k["node"].lower())), None)
        at = next((i for i, m in enumerate(there["marks"]) if m.get("from") == mark["from"]), None) if there else None
        with self._as_one(f"lay {o['name']} on the land"):
            node = there["node"] if there else self.own_map_add(name)["node"]
            self.land_draw(node, mark, at)
        return {"map": there["name"] if there else name, "node": node, "rings": len(got.rings), "square_metres": round(got.square_metres, 1), "cell": round(got.cell, 4),
                "on_land": round(got.seen, 4)}

    def _photo_paint_job(self, photo, outline, close=3.0, smallest=0.0, cell=0.0, leave_front=False):
        """The slow part of photo_paint as a function to call from any thread."""
        from ..photo import models, work

        nid, node, data = self._photo(photo)
        o = self._outline_in(data, outline)
        close, smallest, cell = _number(close, "close", 0.0, 1000.0), _number(smallest, "smallest", 0.0, 1e9), _number(cell, "cell", 0.0, 1000.0)
        path = self._photo_file(node) if leave_front else ""
        if leave_front and not models.available():
            raise _refuse(models.MISSING)
        cam = self._photo_view(nid, data)
        land, key = self._photo_land()

        def job():
            try:
                return work.lay(path, o["rings"], cam, land, key, cell, close, smallest, bool(leave_front))
            except (ValueError, OSError, models.ModelsMissing) as e:
                raise _refuse(str(e)) from None

        return job

    def photo_picture(self, path: str, what: str = "outlines", outline: str = "", photo: str = "", size: int = 1600) -> dict:
        """Write a PNG to look at, ``size`` pixels on its longer side: the photo with its "outlines" (or the one named) and points; its
        "depth" (white is near, black the sky); or "land", the photo with the scene's terrain drawn over it as the matched camera sees
        it: its skyline in yellow and its folds in blue, to judge the match by."""
        from ..photo import models, work
        from ..terrain.images import write_png

        if what not in PICTURES:
            raise _refuse(f"what is one of {', '.join(PICTURES)}")
        size = int(_number(size, "size", 64, 16384))
        nid, node, data = self._photo(photo)
        file = self._photo_file(node)
        try:
            if what == "depth":
                d = work.nearness(file)
                a = np.repeat((255 * np.sqrt(d / max(float(d.max()), 1e-9))).astype(np.uint8)[:, :, None], 3, 2)
                marks: list = []
            else:
                a = work.picture(file)
                marks = [self._outline_in(data, outline)] if outline else data.get("outlines", [])
        except models.ModelsMissing as e:
            raise _refuse(str(e)) from None
        k = min(1.0, size / max(data["size"]))
        lines = [(COLOURS[i % len(COLOURS)], np.asarray(r, float) * k, True) for i, o in enumerate(marks) for r in o["rings"]] if what == "outlines" else []
        dots = [np.asarray(p["px"], float) * k for p in data.get("points", ())] if what == "outlines" else []
        if what == "land":
            lines, dots = self._photo_folds(nid, data, k)
        write_png(path, drawn(a, k, lines, dots))
        return {"path": str(path), "what": what, "size": [round(v * k) for v in data["size"]]}

    def _photo_folds(self, nid: str, data: dict, k: float) -> tuple[list, list]:
        from ..photo import land as L

        cam = self._photo_view(nid, data)
        land, _key = self._photo_land(needed=True)
        t = L.for_camera(land, cam)
        ridge, z = cam.project(L.ridge(t))
        ridge = ridge[z > 0] * k
        cuts = np.flatnonzero(np.linalg.norm(np.diff(ridge, axis=0), axis=1) > 60 * k) + 1
        lines = [((255, 230, 0), r, False) for r in np.split(ridge, cuts) if len(r) > 1]
        step = max(1, round(max(data["size"]) / 1000))
        far = np.log(np.nan_to_num(L.distances(t, cam, step), nan=1e6))
        ys, xs = np.nonzero(np.abs(np.diff(far, axis=0)) > 0.05)
        return lines, list(np.stack([(xs + 0.5) * step, (ys + 1.0) * step], 1) * k)


def drawn(rgb: np.ndarray, k: float, lines: list, dots: list) -> np.ndarray:
    """A photo at ``k`` of its size with lines [(colour, points, closed)] and small dots on it."""
    from PySide6.QtCore import QPointF, Qt
    from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPolygonF

    a = np.ascontiguousarray(rgb)
    h, w = a.shape[:2]
    im = QImage(a.data, w, h, 3 * w, QImage.Format.Format_RGB888)
    W, H = max(1, round(w * k)), max(1, round(h * k))
    im = im.scaled(W, H, Qt.AspectRatioMode.IgnoreAspectRatio, Qt.TransformationMode.SmoothTransformation).convertToFormat(QImage.Format.Format_RGB888)
    p = QPainter(im)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    for colour, pts, closed in lines:
        p.setPen(QPen(QColor(*colour), 1.6))
        poly = QPolygonF([QPointF(float(x), float(y)) for x, y in pts])
        if closed:
            p.drawPolygon(poly)
        else:
            p.drawPolyline(poly)
    p.setPen(QPen(QColor(90, 200, 255), 2.0 if len(dots) > 1000 else 6.0))
    p.drawPoints(QPolygonF([QPointF(float(x), float(y)) for x, y in dots]))
    p.end()
    return np.frombuffer(im.constBits(), np.uint8, count=im.bytesPerLine() * H).reshape(H, -1)[:, : 3 * W].reshape(H, W, 3).copy()


def _resized(data: dict, size: list) -> dict:
    """What is known about a photo, for the same photo at another size."""
    kx, ky = size[0] / data["size"][0], size[1] / data["size"][1]
    if abs(kx / ky - 1.0) > 0.01:
        raise _refuse(f"this picture has another shape ({size[0]} x {size[1]}, was {data['size'][0]} x {data['size'][1]}): bring it in as a photo of its own")
    to = lambda p: [p[0] * kx, p[1] * ky]  # noqa: E731
    out = copy.deepcopy(data)
    for p in out.get("points", ()):
        p["px"] = to(p["px"])
    for d in [*out.get("lines", ()), *([out["length"]] if out.get("length") else [])]:
        d["from"], d["to"] = to(d["from"]), to(d["to"])
    if out.get("origin"):
        out["origin"] = to(out["origin"])
    for o in out.get("outlines", ()):
        o["rings"] = [[to(p) for p in r] for r in o["rings"]]
        o["how"] = {}  # the clicks were pixels of the other size
    return {**out, "size": size}
