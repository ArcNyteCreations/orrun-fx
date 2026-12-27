# SPDX-License-Identifier: GPL-3.0-or-later
"""Sewn outfits worn by people made in the app (docs/CLOTH.md "Sewn clothes on your people").

A person's patterns are cut and placed around their body at rest (arms out in an A), which is rarely how a shot
starts. So an outfit is *fitted* once: it is sewn on the resting body, and the body then moves into the shot's first
pose with the cloth on it. The two draped shapes are kept with the scene, and a shot starts from them, dressed.

``scene.outfits`` holds one record per dressed person::

    {"name": outfit, "character": person, "at": where they stood when dressed, "spec": the outfit spec,
     "pieces": [object names],
     "fit": {} or {"key": what was sewn, "rest": {piece: start}, "pose": {joint: degrees}, "start": {piece: start},
              "belts": {belt: its shrinkage, let out over the clothes}, "flesh": how the body was pressed in then, only with a pose}}

A start is ``{"points": base64 of (N, 3) float32}`` for cloth and ``{"position", "rotation"}`` for a buckle, in metres
from the person's own place (their ``position``, before the shot's travel), so moving a person keeps their fit.
"""

from __future__ import annotations

import base64
import copy
import hashlib
import json
import math
import re
from collections.abc import Callable
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np

from .closures import as_shut, snap_names

SETTLE = 0.6  # seconds the sewn outfit hangs on the resting body before it is kept
LEFT_OPEN = 0.02  # [m] a seam wider than this, past the cloth's own thickness, has caught on something: that piece is sewn once more, slower
MOVE = 1.2  # seconds the body takes from rest to the first pose
MEET = 0.25  # the last part of the move, in which the body meets the shot's first frame exactly
SNUG = 0.985  # a belt is closed this much shorter than what it goes round
SLIP = 0.1  # the skin's friction during the move: gripped at full, the sleeves and shoulders would stay stretched from the arms coming down
SETTLED = 0.03  # [m/s] cloth slower than this (its 95th percentile) hangs still
DRAWN = ("solidify", "solid_thickness", "solid_offset", "solid_rim", "subdivisions", "render_stitches", "quilt", "bindings", "rings")  # of a garment: how renders draw it
MOST_SETTLE = 1.5  # seconds to wait for that at most
SAME_POSE = 0.05  # degrees


class NotFitted(ValueError):
    """The outfit has not been fitted to the shot's first pose."""


# -- records --------------------------------------------------------------------------------------------------------
def record_of(scene, name: str) -> dict | None:
    """The record of an outfit, or of the person who wears it."""
    rs = getattr(scene, "outfits", None) or []
    return next((r for r in rs if r["name"] == name), None) or next((r for r in rs if r["character"] == name), None)


def wearer_of(scene, piece: str) -> dict | None:
    return next((r for r in getattr(scene, "outfits", None) or [] if piece in r["pieces"]), None)


def person(scene, r: dict):
    return next((c for c in scene.characters if c.name == r["character"]), None)


def check_outfits(scene) -> None:
    """Raise ValueError when ``scene.outfits`` is not what this module writes (a hand-edited file, an agent)."""
    seen = set()
    if not isinstance(scene.outfits, list):
        raise ValueError("outfits is a list")
    for r in scene.outfits:
        if not isinstance(r, dict) or not {"name", "character", "at", "spec", "pieces", "fit"} <= set(r):
            raise ValueError("an outfit holds name, character, at, spec, pieces and fit")
        if not isinstance(r["name"], str) or r["name"] in seen:
            raise ValueError(f"outfit {r['name']!r} appears twice")
        seen.add(r["name"])
        if not isinstance(r["pieces"], list) or not isinstance(r["spec"], dict) or not isinstance(r["fit"], dict):
            raise ValueError(f"outfit {r['name']!r}: pieces is a list, spec and fit are tables")
        if (kept := r["fit"].get("flesh")) is not None:
            if not isinstance(kept, dict) or set(kept) != {"at", "by", "open"} or len(_ints(kept["at"])) != len(_points({"points": kept["by"]})):
                raise ValueError(f"outfit {r['name']!r}: the kept shape of the body is damaged; fit it again")
        for part in ("rest", "start"):
            for n, s in (r["fit"].get(part) or {}).items():
                if "points" in s:
                    x = _points(s)
                    if not np.isfinite(x).all() or np.abs(x).max(initial=0.0) > 100.0:
                        raise ValueError(f"outfit {r['name']!r}: the kept shape of {n!r} is damaged; fit it again")


def check_guides(scene) -> None:
    from .arrange import GUIDE_POINTS, GUIDE_RADIUS

    seen = set()
    for x in scene.body_guides:
        if not isinstance(x, dict) or set(x) != {"name", "character", "start", "end", "radius", "depth", "points"}:
            raise ValueError("a body guide holds name, character, start, end, radius, depth and points")
        if x["name"] in seen:
            raise ValueError(f"body guide {x['name']!r} appears twice")
        seen.add(x["name"])
        lo, hi = GUIDE_RADIUS
        if not all(isinstance(x[k], (int, float)) and lo <= x[k] <= hi for k in ("radius", "depth")):
            raise ValueError(f"body guide {x['name']!r}: radius and depth are {lo} to {hi} metres")
        if x["points"] not in range(GUIDE_POINTS[0], GUIDE_POINTS[1] + 1):
            raise ValueError(f"body guide {x['name']!r}: points around it are {GUIDE_POINTS[0]} to {GUIDE_POINTS[1]}")


def outfit_name(scene, character: str) -> str:
    """The name of a person's outfit: theirs, in the letters, digits and underscores pieces are named with."""
    base = re.sub(r"[^A-Za-z0-9]+", "_", character).strip("_") or "person"
    taken = {x["name"] for x in scene.outfits if x["character"] != character}
    name, i = f"{base}_outfit", 2
    while name in taken:
        name, i = f"{base}_outfit{i}", i + 1
    return name


def join(scene, character: str, garment: str) -> dict:
    """Make a garment part of what a person wears, so it is fitted with it. Returns the record."""
    c = next(c for c in scene.characters if c.name == character)
    r: Any = next((r for r in scene.outfits if r["character"] == character), None)
    if r is None:
        new: dict[str, Any] = {"name": outfit_name(scene, character), "character": character, "at": [float(v) for v in c.position], "spec": {}, "pieces": [], "fit": {}}
        scene.outfits.append(new)
        r = new
    follow(scene, r)
    if garment not in r["pieces"]:
        for other in scene.outfits:
            if other is not r:
                other["pieces"] = [p for p in other["pieces"] if p != garment]
                other["joined"] = [p for p in other.get("joined", []) if p != garment]
        room = room_worn(scene, character)
        r["pieces"].append(garment)
        make_room(scene, character, room)
        r["joined"] = [*r.get("joined", []), garment]  # placed by hand: no settings make it, so dressing anew keeps it
        tidy(scene)
    if not any(x["source"] == "character" and x["target"] == "cloth" for x in scene.coupling):
        scene.coupling.append({"source": "character", "target": "cloth", "mode": "one_way"})
    return r


def room_worn(scene, character: str) -> float | None:
    """The arm room what a person wears now needs [m]; None when they wear nothing sewn."""
    from ..character.clothed_arms import needed

    on = {n for r in scene.outfits if r["character"] == character for n in r["pieces"]}
    return needed([g for g in scene.garments if g.name in on]) if on else None


def make_room(scene, character: str, was: float | None) -> None:
    """Hold a person's arms as far out as what they wear needs. ``was``: :func:`room_worn` before it changed. A room somebody chose
    themselves, or turned off, stays."""
    c = next(c for c in scene.characters if c.name == character)
    if was is None or abs(c.arm_room - was) < 1e-6:
        c.arm_room = room_worn(scene, character) or 0.0


def follow(scene, r: dict) -> None:
    """Bring an outfit's patterns to where its person stands now; what was fitted stays fitted."""
    c = person(scene, r)
    by = np.asarray(c.position, float) - np.asarray(r["at"], float)
    if not np.any(np.abs(by) > 1e-9):
        return
    held = r["fit"].get("key") == key_of(scene, r) if r["fit"] else False
    shift(scene.garments, scene.straps, scene.hardware, set(r["pieces"]), by)
    r["at"] = [float(v) for v in c.position]
    if held:
        r["fit"]["key"] = key_of(scene, r)


def shift(garments, straps, hardware, names: set, by) -> None:
    by = np.asarray(by, float)
    for g in garments:
        if g.name in names:
            for p in g.panels:
                move_panel(p, by)
    for s in straps:
        if s.name in names:
            s.start, s.end = (tuple(float(a) for a in np.asarray(v, float) + by) for v in (s.start, s.end))
            s.path = tuple(tuple(float(a) for a in np.asarray(v, float) + by) for v in s.path)
    for h in hardware:
        if h.name in names:
            h.position = tuple(float(a) for a in np.asarray(h.position, float) + by)


def tidy(scene) -> None:
    """Drop what a removed person or removed pieces leave behind."""
    names = set(scene.object_names())
    kept = []
    for r in scene.outfits:
        if r["character"] in names and any(p in names for p in r["pieces"]):
            kept.append(r)
    scene.outfits = kept


def _pack(x: np.ndarray) -> dict:
    return {"points": base64.b64encode(np.asarray(x, "<f4").tobytes()).decode("ascii")}


def _points(s: dict) -> np.ndarray:
    try:
        return np.frombuffer(base64.b64decode(s["points"], validate=True), "<f4").reshape(-1, 3).astype(float)
    except (ValueError, TypeError) as e:
        raise ValueError(f"a kept outfit shape is damaged ({e}); fit it again") from None


def _objects(scene, r: dict) -> list:
    want = set(r["pieces"])
    return [o for o in (*scene.garments, *scene.straps, *scene.hardware) if o.name in want]


def ties(scene, r: dict, pieces: set[str]) -> list:
    """What holds ``pieces`` while they are sewn on. A drag, a pin that lets go and a tie to something that is not worn are the shot's."""
    ends = {"world", r["character"], *pieces}
    return [a for a in scene.attachments if a.object in pieces and a.target in ends and not a.path and a.release is None]


def key_of(scene, r: dict) -> str:
    """What was sewn: every pattern, seam and tie of the outfit, and the body it is on. Colours and drawing settings
    do not count."""
    def cut(o) -> dict:
        d = asdict(as_shut(o) if hasattr(o, "closures") else o)  # when it opens is the shot's business, not the fitting's
        for k in ("frays", "size", "sizes", "closures", *DRAWN):
            d.pop(k, None)
        for p in d.get("panels", ()):
            for k in ("layout", "notches", "mirror", "grade"):  # the 2D pattern window's own
                p.pop(k, None)
        for s in d.get("seams", ()):
            s.pop("stitch", None)
        return d

    c = person(scene, r)
    pieces = set(r["pieces"])
    body = "/".join(c.package.replace("\\", "/").split("/")[-2:]) if c else ""  # its version and name: a project folder may move
    what = {"body": body, "pieces": [cut(o) for o in _objects(scene, r)],
            "ties": [asdict(a) for a in ties(scene, r, pieces)],
            **({"armor": c.armor} if c and over_armor(scene, r) else {})}
    return hashlib.sha256(json.dumps(what, sort_keys=True, default=str).encode()).hexdigest()[:24]


# -- poses ----------------------------------------------------------------------------------------------------------
def first_pose(c) -> dict[str, list[float]]:
    """The joints a shot starts turned, in degrees."""
    from ..solvers.character import worn_pose_at

    out = {}
    for j, v in worn_pose_at(c, 0.0).items():
        v = np.asarray(v, float)
        if np.abs(v).max() > SAME_POSE:
            out[j] = [round(float(a), 3) for a in v]
    return out


def _same_pose(a: dict, b: dict) -> bool:
    z = [0.0, 0.0, 0.0]
    return all(max(abs(x - y) for x, y in zip(a.get(j, z), b.get(j, z), strict=True)) <= SAME_POSE for j in set(a) | set(b))


def state(scene, r: dict) -> str:
    """"fitted", "pose" (sewn, but the shot now starts in another pose), or "new" (never fitted, or cut differently since)."""
    fit = r["fit"]
    if not fit or fit.get("key") != key_of(scene, r):
        return "new"
    c = person(scene, r)
    return "fitted" if c is not None and _same_pose(fit["pose"], first_pose(c)) else "pose"


def starts(scene) -> dict[str, dict]:
    """How each piece worn by a person starts the shot: ``{piece: {"points"} or {"position", "rotation"}}`` in world
    metres. A person at rest in one garment that was never fitted is sewn in the shot itself, so nothing is given for them."""
    from ..cloth.pattern import euler_from_matrix, euler_matrix
    from ..solvers.character import root_at, root_matrix

    out: dict[str, dict] = {}
    for r in getattr(scene, "outfits", None) or []:
        c = person(scene, r)
        if c is None:
            continue
        s = state(scene, r)
        pose = first_pose(c)
        if s == "fitted":
            shapes = r["fit"]["start"]
        elif s == "pose" and not pose:
            shapes = r["fit"]["rest"]
        elif not pose and np.allclose(c.position, r["at"], atol=1e-6) and root_at(c, 0.0) is None and len(dressing(scene, r)) < 2:
            continue  # sewn in the shot itself; several layers go on one after the other, so they need fitting
        else:
            raise NotFitted(f"{r['name']!r} is not fitted to how {c.name!r} starts the shot yet: run Fit Outfit")
        root = root_matrix(root_at(c, 0.0))
        at = np.asarray(c.position, float)
        for n, k in shapes.items():
            if "points" in k:
                out[n] = {"points": _points(k) @ root[:3, :3].T + root[:3, 3] + at}
            else:
                p = np.asarray(k["position"], float) @ root[:3, :3].T + root[:3, 3] + at
                out[n] = {"position": tuple(p.tolist()), "rotation": euler_from_matrix(root[:3, :3] @ euler_matrix(k["rotation"]))}
    return out


# -- the body -------------------------------------------------------------------------------------------------------
def body_mesh(c) -> tuple[np.ndarray, np.ndarray]:
    """The person's skin at rest: points in metres from their own place, and triangles facing out."""
    from ..character.wardrobe import _body

    b = _body(str(c.package), Path(c.package).stat().st_mtime_ns)
    return np.asarray(b.points, float), np.asarray(b.tris, int)


def _alone(c, keys: list):
    """The person with only these keys: no lines, layers, hair or travel."""
    d = copy.deepcopy(c)
    d.layers, d.live, d.contacts, d.speech = [], [], [], []
    d.hairstyle, d.outfit = {}, {}
    d.channels = {}
    d.muscles = {}
    d.arm_room, d.armor = 0.0, {}  # the keys given have the arms out already
    d.keys = keys
    if d.blend in ("euler", "curves"):
        d.blend = "limits"
    d.position = (0.0, 0.0, 0.0)
    return d


def _skin_now(c, fps: float, device: str) -> np.ndarray:
    """The skin of a shot's first frame, from the person's own place and before their travel."""
    from ..scene.scene import Scene
    from ..solvers.character import CharacterSolver, root_at, root_matrix

    one = copy.deepcopy(c)
    one.position = (0.0, 0.0, 0.0)
    s = Scene()
    s.settings.fps = fps
    s.characters = [one]
    solver = CharacterSolver()
    try:
        solver.build(s, device)
        x = np.asarray(solver.skin_mesh(one.name)[0], float)
    finally:
        solver.close()
    m = root_matrix(root_at(one, 0.0))
    return (x - m[:3, 3]) @ m[:3, :3]


# -- fitting --------------------------------------------------------------------------------------------------------
Tell = Callable[[float, str], Any]  # share done, words; returns True to stop


class Stopped(Exception):
    pass


def dressing(scene, r: dict) -> list[set[str]]:
    """What a person has on after each step of getting dressed: one garment more each time, from the skin out. Buckles and what hangs from a
    belt go on with it. Sewn all at once, the layers would start in each other's way."""
    cloth = [g.name for g in scene.garments if g.name in r["pieces"]]
    rest = set(r["pieces"]) - set(cloth)
    at = next((n for n in cloth if n.endswith("_belt")), cloth[-1] if cloth else "")
    steps: list[set[str]] = []
    for n in cloth:
        steps.append({n, *(steps[-1] if steps else ()), *(rest if n == at else ())})
    return steps or [rest]


def _stage(scene, r: dict, body, starts_in: dict | None, on: set[str] | None = None, slower: float = 1.0):
    """A scene with only this outfit and its person, standing at the origin. ``on``: only these pieces of it. ``slower``: what is not on
    yet takes so many times as long to sew."""
    from ..scene.scene import Scene

    pieces = set(r["pieces"]) if on is None else on
    s: Any = Scene()
    s.settings = copy.deepcopy(scene.settings)
    c = _alone(person(scene, r), [])
    s.characters = [c]
    s.garments = [as_shut(copy.deepcopy(g)) for g in scene.garments if g.name in pieces]
    for g in s.garments:
        if g.name not in (starts_in or {}):
            g.sew_time *= slower  # (before the key below: it counts as part of what was sewn)
    timed = {n for g in scene.garments if g.name in pieces for n in snap_names(g)}
    s.straps = [copy.deepcopy(g) for g in scene.straps if g.name in pieces]
    s.hardware = [copy.deepcopy(g) for g in scene.hardware if g.name in pieces]
    off = np.asarray(r["at"], float)
    if np.any(off):  # the patterns lie around the person where they stood
        shift(s.garments, s.straps, s.hardware, pieces, -off)
    s.attachments = [copy.deepcopy(a) for a in ties(scene, r, pieces)]
    s.snaps = [copy.deepcopy(n) for n in scene.snaps if {n.a, n.b} <= pieces and n.name not in timed]
    s.coupling = [{"source": "character", "target": "cloth", "mode": "one_way"}]
    rec = {**r, "at": [0.0, 0.0, 0.0], "pieces": [n for n in r["pieces"] if n in pieces], "fit": {}}
    s.outfits = [rec]
    if starts_in is not None:
        rec["fit"] = {"key": key_of(s, rec), "rest": starts_in, "pose": {}, "start": starts_in}
    s.body_frames = {c.name: body}
    return s


def over_armor(scene, r: dict) -> bool:
    """Does the outfit go over the person's plate armor? Capes, cloaks and scarves do. With anything else in it (a gambeson, mail) it is
    worn beneath, as the plates' padding is, and does not meet them."""
    c = person(scene, r)
    if c is None or not c.armor:
        return False
    on = [g for g in scene.garments if g.name in r["pieces"]]
    return bool(on) and all(g.name.endswith("_scarf") or any(p.name in ("cloak", "cape") and p.material not in ("mail", "mail_light") for p in g.panels) for g in on)


def plates(c, d, times) -> tuple[np.ndarray, np.ndarray]:
    """The outside of ``c``'s armor as the body ``d`` moves (the same person, posed alone): points (K, N, 3) and triangles."""
    from ..character.core.skinning import world_from_spec

    from ..character import armory
    from ..solvers.character import load_character, pose_at

    a = armory.make(c.package, c.armor, c.outfit)
    if a is None:
        return np.zeros((len(times), 0, 3)), np.zeros((0, 3), int)
    ch, out, tris = load_character(c), [], np.zeros((0, 3), int)
    for t in times:
        x, tris = a.outer(a.frames(world_from_spec(ch, pose_at(d, float(t)))), d.position)
        out.append(x)
    return np.stack(out), np.asarray(tris, int)


def move_panel(p, by) -> None:
    """Move a pattern piece where it lies around the body, with the lines it is laid along."""
    dx, dy, dz = (float(v) for v in by)
    x, y, z = p.position
    p.position = (x + dx, y + dy, z + dz)
    if getattr(p, "spine", None):
        p.spine = [(v, a + dx, b + dy, c + dz) for v, a, b, c in p.spine]
    if getattr(p, "path", None):
        p.path = [(a + dx, b + dy) for a, b in p.path]
    if getattr(p, "rings", None):
        p.rings = [(r[0], r[1] + dx, r[2] + dy, *r[3:]) for r in p.rings]


def _take(sim, s) -> dict[str, dict]:
    from ..cloth.pattern import euler_from_matrix
    from ..core.attach import quat_matrix

    cloth = sim.solvers["cloth"]
    out: dict[str, dict] = {}
    for o in (*s.garments, *s.straps):
        out[o.name] = _pack(cloth.positions(o.name))
    for h in s.hardware:
        at = np.asarray(cloth.hardware_transform(h.name), float)  # x, y, z and a quaternion
        out[h.name] = {"position": [round(float(v), 6) for v in at[:3]],
                       "rotation": [round(float(v), 4) for v in euler_from_matrix(quat_matrix(at[3:]))]}  # fmt: skip
    for c in s.characters:
        if c.name in cloth.used:
            n, t = len(cloth.used[c.name]), np.asarray(cloth.bodies[c.name][2])  # (plates come after the skin)
            s.body_now = (cloth.used[c.name], np.array(cloth.positions(c.name), float)[:n], t[t.max(axis=1) < n])
    return out


# -- flesh ----------------------------------------------------------------------------------------------------------
FADE = 0.5  # seconds in which a shot's body goes over from the give its fit ended with to its own


def _flesh(skin: np.ndarray, base: np.ndarray, used: np.ndarray, now: np.ndarray, tris: np.ndarray) -> dict:
    """What a fit has to keep of the body it ended on: how far its points were pressed from the ``skin`` (V, 3) of that pose, and which of
    the ``base`` triangles it left out in the creases. Without it the shot's body would start through the cloth."""
    by = now - skin[used]
    moved = np.linalg.norm(by, axis=1) > 1e-6
    kept = np.unique(_keys(used[tris], len(skin)))
    left = base[~np.isin(_keys(base, len(skin)), kept)]
    return {"at": _pack_ints(used[moved]), "by": _pack(by[moved])["points"], "open": _pack_ints(left)}


def _keys(tris: np.ndarray, n: int) -> np.ndarray:
    """One number per triangle, whichever corner it starts at."""
    t = np.sort(np.asarray(tris, np.int64), axis=1)
    return (t[:, 0] * n + t[:, 1]) * n + t[:, 2]


def _pack_ints(x: np.ndarray) -> str:
    return base64.b64encode(np.asarray(x, "<i4").tobytes()).decode("ascii")


def _ints(s: str) -> np.ndarray:
    try:
        return np.frombuffer(base64.b64decode(s, validate=True), "<i4").astype(int)
    except (ValueError, TypeError) as e:
        raise ValueError(f"a kept outfit shape is damaged ({e}); fit it again") from None


def body_start(scene, r: dict, c, times: np.ndarray, raw: np.ndarray, frames: np.ndarray, tris: np.ndarray, gives: np.ndarray):
    """A shot's body ``(frames, tris, gives)`` starting as the fit left it, pressed in where the cloth lies, and going over to its own give
    from there. ``raw``: (V, 3) the first frame's skin before any give."""
    from ..solvers.character import root_at, root_matrix
    from ..solvers.skin_folds import folded_over

    kept = r["fit"].get("flesh")
    if not kept or state(scene, r) != "fitted" or not first_pose(c):
        return frames, tris, gives
    at, by, left = _ints(kept["at"]), _points({"points": kept["by"]}), _ints(kept["open"]).reshape(-1, 3)
    n = frames.shape[1]
    if len(at) != len(by) or (len(at) and at.max() >= n) or (len(left) and left.max() >= n):
        raise ValueError(f"{r['name']!r} was fitted to another body: run Fit Outfit again")
    start = np.array(raw, float)
    start[at] += by @ root_matrix(root_at(c, 0.0))[:3, :3].T
    over = start - frames[0]
    k = np.clip(1.0 - np.asarray(times, float) / FADE, 0.0, 1.0)
    frames = frames + over[None] * (k * k * (3.0 - 2.0 * k))[:, None, None]
    soft = np.array(gives, bool)
    soft[np.linalg.norm(over, axis=1) > 1e-4] = True
    tris = tris[~np.isin(_keys(tris, n), _keys(left, n))]
    return frames, tris[~folded_over(frames[0], tris, soft)], soft  # pressed skin may lie folded on itself, always under the cloth


def _run(s, seconds: float, tell: Callable[[float], Any], still_after: float | None = None) -> tuple[dict, dict]:
    from ..core.simulation import Simulation
    from ..solvers.cloth_unified import available

    ok, why = available()
    if not ok:
        raise RuntimeError(f"fitting an outfit needs the cloth solver: {why}")
    sim = Simulation(s)
    try:
        cloth: Any = sim.solvers["cloth"]
        n = max(1, int(math.ceil(seconds * s.settings.fps)))
        for k in range(n):
            if tell((k + 0.5) / n):
                raise Stopped
            sim.step(1)
            if still_after is not None and (k + 1) / s.settings.fps >= still_after:
                v = [_speed(cloth, o.name) for o in (*s.garments, *s.straps)]
                if not v or np.percentile(np.concatenate(v), 95) < SETTLED:
                    break
        gaps = {g.name: float(cloth.seam_gap(g.name)) for g in s.garments}
        return _take(sim, s), gaps
    finally:
        sim.close()


def _speed(cloth, name: str) -> np.ndarray:
    return np.linalg.norm(cloth.velocities(name), axis=1)


def let_out(s, on: dict) -> dict[str, float]:
    """The belts of a stage that are too short for the clothes in ``on`` (name -> kept shape), with the shrinkage that lets each close
    round them: whoever puts a belt on takes the hole that fits. It is cut before the clothes are sewn, and how thick a padded coat lies at the
    waist shows only once they are. Drawn on too short it stretches, and pulls its hole off the buckle's prong. Loose cloth and mail are
    pulled in instead: a belt as long as they hang wide slides down over the hips."""
    from scipy.spatial import ConvexHull

    from .materials import sheet
    from .pattern import build_garment

    out = {}
    for b in s.garments:
        if not b.name.endswith("_belt") or b.name in on or b.shrink_weft >= 1.0:
            continue
        band = b.panels[0]
        lo, hi = (band.position[2] + f(q[1] for q in band.outline) for f in (min, max))
        need = over = 0.0
        for g in s.garments:
            if "points" not in on.get(g.name, {}):
                continue
            if not g.quilt:  # a belt pulls it in, and it lies in small folds
                over += max(sheet(p.material).thickness for p in g.panels)
                continue
            over = 0.0  # (inner ones come first: what lies under the coat is in its girth)
            gm, x = build_garment(g.panels, g.seams, g.resolution, g.tacks, g.fasteners), _points(on[g.name])
            trunk = np.array([not q.name.startswith(("sleeve", "cuff", "hood")) for q in g.panels])[gm.vertex_panel]
            q = x[trunk & (x[:, 2] > lo - 0.01) & (x[:, 2] < hi + 0.01), :2]
            if len(q) > 2:
                h = q[ConvexHull(q).vertices]
                apart = 0.5 * (max(sheet(p.material).thickness for p in g.panels) + sheet(band.material).thickness)
                need = max(need, float(np.linalg.norm(np.roll(h, -1, 0) - h, axis=1).sum()) + 2.0 * np.pi * apart)
        need += 2.0 * np.pi * over if need else 0.0
        ends = [q[0] for q in band.outline]
        round_ = (band.holes[0][0] if band.holes else max(ends)) - min(ends)  # as cut: up to the hole the prong goes through
        if need * SNUG > round_ * b.shrink_weft:
            out[b.name] = min(1.0, need * SNUG / round_)
    return out


def fit(scene, r: dict, tell: Tell = lambda share, words: False, again: bool = False) -> dict:
    """Sew the outfit on the resting person, take it to the shot's first pose, and return the new ``fit`` (its "belts": the shrinkage of those let
    out, to go with it). Raises
    :class:`Stopped` when ``tell`` returns True. A shape sewn before is used again when only the pose changed."""
    from ..core.simulation import default_device
    from ..solvers.character import SKIN_FRICTION, character_frames
    from ..solvers.skin_folds import mittens, parted, room_for
    from ..scene.scene import PoseKey

    c = person(scene, r)
    if c is None:
        raise ValueError(f"{r['character']!r}, who wears {r['name']!r}, is not in the scene")
    if not _objects(scene, r):
        raise ValueError(f"{r['name']!r} has no pieces left")
    fps, device = float(scene.settings.fps), default_device(scene.settings.device)
    key, pose = key_of(scene, r), first_pose(c)
    old = r["fit"]
    gaps: dict[str, float] = {}
    belts = {g.name: g.shrink_weft for g in scene.garments if old and old.get("belts", {}).get(g.name) == g.shrink_weft}
    sewn = not again and old and old.get("key") == key
    half = 0.0 if sewn else (0.5 if pose else 1.0)
    if tell(0.0, "measuring the body"):
        raise Stopped
    _, rest_frames, tris, _ = character_frames(_alone(c, []), fps, device)
    if sewn:
        rest = old["rest"]
        gaps = dict(old.get("gaps", {}))
    else:
        gloved, gloved_tris, _ = mittens(rest_frames[:1], tris, rest_frames[0])
        still = (np.zeros(1), gloved, gloved_tris, SKIN_FRICTION)
        rest, steps = {}, dressing(scene, r)
        metal = {c.name: plates(c, _alone(c, []), [0.0])} if over_armor(scene, r) else {}
        for k, on in enumerate(steps):
            last, tried = k + 1 == len(steps), []
            for slower in (1.0, 1.5):
                s = _stage(scene, r, still, rest or None, on, slower)
                if longer := let_out(s, rest):
                    belts.update(longer)
                    scene = copy.copy(scene)  # the caller's belt keeps its size until the fit is done
                    scene.garments = [replace(g, shrink_weft=belts.get(g.name, g.shrink_weft)) for g in scene.garments]
                    s = _stage(scene, r, still, rest or None, on, slower)
                s.body_plates = metal
                fresh = [g for g in s.garments if g.name not in rest]
                sew = max((g.sew_time for g in fresh), default=0.0)
                words = "sewing it on" if slower == 1.0 else "sewing it on again: a seam was left open"
                got = _run(s, sew + SETTLE + (MOST_SETTLE if last else 0.0),
                           lambda a, k=k, words=words: tell((k + a) / len(steps) * half, words), sew + SETTLE if last else None)  # fmt: skip
                tried.append((max((got[1].get(g.name, 0.0) - 2.0 * g.contact_offset for g in fresh), default=0.0), got))
                if tried[-1][0] <= LEFT_OPEN:
                    break
            rest, gaps = min(tried, key=lambda t: t[0])[1]
    start, flesh = rest, None
    if pose:
        moving = _alone(c, [PoseKey(0.0, {}), PoseKey(MOVE, {j: (v[0], v[1], v[2]) for j, v in pose.items()})])
        times, frames, tris, mu = character_frames(moving, fps, device, after=MEET)
        goal = _skin_now(c, fps, device)
        w = np.clip((times - MOVE) / max(times[-1] - MOVE, 1e-6), 0.0, 1.0)[:, None, None]
        tris0 = tris
        frames, tris, gives = parted(frames * (1.0 - w) + goal[None] * w, tris, rest_frames[0],
                               room_for([g for g in scene.garments if g.name in r["pieces"]]))
        s = _stage(scene, r, (times, frames, tris, mu), rest)
        s.body_plates = {c.name: plates(c, moving, times)} if over_armor(scene, r) else {}
        s.body_gives, s.body_slides = {c.name: gives}, (SLIP, float(times[-1]))
        start, gaps = _run(s, times[-1] + SETTLE + MOST_SETTLE,
                           lambda a: tell(half + a * (1.0 - half), "moving into the first pose"), times[-1] + SETTLE)
        if getattr(s, "body_now", None) is not None:
            skin, base = gloved_body(goal, tris0, rest_frames[0])
            flesh = _flesh(skin, base, *s.body_now)
    done = {"key": key_of(scene, r), "belts": belts, "rest": rest, "pose": pose, "start": start, "gaps": {k: round(v, 5) for k, v in gaps.items()}}
    return done if flesh is None else {**done, "flesh": flesh}


def gloved_body(skin: np.ndarray, tris: np.ndarray, rest: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """One frame of a person's skin with mittens, and the triangles cloth can meet, before any skin gives way."""
    from ..solvers.skin_folds import mittens, outermost

    frames, tris, rest = mittens(np.asarray(skin)[None], tris, rest)
    return np.asarray(frames[0], float), outermost(rest, tris)


def resting(c, fps: float, device: str) -> np.ndarray:
    """A person's skin at rest where they stand: what an outfit is first laid around."""
    from ..solvers.character import character_frames

    return character_frames(_alone(c, []), fps, device)[1][0]


def at_rest(c) -> tuple[np.ndarray, np.ndarray]:
    """A person's skin at rest from their own place, and its triangles: what :func:`worn` lies on."""
    from ..core.character_view import triangulate_faces
    from ..solvers.character import load_character

    body = load_character(c).body
    return np.asarray(body.points, float), triangulate_faces(body.face_counts, body.face_indices)


def worn(scene, character: str) -> tuple[np.ndarray, np.ndarray, list[str]] | None:
    """The fitted outfit on a person at rest, for what is made to go over it (plates, straps): points in metres from the
    person's own place, triangles, and the layers' names from the skin out. None before the outfit is fitted."""
    from .pattern import build_garment

    r = record_of(scene, character)
    if r is None or state(scene, r) == "new":
        return None
    pts, tris, n = [], [], 0
    garments = sorted((g for g in scene.garments if g.name in set(r["pieces"])), key=lambda g: g.layer)
    for g in garments:
        gm = build_garment(g.panels, g.seams, g.resolution, g.tacks, g.fasteners)
        x = _points(r["fit"]["rest"][g.name])
        pts.append(x)
        tris.append(np.asarray(gm.triangles, int) + n)
        n += len(x)
    if not pts:
        return None
    return np.concatenate(pts), np.concatenate(tris), [g.name for g in garments]
