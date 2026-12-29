# SPDX-License-Identifier: GPL-3.0-or-later
"""An outfit in a file of its own, to put on somebody else or in another scene.

The file is JSON: ``{"format": "orrunfx outfit", "version": 1, "outfit": the outfit's settings, "garments": {piece: the garment},
"edited": [pieces whose patterns were changed by hand], "body": the measures they were cut to}``. Loading drafts the outfit
again for the new body, so it fits; fabrics, stitches, finish and closing times come along. Patterns changed by hand are for one
body's measures, so they are used as they are only on a body of the same size. Keys this module doesn't know (armor worn with the
outfit) are kept when a file is written again.
"""

from __future__ import annotations

import copy
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from ..scene import fileformat, upgrade
from ..scene.scene import Garment, Scene, atomic_write_text, garment_from_dict

FORMAT = "orrunfx outfit"
VERSION = 1
SUFFIX = ".outfit.json"
OWN = ("format", "version", "scene_format", "outfit", "garments", "edited", "removed", "settings", "body")
SET = ("resolution", "sew_time", "shrink_weft", "shrink_warp", "tear", "interfacing")  # kept where they were changed by hand
SAME = 0.004  # [m] bodies whose measures differ less are the same size
MEASURES = ("height", "chest", "waist", "hips")
LOOK = ("solidify", "solid_thickness", "solid_offset", "solid_rim", "subdivisions", "render_stitches", "quilt", "rings", "contact_offset", "pressure")
CUT = ("outline", "curves", "holes", "darts", "folds")


def _cut(g: dict) -> str:
    """The part of a garment that is its pattern: outlines and how they are joined."""
    seams = [{k: v for k, v in s.items() if k not in ("stitch", "stiffness")} for s in g["seams"]]
    return json.dumps([[[p["name"], *(p.get(k) for k in CUT)] for p in g["panels"]], seams, g["tacks"], g["fasteners"]], default=list)


def outfit_data(scene: Scene, r: dict) -> dict:
    """What a file holds of a worn outfit (a record of ``scene.outfits``)."""
    from .closures import as_shut
    from .outfit import Outfit, dress
    from .worn import shift

    if not r["spec"]:
        raise ValueError("this outfit was put together from pieces placed by hand; there are no settings to cut it again for somebody else")
    pieces = set(r["pieces"])
    now = {g.name: g for g in scene.garments if g.name in pieces}
    home = -np.asarray(r["at"], float)  # patterns are kept as they lie round somebody at the origin
    trial = Scene.from_dict(scene.to_dict())  # drafted again, to see which patterns are no longer as drafted
    dress(trial, Outfit.from_dict(r["spec"]))
    fresh = {g.name: g for g in trial.garments}
    as_data = {}
    for n, g in now.items():
        moved = as_shut(copy.deepcopy(g))
        shift([moved], [], [], {n}, home)
        as_data[n] = json.loads(json.dumps(asdict(moved), default=list))
    shift(list(fresh.values()), [], [], set(fresh), -np.asarray(next(x for x in trial.outfits if x["name"] == r["name"])["at"], float))
    edited = [n for n, g in as_data.items() if n not in fresh or _cut(g) != _cut(json.loads(json.dumps(asdict(fresh[n]), default=list)))]
    drafted = next(x for x in trial.outfits if x["name"] == r["name"])
    belts = r["fit"].get("belts", {})  # let out over the clothes by the fit, not by hand
    settings = {n.removeprefix(f"{r['name']}_"): {k: g[k] for k in SET if g[k] != getattr(fresh[n], k) and not (k == "shrink_weft" and belts.get(n) == g[k])}
                for n, g in as_data.items() if n in fresh}
    gone = [n for n in drafted["pieces"] if n not in drafted["joined"] and n not in scene.object_names()]  # taken away by hand
    spec = {k: v for k, v in r["spec"].items() if k not in ("character", "name")}
    return {"format": FORMAT, "version": VERSION, "scene_format": fileformat.FORMAT_VERSION, "outfit": spec, "body": {k: spec["body"][k] for k in MEASURES},
            "garments": {n.removeprefix(f"{r['name']}_"): g for n, g in as_data.items()},
            "edited": sorted(n.removeprefix(f"{r['name']}_") for n in edited),
            "settings": {n: d for n, d in settings.items() if d},
            "removed": sorted(n.removeprefix(f"{r['name']}_") for n in gone)}  # fmt: skip


def save(scene: Scene, r: dict, path: Path) -> dict:
    data = outfit_data(scene, r)
    if path.exists():
        try:
            old = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            old = {}
        if isinstance(old, dict) and old.get("format") == FORMAT:
            data.update({k: v for k, v in old.items() if k not in OWN})
    atomic_write_text(path, json.dumps(data, indent=1))
    return data


def read(path: Path) -> dict:
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
    except OSError as e:
        raise ValueError(f"cannot read {path}: {e.strerror or e}") from None
    except ValueError:
        raise ValueError(f"{path.name} is not an outfit file") from None
    if not isinstance(d, dict) or d.get("format") != FORMAT or not isinstance(d.get("outfit"), dict):
        raise ValueError(f"{path.name} is not an outfit file")
    if not isinstance(d.get("version"), int) or d["version"] > VERSION:
        raise ValueError(f"{path.name} was saved by a newer Orrastra; update to open it")
    if not isinstance(d.get("garments", {}), dict) or not isinstance(d.get("edited", []), list) or not isinstance(d.get("removed", []), list) or not isinstance(d.get("settings", {}), dict):
        raise ValueError(f"{path.name} is damaged: its garments cannot be read")
    try:  # its garments are a part of a scene, saved by some build
        was = fileformat.check_piece(d.get("scene_format", upgrade.OLDEST))
    except ValueError as e:
        raise ValueError(f"{path.name}: {e}") from None
    worn = upgrade.run({"garments": list(d.get("garments", {}).values())}, was, fileformat.FORMAT_VERSION)["garments"]
    return {**d, "garments": dict(zip(d.get("garments", {}), worn, strict=True)), "scene_format": fileformat.FORMAT_VERSION}


def _dress_like(g: Garment, saved: Garment) -> None:
    """Fabrics, stitches and finish of ``saved`` on the freshly cut ``g``."""
    for k in LOOK:
        setattr(g, k, copy.deepcopy(getattr(saved, k)))
    was = {p.name: p for p in saved.panels}
    for p in g.panels:
        if p.name in was:
            p.material, p.stiffness = was[p.name].material, was[p.name].stiffness
    threads = {(s.a, s.a_edge, s.b, s.b_edge): s.stitch for s in saved.seams}
    for s in g.seams:
        s.stitch = copy.deepcopy(threads.get((s.a, s.a_edge, s.b, s.b_edge), s.stitch))
    sides = {p.name: len(p.outline) for p in g.panels}
    g.bindings = [copy.deepcopy(b) for b in saved.bindings if b["edge"] < sides.get(b["panel"], 0)]


def put_on(scene: Scene, data: dict, character: str, name: str = "") -> dict:
    """Dress ``character`` in a file's outfit; returns ``dress``'s summary with the notes of what could not come along."""
    from .closures import after_edit, set_times
    from .outfit import Outfit, dress
    from .worn import outfit_name, shift

    o = Outfit.from_dict({**{k: v for k, v in data["outfit"].items() if k not in ("character", "name")}, "name": name or outfit_name(scene, character)})
    o.character = character
    out = dress(scene, o)
    notes = out["notes"]
    body = out["outfit"]["body"]
    same = all(abs(float(body[k]) - float(data.get("body", {}).get(k, -1.0))) < SAME for k in MEASURES)
    r = next(x for x in scene.outfits if x["name"] == o.name)
    at = r["at"]
    for n in (f"{o.name}_{piece}" for piece in data.get("removed", [])):
        if n in r["pieces"] and n in scene.object_names():
            scene.remove(n)
            r["pieces"].remove(n)
            scene.attachments = [a for a in scene.attachments if n not in (a.object, a.target)]
            for k in ("garments", "straps", "hardware"):
                out[k] = [x for x in out[k] if x != n]
    edited = set(data.get("edited", []))
    here = {g.name.removeprefix(f"{o.name}_"): g for g in scene.garments if g.name in out["garments"]}
    for piece, d in data.get("garments", {}).items():
        saved = garment_from_dict(copy.deepcopy(d))
        shift([saved], [], [], {saved.name}, at)
        g = here.get(piece)
        if g is None:
            notes.append(f"{piece}: left out, it was placed by hand or the outfit's settings no longer make it")
            continue
        if piece in edited and same:
            for k in ("panels", "seams", "tacks", "fasteners", "closures", "interfacing", "resolution", "sew_time", "shrink_weft", "shrink_warp"):
                setattr(g, k, copy.deepcopy(getattr(saved, k)))
            for c in g.closures:
                c.pop("snaps", None)  # their snaps stayed with the scene it was saved from
        elif piece in edited:
            notes.append(f"{piece}: its pattern was changed by hand for another body; cut to its settings here instead")
        for k, v in (data.get("settings", {}).get(piece) or {}).items():
            if k in SET:
                setattr(g, k, v)
        _dress_like(g, saved)
        after_edit(g, [])
        for c in saved.closures:
            if (c.get("opens") or c.get("closes")) and any(x["name"] == c["name"] for x in g.closures):
                set_times(scene, g.name, c["name"], c.get("opens"), c.get("closes"), c.get("first", "top"))
    return out
