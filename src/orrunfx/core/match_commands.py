# SPDX-License-Identifier: GPL-3.0-or-later
"""Match Points commands (docs/plans/match-points.md): name the same spots on two bodies, check the match they give,
and move a region's shape from one onto the other's own mesh. The Match Points window sends these; scripts can too.

Points are one undo step each and live in ``scene.matches``; the body files stay where they are and are never changed.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

MATCH_COMMANDS = ("match_start", "match_set_point", "match_remove_point", "match_remove", "match_set_height",
                  "get_match", "match_check", "match_transfer")
MATCH_READS = ("get_match", "match_check", "match_transfer")


def _err(msg: str):
    from .commands import CommandError

    return CommandError(msg)


class MatchCommands:
    """Mixed into Engine."""

    if TYPE_CHECKING:
        scene: Any

        def _checkpoint(self, label: str) -> None: ...

    def _match(self, name: str) -> dict:
        for m in self.scene.matches:
            if m["name"] == name:
                return m
        names = ", ".join(m["name"] for m in self.scene.matches) or "none yet"
        raise _err(f"no match named {name!r} (there are: {names})")

    def _put_match(self, new: dict, label: str) -> dict:
        self._checkpoint(label)
        keep = [m for m in self.scene.matches if m["name"] != new["name"]]
        at = next((i for i, m in enumerate(self.scene.matches) if m["name"] == new["name"]), len(keep))
        self.scene.matches = [*keep[:at], new, *keep[at:]]
        return self.get_match(new["name"])

    def match_start(self, name: str, keep: str, take: str, points: str = "chest") -> dict:
        """Start matching two body files (OBJ, glTF, GLB): ``keep`` is the body whose mesh stays, ``take`` the one a
        shape comes from. ``points`` picks what is matched, and so the
        list of spots to place: "chest" or "mouth" (the lips). Nothing is copied into the scene."""
        from ..character.match import mesh as MM
        from ..character.match import points as PT

        if points not in PT.LISTS:
            raise _err(f"points is one of {', '.join(PT.LISTS)}")
        if any(m["name"] == name for m in self.scene.matches):
            raise _err(f"a match named {name!r} already exists")
        sides = {}
        for side, path in (("a", keep), ("b", take)):
            try:
                body = MM.load_body(path, images=False)
                sides[side] = {"path": str(Path(path).resolve()), "sha256": MM.file_hash(path),
                               "scale": body.guess_scale()[0]}
            except (OSError, ValueError, KeyError, IndexError, UnicodeDecodeError) as e:
                raise _err(f"could not read {Path(path).name}: {e}") from None
        return self._put_match({"name": name, "list": points, **sides, "points": {}}, f"match {name}")

    def match_set_point(self, match: str, point: str, side: str, position: list[float]) -> dict:
        """Place (or move) one named point: ``side`` "a" is the body that stays, "b" the source; ``position`` is on
        its skin, in the file's own coordinates. get_match lists the names."""
        m = copy.deepcopy(self._match(match))
        from ..character.match import points as PT

        if point not in {s.key for s in PT.spots(m["list"])}:
            raise _err(f"no point {point!r} on the {m['list']} list (get_match shows them)")
        if side not in PT.SIDES:
            raise _err('side is "a" (the body that stays) or "b" (the source)')
        if len(position) != 3:
            raise _err("position is three numbers")
        m["points"].setdefault(point, {})[side] = [float(x) for x in position]
        return self._put_match(m, f"place {point}")

    def match_remove_point(self, match: str, point: str, side: str = "") -> dict:
        """Take a point off body "a" or "b", or off both."""
        m = copy.deepcopy(self._match(match))
        at = m["points"].get(point, {})
        gone = [s for s in ((side,) if side else ("a", "b")) if s in at]
        if not gone:
            raise _err(f"{point!r} is not placed there")
        for s in gone:
            del at[s]
        if not at:
            m["points"].pop(point)
        return self._put_match(m, f"remove {point}")

    def match_set_height(self, match: str, side: str, height: float) -> dict:
        """Say how tall a body is, in metres, when its file's units were read wrong."""
        m = copy.deepcopy(self._match(match))
        if side not in ("a", "b"):
            raise _err('side is "a" (the body that stays) or "b" (the source)')
        if not 0.05 <= height <= 100.0:
            raise _err("height is 0.05 to 100 metres")
        m[side]["scale"] = float(height) / max(self._match_body(m, side).height, 1e-12)
        return self._put_match(m, f"height of body {side}")

    def match_remove(self, match: str) -> dict:
        """Forget a match and its points (the body files stay)."""
        m = self._match(match)
        self._checkpoint(f"remove match {match}")
        self.scene.matches = [x for x in self.scene.matches if x is not m]
        return {"matches": [x["name"] for x in self.scene.matches]}

    def get_match(self, match: str = "") -> dict:
        """A match: its bodies, every spot on its list (name, what to click, where it is placed) and
        the next one to place. Without a name, the names of all matches."""
        from ..character.match import points as PT

        if not match:
            return {"matches": [m["name"] for m in self.scene.matches], "lists": dict(PT.LIST_LABELS)}
        m = self._match(match)
        nxt = PT.next_point(m)
        return {"name": m["name"], "list": m["list"], "a": dict(m["a"]), "b": dict(m["b"]),
                "spots": [{"name": s.key, "label": s.label, "hint": s.hint, "role": s.role,
                           **copy.deepcopy(m["points"].get(s.key, {}))} for s in PT.spots(m["list"])],
                "doubts": PT.doubts(m), "next": None if nxt is None else {"name": nxt[0], "side": nxt[1]}}

    # -- the work ------------------------------------------------------------------------------------------
    def _match_file(self, m: dict, side: str) -> Path:
        """The body's file, which must still be the one its points were placed on."""
        from ..character.match import mesh as MM

        at = m[side]
        p = Path(at["path"])
        if not p.is_file():
            raise _err(f"{p.name} is not at {p.parent} any more; put it back, or start the match again")
        if MM.file_hash(p) != at["sha256"]:
            raise _err(f"{p.name} has changed since its points were placed; start the match again")
        return p

    def _match_body(self, m: dict, side: str, images: bool = False):
        from ..character.match import mesh as MM

        p = self._match_file(m, side)
        try:
            return MM.load_body(p, images=images)
        except (OSError, ValueError) as e:
            raise _err(f"could not read {p.name}: {e}") from None

    def _match_map(self, m: dict):
        """(body A, the map, the check's answer), kept for the last match worked on."""
        from ..character.match import mouth as MO
        from ..character.match import points as PT
        from ..character.match import wrap as W

        key = json.dumps(m, sort_keys=True)
        kept = self.__dict__.get("_match_kept")
        if kept is not None and kept[0] == key:
            for side in PT.SIDES:
                self._match_file(m, side)  # still the files the map was made from
            return kept[1]
        nxt = PT.next_point(m)
        if nxt is not None:
            spot = {s.key: s for s in PT.spots(m["list"])}[nxt[0]]
            raise _err(f"not every point is placed: {spot.label} is missing on "
                       f"{'the body that stays' if nxt[1] == 'a' else 'the source body'}")
        a, b = self._match_body(m, "a"), self._match_body(m, "b")
        try:
            if m["list"] == "mouth":
                mp = MO.lay_mouth(a, b, m)
                answer = MO.check(mp)
            else:
                mp = W.lay_match(a, b, m)
                answer = W.check(mp)
        except ValueError as e:
            raise _err(str(e)) from None
        answer |= {"match": m["name"], "size_ratio": round(mp.scale, 4),
                   "list": m["list"], "fold_guides": len(mp.guides[0]), "surface_gap_mm": round(mp.stats["gap_median_mm"], 2), "doubts": PT.doubts(m)}
        self.__dict__["_match_kept"] = (key, (a, mp, answer))
        return a, mp, answer

    def match_check(self, match: str) -> dict:
        """Fit the source body to the body that stays, from the clicked points and the fold under each breast (found
        from the nipples), and say how many millimetres off the fold lands at spots held back from the fit (at the size
        of the body that stays). Over 5 mm at any of them fails, and so does a breast with no clear fold, where nothing
        can be checked (``unchecked``). Lips are checked the same way on the line between them, within 3 mm,
        and it must be the face's deepest groove. ``doubts`` names points that look misplaced on their own body. A pass covers the fold only;
        smooth skin can still be matched to the side. Takes about a minute, or several for a sculpt of many millions of triangles."""
        return copy.deepcopy(self._match_map(self._match(match))[2])

    def match_transfer(self, match: str, out: str, even_if_off: bool = False, part: str = "breasts",
                       size: float = 1.0, smooth: int = 0) -> dict:
        """Move the region's shape from the source onto the body that stays, and write that body to the new OBJ file
        ``out`` (never over an existing one). Its points, UVs and materials outside the region stay
        exactly the same, and its polygons beyond a ring of finer triangles round it; ``not_kept`` names what the new file leaves out (normals, groups, vertex colours). Colour is not moved.
        ``part`` "nipples" moves only 4 cm of skin round each nipple, fading into the body's own breasts, and ``size``
        (0.4 to 1.25) makes them smaller or larger.
        A "mouth" match moves the lips and leaves both options alone; the skin inside the mouth stays the body's own.
        ``smooth`` (0 to 3) first rounds the whole body's coarse triangles, each step cutting every one into four, so its
        skin matches the finer patch; fingers, toes and ears keep their triangles. Then every point has a new number. Refused when the check fails, or new lips come out creased or without a clear
        line between them, unless ``even_if_off``."""
        from ..character.match import mesh as MM
        from ..character.match import mouth as MO
        from ..character.match import transfer as TR

        m = self._match(match)
        p = Path(out)
        if part not in TR.PARTS:
            raise _err(f"part is one of {', '.join(TR.PARTS)}")
        if m["list"] == "mouth" and (part != "breasts" or size != 1.0):
            raise _err("part and size are for a chest match")
        if not TR.SIZES[0] <= size <= TR.SIZES[1] or (part != "nipples" and size != 1.0):
            raise _err(f"size is {TR.SIZES[0]:g} to {TR.SIZES[1]:g}, for part 'nipples' only")
        if not 0 <= smooth <= TR.SMOOTHEST:
            raise _err(f"smooth is 0 to {TR.SMOOTHEST}")
        if p.suffix.lower() != ".obj":
            raise _err("out is a new .obj file")
        if p.exists():
            raise _err(f"{p.name} already exists; pick a new name")
        a, mp, answer = self._match_map(m)
        if not answer["passed"] and not even_if_off:
            why = (f"the fold lands {answer['worst_mm']} mm off (limit {answer['limit_mm']:g} mm)" if answer["points"]
                   else "no clear fold was found on both bodies, so nothing could be checked")
            if answer["points"] and answer["worst_mm"] <= answer["limit_mm"]:
                why = f"no clear fold was found under the {' and '.join(answer['unchecked'])} breast"
            if m["list"] == "mouth":
                why = ("no clear line was found between the lips" if answer["unchecked"] else
                       f"the line between the lips lands {answer['worst_mm']} mm off (limit {answer['limit_mm']:g} mm)")
            raise _err(f"the check failed: {why}. Fix the points, or use even_if_off to look at it anyway")
        try:
            if m["list"] == "mouth":
                body, report = MO.transfer(a, mp, m, smooth=smooth)
            else:
                body, report = TR.transfer(a, mp, m, part=part, size=size, smooth=smooth)
            if m["list"] == "mouth" and not report["look"]["passed"] and not even_if_off:
                raise _err(f"the new lips do not look like clean lips, so nothing was written: {json.dumps(report['look'])}. "
                           "Fix the points, or use even_if_off to look at it anyway")
            MM.write_obj(p, body, Path(m["a"]["path"]).parent)
        except (OSError, ValueError) as e:
            raise _err(str(e)) from None
        return {"path": str(p.resolve()), "check": copy.deepcopy(answer), "report": report, "not_kept": list(a.not_kept)}
