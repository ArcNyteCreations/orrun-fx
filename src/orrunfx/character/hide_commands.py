# SPDX-License-Identifier: GPL-3.0-or-later
"""Patterns of stones and the hides made of them, by name: the engine commands of docs/plans/stone-hide.md (guide: docs/PATTERNS.md).

A pattern is a file of the user's own (``~/Orrastra/patterns``), read from a picture or ready. ``character_hide`` grows one on
a character and puts marble in its skin; what is chosen is kept on the scene's character as names and numbers."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

HIDE_READS = ("list_patterns", "pattern_info", "hide_info")
PATTERN_FILES = ("pattern_read", "pattern_edit", "pattern_set", "pattern_remove")  # they write files of the user's own, not the scene
HIDE_EDITS = ("character_hide", "hide_stone")
BAD = (OSError, KeyError, TypeError, ValueError, AttributeError, IndexError)


def _err(msg: str):
    from ..core.commands import CommandError

    return CommandError(msg)


class HideCommands:
    """Mixed into the Engine (through ``DressCommands``)."""

    if TYPE_CHECKING:
        scene: Any

        def _tools_write(self, label: str, c, **fields) -> None: ...
        def _wearer(self, name: str): ...

    # -- patterns ---------------------------------------------------------------------------------------------------------
    def list_patterns(self) -> dict[str, Any]:
        """The patterns of stones there are, and all that ``character_hide`` takes: the areas of a body with their settings, the
        settings of the whole hide and of the marble, each as {name: {"usual", "least", "most", "about"}}."""
        from . import hide as H
        from . import pattern as P

        say = lambda t: {k: {"usual": v[0], "least": v[1], "most": v[2], "about": v[3]} for k, v in t.items()}  # noqa: E731
        return {"patterns": P.names(), "folder": str(P.folder()), "areas": {a: {"about": x["about"], "settings": say(H.area_table(a))} for a, x in H.AREAS.items()},
                "whole": say(H.WHOLE), "marble": say(H.MARBLE), "marble_colours": {k: list(v) for k, v in H.MARBLE_COLOURS.items()}}  # fmt: skip

    def pattern_info(self, name: str) -> dict[str, Any]:
        """A pattern's measures (how many stones, how large, how long, the gaps, how many outlines are guesses that want a look),
        its picture, and each stone's middle in the picture."""
        from . import pattern as P

        try:
            d = P.find(name)
        except BAD as e:
            raise _err(str(e)) from None
        return {"name": d["name"], "about": d.get("about", ""), "picture": d.get("picture", ""), "size": list(d["size"]), "across": d["across"], **P.measures(d),
                "at": [s["at"] for s in d["stones"]], "by": [s.get("by", "hand") for s in d["stones"]]}  # fmt: skip

    def pattern_read(self, picture: str, name: str, area: list | None = None, size: float = 0.0, across: float = 0.014) -> dict[str, Any]:
        """Read the pattern of stones, scales or plates in a ``picture`` file and keep it as ``name``. ``area``: an outline [[x, y],
        ...] round the patterned part, in the picture's pixels, or several of them (all of the picture without one); ``size``:
        about how many pixels a stone is across (0 finds it); ``across``: how many metres a usual stone is across on a body. Needs the photo
        models. Takes a minute or two. Returns ``pattern_info``."""
        from . import pattern as P
        from . import pattern_tools as T

        try:
            P.save(T.read(picture, name, area, float(size), float(across)))
        except (*BAD, RuntimeError) as e:
            raise _err(f"can't read that pattern: {e}") from None
        return self.pattern_info(name)

    def pattern_edit(self, name: str, do: str, at: list | None = None, places: list | None = None, start: list | None = None, end: list | None = None,
                     ring: list | None = None) -> dict[str, Any]:  # fmt: skip
        """Put a read pattern right. ``do``: "add" outlines the stone at ``at`` [x, y]; "remove" drops the one there; "keep" says a
        guess is right and "keep all" that all are; "join" makes the stones at ``places`` [[x, y], ...] one; "split" cuts along the line ``start`` to ``end``;
        "draw" adds one drawn as ``ring`` [[x, y], ...]. Places are pixels of the picture as read (``pattern_info`` size)."""
        from . import pattern as P
        from . import pattern_tools as T

        what = {k: v for k, v in (("at", at), ("places", places), ("start", start), ("end", end), ("ring", ring)) if v is not None}
        try:
            P.save(T.edited(P.find(name), do, **what))
        except (*BAD, RuntimeError) as e:
            raise _err(f"can't change {name}: {e}") from None
        return self.pattern_info(name)

    def pattern_set(self, name: str, across: float | None = None, gap: float | None = None, about: str | None = None) -> dict[str, Any]:
        """Change what a pattern says of itself: ``across``, the metres a usual stone is across on a body; ``gap``, the seams' width in
        stones across; ``about``, a line on what it is. A ready pattern gets a copy of your own."""
        from . import pattern as P

        try:
            d = dict(P.find(name))
            for k, v in (("across", across), ("gap", gap)):
                if v is not None:
                    d[k] = float(v)
            if gap is not None:
                d["gap_by"] = "hand"  # an outline put right later doesn't measure it again
            if about is not None:
                d["about"] = str(about)
            P.save(d)
        except BAD as e:
            raise _err(f"can't change {name}: {e}") from None
        return self.pattern_info(name)

    def pattern_remove(self, name: str) -> dict[str, Any]:
        """Delete one of your own patterns. Not while a character in the scene wears it; a ready pattern stays."""
        from . import pattern as P

        worn = [c.name for c in self.scene.characters if P.same(c.hide.get("pattern", ""), name)]
        if worn:
            raise _err(f"{', '.join(worn)} wears {name}: give another pattern first")
        try:
            p = P.folder() / f"{P.slug(name)}.json"
            if not p.is_file():
                raise ValueError(f"there is no pattern of your own named {name!r}")
            p.unlink()
        except BAD as e:
            raise _err(str(e)) from None
        return {"removed": name}

    # -- on a character -----------------------------------------------------------------------------------------------------
    def character_hide(self, name: str, pattern: str = "", areas: dict | None = None, settings: dict | None = None, whole: dict | None = None,
                       marble: dict | None = None, copies: dict | None = None, painted: list | None = None, rubbed: list | None = None,
                       seed: int | None = None) -> dict[str, Any]:  # fmt: skip
        """Grow stones on character ``name``'s skin, and marble in it. ``pattern``: its name (``list_patterns``; "none" takes the
        whole hide off; "" keeps the one worn). ``areas``: {"forearms": {"width": 160}, "shins": {"side": "left"}, "neck": None}
        adds or changes areas, None drops one; an empty {} drops them all. ``settings`` go over every area, such as {"size": 1.2}; ``whole``: the
        hide's own, such as {"gloss": 0.9, "agate": 1.0}; ``marble``: {"amount": 0.9, "veins": 0.1, "colour": [r, g, b]}. ``copies`` puts the
        picture's own stones on the same places of the face: {"places": {"left eye": [x, y], "nose tip": [x, y], ...}} (4 or
        more of ``hide_info``'s places, in the picture's pixels; left and right are the person's own) or {"pins": [[picture x,
        picture y, x, y, z], ...]}, with "mirror", "height", "vary", "neck"; {} takes them off. ``painted`` and ``rubbed``: [[x, y, z,
        radius], ...] on the resting body, where stones grow besides (area "painted") and where none do. ``seed`` lays them another way.
        What isn't named stays. One undo step."""
        from . import hide as H
        from . import hide_make as M
        from . import pattern as P
        from . import pattern_tools as T

        c = self._wearer(name)
        if pattern == "none":
            self._tools_write(f"hide off {name}", c, hide={})
            return {"name": name, "hide": {}}
        try:
            new: dict = {k: (dict(v) if isinstance(v, dict) else list(v) if isinstance(v, list) else v) for k, v in c.hide.items()}
            if pattern:
                if new.get("pattern") and not P.same(new["pattern"], pattern):  # what was said of the other's stones doesn't hold for these
                    new.pop("copies", None)
                    new.pop("edits", None)
                new["pattern"] = pattern
            if areas is not None:
                was = {k: dict(v) for k, v in new.get("areas", {}).items()} if areas else {}
                if settings:  # what is said last counts: an area's own earlier choice of the same setting goes, not one made in this call
                    was = {a: {k: v for k, v in own.items() if k not in settings} for a, own in was.items()}
                for a, own in dict(areas).items():
                    if own is None:
                        was.pop(a, None)
                    else:
                        was[a] = {**was.get(a, {}), **dict(own)}
                new["areas"] = was
            if settings:
                new["all"] = {**new.get("all", {}), **dict(settings)}
                if areas is None:
                    new["areas"] = {a: {k: v for k, v in own.items() if k not in settings} for a, own in new.get("areas", {}).items()}
            new |= dict(whole or {})
            if marble is not None:
                new["marble"] = {**new.get("marble", {}), **dict(marble)}
                eyes_only = all(k.startswith("eye") or k == "ember" for k in marble)
                if marble and not eyes_only and "amount" not in new["marble"]:
                    new["marble"]["amount"] = 1.0
            if copies is not None:
                more = dict(copies)
                if "places" in more:
                    more["pins"] = T.pins_for(c.package, more.pop("places"))
                was = {} if more.get("placed") else {k: v for k, v in new.get("copies", {}).items() if k != "placed"}
                new["copies"] = {**was, **more} if more else {}
            for k, v in (("painted", painted), ("rubbed", rubbed), ("seed", seed)):
                if v is not None:
                    new[k] = v
            if painted:
                new.setdefault("areas", {}).setdefault("painted", {})
            new = {k: v for k, v in new.items() if v not in ({}, [])}
            H.settings_of(new)
            got = M.worn(c.package, new)
        except BAD as e:
            raise _err(f"{name} can't wear that: {e}") from None
        self._tools_write(f"{new.get('pattern') or 'marble'} hide on {name}", c, hide=new)
        return {"name": name, "hide": new, **_counts(got)}

    def hide_stone(self, name: str, at: list, do: str = "change", size: float | None = None, height: float | None = None, turn: float | None = None,
                   move: list | None = None, colour: list | None = None) -> dict[str, Any]:  # fmt: skip
        """Change the one stone of character ``name``'s hide nearest to ``at`` [x, y, z] on the resting body (``hide_info`` "at"). ``do``:
        "change" (times its ``size`` and ``height``, ``turn`` degrees, ``move`` [along, across] metres, ``colour`` [r, g, b]),
        "remove", or "restore" to forget what was changed there. One undo step."""
        import numpy as np

        from . import hide_make as M

        c = self._wearer(name)
        try:
            old = [dict(e) for e in c.hide.get("edits", [])]
            p = np.asarray(at, float).reshape(3)
            plain = M.make(c.package, {**c.hide, "edits": []})
            if plain is None:
                raise ValueError("it has no stones")
            s = plain.stones
            # where each stone is now: one that was moved is meant by its new place too
            got = M.make(c.package, c.hide)
            now = {} if got is None else {int(q): x for q, x in zip(got.stones.seed, got.stones.centre, strict=True)}
            there = np.array([now.get(int(q), x) for q, x in zip(s.seed, s.centre, strict=True)])
            far = np.minimum(np.linalg.norm(there - p, axis=1), np.where(np.linalg.norm(s.centre - p, axis=1) < 2e-5, 0, np.inf))
            k = int(np.argmin(far))
            if far[k] > 2 * s.outline[k].max():
                raise ValueError("there is no stone near that place")
            spot = [round(float(x), 6) for x in s.centre[k]]
            mine = [e for e in old if np.linalg.norm(np.subtract(e["at"], spot)) < 1e-4]
            rest = [e for e in old if e not in mine]
            if do == "restore":
                if not mine:
                    raise ValueError("nothing was changed there")
            else:
                more = {q: v for q, v in (("size", size), ("height", height), ("turn", turn), ("move", move), ("colour", colour)) if v is not None}
                if do == "change" and not more:
                    raise ValueError("say what to change: size, height, turn, move or colour")
                was = mine[-1] if mine and do == "change" and mine[-1]["do"] == "change" else {}
                rest.append({**was, "at": spot, "do": do, **(more if do == "change" else {})})
            new = {**c.hide, "edits": rest}
            if not rest:
                del new["edits"]
            got = M.worn(c.package, new)
        except BAD as e:
            raise _err(f"can't change that stone: {e}") from None
        self._tools_write(f"a stone on {name}", c, hide=new)
        return {"name": name, "at": spot, **_counts(got)}

    def hide_info(self, name: str) -> dict[str, Any]:
        """Character ``name``'s hide as it is: its settings, how many stones each area has and how large they are, where each is
        on the resting body ("at"), and the places of the face that ``character_hide``'s copies can be pinned to."""
        import numpy as np

        from . import hide_make as M
        from . import pattern_tools as T
        from .hide_copy import landmarks

        c = self._wearer(name)
        try:
            got = M.worn(c.package, c.hide)
            try:
                places = {k: [round(float(x), 5) for x in v] for k, v in landmarks(T.body(c.package)).items()}
            except ValueError:
                places = {}
        except BAD as e:
            raise _err(str(e)) from None
        s = None if got is None or got.stones is None else got.stones.stones
        return {"name": name, "hide": dict(c.hide), "places": places, **_counts(got), "at": [] if s is None else np.round(s.centre, 5).tolist()}


def _counts(got) -> dict[str, Any]:
    import numpy as np

    if got is None or got.stones is None:
        return {"stones": 0, "areas": {}}
    s, full = got.stones.stones, got.stones.full
    out = {}
    for i, a in [(-1, "copied"), *enumerate(full["areas"])]:
        on = s.layer == i
        if on.any():
            out[a] = {"stones": int(on.sum()), "across_mm": round(2000 * float(np.sqrt(np.median(s.area[on]) / np.pi)), 2)}
    return {"stones": len(s), "areas": out}


__all__ = ["HIDE_EDITS", "HIDE_READS", "PATTERN_FILES", "HideCommands"]
