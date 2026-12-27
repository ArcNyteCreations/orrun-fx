# SPDX-License-Identifier: GPL-3.0-or-later
"""Dressing characters by name: the engine commands of docs/plans/outfits-hair-ages.md (guide: docs/PEOPLE.md).

``character_outfit`` puts a ready outfit on, in the colours and fabrics asked for; ``character_facial_hair`` gives a beard and
shapes the brows; ``change_person`` makes someone older, younger or heavier and keeps everything else about them. Hair is
``character_hair`` (``perform.py``). What is chosen is kept on the scene's character as names and numbers, so any of it can
be changed later."""

from __future__ import annotations

from dataclasses import asdict, replace
from typing import TYPE_CHECKING, Any

from .armor_commands import ARMOR_EDITS, ARMOR_READS, ArmorCommands
from .creator_commands import characters_dir
from .hide_commands import HIDE_EDITS, HIDE_READS, PATTERN_FILES, HideCommands

DRESS_READS = ("list_outfits", "list_ages", *ARMOR_READS, *HIDE_READS, *PATTERN_FILES)  # (a pattern is a file of its own: the scene is never touched)
DRESS_EDITS = ("character_outfit", "character_facial_hair", "change_person", *ARMOR_EDITS, *HIDE_EDITS)


def _err(msg: str):
    from ..core.commands import CommandError

    return CommandError(msg)


def age_of(age) -> float:
    """Years from a number or a named age (``ages.READY``)."""
    from .ages import READY

    if isinstance(age, str):
        if age not in READY:
            raise _err(f"no age {age!r}; there is {', '.join(READY)}, or give years")
        return READY[age]
    return float(age)


def _rescaled(channels: dict, k: float) -> dict:
    """Channels with the body's travel ``k`` times as far: shorter legs take shorter steps."""
    from ..anim import keys as K

    out = dict(channels)
    for n in ("root.x", "root.y", "root.z"):
        ch = out.get(n)
        if ch is None:
            continue
        keys = ch["keys"] if isinstance(ch, dict) else ch
        new = []
        for key in keys:
            more = dict(K.extras(key))
            for h in ("hl", "hr"):
                if h in more:  # a handle is (frames, value) from its key
                    more[h] = [more[h][0], more[h][1] * k]
            new.append(K.make(K.frame(key), float(K.value(key)) * k, K.interp(key), **more))
        out[n] = {**ch, "keys": new} if isinstance(ch, dict) else new
    return out


class DressCommands(ArmorCommands, HideCommands):
    """Mixed into the Engine (through ``PerformCommands``)."""

    if TYPE_CHECKING:
        scene: Any

        def _tools_write(self, label: str, c, **fields) -> None: ...

    def _wearer(self, name: str):
        c = next((x for x in self.scene.characters if x.name == name), None)
        if c is None:
            raise _err(f"no character named {name!r}")
        return c

    def list_outfits(self) -> dict[str, Any]:
        """The ready outfits for ``character_outfit``: what each is and its pieces with their colour and fabric; the named
        colours (sRGB, 0 to 1), the fabrics, the fits, the kinds of piece that can be added, and what each setting may be."""
        from .outfits import COLOURS, FABRICS, OUTFITS, PIECES
        from .wardrobe import FITS, LIMITS, NECKS

        return {"outfits": {n: {"about": o["about"], "pieces": {p: {"kind": v["kind"], "colour": v["colour"], "fabric": v["fabric"]}
                                                               for p, v in o["pieces"].items()}} for n, o in OUTFITS.items()},
                "colours": {k: list(v) for k, v in COLOURS.items()}, "fabrics": list(FABRICS), "fits": list(FITS),
                "kinds": {k: {n: x for n, x in v.items() if n != "make"} for k, v in PIECES.items()},
                "limits": {k: list(v) for k, v in LIMITS.items()}, "necks": list(NECKS)}  # fmt: skip

    def list_ages(self) -> dict[str, Any]:
        """The named ages ``new_person`` and ``change_person`` take besides years, with the usual height at each."""
        from .ages import READY, height

        return {"ages": {n: {"years": y, "height_m": {s: round(height(y, s), 3) for s in ("female", "male")}} for n, y in READY.items()}}

    def character_outfit(self, name: str, outfit: str = "", colours: dict | None = None, fabrics: dict | None = None,
                         fit: str = "", without: list | None = None, pieces: dict | None = None) -> dict[str, Any]:  # fmt: skip
        """Dress character ``name`` in a ready ``outfit`` (``list_outfits``; "none" takes it off; "" keeps the one it wears and
        changes that). ``colours`` and ``fabrics`` by piece, such as {"top": "red"} and {"top": "wool"}; a colour is a name or
        three numbers from 0 to 1. ``fit`` slim, regular or loose; ``without`` leaves pieces out, such as ["scarf"];
        ``pieces`` change or add pieces: {"top": {"sleeve": 1.9, "neck": "v"}, "belt": {"kind": "belt"}}. The clothes are cut
        to this body, move with it, and are cut again when the body changes. Works on any character with our own skeleton.
        Choices not named keep what they were as long as the outfit stays the same. One undo step."""
        from . import wardrobe

        c = self._wearer(name)
        if outfit == "none":
            self._tools_write(f"outfit off {name}", c, outfit={})
            return {"name": name, "outfit": {}}
        if not outfit and not c.outfit:
            raise _err(f"{name} wears no outfit yet; name one (list_outfits)")
        same = not outfit or outfit == c.outfit.get("outfit")
        new: dict = {k: v for k, v in c.outfit.items()} if same else {"outfit": outfit}
        for key, v in (("colours", colours), ("fabrics", fabrics)):
            if v:
                new[key] = {**new.get(key, {}), **dict(v)}
        if pieces:
            for key in ("colours", "fabrics"):  # what is said last counts
                new[key] = {p: v for p, v in new.get(key, {}).items() if key[:-1] not in (pieces.get(p) or {})}
                if not new[key]:
                    del new[key]
            old = new.get("pieces", {})
            new["pieces"] = {**old, **{p: {**old.get(p, {}), **dict(x)} for p, x in dict(pieces).items()}}
        if fit:
            new["fit"] = fit
        if without is not None:
            new["without"] = list(without)
        try:
            full = wardrobe.settings_of(new)
            made = wardrobe.make(c.package, new)
        except (OSError, KeyError, TypeError, ValueError, AttributeError) as e:
            raise _err(f"{name} can't wear that: {e}") from None
        self._tools_write(f"{full['outfit']} on {name}", c, outfit=new)
        return {"name": name, "outfit": full["outfit"], "fit": full["fit"], "triangles": sum(len(p.tris) for p in made.pieces) if made else 0,
                "pieces": {p: {"kind": v["kind"], "colour": list(v["colour"]), "fabric": v["fabric"]} for p, v in full["pieces"].items()}}  # fmt: skip

    def character_facial_hair(self, name: str, beard: str = "", brows: str = "", length: float = 0.0, colour: str = "") -> dict[str, Any]:
        """Give person ``name`` a ``beard`` (none, stubble, short, full, long, goatee, moustache) and ``brows`` (natural, thin,
        thick, straight, arched, bushy); "" leaves either as it is. ``length`` 0.3 to 2 times the beard's usual (0: leaves it).
        ``colour``: a hair colour's name, for the hair on the head too. The beard follows the jaw. No beards under 16. One
        undo step."""
        from .hairdo import BEARD_AGE, COLOURS, settings_of
        from .person import spec_of

        c = self._wearer(name)
        spec = spec_of(c.package)
        if spec is None:
            raise _err(f"{name} isn't one of the people made with new_person, who can have a beard and brows")
        if beard and beard != "none" and spec.age < BEARD_AGE:
            raise _err(f"{name} is {spec.age:g}: beards are for people of {BEARD_AGE} and older")
        new = dict(c.hairstyle)
        for k, v, plain in (("beard", beard, "none"), ("brows", brows, "natural")):
            if v == plain:
                new.pop(k, None)
            elif v:
                new[k] = v
        if length:
            new["beard_length"] = length
        if "beard" not in new:
            new.pop("beard_length", None)
        if colour:
            if colour not in COLOURS:
                raise _err(f"no hair colour {colour!r}; there is {', '.join(COLOURS)}")
            new["melanin"], new["redness"] = COLOURS[colour]
        try:
            full = settings_of(new, spec.age)
        except (TypeError, ValueError) as e:
            raise _err(str(e)) from None
        self._tools_write(f"beard and brows of {name}", c, hairstyle=new)
        return {"name": name, "hair": full}

    def change_person(self, name: str, age: float | str | None = None, sex: str = "", weight: float | None = None,
                      height_m: float | None = None, face: dict | None = None, tone: float | None = None, eyes: str = "",
                      skin_mm: float = 0.0, look: bool = True, ears: bool | None = None) -> dict[str, Any]:  # fmt: skip
        """Make person ``name`` older, younger, heavier or otherwise different: ``age`` in years or by name (``list_ages``), the
        other choices as ``new_person`` takes them; what isn't given stays, the shirt's and shorts' colours included. A new body is made; the outfit, ready made or sewn, is cut to it (then call
        fit_outfit for a sewn one), and hair,
        animation, face and lines are kept, with the steps of a walk scaled to the new legs. A height given before is kept
        only while the age stays. A beard goes when they get too young for one, and simulated flesh under 18. About 15 s, and one to three minutes more
        for the look. One undo step."""
        from ..cloth.outfit_file import outfit_data, put_on
        from . import person as P
        from .hairdo import BEARD_AGE

        c = self._wearer(name)
        was = P.spec_of(c.package)
        if was is None:
            raise _err(f"{name} isn't one of the people made with new_person")
        given: dict[str, Any] = {k: v for k, v in (("age", None if age is None else age_of(age)), ("sex", sex or None), ("weight", weight),
                                                   ("height_m", height_m), ("face", face), ("tone", tone), ("eyes", eyes or None), ("ears", ears))
                                 if v is not None}  # fmt: skip
        if not given:
            raise _err("say what to change: age, sex, weight, height_m, face, tone, eyes or ears")
        if height_m is None and ("age" in given or "sex" in given):
            given["height_m"] = 0.0
        if given.get("age", was.age) < P.ADULT:
            given["base_layer"] = True
        try:
            if skin_mm:
                given["skin_mm"] = float(skin_mm)
            if "age" in given or "sex" in given:  # (an older package keeps its own proportions until then)
                given["growth"] = P.Spec.growth
            fields: dict[str, Any] = {**asdict(was), **given}
            spec = P.Spec(**fields)
            before = P.shape(was)[:, 2]
            package, report = P.build(name, spec, characters_dir(), look=bool(look))
        except (ValueError, TypeError) as e:
            raise _err(str(e)) from None
        after = P.shape(spec)[:, 2]
        k = float((after.max() - after.min()) / (before.max() - before.min()))
        hair = dict(c.hairstyle)
        if spec.age < BEARD_AGE:
            hair.pop("beard", None)
            hair.pop("beard_length", None)
        layers = [{**ly, "channels": _rescaled(ly["channels"], k)} for ly in c.layers]
        keys = [replace(x, root=(*(k * v for v in x.root[:3]), x.root[3])) if x.root is not None else x for x in c.keys]
        sewn = next((r for r in self.scene.outfits if r["character"] == name and r["spec"]), None)
        clothes = None if sewn is None else outfit_data(self.scene, sewn)
        off: dict[str, Any] = {}
        if spec.age < P.ADULT and c.tier == "tissue":  # simulated flesh is for grown-ups: back to what they had before it
            off = {"tier": "far", "activation": c.activation, **c.flesh.get("before", {}), "flesh": {}}
        hide, lost = dict(c.hide), []
        if hide:
            from . import hide_make

            try:
                there = hide_make.on_another_body(hide, c.package, package)
            except (OSError, ValueError, KeyError):  # no way to tell where its places are now
                there = {k: v for k, v in hide.items() if k not in ("painted", "rubbed", "copies", "edits")}
            lost = [k for k in hide if k not in there]
            hide = there
        self._tools_write(f"{name} changed", c, **off, hide=hide, package=package, hairstyle=hair, layers=layers, keys=keys, channels=_rescaled(c.channels, k))
        notes: list[str] = []
        if sewn is not None and clothes is not None:  # what they wear is cut again for the new body, and has to be fitted to it
            try:
                notes = put_on(self.scene, clothes, name, sewn["name"])["notes"]
            except ValueError as e:
                notes = [f"the sewn outfit could not be cut for the new body ({e}); dress them again"]
        said = {"notes": [f"its hide lost what was on the old body only: {', '.join(lost)}"]} if lost else {}
        return {"name": name, "package": package, **said, "age": spec.age, **({"outfit_notes": notes} if sewn is not None else {}), "sex": spec.sex, "base_layer": spec.base_layer,
                **{q: report[q] for q in ("height_m", "points", "look") if q in report}}  # fmt: skip


__all__ = ["DRESS_EDITS", "DRESS_READS", "DressCommands", "age_of"]
