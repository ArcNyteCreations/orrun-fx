# SPDX-License-Identifier: GPL-3.0-or-later
"""People who stand, look and talk: the engine commands of docs/plans/talking-character.md (guide: docs/PEOPLE.md).

``new_person`` makes someone by age, ``character_motion`` puts a ready motion on them, ``face_expression``,
``face_blink`` and ``character_look_at`` act with the face and head, ``character_say`` gives them a line with its sound and
lip sync. The face is animation like any other: channels named ``face:jawOpen`` and layers that can be faded, muted
or taken off. Times are scene frames."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from .creator_commands import characters_dir
from .dressing import DRESS_EDITS, DRESS_READS, DressCommands, age_of

PERFORM_READS = ("list_face_expressions", "list_character_motions", "list_hairstyles", "character_face",
                 "save_face_expression", "delete_face_expression", *DRESS_READS)  # (the last two write a file of the user's, not the scene)
PERFORM_EDITS = ("new_person", "character_motion", "face_expression", "face_mouth", "face_shapes", "face_blink", "character_look_at",
                 "character_say", "character_stop_saying", "character_hair", "character_wrinkles", *DRESS_EDITS)  # fmt: skip
PERFORM_COMMANDS = PERFORM_READS + PERFORM_EDITS
MOTIONS = Path(__file__).parent / "data" / "motions"
FACE_KEYS = ("melanin", "redness", "beard", "beard_length", "brows")  # what a new hairstyle leaves as it was
LOOK, BLINK, POSTURE = "look at", "blinks", "posture"


def _both(**kw) -> dict:
    return {f"{k}{side}": v for k, v in kw.items() for side in ("Left", "Right")}


EXPRESSIONS: dict[str, dict[str, float]] = {
    "neutral": {},
    "smile": _both(mouthSmile=0.55, cheekSquint=0.35, eyeSquint=0.2, mouthDimple=0.15),
    "grin": {**_both(mouthSmile=0.85, cheekSquint=0.6, eyeSquint=0.35, mouthUpperUp=0.3), "jawOpen": 0.08},
    "wonder": {**_both(browOuterUp=0.45, eyeWide=0.4, mouthSmile=0.12), "browInnerUp": 0.55, "jawOpen": 0.07},
    "surprise": {**_both(browOuterUp=0.8, eyeWide=0.75), "browInnerUp": 0.8, "jawOpen": 0.3},
    "sad": {**_both(mouthFrown=0.5, browDown=0.1, eyeSquint=0.15), "browInnerUp": 0.7, "mouthShrugLower": 0.25},
    "angry": {**_both(browDown=0.8, eyeSquint=0.35, noseSneer=0.35, mouthPress=0.35), "jawForward": 0.1},
    "afraid": {**_both(eyeWide=0.7, browOuterUp=0.3, mouthStretch=0.4), "browInnerUp": 0.85, "jawOpen": 0.12},
    "thinking": {**_both(browDown=0.25, eyeSquint=0.25, mouthPress=0.2), "mouthLeft": 0.2},
}
FEELING = {"smile": {"joy": 0.5}, "grin": {"joy": 0.8}, "wonder": {"amazement": 0.6}, "surprise": {"amazement": 1.0},
           "sad": {"sadness": 0.7}, "angry": {"anger": 0.7}, "afraid": {"fear": 0.7}}  # fmt: skip
OURS = ("eyeLook", "eyeBlink", "eyeWide")  # the lip sync leaves gaze, blinks and wide eyes to the other commands


def _err(msg: str):
    from ..core.commands import CommandError

    return CommandError(msg)


def _number(what: str, v, lo: float, hi: float) -> float:
    try:
        x = float(v)
    except (TypeError, ValueError):
        raise _err(f"{what} must be a number") from None
    if not lo <= x <= hi:
        raise _err(f"{what} must be {lo:g} to {hi:g}")
    return x


def _put(old, keys: list, a: float, b: float) -> list:
    """Channel keys with those between frames ``a`` and ``b`` replaced by ``keys``."""
    from ..anim import keys as K
    from ..anim.curve import channel_parts

    kept = [k for k in (channel_parts(old)[0] if old is not None else []) if not a - 1e-6 <= K.frame(k) <= b + 1e-6]
    return sorted([*kept, *keys], key=K.frame)


def _whole(old, a: float, b: float) -> tuple[float, float]:
    """The range ``a`` to ``b`` made longer so that it cuts no blink of ``old`` in two."""
    from ..anim import keys as K
    from ..anim.curve import channel_parts, value_at

    if old is None:
        return a, b
    open_ = [K.frame(k) for k in channel_parts(old)[0] if abs(float(K.value(k))) < 1e-6]
    if float(value_at(old, a)) > 1e-6:
        a = max((f for f in open_ if f <= a), default=a)
    if float(value_at(old, b)) > 1e-6:
        b = min((f for f in open_ if f >= b), default=b)
    return a, b


def blink_frames(start: float, end: float, fps: float, every: float, seed: int) -> list[float]:
    """When someone blinks between two frames: uneven gaps round ``every`` seconds, as people do."""
    rng = np.random.default_rng(seed)
    out, f = [], start + fps * every * rng.uniform(0.2, 0.8)
    while f < end:
        out.append(float(round(f)))
        f += fps * max(0.8, every * float(rng.lognormal(-0.08, 0.4)))
    return out


def blink_keys(f: float, fps: float, amount: float = 1.0) -> list:
    """One blink: shut in 70 ms, open again in 170 ms."""
    from ..anim import keys as K

    return [K.make(f, 0.0, "ease"), K.make(f + 0.07 * fps, amount, "ease"), K.make(f + 0.10 * fps, amount, "ease"),
            K.make(f + 0.27 * fps, 0.0, "ease")]  # fmt: skip


def _first_seconds(path: Path, seconds: float) -> Path:
    """The start of a BVH clip as a file of its own (kept beside the characters, so an import is worked out once)."""
    head, _, rest = path.read_text(encoding="utf-8").partition("MOTION\n")
    lines = rest.splitlines()
    step = float(lines[1].split(":")[1])
    n = min(int(np.ceil(seconds / step)) + 1, len(lines) - 2)
    out = characters_dir() / "motions" / f"{path.stem}-{n}.bvh"
    text = head + "\n".join(["MOTION", f"Frames: {n}", lines[1], *lines[2 : 2 + n]]) + "\n"
    if not out.is_file() or out.read_text(encoding="utf-8") != text:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
    return out


class PerformCommands(DressCommands):
    """Mixed into the Engine."""

    if TYPE_CHECKING:
        scene: Any
        _undo: list

        def _box_at(self, b, frame: float) -> Any: ...
        def _find(self, name: str) -> Any: ...
        def _tools_write(self, label: str, c, **fields) -> None: ...
        def _creator_label(self, label: str) -> None: ...
        def create_object(self, *args: Any, **kwargs: Any) -> Any: ...
        def char_rig_import_motion(self, *args: Any, **kwargs: Any) -> Any: ...

    def _face_of(self, name: str):
        """(character, its Face, character frames per scene frame)."""
        from . import face as F

        c = next((x for x in self.scene.characters if x.name == name), None)
        if c is None:
            raise _err(f"no character named {name!r}")
        try:
            face = F.find(c.package)
        except (OSError, ValueError, KeyError) as e:
            raise _err(f"{name}: its face can't be read: {e}") from None
        if face is None:
            raise _err(f"{name} has no face that moves; people made with new_person have one, and so do bodies "
                       "imported from an FBX that holds face shapes")
        return c, face, float(c.fps) / float(self.scene.settings.fps)

    def _face_layer(self, c, layer: str, channels: dict, label: str, mode: str = "add", **fields) -> None:
        layers = [dict(x) for x in c.layers if x["name"] != layer]
        was = next((x for x in c.layers if x["name"] == layer), {"weight": 1.0, "mute": False})
        if channels:
            layers.append({"name": layer, "mode": mode, "weight": was["weight"], "mute": was["mute"], "channels": channels})
        self._tools_write(label, c, layers=layers, **fields)

    # -- reads ----------------------------------------------------------------------------------------------------
    def list_face_expressions(self) -> dict[str, Any]:
        """The ready expressions and ``mouths``, the mouth's shapes for talking (each a set of ARKit face shapes, 0 to 1), those you
        saved yourself (``own``), and the names of all 52 shapes."""
        from .face_rig import MOUTHS
        from .person import data

        return {"expressions": EXPRESSIONS, "mouths": MOUTHS, "own": self._own_faces(), "shapes": [str(n) for n in data()["face_names"]]}

    def _own_faces(self) -> dict[str, dict[str, float]]:
        from ..core.commands import CommandError
        from .person import data

        known, out = {str(n) for n in data()["face_names"]}, {}
        for x in self.list_setting_presets("face")["presets"]:  # ty: ignore[missing-attribute]
            try:
                got = self._read_preset(x["name"], "face")  # ty: ignore[missing-attribute]
                out[x["name"]] = {n: min(max(float(v), 0.0), 1.0) for n, v in got.items() if n in known}
            except (ValueError, TypeError, CommandError):  # a file somebody edited: the others still work
                continue
        return out

    def save_face_expression(self, name: str, expression: str, frame: float = 0.0, overwrite: bool = False) -> dict[str, Any]:
        """Keep the face of character ``name`` at ``frame`` as an expression of your own, called ``expression``, for anyone whose
        face moves, in any scene. Blinks and where the eyes look are left out. A name that is taken is refused unless ``overwrite``."""
        import json

        if expression.strip().lower() in EXPRESSIONS:
            raise _err(f"{expression!r} is one of the ready expressions; pick another name")
        got = {n: v for n, v in self.character_face(name, frame)["shapes"].items() if not n.startswith(("eyeLook", "eyeBlink"))}
        f = self._preset_file(expression, "face")  # ty: ignore[missing-attribute]
        if f.stem.lower() in EXPRESSIONS:
            raise _err(f"{f.stem!r} is one of the ready expressions; pick another name")
        if f.exists() and not overwrite:
            raise _err(f"there is an expression {f.stem!r} already: use overwrite to replace it")
        f.parent.mkdir(parents=True, exist_ok=True)
        part = f.with_suffix(".part")
        part.write_text(json.dumps({"format": 1, "kind": "face", "name": f.stem, "settings": got}, indent=1), encoding="utf-8")
        part.replace(f)
        return {"expression": f.stem, "shapes": got}

    def delete_face_expression(self, expression: str) -> dict[str, Any]:
        """Throw away an expression you saved (``save_face_expression``). Faces that use it keep their keys."""
        self.delete_setting_preset(expression, "face")  # ty: ignore[missing-attribute]
        return {"deleted": expression}

    def face_mouth(self, name: str, shape: str, frame: float = 0.0, amount: float = 1.0, seconds: float = 0.12) -> dict[str, Any]:
        """Give the mouth of character ``name`` a shape for talking (``list_face_expressions``, "mouths": ah, ee, oh, "m b p" ...) at
        ``amount`` 0 to 1, reached at ``frame`` after ``seconds``; it holds until the next one ("rest" shuts it). The rest of the
        face stays. One undo step."""
        from .face import CHANNEL
        from .face_rig import MOUTH_SHAPES, MOUTHS

        c, _face, s = self._face_of(name)
        if shape not in MOUTHS:
            raise _err(f"no mouth shape {shape!r}; there is {', '.join(MOUTHS)}")
        k = _number("amount", amount, 0.0, 1.0)
        want = {n: 0.0 for n in sorted(MOUTH_SHAPES) if CHANNEL + n in c.channels} | {n: k * v for n, v in MOUTHS[shape].items()}
        if want:
            self._face_keys(c, want, _number("frame", frame, 0.0, 1e6) * s, _number("seconds", seconds, 0.0, 60.0), f"{shape} on {name}")
        return self.character_face(name, frame)

    def list_character_motions(self) -> dict[str, Any]:
        """The ready motions for ``character_motion``: name, what it is, seconds, and whom to credit."""
        return {"motions": json.loads((MOTIONS / "motions.json").read_text(encoding="utf-8"))}

    def list_hairstyles(self) -> dict[str, Any]:
        """The hairstyles for ``character_hair`` with their usual settings, the named hair colours (melanin and redness, 0 to
        1), and the beards and brows for ``character_facial_hair``."""
        from .hairdo import BEARDS, BROWS, COLOURS, COUNT, STYLES

        return {"styles": STYLES, "colours": {k: {"melanin": m, "redness": r} for k, (m, r) in COLOURS.items()}, "count": COUNT,
                "beards": list(BEARDS), "brows": list(BROWS)}  # fmt: skip

    def character_face(self, name: str, frame: float = 0.0) -> dict[str, Any]:
        """The face of character ``name`` at ``frame``: the shapes that are on and how much, the layers that move it,
        and the lines it says."""
        from .face import CHANNEL, weights_at

        c, face, s = self._face_of(name)
        w = weights_at(c, face, float(frame) * s / float(c.fps))
        return {"name": name, "shapes": {n: round(float(v), 4) for n, v in zip(face.names, w, strict=True) if v > 1e-4},
                "layers": [ly["name"] for ly in c.layers if any(p.startswith(CHANNEL) for p in ly["channels"])],
                "speech": [{**x, "start": x["start"] / s} for x in c.speech]}  # fmt: skip

    # -- who ------------------------------------------------------------------------------------------------------
    def new_person(self, name: str, age: float | str = 25.0, sex: str = "female", weight: float = 0.5, height_m: float = 0.0,
                   face: dict | None = None, tone: float = 0.3, eyes: str = "brown", shirt: list | None = None,
                   shorts: list | None = None, base_layer: bool = True, position: list | None = None,
                   skin_mm: float = 0.0, look: bool = True, ears: bool = True) -> dict[str, Any]:  # fmt: skip
        """Make a posable person of any ``age`` (1 to 90 years, or by name: ``list_ages``) with a face that moves: ``sex`` female or male,
        ``weight`` 0 thin to 1 heavy, ``height_m`` (0: usual for the age), ``face`` a blend of face types such as
        {"african": 1, "asian": 1}, ``tone`` 0 the palest skin to 1 the darkest, ``eyes`` brown, hazel, green, blue,
        grey or dark. They wear a T-shirt and shorts (``shirt`` and ``shorts``: colours, 0 to 1 each) that are part of
        the body; an adult can go without (``base_layer`` false), someone under 18 can't. ``skin_mm``: the skin's
        detail, 0.3 to 4 (0: 1 mm). ``look`` false leaves the skin's colours out (quicker), ``ears`` false makes
        the sides of the head smooth. About 15 s, and one to
        three minutes more for the look. One undo step."""
        from . import person as P
        from .body_look import SKIN_MM_RANGE

        if name in self.scene.object_names():
            raise _err(f"object {name!r} already exists")
        if skin_mm and not SKIN_MM_RANGE[0] <= skin_mm <= SKIN_MM_RANGE[1]:
            raise _err(f"skin_mm must be {SKIN_MM_RANGE[0]} to {SKIN_MM_RANGE[1]}, or 0")
        colours: dict[str, Any] = {}
        for k, v in (("shirt", shirt), ("shorts", shorts)):
            if v is not None:
                if len(v) != 3:
                    raise _err(f"{k} is a colour: three numbers from 0 to 1")
                colours[k] = tuple(_number(k, x, 0.0, 1.0) for x in v)
        try:
            spec = P.Spec(age_of(age), str(sex), float(weight), float(height_m), dict(face or {}), float(tone), str(eyes),
                          bool(base_layer), skin_mm=float(skin_mm), ears=bool(ears), **colours)  # fmt: skip
            package, report = P.build(name, spec, characters_dir(), look=bool(look))
        except (ValueError, TypeError) as e:
            raise _err(str(e)) from None
        self.create_object("character", name, package=package, tier="far",
                           position=list(position or [0.0, 0.0, 0.0]))  # fmt: skip
        self._creator_label(f"new person {name}")
        return {"name": name, "package": package, "age": spec.age, "sex": spec.sex, "base_layer": spec.base_layer,
                **{k: report[k] for k in ("height_m", "points", "fit_p90_mm", "look") if k in report}}  # fmt: skip

    def character_hair(self, name: str, style: str = "bob", colour: str = "", settings: dict | None = None) -> dict[str, Any]:
        """Give character ``name`` a hairstyle (``list_hairstyles``; "none" takes it off) in a named ``colour``.
        ``settings`` change the style: ``length`` (in eye-to-crown heights: of a hair for short and tied styles, how far the
        ends hang under the eyes for the others), ``fringe`` 0 none to 1 deep, ``part`` -1 to 1 where the parting is, ``wave`` and ``curl`` 0 to 1,
        ``volume``, ``melanin`` and ``redness`` 0 to 1, ``count`` of hairs, ``seed``. It moves with the head, by the hair
        solver. Settings not named keep what they were. One undo step."""
        from .hairdo import COLOURS, settings_of
        from .person import spec_of

        c, _face, _s = self._face_of(name)
        if style == "none":
            new: dict = {k: v for k, v in c.hairstyle.items() if k in FACE_KEYS}  # beard and brows stay, in their colour
        else:
            new = {**(c.hairstyle if c.hairstyle.get("style") == style else
                      {k: v for k, v in c.hairstyle.items() if k in ("count", *FACE_KEYS)}), "style": style}  # fmt: skip
            if colour:
                if colour not in COLOURS:
                    raise _err(f"no hair colour {colour!r}; there is {', '.join(COLOURS)}")
                new["melanin"], new["redness"] = COLOURS[colour]
            new |= dict(settings or {})
        try:
            who = spec_of(c.package)
            full = settings_of(new, who.age if who else 0.0)
        except (TypeError, ValueError) as e:
            raise _err(str(e)) from None
        self._tools_write(f"hair of {name}", c, hairstyle=new)
        return {"name": name, "hair": full}

    def character_wrinkles(self, name: str, strength: float | None = None, regions: dict | None = None,
                           curves: dict | None = None) -> dict[str, Any]:  # fmt: skip
        """How strongly the skin of an imported face creases as it moves (a Character Creator 4 body exported with its
        Expression Wrinkles). ``strength`` 0 to 2: all of it, times the file's own. ``regions``: the same for single ones,
        {"blink": 0.5}; ``curves`` 0.25 to 2: above 1 a region's creases come later in the move, below 1 sooner. Regions:
        brow_raise, brow_drop, blink, squint, nose, cheek_raise, nose_crease, purse_lips, smile, mouth_stretch, chin, jaw, neck.
        What isn't named stays as it was; with nothing named it only tells. The creases show in Rendered view and in
        renders. One undo step."""
        from . import body_look
        from .wrinkles import settings_of

        c, _face, _s = self._face_of(name)
        look = body_look.reopen(str(Path(c.package).parent / body_look.FOLDER))
        if look is None or not look.creases:
            raise _err(f"{name} has no moving wrinkles: its file brought none")
        if strength is None and not regions and not curves:
            return {"name": name, "wrinkles": settings_of(c.wrinkles)}
        try:
            new = dict(c.wrinkles)
            if strength is not None:
                new["strength"] = strength
            for k, got in (("regions", regions), ("curves", curves)):
                if got:
                    new[k] = {**new.get(k, {}), **got}
            full = settings_of(new)
        except (TypeError, ValueError) as e:
            raise _err(str(e)) from None
        self._tools_write(f"wrinkles of {name}", c, wrinkles=new)
        return {"name": name, "wrinkles": full}

    def character_motion(self, name: str, motion: str = "stand", frame: float = 0.0, seconds: float = 0.0) -> dict[str, Any]:
        """Put a ready motion (``list_character_motions``) on character ``name`` from ``frame``, all of it or its first
        ``seconds``: motion capture of a real person fitted to this body, as pose keys. A layer "posture" lets the arms
        hang and the feet stand as they did on that person; mute or fade it to taste. One undo step."""
        import copy

        from . import gaze
        from .motion_import import motion_of

        shelf = {m["name"]: m for m in PerformCommands.list_character_motions(self)["motions"]}
        if motion not in shelf:
            raise _err(f"no motion {motion!r}; there is {', '.join(sorted(shelf))}")
        m = shelf[motion]
        at = _number("frame", frame, 0.0, 1e6) / float(self.scene.settings.fps)
        long = _number("seconds", seconds, 0.0, 3600.0)
        path = _first_seconds(MOTIONS / m["file"], long) if long and long < m["seconds"] else MOTIONS / m["file"]
        before = len(self._undo)
        got = self.char_rig_import_motion(name, str(path), start=at)
        c = self._find(name)
        if m.get("posture") and gaze.has_limbs(c):
            clip = motion_of(str(path))[0]
            p, n = clip.positions, list(clip.names)
            across = p[:, n.index("LeftHip")] - p[:, n.index("RightHip")]
            across[:, 2] = 0.0
            x = across / np.linalg.norm(across, axis=1, keepdims=True)
            y = np.cross([0.0, 0.0, 1.0], x)
            limbs = {}
            for s, side in (("l", "Left"), ("r", "Right")):
                for limb, a, b in (("arm", "Shoulder", "Wrist"), ("leg", "Hip", "Ankle")):
                    d = p[:, n.index(side + b)] - p[:, n.index(side + a)]
                    limbs[f"{s}_{limb}"] = np.stack([(d * x).sum(1), (d * y).sum(1), d[:, 2]], 1).mean(0)
            bare = copy.copy(c)  # as the motion alone leaves it
            object.__setattr__(bare, "layers", [ly for ly in c.layers if ly["name"] not in {POSTURE, LOOK, *(x["name"] for x in c.speech)}])
            channels = gaze.posture(bare, limbs, at * float(c.fps))
            layers = [ly for ly in c.layers if ly["name"] != POSTURE]
            self._tools_write(f"posture of {name}", c, layers=[
                {"name": POSTURE, "mode": "add", "weight": 1.0, "mute": False, "channels": channels}, *layers])  # fmt: skip
        del self._undo[before + 1:]  # one step for both
        self._creator_label(f"{motion} motion on {name}")
        return {"name": name, "motion": motion, "credit": m["credit"], "keys": got["imported"],
                "end": got["end"] * float(self.scene.settings.fps)}  # fmt: skip

    # -- the face -------------------------------------------------------------------------------------------------
    def face_shapes(self, name: str, shapes: dict, frame: float = 0.0, seconds: float = 0.3) -> dict[str, Any]:
        """Key single face shapes ({"jawOpen": 0.4, ...}, 0 to 1) of character ``name``: from what they are ``seconds``
        before ``frame`` to these values at ``frame``. The rest hold. One undo step."""
        c, face, s = self._face_of(name)
        bad = sorted(set(shapes) - set(face.names))
        if bad:
            raise _err(f"unknown face shapes {bad}; list_face_expressions names all of them")
        want = {n: _number(n, v, 0.0, 1.0) for n, v in shapes.items()}
        self._face_keys(c, want, _number("frame", frame, 0.0, 1e6) * s, _number("seconds", seconds, 0.0, 60.0),
                        f"face of {name}")  # fmt: skip
        return self.character_face(name, frame)

    def _face_keys(self, c, want: dict, at: float, seconds: float, label: str) -> None:
        from ..anim import keys as K
        from ..anim.curve import value_at
        from .face import CHANNEL

        channels = dict(c.channels)
        a = max(0.0, at - seconds * float(c.fps))
        for n, v in want.items():
            old = channels.get(CHANNEL + n)
            now = float(value_at(old, a)) if old is not None else 0.0
            new = [K.make(at, v, "ease")] if at - a < 1e-6 else [K.make(a, now, "ease"), K.make(at, v, "ease")]
            channels[CHANNEL + n] = _put(old, new, a, at)
        self._tools_write(label, c, channels=channels)

    def face_expression(self, name: str, expression: str, frame: float = 0.0, amount: float = 1.0,
                        seconds: float = 0.4) -> dict[str, Any]:  # fmt: skip
        """Give character ``name`` a ready expression, or one of your own (``list_face_expressions``), at ``amount`` 0 to 1, reached at
        ``frame`` after ``seconds``; it holds until the next one ("neutral" ends it). Lips, blinks and gaze play on
        top of it. One undo step."""
        from .face import CHANNEL

        c, _face, s = self._face_of(name)
        every = {**self._own_faces(), **EXPRESSIONS}
        if expression not in every:
            raise _err(f"no expression {expression!r}; there is {', '.join(every)}")
        k = _number("amount", amount, 0.0, 1.0)
        used = {n for e in every.values() for n in e}
        want = {p[len(CHANNEL):]: 0.0 for p in c.channels if p.startswith(CHANNEL) and p[len(CHANNEL):] in used}
        want |= {n: k * v for n, v in every[expression].items()}
        if want:
            self._face_keys(c, want, _number("frame", frame, 0.0, 1e6) * s, _number("seconds", seconds, 0.0, 60.0),
                            f"{expression} on {name}")  # fmt: skip
        return self.character_face(name, frame)

    def face_blink(self, name: str, start: float = 0.0, end: float = 240.0, every: float = 3.5, at: list | None = None,
                   seed: int = 0) -> dict[str, Any]:  # fmt: skip
        """Character ``name`` blinks between frames ``start`` and ``end``, about once in ``every`` seconds and unevenly,
        as people do (``seed`` picks another pattern), or exactly at the frames ``at``. Replaces its blinks there. One
        undo step."""
        from .face import CHANNEL

        c, _face, s = self._face_of(name)
        a, b = _number("start", start, 0.0, 1e6), _number("end", end, 0.0, 1e6)
        if b <= a:
            raise _err("end must be after start")
        fps = float(self.scene.settings.fps)
        when = sorted(_number("at", f, a, b) for f in at) if at else blink_frames(a, b, fps, _number("every", every, 0.8, 60.0), int(seed))
        old = next((x["channels"] for x in c.layers if x["name"] == BLINK), {})
        keys: list = []
        for f in when:
            new = blink_keys(f * s, float(c.fps))
            if not keys or new[0][0] > keys[-1][0]:
                keys += new
        channels = {}
        for n in ("eyeBlinkLeft", "eyeBlinkRight"):
            was = old.get(CHANNEL + n)
            channels[CHANNEL + n] = _put(was, keys, *_whole(was, a * s, max([b * s, *(k[0] for k in keys[-1:])])))
        self._face_layer(c, BLINK, {k: v for k, v in channels.items() if v}, f"blinks on {name}")
        return {"name": name, "blinks": when}

    def character_look_at(self, name: str, target: list | str, frame: float = 0.0, seconds: float = 0.7, hold: float = 0.0,
                          head: float = 0.7, blink: bool = True) -> dict[str, Any]:  # fmt: skip
        """Character ``name`` turns their gaze to ``target`` ([x, y, z] in metres, or an object's name) at ``frame``: the
        eyes go first, the head follows over ``seconds`` and takes ``head`` (0 to 1) of the turn, and the eyes stay on
        the target while the body moves. They look for ``hold`` seconds (0: to the end of their motion), then keep the
        head there. Looks that came after ``frame`` are replaced. ``blink``: a small blink as the gaze goes, as people do.
        Someone whose face doesn't move turns neck and head only. One undo step."""
        from . import face as F
        from . import gaze

        c = next((x for x in self.scene.characters if x.name == name), None)
        if c is None:
            raise _err(f"no character named {name!r}")
        try:
            face = F.find(c.package) or gaze.still_face(c)
        except (OSError, ValueError, KeyError) as e:
            raise _err(f"{name}: its face can't be read: {e}") from None
        s = float(c.fps) / float(self.scene.settings.fps)
        if isinstance(target, str):
            from . import places

            made = None if target in self.scene.object_names() else places.shape(self, target, float(frame))
            obj = made[0] if made else self._find(target)
            boxed = any(obj is b for b in (*self.scene.rigid_boxes, *self.scene.animated_boxes))
            corners = self._box_at(obj, float(frame)) if boxed else None  # where it is then
            at = 0.5 * (made[1].lo + made[1].hi) if made else corners.mean(0) if corners is not None else getattr(obj, "position", None)
            if at is None:
                raise _err(f"{target!r} has no place to look at; give [x, y, z]")
            if any(obj is c for c in self.scene.characters):
                at = gaze.head_place(obj, float(frame) / float(self.scene.settings.fps))
        else:
            at = target
            if len(at) != 3:
                raise _err("target is [x, y, z] in metres, or an object's name")
        at = np.array([_number("target", x, -1e5, 1e5) for x in at])
        share = _number("head", head, 0.0, 1.0)
        a = _number("frame", frame, 0.0, 1e6) * s
        turn = _number("seconds", seconds, 0.05, 30.0) * float(c.fps)
        stay = _number("hold", hold, 0.0, 3600.0) * float(c.fps)
        last = max([k.time * float(c.fps) for k in c.keys], default=0.0)
        end = a + turn + stay if stay else max(last, a + 2 * turn)
        old = next((x["channels"] for x in c.layers if x["name"] == LOOK), {})
        try:
            channels, info = gaze.look(c, face, at, a, turn, end, share, old, bool(blink))
            if isinstance(face, gaze.StillFace):
                channels = {n: k for n, k in channels.items() if not n.startswith(F.CHANNEL)}
        except gaze.CantLook as e:
            raise _err(f"{name}: {e}") from None
        self._face_layer(c, LOOK, channels, f"{name} looks")
        return {"name": name, "target": at.tolist(), "end": end / s, **info}

    # -- the voice ------------------------------------------------------------------------------------------------
    def character_say(self, name: str, text: str = "", voice: str = "", sound: str = "", frame: float = 0.0,
                      feeling: str = "", strength: float = 1.0, volume: float = 1.0, language: str = "English",
                      head: float = 1.0) -> dict[str, Any]:  # fmt: skip
        """Character ``name`` says a line from ``frame``, with lip sync. Give a recording (``sound``: a WAV), or ``text``
        and a description of the ``voice`` ("a ten year old girl, clear and soft, full of wonder"): then the voice is
        made up from that description (Qwen3-TTS; no real person's voice is copied). ``feeling`` (an expression's name)
        colours how the mouth moves, ``strength`` how far. ``head``: how much the head moves with the voice (0 not at all, 1 as people's
        do); the eyes stay on what they look at. The line's face is a layer named after it, its sound goes
        into rendered videos. One undo step. Needs the audio2face component, and qwen3-tts for ``text``."""
        from ..anim import keys as K
        from ..audio import wav
        from ..audio.voice import lipsync, tts
        from .face import CHANNEL

        c, face, s = self._face_of(name)
        k = _number("strength", strength, 0.0, 2.0)
        vol = _number("volume", volume, 0.0, 4.0)
        a = _number("frame", frame, 0.0, 1e6) * s
        if feeling and feeling not in EXPRESSIONS:
            raise _err(f"no feeling {feeling!r}; there is {', '.join(EXPRESSIONS)}")
        if not sound and not (text.strip() and voice.strip()):
            raise _err("give a recording (sound), or the text and a description of the voice")
        try:
            if sound:
                x, rate = wav.read(sound)
                path = Path(sound).resolve()
            else:
                key = hashlib.sha256(json.dumps([text, voice, language, tts.DESIGN_MODEL]).encode()).hexdigest()[:16]
                path = characters_dir() / "lines" / f"{key}.wav"
                if path.is_file():
                    x, rate = wav.read(path)
                else:
                    got, rate = tts.design(text, voice, language)
                    wav.write(path, got, rate, 24)
                    x, rate = wav.read(path)
            x = np.asarray(x, float)
            track = lipsync.track(x.mean(1) if x.ndim == 2 else x, rate, FEELING.get(feeling)).worn(face.mouth())
        except (OSError, ValueError, tts.TTSError, lipsync.LipSyncError) as e:
            raise _err(str(e)) from None
        n = int(np.ceil(track.seconds * float(c.fps)))
        w = np.clip(k * track.at(np.arange(n + 1) / float(c.fps)), 0.0, 1.0)
        fade = np.clip(np.minimum(np.arange(n + 1), n - np.arange(n + 1)) / (0.12 * float(c.fps)), 0.0, 1.0)
        w *= fade[:, None]
        channels = {CHANNEL + q: [K.make(a + i, round(float(v), 4), "linear") for i, v in enumerate(w[:, j])]
                    for j, q in enumerate(track.names)
                    if q in face.index and not q.startswith(OURS) and w[:, j].max() > 0.01}  # fmt: skip
        nod = _number("head", head, 0.0, 3.0)
        if nod:
            from . import gaze, talk

            first = max(0, int(np.floor(a - talk.BREATH_SECONDS * float(c.fps))))
            frames = np.arange(first, int(np.ceil(a)) + n + int(0.5 * float(c.fps)) + 1, dtype=float)
            turns = nod * talk.head_turns(x.mean(1) if x.ndim == 2 else x, rate, (frames - a) / float(c.fps), len(x) % 9973)
            turns[[0, -1]] = 0.0
            channels |= gaze.nods(c, turns, frames) | gaze.held(turns, frames)
        taken = {x["name"] for x in c.speech} | {x["name"] for x in c.layers}
        line = next(f"line {i}" for i in range(1, 10**6) if f"line {i}" not in taken)
        said = {"name": line, "sound": str(path), "start": a, "volume": vol, "text": text}
        self._face_layer(c, line, channels, f"{name} says a line", speech=[*c.speech, said])
        return {"name": name, "line": line, "sound": str(path), "seconds": round(len(x) / rate, 3),
                "start": float(frame), "end": float(frame) + n / s, "shapes": sorted(p[len(CHANNEL):] for p in channels if p.startswith(CHANNEL) and not p[len(CHANNEL):].startswith(OURS))}  # fmt: skip

    def character_stop_saying(self, name: str, line: str) -> dict[str, Any]:
        """Take a line (its name from ``character_say``) and its lip sync off character ``name``. One undo step."""
        c, _face, _s = self._face_of(name)
        if not any(x["name"] == line for x in c.speech):
            raise _err(f"{name} has no line {line!r}; there is {[x['name'] for x in c.speech]}")
        self._face_layer(c, line, {}, f"{name}: {line} off", speech=[x for x in c.speech if x["name"] != line])
        return {"name": name, "lines": [x["name"] for x in c.speech]}


__all__ = ["EXPRESSIONS", "PERFORM_COMMANDS", "PERFORM_EDITS", "PERFORM_READS", "PerformCommands"]
