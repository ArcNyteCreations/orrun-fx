# SPDX-License-Identifier: GPL-3.0-or-later
"""A story: cards one after another (shots of scenes, videos, pictures, titles) with texts, sounds and subtitles, and where each
of them is in time (docs/STORY.md). Plain data; nothing here draws or renders."""

from __future__ import annotations

import copy
import json
import math
import os
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import options as O

FORMAT_NAME = "orrun-story"
FORMAT_VERSION = 1
ENDING = ".orrstory"
MOST_CARDS, MOST_ITEMS, MOST_BYTES = 10_000, 100_000, 64 * 2**20
MOST_FRAMES = 10_000_000
FACTS = ("fps", "frames", "seconds", "width", "height", "sound", "said")  # what is known of a card's file, kept so a missing file loses no timing
_ID = re.compile(r"[a-z]+[0-9]+\Z")
_MAY_LACK: dict[str, dict] = {
    "cards": {"name": "", "file": "", "settings": {}, "keys": {}, "facts": {}},
    "texts": {"card": "", "settings": {}, "keys": {}},
    "sounds": {"card": "", "name": "", "settings": {}, "keys": {}, "facts": {}},
    "subtitles": {"card": ""},
}
FONTS = (".ttf", ".otf", ".ttc", ".woff", ".woff2")
MIGRATIONS: dict[int, Callable[[dict], dict]] = {}  # old version -> what turns it into the next


class StoryError(ValueError):
    pass


@dataclass
class Story:
    settings: dict = field(default_factory=dict)
    subtitle_look: dict = field(default_factory=dict)
    cards: list[dict] = field(default_factory=list)  # {id, kind, name, file, settings, keys, facts}
    texts: list[dict] = field(default_factory=list)  # {id, card, settings, keys}
    sounds: list[dict] = field(default_factory=list)  # {id, card, file, name, settings, keys, facts}
    subtitles: list[dict] = field(default_factory=list)  # {id, card, start, seconds, text}

    # -- looking things up ------------------------------------------------------------------------------------------
    def setting(self, name: str):
        return self.settings.get(name, O.STORY[name].default)

    @property
    def fps(self) -> float:
        return float(self.setting("fps"))

    @property
    def size(self) -> tuple[int, int]:
        return int(self.setting("width")), int(self.setting("height"))

    def find(self, id: str) -> tuple[str, dict]:
        """(cards, texts, sounds or subtitles; the item) of an id or a card's name."""
        for what in ("cards", "texts", "sounds", "subtitles"):
            for x in getattr(self, what):
                if x["id"] == id:
                    return what, x
        named = [x for x in (*self.cards, *self.sounds) if x.get("name") == id]
        if len(named) == 1:
            return ("cards" if named[0] in self.cards else "sounds"), named[0]
        if named:
            raise StoryError(f"{len(named)} things are named {id!r}; use an id: {', '.join(x['id'] for x in named)}")
        raise StoryError(f"nothing in the story is called {id!r}; its cards are {', '.join(x['id'] for x in self.cards) or 'none yet'}")

    def new_id(self, kind: str) -> str:
        used = {x["id"] for w in ("cards", "texts", "sounds", "subtitles") for x in getattr(self, w)}
        return next(f"{kind}{i}" for i in range(1, len(used) + 2) if f"{kind}{i}" not in used)

    # -- files ------------------------------------------------------------------------------------------------------
    def to_dict(self) -> dict:
        from .. import __version__

        return {"format": {"name": FORMAT_NAME, "version": FORMAT_VERSION, "app": __version__},
                **{k: copy.deepcopy(getattr(self, k)) for k in ("settings", "subtitle_look", "cards", "texts", "sounds", "subtitles")}}

    @classmethod
    def from_dict(cls, data) -> Story:
        """A story from untrusted data; StoryError says what is wrong with it."""
        if not isinstance(data, dict):
            raise StoryError("a story file holds a JSON object")
        head = data.get("format")
        if not isinstance(head, dict) or head.get("name") != FORMAT_NAME:
            raise StoryError("this is not a story file" + (" but a scene: add it to a story as a card" if isinstance(head, dict) and head.get("name") == "orrun-scene" else ""))
        v = head.get("version")
        if isinstance(v, bool) or not isinstance(v, int) or v < 1:
            raise StoryError("the story file doesn't say its version")
        if v > FORMAT_VERSION:
            raise StoryError(f"the story was saved by a newer Orrastra (story version {v}, this one reads up to {FORMAT_VERSION})")
        data = {k: copy.deepcopy(x) for k, x in data.items() if k != "format"}
        while v < FORMAT_VERSION:
            data = MIGRATIONS[v](data)
            v += 1
        if bad := set(data) - {"settings", "subtitle_look", "cards", "texts", "sounds", "subtitles"}:
            raise StoryError(f"the story holds {sorted(map(str, bad))}, which this version doesn't know")
        for what, rest in _MAY_LACK.items():  # written by hand or by a script: what is left out is empty
            for x in data.get(what) or () if isinstance(data.get(what), list) else ():
                if isinstance(x, dict):
                    for k, v in rest.items():
                        x.setdefault(k, copy.deepcopy(v))
        s = cls(**data)
        s.check()
        return s

    def save(self, path, base=None) -> None:
        """``base``: the folder this story's relative files are in now (they are named afresh from the new place)."""
        from ..scene.scene import atomic_write_text

        path = Path(path).expanduser().absolute()
        there = copy.deepcopy(self)
        there.rename(base, path.parent)
        atomic_write_text(path, json.dumps(there.to_dict(), indent=1, ensure_ascii=False, allow_nan=False))
        self.rename(base, path.parent)

    def files(self) -> list[tuple[dict, str]]:
        """Every place that names a file: (the dict, its key)."""
        out = [(x, "file") for x in (*self.cards, *self.sounds) if x.get("file")]
        looks = [self.subtitle_look, *(x.get("settings", {}) for x in (*self.cards, *self.texts))]
        return out + [(s, "font") for s in looks if is_font_file(s.get("font", ""))]

    def rename(self, old, new) -> None:
        """Files named from the folder ``old`` get named from ``new``."""
        for x, k in self.files():
            x[k] = relative(full_path(x[k], old), new)

    @classmethod
    def load(cls, path) -> Story:
        path = Path(path).expanduser()
        try:
            if path.stat().st_size > MOST_BYTES:
                raise StoryError(f"{path.name} is larger than {MOST_BYTES // 2**20} MB; not a story file")
            data = json.loads(path.read_text("utf-8"))
        except OSError as e:
            raise StoryError(f"could not read {path}: {e.strerror or e}") from None
        except StoryError:
            raise
        except (ValueError, RecursionError) as e:
            raise StoryError(f"{path.name} is not a valid story file: {str(e)[:200]}") from None
        return cls.from_dict(data)

    # -- checks -----------------------------------------------------------------------------------------------------
    def check(self) -> None:
        """StoryError when anything is out of its limits."""
        try:
            self._check()
        except StoryError:
            raise
        except ValueError as e:
            raise StoryError(str(e)) from None

    def _check(self) -> None:
        O.check(O.STORY, self.settings, "the story")
        O.check(O.SUBTITLE, self.subtitle_look, "the subtitles' look")
        ids: set[str] = set()
        for what, most in (("cards", MOST_CARDS), ("texts", MOST_ITEMS), ("sounds", MOST_ITEMS), ("subtitles", MOST_ITEMS)):
            rows = getattr(self, what)
            if not isinstance(rows, list) or len(rows) > most:
                raise StoryError(f"{what} is a list of at most {most:,}")
            for x in rows:
                if not isinstance(x, dict) or not isinstance(x.get("id"), str) or not _ID.match(x["id"]) or len(x["id"]) > 32:
                    raise StoryError(f"each of the {what} needs an id like card1")
                if x["id"] in ids:
                    raise StoryError(f"two things have the id {x['id']!r}")
                ids.add(x["id"])
        cards = {c["id"] for c in self.cards}
        for c in self.cards:
            _shape(c, {"id", "kind", "name", "file", "settings", "keys", "facts"})
            if not isinstance(c.get("kind"), str) or c["kind"] not in O.CARDS:
                raise StoryError(f"{c['id']}: a card is one of {', '.join(O.CARDS)}")
            _named(c, c["kind"] != "title")
            _settings(O.CARDS[c["kind"]], c)
            s = full(c)
            if "first" in s and s["last"] < s["first"]:
                raise StoryError(f"{c['id']}: the last {'frame' if c['kind'] == 'scene' else 'number'} ({s['last']}) is before the first ({s['first']})")
            if c["kind"] == "video" and s["to"] and s["to"] <= s["from"]:
                raise StoryError(f"{c['id']}: it ends at {s['to']:g} s, before it starts at {s['from']:g} s")
            if "crop_left" in s and (s["crop_left"] + s["crop_right"] >= 1.0 or s["crop_top"] + s["crop_bottom"] >= 1.0):
                raise StoryError(f"{c['id']}: the crop leaves nothing of the picture")
            if s.get("retime"):
                points = O.pairs(s["retime"])
                if len(points) < 2 or points[0][0] != 0.0 or min(b for _, b in points) < 0.0:
                    raise StoryError(f"{c['id']}: speed changes start at second 0 and need two points or more, e.g. 0:0 2:4")
        for t in self.texts:
            _shape(t, {"id", "card", "settings", "keys"})
            _anchor(t, cards)
            _settings(O.TEXT, t)
        for t in self.sounds:
            _shape(t, {"id", "card", "file", "name", "settings", "keys", "facts"})
            _named(t, True)
            _anchor(t, cards)
            _settings(O.SOUND, t)
        for t in self.subtitles:
            _shape(t, {"id", "card", "start", "seconds", "text"})
            _anchor(t, cards)
            O.TEXT["start"].spec.check(f"{t['id']}: start", t.get("start"))
            O.TEXT["seconds"].spec.check(f"{t['id']}: seconds", t.get("seconds"))
            if not isinstance(t.get("text"), str) or len(t["text"]) > 2000:
                raise StoryError(f"{t['id']}: a subtitle is a text of at most 2,000 letters")
        layout(self)


def _shape(x: dict, keys: set) -> None:
    if bad := set(x) - keys:
        raise StoryError(f"{x['id']} holds {sorted(map(str, bad))}, which this version doesn't know")


def _named(x: dict, file: bool) -> None:
    if not isinstance(x.get("name", ""), str) or len(x.get("name", "")) > 200:
        raise StoryError(f"{x['id']}: a name is a text of at most 200 letters")
    f = x.get("file", "")
    if not isinstance(f, str) or "\x00" in f or len(f) > 4096 or (file and not f.strip()):
        raise StoryError(f"{x['id']}: file is the path of a file")
    facts = x.get("facts", {})
    if not isinstance(facts, dict) or set(facts) - set(FACTS):
        raise StoryError(f"{x['id']}: facts holds {', '.join(FACTS)}")
    for k, v in facts.items():
        if k == "said":
            if not isinstance(v, list) or len(v) > MOST_ITEMS or not all(isinstance(r, list) and len(r) == 3 and _number(r[0]) and _number(r[1]) and isinstance(r[2], str) for r in v):
                raise StoryError(f"{x['id']}: said is a list of [frame, seconds, text]")
        elif k == "sound":
            if not isinstance(v, bool):
                raise StoryError(f"{x['id']}: sound is true or false")
        elif not _number(v) or not 0 <= v <= 1e9 or (k == "fps" and v <= 0):
            raise StoryError(f"{x['id']}: {k} is a number from 0 up")


def _number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _settings(table: dict, x: dict) -> None:
    O.check(table, x.get("settings", {}), x["id"])
    O.check_keys(table, x.get("keys", {}), x["id"])


def _anchor(x: dict, cards: set) -> None:
    if not isinstance(x.get("card", ""), str) or x.get("card", "") not in {"", *cards}:
        raise StoryError(f"{x['id']} is on the card {x.get('card')!r}, which is not there")


def relative(path, folder) -> str:
    """``path`` as the story writes it: from its own folder when it is in or beside it, with / on every system."""
    path = Path(path)
    try:
        r = os.path.relpath(path, folder)
    except ValueError:  # another drive
        return path.as_posix()
    return Path(r).as_posix() if r.count("..") <= 2 else path.as_posix()


def full_path(file: str, base) -> Path:
    p = Path(file).expanduser()
    return p if p.is_absolute() or base is None else Path(os.path.normpath(Path(base) / p))


def is_font_file(name) -> bool:
    """Whether a font setting names a file, and not one of the app's own fonts."""
    return isinstance(name, str) and name.strip().strip('"').lower().endswith(FONTS)


def font_of(name: str, base) -> str:
    """The font as core/letters.py finds it from anywhere."""
    name = name.strip().strip('"')
    return str(full_path(name, base)) if is_font_file(name) else name


# -- settings and their keys -----------------------------------------------------------------------------------------
def table_of(item: dict) -> dict:
    return O.CARDS[item["kind"]] if "kind" in item else O.SOUND if "file" in item else O.TEXT


def full(item: dict) -> dict:
    """Every setting of a card, text or sound, without its keys."""
    return {**_defaults(id(table_of(item)), item), **item.get("settings", {})}


_DEFAULTS: dict[int, dict] = {}


def _defaults(key: int, item: dict) -> dict:
    if key not in _DEFAULTS:
        _DEFAULTS[key] = O.defaults(table_of(item))
    return _DEFAULTS[key]


@lru_cache(maxsize=4096)
def _smooth(text: str):
    from scipy.interpolate import PchipInterpolator

    points = np.array(O.pairs(text), float)
    if len(points) == 1:
        return points, None
    return points, PchipInterpolator(points[:, 0], points[:, 1])


def value(text: str, t):
    """The keys ``text`` at ``t`` (seconds, a number or an array): a smooth way through them that never swings past one, held at both ends."""
    points, f = _smooth(text)
    if f is None:
        return np.full_like(np.asarray(t, float), points[0, 1])[()]
    return f(np.clip(t, points[0, 0], points[-1, 0]))[()]


def at(item: dict, t: float) -> dict:
    """Every setting ``t`` seconds into a card, text or sound."""
    s = full(item)
    for k, text in item.get("keys", {}).items():
        s[k] = float(value(text, t))
    return s


# -- time ------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Clock:
    """Which moment of its source (seconds) a playing card shows at each of its own (seconds)."""

    length: float  # of the source, from its trim to its trim
    speed: float = 1.0
    points: tuple = ()  # (card second, source second), in place of the speed
    smooth: bool = False
    reverse: bool = False
    hold_start: float = 0.0
    hold_end: float = 0.0

    @property
    def playing(self) -> float:
        return self.points[-1][0] if self.points else self.length / self.speed

    @property
    def seconds(self) -> float:
        return self.hold_start + self.playing + self.hold_end

    def source(self, t):
        """Seconds into the source at ``t`` (a number or an array)."""
        p = np.clip(np.asarray(t, float) - self.hold_start, 0.0, self.playing)
        if self.points:
            a = np.array(self.points)
            if self.smooth and len(a) > 2:
                from scipy.interpolate import PchipInterpolator

                s = PchipInterpolator(a[:, 0], a[:, 1])(p)
            else:
                s = np.interp(p, a[:, 0], a[:, 1])
            s = np.clip(s, 0.0, self.length)
        else:
            s = p * self.speed
        return (self.length - s if self.reverse else s)[()]

    def picture(self, t: float, fps: float, n: int, blend: bool = False) -> tuple[int, int, float]:
        """(one of the source's ``n`` pictures, the next, how much of the next is mixed in) at ``t``."""
        x = float(self.source(t)) * fps
        if self.reverse:  # each picture stands from its end to its start
            x = self.length * fps - x
        x = min(max(x, 0.0), n - 1e-6)
        k = min(int(math.floor(x + 1e-6)), n - 1)
        mix = max(0.0, x - k) if blend else 0.0
        a, b = k, min(k + 1, n - 1)
        if self.reverse:
            a, b = n - 1 - a, n - 1 - b
        return a, b, mix

    def when(self, s: float) -> float | None:
        """The first moment of the card that shows ``s`` seconds of the source, None when it never does."""
        if not self.points:
            if not -1e-9 <= s <= self.length + 1e-9:
                return None
            return self.hold_start + (self.length - s if self.reverse else s) / self.speed
        t = np.linspace(self.hold_start, self.hold_start + self.playing, 1 + max(1000, int(self.playing * 200)))
        got = self.source(t) - s
        hit = np.flatnonzero((got[:-1] <= 0) != (got[1:] <= 0)) if len(got) > 1 else np.zeros(0, int)
        if abs(got[0]) < 1e-9:
            return float(t[0])
        if not len(hit):
            return None
        i = int(hit[0])
        return float(t[i] - got[i] * (t[i + 1] - t[i]) / (got[i + 1] - got[i]))


def source_fps(card: dict) -> float:
    return float(full(card)["pictures_a_second"]) if card["kind"] == "sequence" else float(card.get("facts", {}).get("fps") or 24.0)


def clock(card: dict) -> Clock:
    s = full(card)
    if card["kind"] in ("picture", "title"):
        return Clock(float(s["seconds"]))
    if card["kind"] == "video":
        end = float(card.get("facts", {}).get("seconds") or 0.0) or max(s["from"] + 1.0, s["to"])
        stop = min(s["to"], end) if s["to"] else end
        length = max(stop - s["from"], 1.0 / source_fps(card))
    else:
        length = (s["last"] - s["first"] + 1) / source_fps(card)
    return Clock(length, float(s["speed"]), O.pairs(s["retime"]), bool(s["retime_smooth"]), bool(s["reverse"]), float(s["hold_start"]), float(s["hold_end"]))


@dataclass(frozen=True)
class Slot:
    """A card's place: it shows the story's frames ``at`` to ``at + n``, the first ``over`` of them together with the card before."""

    card: dict
    at: int
    n: int
    over: int
    clock: Clock


@dataclass(frozen=True)
class Layout:
    slots: tuple[Slot, ...]
    frames: int
    fps: float

    def slot(self, id: str) -> Slot | None:
        return next((s for s in self.slots if s.card["id"] == id), None)

    def showing(self, i: int) -> list[Slot]:
        """The card (two within a change) at the story's frame ``i``."""
        return [s for s in self.slots if s.at <= i < s.at + s.n]

    @property
    def seconds(self) -> float:
        return self.frames / self.fps


def layout(story: Story) -> Layout:
    fps = story.fps
    out: list[Slot] = []
    at, before = 0, None
    cards = [c for c in story.cards if not c.get("settings", {}).get("mute")]
    for c in cards:
        k, s = clock(c), full(c)
        n = max(1, int(math.floor(k.seconds * fps + 0.5)))
        if n > MOST_FRAMES:
            raise StoryError(f"{c['id']} is {k.seconds:,.0f} seconds long: too long")
        over = 0
        if before is not None and s["change"] != "cut":  # what the card before still has to itself, so that never three show at once
            over = min(int(math.floor(s["change_seconds"] * fps + 0.5)), n - 1, before.n - before.over - 1)
            over = max(0, over)
        before = Slot(c, at - over, n, over, k)
        out.append(before)
        at = before.at + n
    if at > MOST_FRAMES:
        raise StoryError(f"the story is {at / fps:,.0f} seconds long: too long")
    return Layout(tuple(out), at, fps)


def starts(item: dict, lay: Layout) -> float | None:
    """When a text, sound or subtitle begins, in seconds of the story; None when it is left out, or its card is."""
    s = item if "settings" not in item else full(item)
    if s.get("mute"):
        return None
    if not item.get("card"):
        return float(s["start"])
    slot = lay.slot(item["card"])
    return None if slot is None else slot.at / lay.fps + float(s["start"])


def subtitles(story: Story, lay: Layout | None = None) -> list[tuple[float, float, str]]:
    """(start, end, text) of every subtitle in the story's seconds, in order: the typed ones, and what characters say where no
    typed one is."""
    lay = lay or layout(story)
    rows = []
    for t in story.subtitles:
        a = starts(t, lay)
        if a is not None and t["text"].strip():
            rows.append((a, a + float(t["seconds"]), t["text"]))
    typed = list(rows)
    if story.setting("subtitles_said"):
        for slot in lay.slots:
            c = slot.card
            if c["kind"] != "scene" or full(c)["silent"] or full(c)["reverse"]:
                continue
            fps, first = source_fps(c), full(c)["first"]
            for frame, long, text in c.get("facts", {}).get("said", []):
                a, b = (frame - first) / fps, (frame - first) / fps + long
                a, b = max(a, 0.0), min(b, slot.clock.length)
                if b <= a or not text.strip():
                    continue
                t0, t1 = slot.clock.when(a), slot.clock.when(b)
                if t0 is None:
                    continue
                t1 = t1 if t1 is not None and t1 > t0 else slot.n / lay.fps
                x, y = slot.at / lay.fps + t0, slot.at / lay.fps + t1
                if not any(p < y and q > x for p, q, _ in typed):
                    rows.append((x, y, text.strip()))
    end = lay.seconds
    return sorted((max(a, 0.0), min(b, end), t) for a, b, t in rows if a < end and b > 0.0)


# -- pictures --------------------------------------------------------------------------------------------------------
def count(card: dict, k: Clock) -> int:
    """How many pictures lie between a card's trims."""
    s = full(card)
    return int(s["last"] - s["first"] + 1) if "first" in s else max(1, int(round(k.length * source_fps(card))))


def picked(slot: Slot, j: int, fps: float) -> tuple[int, int, float]:
    """Which of its source's pictures a card shows at its own frame ``j`` of the story, as in :meth:`Clock.picture`: scenes and rows of
    pictures by their numbers, videos counted from their trim."""
    s = full(slot.card)
    j -= j % int(s["strobe"])
    a, b, mix = slot.clock.picture(j / fps, source_fps(slot.card), count(slot.card, slot.clock), bool(s["blend_frames"]))
    first = int(s.get("first", 0))
    return first + a, first + b, mix


def used(slot: Slot, fps: float) -> list[int]:
    """The numbers of all the pictures a scene card shows."""
    out: set[int] = set()
    for j in range(slot.n):
        a, b, mix = picked(slot, j, fps)
        out.add(a)
        if mix > 0.0:
            out.add(b)
    return sorted(out)
