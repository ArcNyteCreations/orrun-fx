# SPDX-License-Identifier: GPL-3.0-or-later
"""Changing a story, one step of undo at a time. The commands (commands.py) and the strip in the app both go through here."""

from __future__ import annotations

import copy
import functools
import threading
from pathlib import Path

from . import captions, shots, sources, words
from . import model as M
from . import options as O

UNDO = 200
LONG = O.LONG
LISTS = ("cards", "texts", "sounds", "subtitles")


def _step(label: str):
    """All or nothing: the story is checked afterwards, and put back when anything is wrong."""

    def wrap(fn):
        @functools.wraps(fn)
        def run(self, *a, **kw):
            with self.lock:
                before = copy.deepcopy(self.story)
                try:
                    got = fn(self, *a, **kw)
                    self.story.check()
                except BaseException as e:
                    self.story = before
                    if isinstance(e, ValueError) and not isinstance(e, M.StoryError):
                        raise M.StoryError(str(e)) from None
                    raise
                if self.story != before:
                    self.undone.clear()
                    self.done.append((label, before))
                    del self.done[:-UNDO]
                    self.changes += 1
                return got

        return run

    return wrap


class Editor:
    """A story being worked on: the file it belongs to, and its steps back and forward."""

    def __init__(self, story: M.Story | None = None, path=None):
        self.story = story or M.Story()
        self.path = Path(path).expanduser().absolute() if path else None
        self.done: list[tuple[str, M.Story]] = []
        self.undone: list[tuple[str, M.Story]] = []
        self.changes = 0  # counts every change, undo too
        self.saved = 0  # ``changes`` when it was last saved
        self.lock = threading.RLock()  # the window and a command (an AI's script) may both be at it

    # -- the file ---------------------------------------------------------------------------------------------------
    @classmethod
    def open(cls, path) -> Editor:
        return cls(M.Story.load(path), path)

    @property
    def base(self) -> Path | None:
        return self.path.parent if self.path else None

    @property
    def unsaved(self) -> bool:
        return self.changes != self.saved

    def save(self, path=None) -> Path:
        to = Path(path).expanduser().absolute() if path else self.path
        if to is None:
            raise M.StoryError("the story has no file yet: say where to save it, e.g. film.orrstory")
        if to.suffix.lower() != M.ENDING:
            to = to.with_name(to.name + M.ENDING)
        old = self.base
        try:
            self.story.save(to, old)
        except OSError as e:
            raise M.StoryError(f"could not write {to}: {e.strerror or e}") from None
        if old != to.parent:  # the steps back name their files from the old place
            for _, s in (*self.done, *self.undone):
                s.rename(old, to.parent)
        self.path, self.saved = to, self.changes
        return to

    def copy(self) -> M.Story:
        """The story as it is now, to draw or export while it goes on being changed."""
        with self.lock:
            return copy.deepcopy(self.story)

    def ready(self) -> Path:
        """The story's file, for what is kept beside it."""
        if self.path is None:
            raise M.StoryError("save the story first: its rendered frames are kept beside it")
        return self.path

    # -- undo -------------------------------------------------------------------------------------------------------
    def undo(self) -> str:
        return self._back(self.done, self.undone, "undo")

    def redo(self) -> str:
        return self._back(self.undone, self.done, "redo")

    def _back(self, a, b, word: str) -> str:
        if not a:
            raise M.StoryError(f"nothing to {word} in the story")
        with self.lock:
            label, story = a.pop()
            b.append((label, self.story))
            self.story = story
            self.changes += 1
        return label

    # -- adding -----------------------------------------------------------------------------------------------------
    def _file(self, file: str) -> tuple[Path, str]:
        path = M.full_path(file, self.base).absolute()
        return path, M.relative(path, self.base) if self.base else path.as_posix()

    def _open(self, id: str) -> tuple[str, dict]:
        """The thing with that id, unless its card is locked."""
        what, x = self.story.find(id)
        card = x if what == "cards" else next((c for c in self.story.cards if c["id"] == x.get("card")), None)
        if card is not None and card.get("settings", {}).get("lock"):
            raise M.StoryError(f"{card['id']} is locked: unlock it first (lock=False)")
        return what, x

    @_step("add a card")
    def add(self, file: str = "", at: int = -1, name: str = "", settings: dict | None = None) -> str:
        """A card for a file, or a title without one; ``at`` counts from 0, -1 is the end."""
        settings = dict(settings or {})
        s = self.story
        if not file:
            card = {"id": s.new_id("card"), "kind": "title", "name": name, "file": "", "settings": {}, "keys": {}, "facts": {}}
        else:
            kind = sources.kind_of(file)
            path, short = self._file(file)
            if kind == "scene":
                if not path.is_file():
                    raise M.StoryError(f"there is no file {str(path)!r}")
                scene = shots.read_scene(path)
                facts = shots.facts(path, scene, str(settings.get("camera", "")))
                settings.setdefault("last", max(shots.last_frame(scene), int(settings.get("first", 0)) if isinstance(settings.get("first", 0), int) else 0))
                r = scene.render.options
                if r.get("time_old", 100) != r.get("time_new", 100):  # a shot set to play slower does so here
                    settings.setdefault("speed", round(r.get("time_old", 100) / r.get("time_new", 100), 6))
            else:
                facts = sources.facts(path, kind)
            if kind == "sequence":
                have = sources.numbers(path)
                settings.setdefault("first", have[0])
                settings.setdefault("last", have[-1])
            card = {"id": s.new_id("card"), "kind": kind, "name": name or path.stem.rstrip("#_-. "), "file": short, "settings": {}, "keys": {}, "facts": facts}
        self._set(card, settings)
        s.cards.insert(len(s.cards) if at < 0 else at, card)
        return card["id"]

    def _set(self, x: dict, settings: dict, keys: dict | None = None) -> None:
        table = M.table_of(x)
        O.check(table, settings, x["id"])
        settings = self._font(settings)
        x["settings"] = O.slim(table, {**x.get("settings", {}), **settings})
        if keys is not None:
            if not isinstance(keys, dict):
                raise M.StoryError("keys are {setting: 'seconds:value ...'}")
            O.check_keys(table, {k: v for k, v in keys.items() if v != ""}, x["id"])
            x["keys"] = {k: v for k, v in {**x.get("keys", {}), **keys}.items() if v != ""}

    def _font(self, settings: dict) -> dict:
        """A font that is there, its file named like the others."""
        if not settings.get("font"):
            return settings
        words.check_font(M.font_of(settings["font"], self.base))
        return {**settings, "font": self._file(settings["font"].strip().strip('"'))[1]} if M.is_font_file(settings["font"]) else settings

    def _card(self, id: str) -> str:
        """The id of a card, given that or its name; "" stays the story itself."""
        if not id:
            return ""
        what, x = self._open(id)
        if what != "cards":
            raise M.StoryError(f"{id!r} is not a card")
        return x["id"]

    @_step("add a text")
    def add_text(self, text: str, card: str = "", settings: dict | None = None) -> str:
        x = {"id": self.story.new_id("text"), "card": self._card(card), "settings": {}, "keys": {}}
        self._set(x, {**(settings or {}), "text": text})
        self.story.texts.append(x)
        return x["id"]

    @_step("add a sound")
    def add_sound(self, file: str, card: str = "", name: str = "", settings: dict | None = None) -> str:
        path, short = self._file(file)
        x = {"id": self.story.new_id("sound"), "card": self._card(card), "file": short, "name": name or path.stem, "settings": {}, "keys": {}, "facts": sources.facts(path, "sound")}
        self._set(x, settings or {})
        self.story.sounds.append(x)
        return x["id"]

    @_step("add a subtitle")
    def add_subtitle(self, text: str, start: float, seconds: float = 0.0, card: str = "") -> str:
        x = {"id": self.story.new_id("subtitle"), "card": self._card(card), "start": start, "seconds": seconds or reading_time(text), "text": text}
        self.story.subtitles.append(x)
        return x["id"]

    @_step("read subtitles")
    def read_subtitles(self, file: str, clear: bool = True) -> list[str]:
        """The subtitles of an .srt or .vtt file, in place of the typed ones or (``clear`` False) beside them."""
        rows = captions.read(M.full_path(file, self.base))
        if clear:
            self.story.subtitles.clear()
        out, k = [], 1
        used = {x["id"] for w in LISTS for x in getattr(self.story, w)}
        for a, b, text in rows:
            while f"subtitle{k}" in used:
                k += 1
            used.add(f"subtitle{k}")
            out.append(f"subtitle{k}")
            self.story.subtitles.append({"id": out[-1], "card": "", "start": round(a, 3), "seconds": round(b - a, 3), "text": text})
        return out

    # -- changing ---------------------------------------------------------------------------------------------------
    @_step("change the story's settings")
    def settings(self, **values) -> None:
        O.check(O.STORY, values, "the story")
        self.story.settings = O.slim(O.STORY, {**self.story.settings, **values})

    @_step("change how subtitles look")
    def subtitle_look(self, **values) -> None:
        O.check(O.SUBTITLE, values, "the subtitles' look")
        values = self._font(values)
        self.story.subtitle_look = O.slim(O.SUBTITLE, {**self.story.subtitle_look, **values})

    @_step("change")
    def change(self, id: str, settings: dict | None = None, keys: dict | None = None, name: str | None = None, card: str | None = None) -> None:
        """Changes settings, keys ("" takes one away) and name of a card, text, sound or subtitle; ``card`` puts a text, sound or
        subtitle on another one."""
        settings = dict(settings or {})
        what, x = self.story.find(id) if set(settings) == {"lock"} and not keys and name is None and card is None else self._open(id)
        if what == "subtitles":
            if bad := set(settings) - {"start", "seconds", "text"}:
                raise M.StoryError(f"a subtitle has start, seconds and text, not {', '.join(sorted(bad))}; how all of them look is changed on the story")
            if keys:
                raise M.StoryError("a subtitle doesn't change over time")
            x.update(settings)
        else:
            self._set(x, settings, keys)
            if "camera" in settings and x.get("kind") == "scene":  # each camera has a size of its own
                x["facts"] = shots.facts(M.full_path(x["file"], self.base), camera=settings["camera"])
        if name is not None:
            if "name" not in x:
                raise M.StoryError(f"{x['id']} has no name")
            x["name"] = name
        if card is not None:
            if what == "cards":
                raise M.StoryError("a card isn't on another card; move it to change its place")
            x["card"] = self._card(card)

    @_step("exchange the file")
    def exchange(self, id: str, file: str) -> None:
        """Another file for a card or a sound, its settings kept."""
        what, x = self._open(id)
        if what not in ("cards", "sounds") or not x.get("file"):
            raise M.StoryError(f"{x['id']} has no file")
        kind = x.get("kind", "sound")
        path, short = self._file(file)
        if kind != "sound" and sources.kind_of(file) != kind:
            raise M.StoryError(f"{x['id']} is a {kind}; {path.name} is a {sources.kind_of(file)}: add it as a card of its own")
        x["facts"] = shots.file_facts(path, kind, str(M.full(x).get("camera", "")))
        x["file"] = short

    @_step("move")
    def move(self, id: str, at: int) -> None:
        """A card to place ``at`` (from 0; -1 the end); its texts and sounds go along."""
        what, x = self._open(id)
        if what != "cards":
            raise M.StoryError(f"{x['id']} is not a card: change its start")
        cards = self.story.cards
        cards.remove(x)
        cards.insert(len(cards) if at < 0 else at, x)

    @_step("remove")
    def remove(self, id: str) -> list[str]:
        """Takes away a card with what is on it, or a text, sound or subtitle."""
        what, x = self._open(id)
        gone = [x["id"]]
        getattr(self.story, what)[:] = [y for y in getattr(self.story, what) if y is not x]
        if what == "cards":
            for w in LISTS[1:]:
                gone += [y["id"] for y in getattr(self.story, w) if y["card"] == x["id"]]
                getattr(self.story, w)[:] = [y for y in getattr(self.story, w) if y["card"] != x["id"]]
        return gone

    @_step("trim")
    def trim(self, id: str, side: str, by: float) -> None:
        """Pulls the start or the end of a card ``by`` seconds of the story (above 0: later), as far as its source goes. A text, sound or
        subtitle moves its end; pulling its start keeps the end where it is."""
        what, x = self._open(id)
        if side not in ("start", "end"):
            raise M.StoryError(f"a side is start or end, not {side!r}")
        start = side == "start"
        fps = self.story.fps
        if what != "cards":
            s = x if what == "subtitles" else M.full(x)
            long = float(s["seconds"])
            if what == "sounds" and not long:
                begin, lay = None, M.layout(self.story)
                if s["repeat"]:  # it plays to the end of the story
                    begin = M.starts(x, lay)
                long = lay.seconds - begin if begin is not None else max(float(x.get("facts", {}).get("seconds", 0.0)) - s["from"], 0.0) / s["speed"]
            by = max(min(by, long - 1.0 / fps), -s["from"] / s["speed"] if what == "sounds" else -LONG) if start else max(by, 1.0 / fps - long)
            new = {"seconds": round(long + (-by if start else by), 6)}
            if start:
                new["start"] = round(s["start"] + by, 6)
                if what == "sounds":
                    new["from"] = round(s["from"] + by * s["speed"], 6)
            x.update(new) if what == "subtitles" else self._set(x, new)
            return
        s = M.full(x)
        if x["kind"] in ("picture", "title"):
            self._set(x, {"seconds": round(max(s["seconds"] + (-by if start else by), 1.0 / fps), 6)})
            return
        if str(s["retime"]).strip():
            raise M.StoryError(f"{x['id']} has speed changes: change those (Time > Speed changes), or split it and take a part away")
        by *= s["speed"]
        if s["reverse"]:
            start, by = not start, -by
        if x["kind"] == "video":
            end = float(x.get("facts", {}).get("seconds") or 0.0)
            to = s["to"] or end
            least = 1.0 / M.source_fps(x)
            if start:
                self._set(x, {"from": round(min(max(s["from"] + by, 0.0), to - least), 6)})
            else:
                to = max(to + by, s["from"] + least)
                self._set(x, {"to": 0.0 if end and to >= end else round(to, 6)})
            return
        k = round(by * M.source_fps(x))
        if start:
            low = 0
            if x["kind"] == "sequence":
                low = sources.numbers(M.full_path(x["file"], self.base))[0]
            self._set(x, {"first": min(max(s["first"] + k, low), s["last"])})
        else:
            last = max(s["last"] + k, s["first"])
            if x["kind"] == "sequence":
                last = min(last, sources.numbers(M.full_path(x["file"], self.base))[-1])
            self._set(x, {"last": last})

    @_step("duplicate")
    def duplicate(self, id: str) -> str:
        """A copy right after it, with what is on it."""
        what, x = self.story.find(id)
        rows = getattr(self.story, what)
        new = copy.deepcopy(x)
        new["id"] = self.story.new_id(what[:-1])
        rows.insert(next(i for i, y in enumerate(rows) if y is x) + 1, new)
        if what == "cards":
            for w in LISTS[1:]:
                self._carry(w, x["id"], new["id"], 0.0, copies=True)
        return new["id"]

    def _carry(self, w: str, a: str, b: str, later: float, copies: bool) -> None:
        """What is on the card ``a`` onto ``b``, ``later`` seconds earlier there: copies of all, or what starts from then on."""
        rows = getattr(self.story, w)
        for y in [y for y in rows if y["card"] == a]:
            start = y["start"] if w == "subtitles" else M.full(y)["start"]
            if copies:
                y = copy.deepcopy(y)
                y["id"] = self.story.new_id(w[:-1])
                rows.append(y)
            elif start < later - 1e-9:
                if w == "texts" and start + M.full(y)["seconds"] > later + 1e-9:  # it goes on over the cut
                    self._over(y, b, later, later - start)
                continue
            y["card"] = b
            if w == "subtitles":
                y["start"] = round(start - later, 6)
            else:
                self._set(y, {"start": round(start - later, 6)})

    def _over(self, y: dict, b: str, later: float, shown: float) -> None:
        """A text that stands ``shown`` seconds before the cut goes on after it, on the card ``b``."""
        new = copy.deepcopy(y)
        new.update(id=self.story.new_id("text"), card=b, keys={n: _later(text, shown) for n, text in y.get("keys", {}).items()})
        self._set(new, {"start": 0.0, "seconds": round(M.full(y)["seconds"] - shown, 6), "appear": "at once"})
        self._set(y, {"seconds": round(shown, 6), "leave_seconds": 0.0})
        self.story.texts.append(new)

    def learn(self, found: dict[str, tuple[str, dict]]) -> None:
        """What was read again of files that changed: {id: (its file, facts)}. No step of its own, and true of the steps back too."""
        with self.lock:
            for s in (self.story, *(s for _, s in (*self.done, *self.undone))):
                for x in (*s.cards, *s.sounds):
                    if x["id"] in found and found[x["id"]][0] == x["file"]:
                        x["facts"] = copy.deepcopy(found[x["id"]][1])
            self.changes += 1

    def state(self) -> tuple:
        """For :meth:`back_to` and :meth:`one_step`: a script is all or nothing, and one step."""
        with self.lock:
            return self.copy(), list(self.done), list(self.undone), self.path, self.changes

    def back_to(self, state: tuple) -> None:
        with self.lock:
            if self.changes != state[4]:
                story, self.done, self.undone, self.path, _ = state
                self.story = story
                self.changes += 1

    def one_step(self, state: tuple, label: str) -> None:
        with self.lock:
            if self.changes != state[4] and self.story != state[0]:
                self.done, self.undone = [*state[1], (label, state[0])][-UNDO:], []

    @_step("split")
    def split(self, id: str, at: float) -> str:
        """Cuts a card in two ``at`` seconds into it; both together look and sound as it did, but for a fade or a
        title's way in or out that the cut goes through: it stops there. The id of the second."""
        what, x = self._open(id)
        if what != "cards":
            raise M.StoryError(f"{x['id']} is not a card")
        s, k = M.full(x), M.clock(x)
        fps = self.story.fps
        t = round(at * fps) / fps
        if not 0.0 < t < round(k.seconds * fps) / fps:
            raise M.StoryError(f"{x['id']} is {k.seconds:.2f} seconds long: split it between its start and its end")
        lay = M.layout(self.story)
        if (slot := lay.slot(x["id"])) is not None:  # half a change can't be: the film would get longer
            i, k_after = round(t * fps), next((n.over for n in lay.slots if n.at + n.over == slot.at + slot.n and n is not slot), 0)
            if (slot.over and i <= slot.over) or (k_after and i >= slot.n - k_after):
                raise M.StoryError(f"{x['id']} is changing with the card {'before' if slot.over and i <= slot.over else 'after'} it there: split it between {(slot.over + 1) / fps:.2f} and {(slot.n - k_after - 1) / fps:.2f} seconds")
        a, b = {"fade_out": 0.0}, {"change": "cut", "fade_in": 0.0}
        if "sound_fade_in" in s:
            a["sound_fade_out"] = 0.0
            b["sound_fade_in"] = 0.0
        if x["kind"] in ("picture", "title"):
            a["seconds"], b["seconds"] = round(t, 6), round(s["seconds"] - t, 6)
            if x["kind"] == "title":  # the text is there already in the second half, and doesn't leave in the first
                a["leave_seconds"], b["appear"] = 0.0, "at once"
        else:
            self._split_time(x, s, k, t, a, b)
        new = copy.deepcopy(x)
        new["id"] = self.story.new_id("card")
        self._set(x, a)
        self._set(new, b)
        new["keys"] = {n: _later(text, t) for n, text in x.get("keys", {}).items()}
        self.story.cards.insert(next(i for i, c in enumerate(self.story.cards) if c is x) + 1, new)
        for w in LISTS[1:]:
            self._carry(w, x["id"], new["id"], t, copies=False)
        return new["id"]

    def _split_time(self, x: dict, s: dict, k: M.Clock, t: float, a: dict, b: dict) -> None:
        """The trims, holds and speed changes of the two halves."""
        moment = (t - k.hold_start) * k.speed  # of the source, from its trim
        frames = moment * M.source_fps(x)
        cut = round(frames)
        whole = "from" in s or (abs(frames - cut) < 1e-6 and 0 < cut <= s["last"] - s["first"])  # scenes are cut between two frames
        if k.points or s["reverse"] or not k.hold_start < t < k.hold_start + k.playing or not whole:
            for half, text in zip((a, b), _points(k, t), strict=True):
                half.update(retime=text, retime_smooth=False, hold_start=0.0, hold_end=0.0, speed=1.0)
            return
        a["hold_end"], b["hold_start"] = 0.0, 0.0
        if "from" in s:
            a["to"] = b["from"] = round(s["from"] + moment, 6)
        else:
            a["last"], b["first"] = s["first"] + cut - 1, s["first"] + cut


def _points(k: M.Clock, t: float) -> tuple[str, str]:
    """A card's way through its source, cut at ``t``, as speed changes: they can say any of it."""
    marks = {0.0, k.hold_start, k.hold_start + k.playing, k.seconds, t, *(k.hold_start + p for p, _ in k.points)}
    if k.smooth and len(k.points) > 2:  # a curve, as many short pieces
        marks |= {k.hold_start + k.playing * i / 200 for i in range(201)}
    out = []
    for lo, hi in ((0.0, t), (t, k.seconds)):
        row: list[str] = []
        last = -1.0
        for m in sorted(marks):
            if lo - 1e-9 <= m <= hi + 1e-9 and m - last > 1e-9:
                v = float(k.source(m))
                row.append(f"{max(m - lo, 0.0):.9g}:{k.length - v if k.reverse else v:.9g}")
                last = m
        out.append(" ".join(row))
    return out[0], out[1]


def _later(text: str, t: float) -> str:
    """Keys as they are seen from ``t`` seconds on."""
    points = O.pairs(text)
    inner = [(a - t, v) for a, v in points if a > t]
    return " ".join(f"{a:.9g}:{v:.9g}" for a, v in [(0.0, float(M.value(text, t))), *inner])


def reading_time(text: str) -> float:
    """How long a subtitle should stay: 15 letters a second, one second to seven."""
    return round(min(max(len(text) / 15.0, 1.0), 7.0), 2)


def report(e: Editor) -> dict:
    """The whole story as plain data, with where everything is in time."""
    s = e.story
    lay = M.layout(s)
    fps = lay.fps
    cards = []
    for i, c in enumerate(s.cards):
        slot = lay.slot(c["id"])
        row = {"id": c["id"], "place": i, "kind": c["kind"], "name": c.get("name", ""), "file": c.get("file", ""), "settings": dict(c.get("settings", {})), "keys": dict(c.get("keys", {}))}
        if slot is None:
            row["left_out"] = True
        else:
            row.update(start=round(slot.at / fps, 4), seconds=round(slot.n / fps, 4), frames=slot.n)
            if slot.over:
                row["overlap"] = round(slot.over / fps, 4)
        cards.append(row)

    def on(x: dict) -> dict:
        at = M.starts(x, lay)
        return {"id": x["id"], "card": x.get("card", ""), **({"starts_at": round(at, 4)} if at is not None else {"left_out": True})}

    out = {"path": str(e.path) if e.path else None, "unsaved": e.unsaved, "seconds": round(lay.seconds, 4), "frames": lay.frames,
           "settings": {k: s.setting(k) for k in O.STORY}, "subtitle_look": dict(s.subtitle_look), "cards": cards,
           "texts": [{**on(x), "settings": dict(x["settings"]), "keys": dict(x.get("keys", {}))} for x in s.texts],
           "sounds": [{**on(x), "name": x.get("name", ""), "file": x["file"], "settings": dict(x["settings"]), "keys": dict(x.get("keys", {}))} for x in s.sounds],
           "subtitles": [{**on(x), "start": x["start"], "seconds": x["seconds"], "text": x["text"]} for x in s.subtitles],
           "undo": [a for a, _ in e.done], "redo": [a for a, _ in reversed(e.undone)]}  # fmt: skip
    gone = [x["id"] for x in (*s.cards, *s.sounds) if x.get("file") and not _there(M.full_path(x["file"], e.base))]
    if gone:
        out["missing_files"] = gone
    return out


def _there(p: Path) -> bool:
    try:
        return bool(sources.numbers(p)) if "#" in p.name else p.is_file()
    except (M.StoryError, OSError):
        return False

