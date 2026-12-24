# SPDX-License-Identifier: GPL-3.0-or-later
"""Commands for a story: shots of any scenes, videos, pictures and titles one after another, made into one video
(docs/STORY.md). The story is a file of its own with its own undo: it never changes the open scene."""

from __future__ import annotations

import functools
from pathlib import Path
from typing import TYPE_CHECKING, Any

STORY_COMMANDS = ("story_new", "story_open", "story_save", "story_info", "story_options", "story_add", "story_text", "story_sound", "story_subtitle", "story_read_subtitles",
                  "story_set", "story_change", "story_exchange", "story_move", "story_split", "story_duplicate", "story_remove", "story_undo", "story_redo",
                  "story_picture", "story_export")  # fmt: skip


def _plain(fn):
    """What is wrong with a story as a CommandError, the one error agents see."""

    @functools.wraps(fn)
    def run(self, *a, **kw):
        from ..core.commands import CommandError
        from .model import StoryError

        try:
            return fn(self, *a, **kw)
        except StoryError as e:
            raise CommandError(str(e)) from None
        except OSError as e:
            raise CommandError(f"{e.filename or 'a file'}: {e.strerror or e}") from None

    return run


def _place(at: Any, what: str) -> None:
    from .model import StoryError

    if isinstance(at, bool) or not isinstance(at, int) or not -1 <= at <= 10_000:
        raise StoryError(f"{what} is a place from 0, or -1 for the end, got {at!r}")


def _file(path: str) -> str:
    from .model import StoryError

    if not path.strip() or "\x00" in path:
        raise StoryError(f"a file path is needed, got {path!r}")
    return path


class StoryCommands:
    """Mixed into Engine. ``self.story`` is the story being worked on (edit.Editor), None before there is one."""

    story: Any = None

    if TYPE_CHECKING:
        renders_folder: Any

    def _story(self) -> Any:
        from .model import StoryError

        if self.story is None:
            raise StoryError("there is no story open: story_new or story_open first")
        return self.story

    @_plain
    def story_new(self, path: str = "", **settings) -> dict:
        """Start a story: cards one after another that become one video. ``path``: its file (.orrstory), written straight away; files it
        uses are named relative to it. ``settings``: width, height, fps, output and the rest of story_options()["story"]. Returns story_info."""
        from .edit import Editor, report
        from .model import ENDING, StoryError

        e = Editor()
        if settings:
            e.settings(**settings)
        if path:
            to = Path(_file(path)).expanduser()
            to = to if to.suffix.lower() == ENDING else to.with_name(to.name + ENDING)
            if to.exists():
                raise StoryError(f"{to} is there already: open it with story_open, or choose another name")
            e.save(to)
        self.story = e
        return report(e)

    @_plain
    def story_open(self, path: str) -> dict:
        """Open a story file. A damaged one is refused with the reason. Returns story_info."""
        from .edit import Editor, report

        self.story = Editor.open(_file(path))
        return report(self.story)

    @_plain
    def story_save(self, path: str = "") -> dict:
        """Save the story, to ``path`` or where it came from. Returns {path}."""
        return {"path": str(self._story().save(_file(path) if path else None))}

    @_plain
    def story_info(self) -> dict:
        """The story: its settings and length, every card in order with its start, seconds and what differs from the defaults, the texts,
        sounds and subtitles with when they start, files that are missing, and the steps undo and redo hold."""
        from .edit import report

        return report(self._story())

    @_plain
    def story_options(self, kind: str = "") -> dict:
        """Every setting with its label, default, limits and Blender's name for it, of one kind or all: story, scene, video, picture,
        sequence and title (cards), text, sound, subtitles (their look). ``moves``: whether it can change over time (keys)."""
        from . import options as O
        from .model import StoryError

        tables = {"story": O.STORY, **O.CARDS, "text": O.TEXT, "sound": O.SOUND, "subtitles": O.SUBTITLE}
        if kind and kind not in tables:
            raise StoryError(f"kinds are {', '.join(tables)}, not {kind!r}")
        return {k: {n: {**o.spec.to_dict(), "group": o.group, "default": o.default, "blender": o.blender, "moves": k != "story" and n in O.MOVES} for n, o in t.items()}
                for k, t in tables.items() if kind in ("", k)}  # fmt: skip

    @_plain
    def story_add(self, file: str = "", at: int = -1, name: str = "", **settings) -> dict:
        """Add a card. ``file``: a scene (.orrun; its frames ``first`` to ``last``, through ``camera``), a video (``from``, ``to`` in seconds), a
        picture, or numbered pictures (shot_####.png); without one it is a title card (``text``, ``seconds``, ``background``). ``at``: its place
        from 0, -1 the end. Settings: story_options; e.g. change="crossfade", change_seconds=1 leads into it from the card before.
        Returns {id, start, seconds, story_seconds}."""
        _place(at, "at")
        e = self._story()
        return self._where(e.add(_file(file) if file else "", at, name, settings))

    def _where(self, id: str) -> dict:
        from . import model as M

        e = self._story()
        lay = M.layout(e.story)
        what, x = e.story.find(id)
        out: dict = {"id": x["id"]}
        if what == "cards":
            slot = lay.slot(x["id"])
            if slot is not None:
                out.update(start=round(slot.at / lay.fps, 4), seconds=round(slot.n / lay.fps, 4))
        elif (a := M.starts(x, lay)) is not None:
            out["start"] = round(a, 4)
        return {**out, "story_seconds": round(lay.seconds, 4)}

    @_plain
    def story_text(self, text: str, card: str = "", start: float = 0.0, seconds: float = 3.0, **settings) -> dict:
        """Put a text over the picture, ``start`` seconds into ``card`` (it then moves and ends with it) or into the story. Settings: font, size
        (percent of the height), x and y (0 to 1 from the bottom left), colour, outline, shadow, box, appear ("fade", "rise", "typed")...
        see story_options("text"). Returns {id, start, story_seconds}."""
        return self._where(self._story().add_text(text, card, {**settings, "start": start, "seconds": seconds}))

    @_plain
    def story_sound(self, file: str, card: str = "", start: float = 0.0, name: str = "", **settings) -> dict:
        """Lay music, a voice or an effect under the pictures from ``start`` seconds into ``card`` or the story: any sound or video file.
        Settings: volume, sound_fade_in, sound_fade_out, repeat, gives_way (dB quieter while someone speaks), speech, pan, speed...
        see story_options("sound"). Returns {id, start, story_seconds}."""
        return self._where(self._story().add_sound(_file(file), card, name, {**settings, "start": start}))

    @_plain
    def story_subtitle(self, text: str, start: float, seconds: float = 0.0, card: str = "") -> dict:
        """Type a subtitle, from ``start`` seconds into ``card`` or the story; ``seconds`` 0 is as long as it takes to read. What characters say in
        the scenes gets subtitles by itself (the setting subtitles_said). Returns {id, start, story_seconds}."""
        return self._where(self._story().add_subtitle(text, start, seconds, card))

    @_plain
    def story_read_subtitles(self, path: str, replace: bool = True) -> dict:
        """Take the subtitles of an .srt or .vtt file, in place of the typed ones or beside them. Returns {ids}."""
        return {"ids": self._story().read_subtitles(_file(path), replace)}

    @_plain
    def story_set(self, look: dict | None = None, **settings) -> dict:
        """Change the story's own settings (width, height, fps, output, samples, loudness, video_codec, subtitles_shown...) and with ``look`` how
        all subtitles look ({"size": 6, "colour": "#ffee88"}). Returns {settings, subtitle_look}."""
        from . import options as O

        e = self._story()
        if settings:
            e.settings(**settings)
        if look:
            e.subtitle_look(**look)
        return {"settings": {k: e.story.setting(k) for k in O.STORY}, "subtitle_look": dict(e.story.subtitle_look)}

    @_plain
    def story_change(self, id: str, keys: dict | None = None, name: str | None = None, card: str | None = None, **settings) -> dict:
        """Change a card, text, sound or subtitle by its id (or a card's name): any of its settings; ``keys`` lets numbers move over time
        ({"zoom": "0:1 4:1.2"}, seconds from its start; "" takes them away); ``card`` puts a text, sound or subtitle on another card.
        lock=True on a card keeps it from being changed. Returns {id, start, seconds, story_seconds}."""
        e = self._story()
        e.change(id, settings, keys, name, card)
        return self._where(e.story.find(id if name is None else self._same(id, name))[1]["id"])

    def _same(self, id: str, name: str) -> str:
        """The id to look a thing up by after it was renamed."""
        from .model import StoryError

        try:
            return self._story().story.find(id)[1]["id"]
        except StoryError:
            return name

    @_plain
    def story_exchange(self, id: str, file: str) -> dict:
        """Give a card or a sound another file of the same kind; its settings stay. Returns {id, start, seconds, story_seconds}."""
        e = self._story()
        id = e.story.find(id)[1]["id"]
        e.exchange(id, _file(file))
        return self._where(id)

    @_plain
    def story_move(self, id: str, at: int) -> dict:
        """Move a card to place ``at`` (from 0; -1 the end), with what is on it. Nothing is rendered again. Returns {order}."""
        _place(at, "at")
        e = self._story()
        e.move(id, at)
        return {"order": [c["id"] for c in e.story.cards]}

    @_plain
    def story_split(self, id: str, at: float) -> dict:
        """Cut a card in two ``at`` seconds into it; together they look and sound as before (a fade the cut goes
        through stops there; not within a change). Returns {id (the second), start, seconds, story_seconds}."""
        return self._where(self._story().split(id, at))

    @_plain
    def story_duplicate(self, id: str) -> dict:
        """Copy a card (with what is on it), text, sound or subtitle; a card's copy comes right after it. Returns {id, start, story_seconds}."""
        return self._where(self._story().duplicate(id))

    @_plain
    def story_remove(self, id: str) -> dict:
        """Take away a card with its texts, sounds and subtitles, or one of those. No file is deleted. Returns {removed}."""
        return {"removed": self._story().remove(id)}

    @_plain
    def story_undo(self) -> dict:
        """Undo the story's last change (the scene's undo is a different one). Returns {undone}."""
        return {"undone": self._story().undo()}

    @_plain
    def story_redo(self) -> dict:
        """Redo the story's last undone change. Returns {redone}."""
        return {"redone": self._story().redo()}

    @_plain
    def story_picture(self, seconds: float, output: str, draft: bool = True) -> dict:
        """One frame of the finished story as a picture file, titles, changes and subtitles included, to look before exporting. Scene frames
        it needs are rendered and kept (``draft``: small and quick). Returns {image, frame, seconds, rendered}."""
        from ..core import progress
        from ..render import picture as P
        from . import model as M
        from . import shots as S
        from .compose import Composer

        e = self._story()
        lay = M.layout(e.story)
        i = int(seconds * lay.fps + 1e-6) if 0.0 <= seconds < lay.seconds + 1e-6 else -1
        i = min(i, lay.frames - 1)
        if i < 0:
            raise M.StoryError(f"the story is {lay.seconds:.2f} seconds long; {seconds!r} is not in it")
        shots = S.Shots(e.story, e.ready(), int(e.story.setting("draft_height")) if draft else 0)

        def need(slot):
            if not slot.at <= i < slot.at + slot.n:
                return []
            a, b, mix = M.picked(slot, i - slot.at, lay.fps)
            return [a, b] if mix > 0.0 else [a]

        done = shots.render(shots.missing(lay, need), progress.current())
        to = Path(_file(output)).expanduser().absolute()
        with Composer(e.story, e.base, shots, shots.height) as c:
            try:
                P.write(to, c.frame(i))
            except P.PictureError as err:
                raise M.StoryError(str(err)) from None
        return {"image": str(to), "frame": i, "seconds": round(i / lay.fps, 4), "rendered": done}

    @_plain
    def story_export(self, output: str = "", draft: bool = False) -> dict:
        """Make the film: one video with sound (.mp4, .mov, .mkv, .webm), or numbered pictures (film_####.png) and a WAV. Scene frames
        that are not there yet are rendered first and kept beside the story, so a change of order, titles or sound renders nothing again and a
        stopped export goes on where it was. ``draft``: small and quick, to judge the timing. A subtitle file goes beside it. Returns {output,
        frames, seconds, width, height, rendered (scene frames made now), sound, subtitles}."""
        from ..core import progress
        from .export import export

        e = self._story()
        return export(e.story, e.ready(), _file(output) if output else "", draft, progress.current())
