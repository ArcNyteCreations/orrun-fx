# SPDX-License-Identifier: GPL-3.0-or-later
"""A story as one video (or numbered pictures and a WAV): renders what is missing, puts the frames together, mixes the sound."""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from pathlib import Path

from ..core import render_options as RO
from . import captions
from . import model as M
from . import shots as S
from .compose import Composer

FILE_OPTIONS = ("bits", "video_codec", "video_quality", "video_keys", "quality")


def refresh(story: M.Story, base) -> list[str]:
    """Reads again what the cards' files are like; the ids of those that changed."""
    known: dict = {}
    out = []
    for x in (*story.cards, *story.sounds):
        if not x.get("file") or M.full(x).get("mute"):  # (what is left out may be gone)
            continue
        kind = x.get("kind", "sound")
        path = M.full_path(x["file"], base)
        camera = str(M.full(x).get("camera", ""))
        if (path, kind, camera) not in known:
            try:
                known[path, kind, camera] = S.file_facts(path, kind, camera)
            except M.StoryError as e:
                raise M.StoryError(f"{x['id']}: {e}") from None
        if x.get("facts") != known[path, kind, camera]:
            x["facts"] = dict(known[path, kind, camera])
            out.append(x["id"])
    story.check()
    return out


def ready(story: M.Story, lay: M.Layout, base) -> None:
    """StoryError for what would stop the film half way: a font or a numbered picture that is not there."""
    from . import words

    shown = [s.card for s in lay.slots if s.card["kind"] == "title"] + [t for t in story.texts if M.starts(t, lay) is not None]
    for x, name in [*((x["id"], M.full(x)["font"]) for x in shown), ("the subtitles", story.subtitle_look.get("font", ""))]:
        try:
            words.check_font(M.font_of(name, base))
        except M.StoryError as e:
            raise M.StoryError(f"{x}: {e}") from None
    have: dict[Path, set[int]] = {}
    for slot in lay.slots:
        if slot.card["kind"] == "sequence":
            p = M.full_path(slot.card["file"], base)
            have.setdefault(p, set(S.sources.numbers(p)) if p not in have else set())
            if gone := sorted(set(M.used(slot, lay.fps)) - have[p]):
                raise M.StoryError(f"{slot.card['id']}: there is no {S.sources.numbered(p, gone[0]).name}" + (f", and {len(gone) - 1} more are missing" if len(gone) > 1 else "") + "; split the card around the gap")


class Beside:
    """The files written next to the film. One that is somebody else's is never written over: another name is taken."""

    def __init__(self, story: M.Story, story_path: Path, root: Path):
        self.record = root / "made.json"
        self.theirs = {_same(M.full_path(x[k], story_path.parent)) for x, k in story.files()}
        try:
            self.made = json.loads(self.record.read_text("utf-8"))
        except (OSError, ValueError):
            self.made = {}
        if not isinstance(self.made, dict):
            self.made = {}

    def free(self, p: Path) -> Path:
        for k in range(1, 1000):
            q = p if k == 1 else p.with_name(f"{p.stem}_story{k if k > 2 else ''}{p.suffix}")
            if _same(q) not in self.theirs and (not q.exists() or self.made.get(_same(q)) == S._stamp(q)):
                return q
        raise M.StoryError(f"there is no free name for {p.name}")

    def note(self, p: Path) -> None:
        self.made[_same(p)] = S._stamp(p)
        self.record.parent.mkdir(parents=True, exist_ok=True)
        self.record.write_text(json.dumps(self.made, indent=1), "utf-8")


def _same(p: Path) -> str:
    return os.path.normcase(os.path.abspath(p))


def output_of(story: M.Story, story_path, output: str = "", draft: bool = False) -> Path:
    """Where the film goes: ``output``, else the story's own setting, else a video beside it."""
    story_path = Path(story_path)
    text = output or str(story.setting("output")).strip()
    p = Path(text).expanduser() if text else Path(story_path.stem + ".mp4")
    if draft and not output:
        p = p.with_name(f"{p.stem}_draft{p.suffix}" if "#" not in p.name else f"draft_{p.name}")
    p = p if p.is_absolute() else story_path.parent / p
    if p.suffix.lower() not in (*RO.STILLS, *RO.VIDEOS) or p.suffix.lower() == ".exr":
        raise M.StoryError(f"a story becomes a video ({' '.join(RO.VIDEOS)}) or numbered pictures ({' '.join(x for x in RO.STILLS if x != '.exr')}), not {p.name!r}")
    if p.suffix.lower() in RO.STILLS and "#" not in p.name:
        p = p.with_name(f"{p.stem}_####{p.suffix}")
    return p


def export(story: M.Story, story_path, output: str = "", draft: bool = False, progress: S.Progress | None = None, stopped: Callable[[], bool] | None = None) -> dict:
    """Makes the film. A video appears only once it is whole. Scene frames already rendered are used again, also after a stop."""
    from ..audio import wav
    from ..render import picture as P
    from . import sound

    story_path = Path(story_path)
    base = story_path.parent
    refresh(story, base)
    lay = M.layout(story)
    if not lay.frames:
        raise M.StoryError("the story has no cards yet")
    out = output_of(story, story_path, output, draft)
    film = out.suffix.lower() in RO.VIDEOS
    options = {k: story.setting(k) for k in FILE_OPTIONS}
    if out.suffix.lower() == ".webm" and "video_codec" not in story.settings:
        options["video_codec"] = "vp9"  # it can't hold the usual one
    if film and (why := P.video_problem(str(out), RO.full(options))):
        raise M.StoryError(why)
    ready(story, lay, base)
    shots = S.Shots(story, story_path, int(story.setting("draft_height")) if draft else 0)
    beside = Beside(story, story_path, shots.root)
    if beside.theirs & {_same(out), *(() if film else (_same(S.sources.numbered(out, i)) for i in range(lay.frames)))}:
        raise M.StoryError(f"{out.name} is one of the story's own files: choose another name for the film")
    if film and not output and not str(story.setting("output")).strip():  # nobody chose this name
        out = beside.free(out)
    todo = shots.missing(lay)
    scene_frames = sum(len(f) for _, f in todo)
    total = scene_frames + lay.frames
    say = progress or (lambda *_: None)
    shots.render(todo, lambda d, _n, m: say(d, total, m), stopped)
    out.parent.mkdir(parents=True, exist_ok=True)
    mute = sound.silent(story, lay)
    track = out.with_name(f".{out.stem.replace('#', '')}-{os.getpid()}.wav") if film else beside.free(out.with_name((out.stem.replace("#", "").rstrip("_-. ") or "film") + ".wav"))
    part = out.with_name(f".{out.stem}-{os.getpid()}{out.suffix}")
    try:
        if not mute:
            say(scene_frames, total, "mixing the sound")
            wav.write(track, sound.mix(story, lay, base), bits=24)
            if not film:
                beside.note(track)
        with Composer(story, base, shots, shots.height) as c:

            def frames():
                for i in range(lay.frames):
                    if stopped is not None and stopped():
                        raise S.Stopped("stopped")
                    yield c.frame(i)
                    say(scene_frames + i + 1, total, f"frame {i + 1} of {lay.frames}")

            if film:
                P.write_video(part, frames(), lay.fps, {**options, "video_sound": "" if mute else str(track)})
                os.replace(part, out)
                beside.note(out)
            else:
                for i, img in enumerate(frames()):
                    P.write(S.sources.numbered(out, i), img, options)
            w, h = c.w, c.h
    except P.PictureError as e:
        raise M.StoryError(str(e)) from None
    finally:
        part.unlink(missing_ok=True)
        if film:
            track.unlink(missing_ok=True)
    result = {"output": str(out), "frames": lay.frames, "seconds": round(lay.seconds, 3), "width": w, "height": h, "rendered": scene_frames,
              "sound": None if mute else str(out if film else track)}  # fmt: skip
    kind = story.setting("subtitles_file")
    rows = M.subtitles(story, lay)
    if kind != "none" and rows:
        stem = out.stem.replace("#", "").rstrip("_-. ") or "film"
        made = captions.write(beside.free(out.with_name(f"{stem}.{kind}")), rows)
        beside.note(made)
        result["subtitles"] = str(made)
    return result


def stills(story: M.Story, story_path, progress: S.Progress | None = None, stopped: Callable[[], bool] | None = None) -> dict[str, S.Path]:
    """One small picture for each card, for the strip: {card: PNG}. Scenes render one draft frame each."""
    from ..render import picture as P

    story_path = Path(story_path)
    refresh(story, story_path.parent)
    lay = M.layout(story)
    ready(story, lay, story_path.parent)
    shots = S.Shots(story, story_path, int(story.setting("draft_height")))
    shots.render(shots.missing(lay, lambda slot: S.middle(slot, lay.fps)), progress, stopped)
    out = {}
    with Composer(story, story_path.parent, shots, shots.height) as c:
        for slot in lay.slots:
            p = shots.root / "cards" / f"{slot.card['id']}.png"
            P.write(p, c.card(slot, slot.n // 2))
            out[slot.card["id"]] = p
    return out
