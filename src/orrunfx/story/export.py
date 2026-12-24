# SPDX-License-Identifier: GPL-3.0-or-later
"""A story as one video (or numbered pictures and a WAV): renders what is missing, puts the frames together, mixes the sound."""

from __future__ import annotations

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
        if not x.get("file"):
            continue
        kind = x.get("kind", "sound")
        path = M.full_path(x["file"], base)
        if (path, kind) not in known:
            try:
                known[path, kind] = S.file_facts(path, kind)
            except M.StoryError as e:
                raise M.StoryError(f"{x['id']}: {e}") from None
        if x.get("facts") != known[path, kind]:
            x["facts"] = dict(known[path, kind])
            out.append(x["id"])
    story.check()
    return out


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
    if film and (why := P.video_problem(str(out), RO.full(options))):
        raise M.StoryError(why)
    if any(M.full_path(x["file"], base) == out for x in (*story.cards, *story.sounds) if x.get("file")):
        raise M.StoryError(f"{out.name} is one of the story's own files: choose another name for the film")
    shots = S.Shots(story, story_path, int(story.setting("draft_height")) if draft else 0)
    todo = shots.missing(lay)
    scene_frames = sum(len(f) for _, f in todo)
    total = scene_frames + lay.frames
    say = progress or (lambda *_: None)
    shots.render(todo, lambda d, _n, m: say(d, total, m), stopped)
    out.parent.mkdir(parents=True, exist_ok=True)
    mute = sound.silent(story, lay)
    track = out.with_name(f".{out.stem.replace('#', '')}-{os.getpid()}.wav") if film else out.with_name((out.stem.replace("#", "").rstrip("_-. ") or "film") + ".wav")
    part = out.with_name(f".{out.stem}-{os.getpid()}{out.suffix}")
    try:
        if not mute:
            say(scene_frames, total, "mixing the sound")
            wav.write(track, sound.mix(story, lay, base), bits=24)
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
        result["subtitles"] = str(captions.write(out.with_name(f"{stem}.{kind}"), rows))
    return result


def stills(story: M.Story, story_path, progress: S.Progress | None = None, stopped: Callable[[], bool] | None = None) -> dict[str, S.Path]:
    """One small picture for each card, for the strip: {card: PNG}. Scenes render one draft frame each."""
    from ..render import picture as P

    story_path = Path(story_path)
    lay = M.layout(story)
    shots = S.Shots(story, story_path, int(story.setting("draft_height")))
    shots.render(shots.missing(lay, lambda slot: S.middle(slot, lay.fps)), progress, stopped)
    out = {}
    with Composer(story, story_path.parent, shots, shots.height) as c:
        for slot in lay.slots:
            p = shots.root / "cards" / f"{slot.card['id']}.png"
            P.write(p, c.card(slot, slot.n // 2))
            out[slot.card["id"]] = p
    return out
