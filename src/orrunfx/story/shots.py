# SPDX-License-Identifier: GPL-3.0-or-later
"""The rendered frames of a story's scenes, kept beside the story: ``film.orrstory.frames/<name>/000012.png``. The name stands for
everything that decides the picture (the scene, the files it uses, the camera, the size, the samples), so order, trims, titles,
colour and sound never render a frame again, and a changed scene does."""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import json
import math
import os
import re
import shutil
from collections.abc import Callable
from pathlib import Path

from . import model as M
from . import sources
from .compose import frame_size

PATTERN = "######.png"
_NOT_SEEN = (".wav", ".mp3", ".flac", ".ogg", ".opus", ".m4a", ".aac")  # files a scene names that no picture shows
_OWN = ("output", "width", "height", "spp", "display")  # what the story decides for itself
Progress = Callable[[int, int, str], None]


class Stopped(M.StoryError):
    """The person stopped it; what was finished is kept."""


class _Stop(BaseException):  # (progress.report swallows ordinary errors)
    pass


def read_scene(path):
    """The scene in a file, with its layers put together; nothing of it is built."""
    from ..core.commands import CommandError, Engine, scene_from_data

    path = Path(path)
    try:
        data = json.loads(path.read_text("utf-8"))
        if isinstance(data, dict) and data.get("compose"):
            e = Engine()
            e.load_scene(str(path))
            return e.scene
        return scene_from_data(data)
    except OSError as e:
        raise M.StoryError(f"could not read the scene {path}: {e.strerror or e}") from None
    except (CommandError, ValueError, RecursionError) as e:
        raise M.StoryError(f"{path.name} is not a scene this version can open: {str(e)[:300]}") from None


# -- what a scene sounds like and how long it is ---------------------------------------------------------------------
def lines(scene, frames) -> list[tuple[str, float, float]]:
    """(sound file, seconds after the first of ``frames``, volume) of the lines characters say."""
    if importlib.util.find_spec("orrunfx.audio.voice.onto_video") is None:
        return []
    return importlib.import_module("orrunfx.audio.voice.onto_video").lines_of(scene, frames)


def said(scene) -> list[list]:
    """[[scene frame, seconds, text]] of the lines characters say, muted ones left out."""
    from ..audio import wav

    out, fps = [], float(scene.settings.fps)
    for c in getattr(scene, "characters", ()):
        muted = {ly.get("name") for ly in getattr(c, "layers", ()) if ly.get("mute")}
        for x in getattr(c, "speech", ()):
            if x["name"] in muted or not str(x.get("text", "")).strip() or float(x.get("volume", 1.0)) <= 0.0:
                continue
            try:
                n, rate = wav.read(Path(str(x["sound"])).expanduser())
                long = len(n) / rate
            except (OSError, ValueError):
                long = max(1.0, len(str(x["text"])) / 15.0)
            out.append([round(float(x["start"]) * fps / float(c.fps), 4), round(long, 4), str(x["text"])])
    return sorted(out)


def _ends(channels, layers=()) -> float:
    from ..anim.store import frame_span

    span = frame_span({"channels": dict(channels or {}), "layers": list(layers or ())})
    return span[1] if span else 0.0


def last_frame(scene) -> int:
    """How long a shot of the scene probably is: to its last key, marker or line, or four seconds. Scenes don't say."""
    fps = float(scene.settings.fps)
    a = scene.anim or {}
    ends = [_ends(a.get("channels"), a.get("layers"))]
    ends += [float(m["frame"]) for m in scene.markers]
    for c in scene.characters:
        ends.append(_ends(c.channels, c.layers) * fps / float(c.fps))
    ends += [f + s * fps for f, s, _ in said(scene)]
    end = int(math.ceil(max(ends, default=0.0)))
    return max(1, min(end, 10**7)) if end > 0 else max(1, int(round(4.0 * fps)) - 1)


def facts(path, scene=None, camera: str = "") -> dict:
    """What a story keeps about a scene: its rate, its size (that of ``camera``, else of the one in use), and what is said in it."""
    from ..camera.solve import cameras
    from ..core import render_options as RO
    from ..core.render_camera import camera_of

    scene = scene or read_scene(path)
    r = scene.render
    known = cameras(scene)
    if camera and camera not in known:
        named = [k for k, p in known.items() if p.get("name") == camera]
        if not named:
            raise M.StoryError(f"{Path(path).name} has no camera {camera!r}; it has {', '.join(known) or 'none'}")
        camera = named[0]
    p = known.get(camera or camera_of(scene, 0.0), {})
    w, h = (p["width"], p["height"]) if p.get("width") and p.get("height") else (r.width, r.height)
    words = said(scene)
    under = str(RO.of(r)["video_sound"]).strip()
    return {"fps": float(scene.settings.fps), "width": int(w), "height": int(h), "sound": bool(words or under or scene.sounds or lines(scene, range(0, 2))), "said": words}


# -- which render a frame belongs to ---------------------------------------------------------------------------------
def _strings(x):
    if isinstance(x, str):
        yield x
    elif isinstance(x, dict):
        for v in x.values():
            yield from _strings(v)
    elif isinstance(x, list):
        for v in x:
            yield from _strings(v)


def _layers(data: dict, folder: Path) -> list[Path]:
    """The scene files a scene is put together from (scene/compose.py)."""
    block = data.get("compose")
    if not isinstance(block, dict):
        return []
    subs, refs = block.get("sublayers"), block.get("references")
    named = [*(subs if isinstance(subs, list) else ()), *(r.get("asset") for r in (refs if isinstance(refs, list) else ()) if isinstance(r, dict))]
    return [M.full_path(s, folder) for s in named if isinstance(s, str) and s]


def _stamp(p: Path) -> str:
    s = p.stat()
    return f"{s.st_size}:{s.st_mtime_ns}"


def scene_mark(path, samples: bool = False, inside: tuple = ()) -> str:
    """A name for what a scene file and the files it uses hold now, the scenes it is put together from with theirs. ``samples``: its own
    number of samples counts too."""
    path = Path(path)
    try:
        data = json.loads(path.read_text("utf-8"))
    except (OSError, ValueError, RecursionError) as e:
        raise M.StoryError(f"could not read the scene {path}: {e}") from None
    if not isinstance(data, dict):
        raise M.StoryError(f"{path.name} is not a scene")
    data = {**data, "format": (data.get("format") or {}).get("version") if isinstance(data.get("format"), dict) else None}
    if isinstance(data.get("render"), dict):
        data["render"] = {k: v for k, v in data["render"].items() if k not in _OWN or (samples and k == "spp")}
    data.pop("node_layout", None)
    h = hashlib.sha256(json.dumps(data, sort_keys=True).encode())
    for s in sorted({s for s in _strings(data) if "." in s and len(s) < 1000 and "\n" not in s and "\0" not in s}):
        if s.lower().endswith(_NOT_SEEN):
            continue
        try:
            p = path.parent / Path(s).expanduser()
            if "#" in p.name:  # a row of files
                files = sorted(p.parent.glob(re.sub(r"#+", "*", p.name)))[:100_000]
            else:
                files = [p] if p.is_file() else []
            for f in files:
                h.update(f"{f.name}={_stamp(f)};".encode())
        except (OSError, ValueError, RuntimeError):
            continue
    for p in _layers(data, path.parent):
        if p not in inside and len(inside) < 32:  # (a circle is refused when it is opened)
            h.update((scene_mark(p, samples, (*inside, path)) if p.is_file() else f"no {p.name}").encode())
    from ..unified.genstore import folder_for

    bricks = folder_for(path)
    if bricks.is_dir():
        for f in sorted(bricks.rglob("*")):
            if f.is_file():
                h.update(f"{f.name}={f.stat().st_size};".encode())  # (named by what they hold)
    return h.hexdigest()


class Shots:
    """Where the frames of a story's scene cards are, and how the missing ones get made. ``height`` 0 is the final film; anything
    else a draft that high."""

    def __init__(self, story: M.Story, story_path, height: int = 0):
        self.story, self.path, self.height = story, Path(story_path), height
        self.base = self.path.parent
        self.w, self.h = frame_size(story, height)
        self.samples = int(story.setting("draft_samples" if height else "samples"))
        self.bits = "16" if not height and int(story.setting("bits")) > 8 else "8"
        self._marks: dict[Path, str] = {}
        self._folders: dict[tuple, Path] = {}

    @property
    def root(self) -> Path:
        return self.path.with_name(self.path.name + ".frames")

    def size(self, card: dict) -> tuple[int, int]:
        """The size a scene is rendered at: the one it shows at, so that nothing is enlarged or shrunk afterwards."""
        s, f = M.full(card), card.get("facts", {})
        w, h = float(f.get("width") or 16), float(f.get("height") or 9)
        if s["fit"] == "original":
            k = self.h / self.story.size[1]
            return max(16, round(w * k)), max(16, round(h * k))
        a, b = self.w / w, self.h / h
        k = max(a, b) if s["fit"] == "fill" else min(a, b)
        up = math.ceil if s["fit"] == "fill" else round
        return max(16, self.w if k == a else int(up(w * k - 1e-6))), max(16, self.h if k == b else int(up(h * k - 1e-6)))

    def folder(self, card: dict) -> Path:
        s = M.full(card)
        scene = M.full_path(card["file"], self.base)
        key = (scene, s["camera"], self.size(card))
        if key not in self._folders:
            if scene not in self._marks:
                self._marks[scene] = scene_mark(scene, samples=not self.samples)
            text = json.dumps([self._marks[scene], s["camera"], key[2], self.samples, self.bits])
            stem = re.sub(r"[^A-Za-z0-9_-]+", "-", scene.stem)[:40] or "scene"
            self._folders[key] = self.root / f"{stem}-{'draft-' if self.height else ''}{hashlib.sha256(text.encode()).hexdigest()[:16]}"
        return self._folders[key]

    def file(self, card: dict, frame: int) -> Path:
        return self.folder(card) / f"{frame:06d}.png"

    def scale(self, card: dict, frame: int, high: int) -> float:
        """How large a rendered pixel shows in a picture ``high``."""
        return high / self.h

    def missing(self, lay: M.Layout | None = None, frames: Callable[[M.Slot], list[int]] | None = None) -> list[tuple[dict, list[int]]]:
        """[(card, its frames to render)], cards of one scene, camera and size together."""
        lay = lay or M.layout(self.story)
        want: dict[Path, tuple[dict, set[int]]] = {}
        for slot in lay.slots:
            if slot.card["kind"] == "scene":
                need = frames(slot) if frames else M.used(slot, lay.fps)
                want.setdefault(self.folder(slot.card), (slot.card, set()))[1].update(need)
        out = []
        for card, need in want.values():
            if left := sorted(k for k in need if not self.file(card, k).is_file()):
                out.append((card, left))
        return out

    def render(self, todo: list[tuple[dict, list[int]]], progress: Progress | None = None, stopped: Callable[[], bool] | None = None) -> int:
        """Renders the frames of :meth:`missing`; each is kept as soon as it is done. Stopped when ``stopped`` says so."""
        total, done = sum(len(f) for _, f in todo), 0
        for card, frames in todo:
            done += self._render(card, frames, done, total, progress, stopped)
        return done

    def _render(self, card, frames, before, total, progress, stopped) -> int:
        from ..core.commands import CommandError, Engine
        from ..core.progress import reporting

        folder, scene = self.folder(card), M.full_path(card["file"], self.base)
        s = M.full(card)
        new = folder / f".new-{os.getpid()}"
        shutil.rmtree(new, ignore_errors=True)
        new.mkdir(parents=True)
        made = 0

        doubtful: set[int] = set()  # frames where some node did not cook: not kept before the render says that nothing is missing in them

        def keep(all_of_them: bool = True) -> None:
            nonlocal made
            for p in sorted(new.glob("*.png")):
                if not all_of_them and int(re.sub(r"\D", "", p.stem) or 0) in doubtful:
                    continue
                right = p.stem.endswith("_R")  # of a 3D pair the left eye is the film's
                if right:
                    p.unlink()
                    continue
                os.replace(p, folder / f"{p.stem.removesuffix('_L')}.png")
                made += 1

        def say(_done: int, _total: int, message: str) -> None:
            if (m := re.match(r"frame (\d+):", message)) and e._not_cooked(int(m[1])):
                doubtful.add(int(m[1]))
            keep(False)
            if progress is not None:
                progress(before + made, total, f"{scene.name}: {made} of {len(frames)} frames rendered")
            if stopped is not None and stopped():
                raise _Stop

        e = Engine()
        if stopped is not None and stopped():
            raise Stopped("stopped")
        if progress is not None:
            progress(before, total, f"opening {scene.name}")
        try:
            if broken := e.load_scene(str(scene)).get("broken"):
                raise M.StoryError(f"{card['id']}: nodes of {scene.name} do not cook: " + "; ".join(f"{k}: {v}" for k, v in broken.items()))
            e.set_render_settings(percent=100, region=False, frame_step=1, time_old=100, time_new=100, burn_in=False, overwrite=True, placeholders=False,
                                  metadata=False, bits=self.bits, stereo_files="separate files", display="sRGB")  # fmt: skip
            w, h = self.size(card)
            with reporting(say):
                got = e.render_final(",".join(map(str, frames)), str(new / PATTERN), self.samples, w, h, s["camera"])
            if got.get("failed"):
                keep()
                for f in got["failed"]:
                    (folder / f"{int(f):06d}.png").unlink(missing_ok=True)
                raise M.StoryError(f"{card['id']}: {scene.name} did not cook at frame " + "; ".join(f"{k}: {v}" for k, v in got["failed"].items()))
            keep()
        except _Stop:
            raise Stopped("stopped") from None
        except CommandError as err:
            raise M.StoryError(f"{card['id']} ({scene.name}): {err}") from None
        finally:
            shutil.rmtree(new, ignore_errors=True)
        if gone := [k for k in frames if not self.file(card, k).is_file()]:
            raise M.StoryError(f"{card['id']}: frame {gone[0]} of {scene.name} was not made")
        return made

    def clear(self) -> int:
        """Takes away kept frames that no card of the story uses any more; how many."""
        used = {self.folder(c) for c in self.story.cards if c["kind"] == "scene"}
        n = 0
        for f in self.root.iterdir() if self.root.is_dir() else ():
            if f.is_dir() and f not in used and re.search(r"-[0-9a-f]{16}\Z", f.name) and ("-draft-" in f.name) == bool(self.height):
                n += len(list(f.glob("*.png")))
                shutil.rmtree(f, ignore_errors=True)
        return n


class Found:
    """What is there to look at while editing: the final frame, else the draft one. Renders nothing."""

    def __init__(self, story: M.Story, story_path):
        self.sets = (Shots(story, story_path), Shots(story, story_path, int(story.setting("draft_height"))))

    def _of(self, card: dict, frame: int) -> Shots:
        return next((s for s in self.sets if s.file(card, frame).is_file()), self.sets[1])

    def file(self, card: dict, frame: int) -> Path:
        return self._of(card, frame).file(card, frame)

    def scale(self, card: dict, frame: int, high: int) -> float:
        return self._of(card, frame).scale(card, frame, high)


def middle(slot: M.Slot, fps: float) -> list[int]:
    """The one picture that stands for a card on the strip."""
    a, b, mix = M.picked(slot, slot.n // 2, fps)
    return [a, b] if mix > 0.0 else [a]


def file_facts(path, kind: str, camera: str = "") -> dict:
    return facts(path, camera=camera) if kind == "scene" else sources.facts(path, kind)
