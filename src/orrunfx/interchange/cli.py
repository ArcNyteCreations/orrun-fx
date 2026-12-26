# SPDX-License-Identifier: GPL-3.0-or-later
"""``orrunfx-shot``: render and exchange shots with no window, for scripts and render farms (docs/INTERCHANGE.md).

    orrunfx-shot info    shot.orrun
    orrunfx-shot render  shot.orrun --frames 1-240 --out renders/shot_####.exr
    orrunfx-shot render  shot.orrun --frames 1-240 --chunk 3/8 --skip-existing
    orrunfx-shot export  shot.orrun shot.abc --frames 1-240
    orrunfx-shot convert walk.fbx walk.usdc

Standard output holds one line of JSON, the result; progress goes to standard error. The exit code is 0 when all of
it worked, 1 when something failed (the JSON line says what) and 2 for a wrong command line. Nothing here imports Qt.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
from pathlib import Path

SCENES = (".orrun", ".json")


class _Failed(Exception):
    """Ends the run with exit code 1; ``result`` still goes in the JSON line."""

    def __init__(self, why: str, result: dict | None = None):
        super().__init__(why)
        self.result = result or {}


def chunk_of(frames: list[int], text: str) -> list[int]:
    """Part ``i/n`` of the frames: n runs in order, as even as they can be (empty when n is more than there are)."""
    i, slash, n = text.partition("/")
    if not (slash and i.isdecimal() and n.isdecimal() and 1 <= int(i) <= int(n)):
        raise ValueError(f"--chunk is like 3/8 (the third of eight parts), got {text!r}")
    k, parts = int(i), int(n)
    return frames[len(frames) * (k - 1) // parts:len(frames) * k // parts]


def _say(done: int, total: int, message: str) -> None:
    print(f"[{done}/{total}] {message}" if message else f"[{done}/{total}]", file=sys.stderr, flush=True)


@contextlib.contextmanager
def _clean_stdout():
    """Everything printed meanwhile goes to standard error, from compiled libraries (Warp, Slang) and worker processes
    too, so that standard output holds the result alone."""
    sys.stdout.flush()
    try:
        keep = os.dup(1)
    except OSError:  # started without a standard output
        yield
        return
    try:
        os.dup2(2, 1)
        with contextlib.redirect_stdout(sys.stderr):
            yield
    finally:
        os.dup2(keep, 1)
        os.close(keep)


def _open(path: str, allow_broken: bool = False):
    """(an engine holding the scene, its nodes that do not cook); a scene with nodes that do not cook is refused unless told otherwise."""
    from ..core.commands import Engine

    engine = Engine()
    broken = engine.load_scene(path).get("broken") or {}
    if broken and not allow_broken:
        raise _Failed("nodes of the scene do not cook: " + "; ".join(f"{k}: {v}" for k, v in broken.items())
                      + " (--allow-broken goes on without them)", {"broken": broken})
    return engine, broken


def _info(a) -> dict:
    from . import FORMATS, read
    from .commands import describe

    if Path(a.file).suffix.lower() in FORMATS:
        return describe(read(a.file, fps=a.fps))
    from dataclasses import asdict

    from ..core.render_camera import moves

    e, broken = _open(a.file, allow_broken=True)
    g = e.scene.graph or {}
    return {"objects": e.scene.object_names(), "nodes": len(g.get("nodes", {})), "display": g.get("display"),
            "fps": e.scene.settings.fps, "render": asdict(e.scene.render), "camera_moves": moves(e.scene),
            "broken": broken}


def _render(a) -> dict:
    from ..core.progress import reporting
    from ..core import render_options as RO
    from ..core.render_camera import camera_at
    from ..render.orrun import frame_files, output_paths, video_path

    out = str(Path(a.out).expanduser().absolute()) if a.out else ""
    e, _ = _open(a.scene, a.allow_broken)
    pairs = dict(RO.frame_pairs(e.scene.render, a.frames))  # the number in a file's name -> the scene's frame it shows
    pattern = out or e.scene.render.output
    film = video_path(pattern) is not None
    if film and a.chunk:
        raise _Failed("a video can't be made in parts: render numbered pictures, e.g. --out shot_####.png")
    frames = chunk_of(list(pairs), a.chunk) if a.chunk else list(pairs)
    many = len(a.frames) > 1 and not film
    if many and out and "#" not in out:  # one name for a frame, whichever part or how few of them are left to render
        p = Path(out)
        out = str(p.with_name(f"{p.stem}_####{p.suffix}"))
    pattern = out or pattern
    if many and "#" not in pattern:
        p = Path(pattern)
        pattern = out = str(p.with_name(f"{p.stem}_####{p.suffix}"))
    skipped = []

    def files(f: int) -> list[str]:
        exr, png = output_paths(pattern, f)
        lens, g = (camera_at(e.scene, float(pairs[f])) or {}).get("lens"), RO.of(e.scene.render)
        return [p for x in ((exr, png), (None, png)) for p in frame_files(*x, lens, g)] if exr else frame_files(None, png, lens, g)

    if a.skip_existing and not film:
        def there(f: int) -> bool:
            return all(Path(p).is_file() and Path(p).stat().st_size > 0 for p in files(f))

        skipped = [f for f in frames if there(f)]
        frames = [f for f in frames if f not in skipped]
    if not frames:
        return {"frames": [], "skipped": skipped}
    with reporting(_say):
        res = e._render_shot(",".join(map(str, a.frames)), a.spp, a.width, a.height, [("", out)], numbers=set(frames))[0]
    res["skipped"] = skipped
    if res.get("failed") and not a.allow_broken:
        for f in res["failed"]:  # pictures that lack the node: --skip-existing must not take them for finished ones
            for p in files(int(f)):
                Path(p).unlink(missing_ok=True)
        raise _Failed("the displayed node did not cook at frame " + "; ".join(f"{k}: {v}" for k, v in
                                                                              res["failed"].items()), res)
    return res


def _export(a) -> dict:
    import tempfile

    e, _ = _open(a.scene, a.allow_broken)
    with tempfile.TemporaryDirectory(prefix="orrunfx-shot-") as tmp:  # a long shot's frames do not fit in memory
        try:
            return _write_shot(e, a, Path(tmp) / "shot.orc")
        finally:
            if e.recorder is not None:
                e.recorder.close()  # Windows deletes no open file


def _write_shot(e, a, frames: Path) -> dict:
    from ..core.progress import reporting

    start = end = None
    if a.frames:
        start, end = a.frames[0], a.frames[-1]
        if e.scene.object_names() and end > 0:
            _say(0, end, "simulating")
            e.start_recording(str(frames))
            with reporting(_say):
                e.step(end)
    with reporting(_say):
        return e.export_scene(str(Path(a.out).expanduser().absolute()), start=start, end=end, skeletons=a.skeletons)


def _convert(a) -> dict:
    import numpy as np

    from . import read, write

    d = read(a.file, fps=a.fps, clip=a.clip)
    if a.scale != 1.0:
        d = d.in_basis(np.eye(3), a.scale)
    out = Path(a.out).expanduser()
    if out.resolve() == Path(a.file).resolve():
        raise _Failed("the new file cannot be the one it is read from")
    out.parent.mkdir(parents=True, exist_ok=True)
    notes = write(d, out)
    return {"path": str(out.absolute()), "start": float(d.frames[0]), "end": float(d.frames[-1]), "fps": d.fps,
            "objects": sum(n.data is not None for n in d.nodes), "bytes": out.stat().st_size, "notes": notes}


def _story(a) -> dict:
    from ..story.edit import Editor
    from ..story.export import export, stills
    from ..story.model import StoryError

    def stopped() -> bool:
        return bool(a.stop_file) and Path(a.stop_file).exists()

    out = str(Path(a.out).expanduser().absolute()) if a.out else ""
    try:
        e = Editor.open(a.file)
        if a.stills:
            return {"stills": {k: str(p) for k, p in stills(e.story, e.path, _say, stopped).items()}}
        return export(e.story, e.path, out, a.draft, _say, stopped)
    except StoryError as err:
        raise _Failed(str(err)) from None


def _frames(text: str) -> list[int]:
    from ..core.render_commands import parse_frames

    try:
        out = parse_frames(text)
    except ValueError:
        out = []
    if not out:
        raise argparse.ArgumentTypeError(f'frames are like "12", "1-240" or "1-240x2", got {text!r}')
    return out


def _range(text: str) -> list[int]:
    out = _frames(text)
    if out != list(range(out[0], out[-1] + 1)):
        raise argparse.ArgumentTypeError(f'a file holds every frame of a range, like "1-240"; got {text!r}')
    return out


def _chunk(text: str) -> str:
    try:
        chunk_of([], text)
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e)) from None
    return text


def _positive(text: str) -> float:
    v = float(text)
    if not 0.0 < v < float("inf"):
        raise argparse.ArgumentTypeError(f"must be more than 0, got {text}")
    return v


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="orrunfx-shot", description="Render and exchange shots without opening the app.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    scene_help = "a scene saved by Orrastra (" + ", ".join(SCENES) + ")"

    p = sub.add_parser("info", help="what a scene, or a USD, Alembic, glTF or FBX file, holds")
    p.add_argument("file")
    p.add_argument("--fps", type=_positive, default=None, help="frames a second to read the file at (default: its own)")
    p.set_defaults(run=_info)

    p = sub.add_parser("render", help="render frames of a scene with Orrastra Render's film mode")
    p.add_argument("scene", help=scene_help)
    p.add_argument("--frames", type=_frames, required=True, help='"12", "1-240", "1-240x2" (every 2nd) or "3,4,8"')
    p.add_argument("--chunk", type=_chunk, default=None, help="only this part of the frames, e.g. 3/8. A machine that "
                   "renders a later part of a simulated scene first simulates up to it")
    p.add_argument("--out", default="", help="picture path, # = frame number, .exr (a .png beside it) or .png "
                   "(default: the scene's own setting)")
    p.add_argument("--skip-existing", action="store_true", help="leave out frames whose pictures are there already")
    p.add_argument("--spp", type=int, default=0, help="samples a pixel (default: the scene's)")
    p.add_argument("--width", type=int, default=0)
    p.add_argument("--height", type=int, default=0)
    p.add_argument("--allow-broken", action="store_true", help="render even if a node does not cook")
    p.set_defaults(run=_render)

    p = sub.add_parser("export", help="write a scene's shot as USD, Alembic, glTF or FBX")
    p.add_argument("scene", help=scene_help)
    p.add_argument("out", help="the new file: .usd .usda .usdc .abc .gltf .glb .fbx")
    p.add_argument("--frames", type=_range, default=None, help='"1-240": simulate to the last, write the range '
                                                               "(default: the start only)")
    p.add_argument("--skeletons", choices=("auto", "on", "off"), default="auto",
                   help="characters as a mesh on a moving skeleton (auto: for glTF and FBX)")
    p.add_argument("--allow-broken", action="store_true", help="export even if a node does not cook")
    p.set_defaults(run=_export)

    p = sub.add_parser("story", help="make the film of a story: its shots, titles and sound as one video")
    p.add_argument("file", help="a story (.orrstory, docs/STORY.md)")
    p.add_argument("--out", default="", help="the video, or numbered pictures like film_####.png (default: the story's own setting, else beside it)")
    p.add_argument("--draft", action="store_true", help="small and quick, to judge the timing")
    p.add_argument("--stills", action="store_true", help="only one small picture for each card")
    p.add_argument("--stop-file", default="", help="stops, keeping the finished frames, once this file is there")
    p.set_defaults(run=_story)

    p = sub.add_parser("convert", help="turn one USD, Alembic, glTF or FBX file into another")
    p.add_argument("file")
    p.add_argument("out")
    p.add_argument("--clip", default=None, help="the animation to take, in a file that holds several")
    p.add_argument("--fps", type=_positive, default=None, help="frames a second to sample at (default: the file's own)")
    p.add_argument("--scale", type=_positive, default=1.0, help="times the file's size (0.01 for an Alembic file made "
                                                               "in centimetres, which it cannot say)")
    p.set_defaults(run=_convert)
    return ap


def main(argv: list[str] | None = None) -> int:
    a = parser().parse_args(argv)
    try:
        with _clean_stdout():
            out, code = {"ok": True, **a.run(a)}, 0
    except _Failed as e:
        out, code = {"ok": False, "error": str(e), **e.result}, 1
    except KeyboardInterrupt:
        out, code = {"ok": False, "error": "stopped"}, 1
    except Exception as e:  # noqa: BLE001 - a farm needs the code and the reason, whatever went wrong
        from ..core.commands import CommandError
        from . import InterchangeError

        if not isinstance(e, (CommandError, InterchangeError, OSError)):  # ours to fix: say where
            import traceback

            traceback.print_exc()
        out, code = {"ok": False, "error": str(e) or type(e).__name__}, 1
    if code:
        print(f"orrunfx-shot: {out['error']}", file=sys.stderr)
    print(json.dumps(out, default=str), flush=True)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
