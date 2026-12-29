# SPDX-License-Identifier: GPL-3.0-or-later
"""Final render commands: render settings and ``render_final`` (Orrastra Render's film mode, headless; docs/RENDERING.md).

``render_final`` renders what the engine holds (built and stepped, or the start state) through
``orrunfx.render.orrun``: every object as what it is (fields from their bricks, sim meshes, the liquid's surface, smoke
as a volume), the studio Look, to a multilayer EXR with Blender's pass names and a display PNG. With ``frames`` it
steps the simulation and renders each frame, as Render Animation does in the app.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import TYPE_CHECKING, Any

from . import render_options as RO
from . import scene_view
from . import view_options as VO

RENDER_COMMANDS = ("get_render_settings", "set_render_settings", "render_final")
SETTING_LIMITS = {"width": (16, 16384), "height": (16, 16384), "spp": (1, 65536), "max_bounces": (0, 64),
                  "seed": (0, 2**31 - 1), "min_samples": (0, 65536), "glare_streaks": (0, 16)}
# format 16: the float settings' limits (0 = off for each)
FLOAT_LIMITS = {"noise_threshold": (0.0, 1.0), "time_limit": (0.0, 7 * 24 * 3600.0), "clamp_direct": (0.0, 1.0e6),
                "clamp_indirect": (0.0, 1.0e6), "glare": (0.0, 1.0), "glare_size": (0.0, 0.5),
                "glare_angle": (-360.0, 360.0)}
# orrunrender.ocio.VIEWS / DISPLAYS (tests/core/test_render_colour.py keeps them equal; no renderer import here)
RENDER_VIEWS, RENDER_DISPLAYS = RO.VIEWS, RO.DISPLAYS


def check_render_settings(r) -> None:
    """Raise ValueError when render settings are out of limits (validate_scene calls this)."""
    from .validate import check_int

    for k, (lo, hi) in SETTING_LIMITS.items():
        check_int(getattr(r, k), f"render {k}", lo, hi)
    for k in ("denoise", "spectral", "motion_blur"):
        if not isinstance(getattr(r, k), bool):
            raise ValueError(f"render {k} is true or false")
    for k, (lo, hi) in FLOAT_LIMITS.items():
        v = getattr(r, k)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not lo <= float(v) <= hi:
            raise ValueError(f"render {k} is a number from {lo:g} to {hi:g} (0 = off)")
    sh = r.shutter
    if isinstance(sh, bool) or not isinstance(sh, (int, float)) or not 0.0 < float(sh) <= 2.0:
        raise ValueError("render shutter is the open time in frames, more than 0 and at most 2 (0.5 = half a frame)")
    if r.view not in RENDER_VIEWS:
        raise ValueError(f"render view is one of {', '.join(RENDER_VIEWS)}")
    if r.display not in RENDER_DISPLAYS:
        raise ValueError(f"render display is one of {', '.join(RENDER_DISPLAYS)}")
    if not isinstance(r.output, str) or not r.output.strip():
        raise ValueError("render output is a path, e.g. renders/shot_####.exr")
    end = Path(r.output).suffix.lower()
    if end not in (*RO.STILLS, *RO.VIDEOS):
        raise ValueError(f"render output ends in .exr (multilayer passes, a .png beside it), {', '.join((*RO.STILLS[1:], *RO.VIDEOS))}")
    RO.check(r.options)
    VO.check(r.viewing)
    if not isinstance(r.active_camera, str):
        raise ValueError("render active_camera is a Camera node's name, or empty for the settings' own camera")
    cam = r.camera
    if cam is not None:
        if not isinstance(cam, dict) or set(cam) - {"eye", "target", "up", "fov", "lens"} or not {"eye", "target"} <= set(cam):
            raise ValueError("render camera is {eye: [x, y, z], target: [x, y, z], up?, fov? (vertical degrees), lens? (docs/CAMERAS.md)}")
        if "lens" in cam:
            from ..camera.optics import check

            check(cam["lens"])
        for k in ("eye", "target", "up"):
            if k in cam and (len(cam[k]) != 3 or not all(isinstance(v, (int, float)) and math.isfinite(v)
                                                         for v in cam[k])):
                raise ValueError(f"render camera {k} is three numbers")
        if math.dist(cam["eye"], cam["target"]) < 1e-6:
            raise ValueError("render camera eye and target are the same point")
        fov = cam.get("fov", 40.0)
        if not isinstance(fov, (int, float)) or not 1.0 <= fov <= 170.0:
            raise ValueError("render camera fov is 1 to 170 degrees (vertical)")


def shot_camera(cam: dict | None):
    """The settings' camera as ``orrun.ShotCamera`` (None stays None)."""
    if cam is None:
        return None
    from ..render.orrun import ShotCamera

    return ShotCamera(tuple(cam["eye"]), tuple(cam["target"]), tuple(cam.get("up", (0.0, 0.0, 1.0))),
                      math.radians(float(cam.get("fov", 40.0))), dict(cam.get("lens") or {}), tuple(cam["size"]) if cam.get("size") else None)


def shot_cameras(scene, frame: float, camera: str | None = None, motion=None):
    """(the render camera at ``frame``, {frame - 1: ..., frame + 1: ...}): the frames beside it through the same camera, so
    nothing smears across a cut. ``camera``: a Camera node in place of the one in use."""
    from .render_camera import camera_at, camera_of

    use = camera_of(scene, frame) if camera is None else camera
    now, before, after = (shot_camera(camera_at(scene, f, use, motion)) for f in (frame, frame - 1, frame + 1))
    return now, {frame - 1: before, frame + 1: after}


def frame_info(scene, frame: float, cam, camera: str = "", size=None, path: str | None = None) -> dict:
    """What a frame's files and burned-in text say about it (render_options BURN)."""
    import datetime

    fps = float(scene.settings.fps)
    s = frame / fps
    node = ((scene.graph or {}).get("nodes") or {}).get(camera) or {}
    lens = (cam.lens if cam is not None else None) or {}
    out = {"scene": Path(path).stem if path else "", "date": datetime.datetime.now().astimezone().strftime("%Y-%m-%d %H:%M"), "frame": f"{frame:g}",
           "time": f"{int(s // 3600):02d}:{int(s // 60) % 60:02d}:{int(s) % 60:02d}:{int(round((s % 1.0) * fps)) % max(1, int(round(fps))):02d}",
           "camera": (node.get("params") or {}).get("name", "")}
    if size:
        out["size"] = f"{size[0]} x {size[1]}"
    if cam is not None and size:
        from ..camera import optics

        out["lens"] = f"{optics.focal_of(lens, size[0] / size[1]) if lens else optics.focal_for({}, size[0] / size[1], math.degrees(cam.fov)):.0f} mm"
        if lens.get("fstop"):
            out["lens"] += f" f/{lens['fstop']:g}"
            out["focus"] = f"focus {lens.get('focus', 0.0):.2f} m"
    return out


def _look_ahead(engine, snaps: dict) -> bool:
    """Record the next frame's snapshot for motion blur and put the simulation back where it was (checkpoint),
    so a render leaves the sim on the last frame it rendered. False when a solver can't be checkpointed (the
    caller then steps on, as a render of the next frame would)."""
    from . import checkpoint as C
    from .snapshot import snapshot

    sim = engine.sim
    if sim is None or C.supports(sim):
        return False
    try:
        state = C.snapshot(sim)
        frame = int(sim.frame)
        sim.step()
        snaps[int(sim.frame)] = snapshot(engine, full=True)
        C.restore(sim, *state)
    except Exception:  # noqa: BLE001 - never hand out a half-restored state: the next step rebuilds
        engine._invalidate()
        raise
    if int(sim.frame) != frame:
        engine._invalidate()
    return True


def own_size(look, width: int = 0, height: int = 0) -> tuple[int, int] | None:
    """A camera's own picture size, or None. ``width`` and ``height`` asked for this one render come before it; one of them alone
    keeps its shape."""
    size = look.size if look is not None else None
    if size is None or not (width or height):
        return size
    return width or max(1, round(height * size[0] / size[1])), height or max(1, round(width * size[1] / size[0]))


def video_sizes(scene, rs, frames: list[int], camera: str = "", width: int = 0, height: int = 0) -> str:
    """Why these frames can't be one video ("" when they can): the cameras cut to have pictures of different sizes."""
    from types import SimpleNamespace

    from ..camera.solve import cameras
    from .render_camera import camera_of

    known, sizes = cameras(scene), {}
    for f in frames:
        p = known.get(camera or camera_of(scene, f), {})
        own = SimpleNamespace(size=(p["width"], p["height"]) if p.get("width") and p.get("height") else None)
        sizes.setdefault(RO.picture_size(rs, own_size(own, width, height)), f)
    if len(sizes) < 2:
        return ""
    return "a video is one size all through, and its cameras are not: " + ", ".join(f"{w} × {h} from frame {f}" for (w, h), f in sizes.items())


def parse_frames(text: str) -> list[int]:
    """"12", "1-48", "1-48x2" (every 2nd) or "3 4 8" / "3,4,8"."""
    out: list[int] = []
    for part in str(text).replace(",", " ").split():
        step = 1
        if "x" in part:
            part, s = part.split("x", 1)
            step = max(1, int(s))
        if "-" in part:
            a, b = part.split("-", 1)
            out += range(int(a), int(b) + 1, step)
        else:
            out.append(int(part))
    return sorted(dict.fromkeys(out))


class RenderCommands:
    """Mixed into Engine."""

    if TYPE_CHECKING:
        scene: Any
        sim: Any

        def _checkpoint(self, label: str) -> None: ...
        def _ensure_sim(self) -> Any: ...
        def _camera_moved(self) -> None: ...
        def step(self, frames: int = 1) -> dict: ...
        def _geo_evaluate(self, g: Any, node: str, frame: float, graph: dict) -> dict: ...

    def get_render_settings(self) -> dict:
        """The scene's final render settings: width, height, spp (samples a pixel), denoise, spectral, max_bounces,
        seed, motion_blur and shutter (open time in frames, centred), view (AgX, Standard, ACES 2.0, Raw) and display
        (sRGB, Display P3), output (path; # = frame number), camera (None: a framing view / the app's viewport),
        noise_threshold and min_samples (adaptive sampling; 0 = off / automatic), time_limit (seconds; 0 = none) and
        clamp_direct, clamp_indirect (the most light one sample adds; 0 = no cap), glare (the share of the light a lens
        spreads round bright things; 0 = off, 0.1 clear, 0.3 misty), glare_size (the halo's radius as a share of the
        picture's longer side), glare_streaks (points of the star, 0 = none) and glare_angle (degrees). active_camera: the
        Camera node renders look through ("" = the camera above). Then every option of the frame, time, film, light paths,
        colour and files (docs/CAMERAS.md "Render settings"), such as transparent, percent, frame_step, look or burn_in."""
        from dataclasses import asdict

        out = asdict(self.scene.render)
        out.pop("viewing")
        return {**out, **RO.full(out.pop("options"))}

    def set_render_settings(self, **values) -> dict:
        """Change final render settings (see get_render_settings); one undo step. Never affects the simulation."""
        from dataclasses import fields, replace

        from .commands import CommandError

        known = {f.name for f in fields(self.scene.render)} - {"options", "viewing"}
        bad = set(values) - known - set(RO.OPTIONS)
        if bad:
            raise CommandError(f"unknown render settings {sorted(bad)}; valid: {sorted(known | set(RO.OPTIONS))}")
        options = {**self.scene.render.options, **{k: v for k, v in values.items() if k in RO.OPTIONS}}
        if values.get("active_camera"):
            from ..camera.solve import cameras

            found = cameras(self.scene)
            use = values["active_camera"]
            use = next((k for k, p in found.items() if p.get("name") == use), use)
            if use not in found:
                raise CommandError(f"no camera {use!r}; cameras are {[p.get('name') or k for k, p in found.items()]}")
            values = {**values, "active_camera": use}
        new = replace(self.scene.render, options=RO.slim(options), **{k: v for k, v in values.items() if k in known})
        try:
            check_render_settings(new)
        except (ValueError, TypeError) as e:
            raise CommandError(str(e)) from None
        if new == self.scene.render:  # OK with nothing changed: no undo step
            return self.get_render_settings()
        named = {k: o for k, o in {**RO.FIELDS, **RO.OPTIONS}.items() if k in values}
        self._checkpoint(next(iter(named.values())).spec.label if len(named) == 1 == len(values) else "render settings")
        if new.camera != self.scene.render.camera:  # a camera set by hand, or none: the old one's keys go with it
            from .render_camera import without

            self.scene.anim = without(self.scene.anim)
        self.scene.render = new
        self._camera_moved()
        return self.get_render_settings()

    def render_final(self, frames: str = "", output: str = "", spp: int = 0, width: int = 0, height: int = 0, camera: str = "") -> dict:
        """Render the scene with Orrastra Render's film mode (the final render; no Blender needed): what the engine holds
        now, or with ``frames`` ("1-48", "12", "1-48x2") the simulation stepped to each frame and rendered. Writes
        ``output`` (default the settings' output; ``#`` = frame number): an .exr gets Blender's multilayer passes and a
        .png display picture beside it; .jpg, .tif, .webp, .avif, .dpx, .cin and .jp2 are pictures, .mp4, .mov, .mkv and .webm
        a video of the frames. ``spp``, ``width``, ``height`` override the settings for this render, ``camera`` (a Camera
        node or its name) the camera.
        Returns {image (the last PNG), exr, frames, seconds, notes, and failed ({frame: why}) when the displayed node
        did not cook at a frame, whose picture then lacks it}."""
        from .commands import CommandError

        if camera:
            from ..camera.solve import cameras

            found = cameras(self.scene)
            camera = next((k for k, p in found.items() if p.get("name") == camera), camera)
            if camera not in found:
                raise CommandError(f"no camera {camera!r}; cameras are {[p.get('name') or k for k, p in found.items()]}")
        return self._render_shot(frames, spp, width, height, [(camera, output)])[0]

    def _render_shot(self, frames: str, spp: int, width: int, height: int, takes: list[tuple[str, str]], numbers=None) -> list[dict]:
        """:meth:`_render_takes`, all its pictures on one graphics device, with one renderer for those that differ in their camera
        alone."""
        from contextlib import closing
        from importlib.util import find_spec

        from .commands import CommandError

        if find_spec("orrunrender") is None:
            raise CommandError("final renders need Orrastra Render (the orrunrender package), which is not installed here")
        from ..render import orrun as O

        with O.one_card(), closing(O.Kept()) as kept:
            return self._render_takes(kept, frames, spp, width, height, takes, numbers)

    def _render_takes(self, kept, frames: str, spp: int, width: int, height: int, takes: list[tuple[str, str]], numbers=None) -> list[dict]:
        """One pass of the simulation, every frame rendered through each of ``takes``: [(Camera node or "" for the one in use,
        output or "" for the settings' own)]. ``numbers``: only the files with these numbers. Returns render_final's answer for each."""
        from dataclasses import replace

        from ..render import orrun as O
        from . import nodegraph as G
        from . import progress
        from .commands import CommandError

        rs = self.scene.render
        over = {k: v for k, v in (("spp", spp), ("width", width), ("height", height)) if v}
        rs = replace(rs, **over)
        outputs = [out or rs.output for _, out in takes]
        base = getattr(self, "renders_folder", None)  # the app's renders folder (Preferences > File Paths)
        base = base() if callable(base) else base
        try:
            for out in outputs:
                check_render_settings(replace(rs, output=out))
            g = RO.of(rs)
            pairs = RO.frame_pairs(rs, parse_frames(frames)) if frames else []
            if numbers is not None:
                pairs = [x for x in pairs if x[0] in numbers]
            if frames and not pairs:
                raise ValueError(f"no picture to render in frames {frames!r}")
            clips = [O.video_path(out, base) for out in outputs]
            if any(clips):
                from ..render.picture import video_problem

                for clip, (cam, _out) in zip(clips, takes, strict=True):
                    if clip and (why := video_problem(clip, g) or video_sizes(self.scene, rs, [f for _, f in pairs], cam, width, height)):
                        raise ValueError(why)
                from ..audio.voice.onto_video import problem, sounds_of

                if why := problem(sounds_of(self.scene, [f for _, f in pairs]), str(g.get("video_sound") or "")):
                    raise ValueError(why)
        except (ValueError, TypeError) as e:
            raise CommandError(str(e)) from None
        many = len(pairs) > 1
        todo = list(dict.fromkeys(f for _, f in pairs))  # a stretched shot shows a frame in several pictures
        settings = O.Settings.of(rs.__dict__)
        from .render_camera import camera_of

        motion = getattr(self, "motion", None)
        rows: list[list[dict]] = [[] for _ in takes]
        failed: list[dict[str, str]] = [{} for _ in takes]
        stills: list[list[str]] = [[] for _ in takes]
        sizes = [RO.picture_size(rs)] * len(takes)
        still = not self.scene.object_names()  # effects, other node geometry and the camera alone: any frame straight away
        if todo and not still:
            sim = self._ensure_sim()
            if todo[0] < sim.frame:  # stepping back would clear the recorded frames: the caller decides
                raise CommandError(f"frame {todo[0]} is before the current frame {sim.frame}: call reset first "
                                   "(it clears the recorded frames), or render frames from here on")
        blur = settings.shutter if settings.motion_blur else 0.0
        # motion blur: neighbour frames (the sim only steps forward), kept for this sim across calls so a frame
        # rendered again still has the frame before it
        held = getattr(self, "_blur_snaps", None)
        snaps: dict[int, Any] = held[1] if held is not None and held[0] is self.sim and self.sim is not None else {}

        def keep() -> None:
            from .snapshot import snapshot

            if blur > 0.0 and self.sim is not None:
                snaps[int(self.sim.frame)] = snapshot(self, full=True)  # ty: ignore[invalid-argument-type] - a mixin of Engine

        from ..render import object_settings

        # objects on held frames show an earlier one: those are kept on the way there
        poses = self.__dict__.setdefault("_held_snaps", {})
        if poses.get("sim") is not self.sim:
            poses.clear()
            poses["sim"] = self.sim
        if not still:
            wanted = {h for f in todo for h in object_settings.held_frames(self.scene, f).values()}
        else:
            wanted = set()

        def pose() -> None:
            from .snapshot import snapshot

            if self.sim is not None and int(self.sim.frame) in wanted and int(self.sim.frame) not in poses:
                poses[int(self.sim.frame)] = snapshot(self, full=True)  # ty: ignore[invalid-argument-type] - a mixin of Engine

        def step(n: int) -> None:
            if not wanted:
                self.step(n)
                return
            for _ in range(n):
                self.step(1)
                pose()

        pose()
        for i, f in enumerate(todo or [None]):
            if f is not None and not still:
                n = f - self.sim.frame
                if blur > 0.0 and n >= 1:  # the frame before f is where the shutter opens from
                    if n > 1:
                        step(n - 1)
                    keep()
                    n = 1
                if n > 0:
                    step(n)
            now = f if f is not None else int(getattr(self.sim, "frame", 0) or 0)
            shots, uses = [], [cam or camera_of(self.scene, now) for cam, _ in takes]
            looks_through = scene_view.reads(self.scene.graph)
            try:
                for (cam, _out), use in zip(takes, uses, strict=True):
                    look_through = shot_cameras(self.scene, now, use, motion)[0]
                    if shots and not looks_through:  # nothing in the scene depends on the camera
                        shots.append(replace(shots[0], camera=look_through, notes=list(shots[0].notes)))
                        continue
                    with scene_view.through(cam), scene_view.carried():
                        shots.append(O.shot_from_engine(self, camera=look_through, frame=now))
            except G.GraphError as e:
                raise CommandError(f"the camera can't be used: {e}") from None
            snap, frame = shots[0].snap, shots[0].frame
            late = any(h not in poses for h in object_settings.held_frames(self.scene, frame).values())
            for shot in shots:
                shot.snap = object_settings.hold(shot.snap, self.scene, poses.get)
                if late:
                    shot.notes.append("held frames: the simulation was past the pose already, so this one moved on; reset and render from the start")
            nxt = None
            if blur > 0.0 and f is not None and still:
                snaps = {f - 1: shots[0].snap, f + 1: shots[0].snap}
                nxt = shots[0].snap
            elif blur > 0.0 and f is not None:  # where things go next: one frame on
                snaps[frame] = snap
                if i < len(todo) - 1 or not _look_ahead(self, snaps):  # the last frame: the sim stays on it
                    step(1)
                    keep()
                nxt = snaps.get(frame + 1)
                if nxt is not None and motion is not None:  # a camera that follows moves on too
                    motion.note(self.scene, nxt)
                for k in [k for k in snaps if k < frame - 1]:  # only f-1, f and f+1 are ever read
                    del snaps[k]
                self._blur_snaps = (self.sim, snaps)
            files = [n for n, x in pairs if x == f] if pairs else [frame]
            for t, (shot, use, out) in enumerate(zip(shots, uses, outputs, strict=True)):
                look_through, shot.cameras = shot_cameras(self.scene, now, use, motion)
                lens = look_through.lens if look_through is not None else {}
                w, h = RO.picture_size(rs, own_size(look_through, width, height))
                opened, position = O.shutter_for(settings, look_through)
                scene, notes = O.build_motion_scene(shot, w, h, opened, snaps.get(frame - 1), nxt, position)
                if len(todo) < 2 and not O.has_content(scene):  # (one empty frame of an animation is a picture too)
                    raise CommandError("nothing to render: the scene is empty")
                for number in files:
                    exr, png = O.output_paths(out, number, many, base)
                    made = O.frame_files(exr, png, lens, g)
                    if clips[t] is None and not RO.claim(made, g):
                        rows[t].append({"frame": number, "seconds": 0.0, "png": png, "exr": exr, "denoised": False, "notes": [f"{Path(made[0]).name} was there: kept"]})
                        continue
                    part = RO.region(rs, w, h)
                    per_frame = replace(settings, seed=settings.seed + number) if g["animate_seed"] else settings
                    try:
                        res = O.render_scene(scene, per_frame, exr, png, exposure=float(getattr(shot.look, "exposure", 0.0)) + float(lens.get("exposure", 0.0)),
                                             info=frame_info(self.scene, number, look_through, use, (w, h), getattr(self, "scene_path", None)),
                                             whole=(w, h) if part and not g["region_crop"] else None, kept=kept)
                    except BaseException:
                        RO.unclaim(made)
                        raise
                    for k in ("image", "alpha", "eyes"):
                        res.pop(k, None)
                    stills[t].append(png)
                    sizes[t] = (w, h)
                    if not (shot.fields or shot.meshes or shot.effects or shot.strands) and (why := self._not_cooked(now)):
                        failed[t][str(number)] = why
                    rows[t].append({"frame": number, **res, "notes": notes + res["notes"]})
                    progress.report(sum(map(len, rows)), max(1, len(pairs)) * len(takes), f"frame {number}: {png}")
            if not still:  # the simulation wants the graphics card's memory for its next step
                kept.close()
        answers = []
        for t, clip in enumerate(clips):
            last = rows[t][-1]
            if clip is not None:
                from ..audio.voice.onto_video import sounds_of
                from ..render.picture import PictureError

                try:
                    last["video"] = O.join_video(clip, stills[t], float(self.scene.settings.fps), g,
                                                 lines=sounds_of(self.scene, [f for _, f in pairs]))
                except PictureError as e:
                    raise CommandError(str(e)) from None
            n = len(rows[t])
            answers.append({"image": last.get("video") or last["png"], "exr": last.get("exr"), "width": sizes[t][0], "height": sizes[t][1],
                            "frames": [r["frame"] for r in rows[t]], "seconds": round(sum(r["seconds"] for r in rows[t]), 2),
                            "denoised": last["denoised"], "notes": sorted({str(x) for r in rows[t] for x in _notes(r)}),
                            "caption": f"Orrastra Render film, {settings.spp} spp, frame {last['frame']}" + (f" ({n} frames)" if n > 1 else ""),
                            **({"failed": failed[t]} if failed[t] else {})})  # fmt: skip
        return answers

    def _not_cooked(self, frame: float) -> str:
        """Why the displayed node does not cook at ``frame`` ("" when it does, or nothing is displayed)."""
        from . import nodegraph as G

        graph = self.scene.graph
        disp = (graph or {}).get("display")
        if not disp:
            return ""
        try:
            self._geo_evaluate(G.Graph(graph), disp, float(frame), graph)
        except G.GraphError as e:
            return str(e)
        return ""


def _notes(row: dict) -> list:
    n = row.get("notes")
    return list(n) if isinstance(n, (list, tuple, set)) else []
