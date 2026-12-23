# SPDX-License-Identifier: GPL-3.0-or-later
"""Final render commands: render settings and ``render_final`` (Orrun Render's film mode, headless; docs/RENDERING.md).

``render_final`` renders what the engine holds (built and stepped, or the start state) through
``orrunfx.render.orrun``: every object as what it is (fields from their bricks, sim meshes, the liquid's surface, smoke
as a volume), the studio Look, to a multilayer EXR with Blender's pass names and a display PNG. With ``frames`` it
steps the simulation and renders each frame, as Render Animation does in the app.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import TYPE_CHECKING, Any

RENDER_COMMANDS = ("get_render_settings", "set_render_settings", "render_final")
SETTING_LIMITS = {"width": (16, 16384), "height": (16, 16384), "spp": (1, 65536), "max_bounces": (0, 64),
                  "seed": (0, 2**31 - 1), "min_samples": (0, 65536), "glare_streaks": (0, 16)}
# format 16: the float settings' limits (0 = off for each)
FLOAT_LIMITS = {"noise_threshold": (0.0, 1.0), "time_limit": (0.0, 7 * 24 * 3600.0), "clamp_direct": (0.0, 1.0e6),
                "clamp_indirect": (0.0, 1.0e6), "glare": (0.0, 1.0), "glare_size": (0.0, 0.5),
                "glare_angle": (-360.0, 360.0)}
# orrunrender.ocio.VIEWS / DISPLAYS (tests/core/test_render_colour.py keeps them equal; no renderer import here)
RENDER_VIEWS = ("AgX", "Standard", "ACES 2.0", "Raw")
RENDER_DISPLAYS = ("sRGB", "Display P3")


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
    if Path(r.output).suffix.lower() not in (".exr", ".png"):
        raise ValueError("render output ends in .exr (multilayer passes, a .png beside it) or .png")
    cam = r.camera
    if cam is not None:
        if not isinstance(cam, dict) or set(cam) - {"eye", "target", "up", "fov"} or not {"eye", "target"} <= set(cam):
            raise ValueError("render camera is {eye: [x, y, z], target: [x, y, z], up?, fov? (vertical degrees)}")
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
                      math.radians(float(cam.get("fov", 40.0))))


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
        picture's longer side), glare_streaks (points of the star, 0 = none) and glare_angle (degrees)."""
        from dataclasses import asdict

        return asdict(self.scene.render)

    def set_render_settings(self, **values) -> dict:
        """Change final render settings (see get_render_settings); one undo step. Never affects the simulation."""
        from dataclasses import fields, replace

        from .commands import CommandError

        known = {f.name for f in fields(self.scene.render)}
        bad = set(values) - known
        if bad:
            raise CommandError(f"unknown render settings {sorted(bad)}; valid: {sorted(known)}")
        new = replace(self.scene.render, **values)
        try:
            check_render_settings(new)
        except (ValueError, TypeError) as e:
            raise CommandError(str(e)) from None
        if new == self.scene.render:  # OK with nothing changed: no undo step
            return self.get_render_settings()
        self._checkpoint("render settings")
        if new.camera != self.scene.render.camera:  # a camera set by hand, or none: the old one's keys go with it
            from .render_camera import without

            self.scene.anim = without(self.scene.anim)
        self.scene.render = new
        self._camera_moved()
        return self.get_render_settings()

    def render_final(self, frames: str = "", output: str = "", spp: int = 0, width: int = 0, height: int = 0) -> dict:
        """Render the scene with Orrun Render's film mode (the final render; no Blender needed): what the engine holds
        now, or with ``frames`` ("1-48", "12", "1-48x2") the simulation stepped to each frame and rendered. Writes
        ``output`` (default the settings' output; ``#`` = frame number): an .exr gets Blender's multilayer passes and a
        .png display picture beside it. ``spp``, ``width``, ``height`` override the settings for this render.
        Returns {image (the last PNG), exr, frames, seconds, notes, and failed ({frame: why}) when the displayed node
        did not cook at a frame, whose picture then lacks it}."""
        from dataclasses import replace

        from importlib.util import find_spec

        from ..render import orrun as O
        from . import progress
        from .commands import CommandError

        if find_spec("orrunrender") is None:
            raise CommandError("final renders need Orrun Render (the orrunrender package), which is not installed here")
        rs = self.scene.render
        over = {k: v for k, v in (("spp", spp), ("width", width), ("height", height)) if v}
        rs = replace(rs, **over, **({"output": output} if output else {}))
        try:
            check_render_settings(rs)
            todo = parse_frames(frames) if frames else []
        except (ValueError, TypeError) as e:
            raise CommandError(str(e)) from None
        settings = O.Settings.of(rs.__dict__)
        from .render_camera import camera_at

        def cam(f: float):
            return shot_camera(camera_at(self.scene, f))

        rows = []
        failed: dict[str, str] = {}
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

        for i, f in enumerate(todo or [None]):
            if f is not None and not still:
                n = f - self.sim.frame
                if blur > 0.0 and n >= 1:  # the frame before f is where the shutter opens from
                    if n > 1:
                        self.step(n - 1)
                    keep()
                    n = 1
                if n > 0:
                    self.step(n)
            now = f if f is not None else int(getattr(self.sim, "frame", 0) or 0)
            shot = O.shot_from_engine(self, camera=cam(now), frame=now)
            shot.cameras = {now - 1: cam(now - 1), now + 1: cam(now + 1)}
            nxt = None
            if blur > 0.0 and f is not None and still:
                snaps = {f - 1: shot.snap, f + 1: shot.snap}
                nxt = shot.snap
            elif blur > 0.0 and f is not None:  # where things go next: one frame on
                snaps[shot.frame] = shot.snap
                if i < len(todo) - 1 or not _look_ahead(self, snaps):  # the last frame: the sim stays on it
                    self.step(1)
                    keep()
                nxt = snaps.get(shot.frame + 1)
                for k in [k for k in snaps if k < shot.frame - 1]:  # only f-1, f and f+1 are ever read
                    del snaps[k]
                self._blur_snaps = (self.sim, snaps)
            scene, notes = O.build_motion_scene(shot, settings.width, settings.height, blur,
                                                snaps.get(shot.frame - 1), nxt)
            if not O.has_content(scene):
                raise CommandError("nothing to render: the scene is empty")
            base = getattr(self, "renders_folder", None)  # the app's renders folder (Preferences > File Paths)
            exr, png = O.output_paths(rs.output, shot.frame, len(todo) > 1, base() if callable(base) else base)
            look = shot.look
            res = O.render_scene(scene, settings, exr, png, exposure=float(getattr(look, "exposure", 0.0)))
            res.pop("image", None)
            if not (shot.fields or shot.meshes or shot.effects or shot.strands) and (why := self._not_cooked(now)):
                failed[str(shot.frame)] = why
            rows.append({"frame": shot.frame, **res, "notes": notes + res["notes"]})
            progress.report(len(rows), len(todo) or 1, f"frame {shot.frame}: {png}")
        last = rows[-1]
        return {"image": last["png"], "exr": last.get("exr"), "width": settings.width, "height": settings.height,
                "frames": [r["frame"] for r in rows], "seconds": round(sum(r["seconds"] for r in rows), 2),
                "denoised": last["denoised"], "notes": sorted({str(n) for r in rows for n in _notes(r)}),
                "caption": f"Orrun Render film, {settings.spp} spp, frame {last['frame']}"
                           + (f" ({len(rows)} frames)" if len(rows) > 1 else ""),
                **({"failed": failed} if failed else {})}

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
