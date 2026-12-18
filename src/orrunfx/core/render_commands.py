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
                  "seed": (0, 2**31 - 1)}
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
        def step(self, frames: int = 1) -> dict: ...

    def get_render_settings(self) -> dict:
        """The scene's final render settings: width, height, spp (samples a pixel), denoise, spectral, max_bounces,
        seed, motion_blur and shutter (open time in frames, centred), view (AgX, Standard, ACES 2.0, Raw) and display
        (sRGB, Display P3), output (path; # = frame number) and camera (None: a framing view / the app's viewport)."""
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
        self.scene.render = new
        return self.get_render_settings()

    def render_final(self, frames: str = "", output: str = "", spp: int = 0, width: int = 0, height: int = 0) -> dict:
        """Render the scene with Orrun Render's film mode (the final render; no Blender needed): what the engine holds
        now, or with ``frames`` ("1-48", "12", "1-48x2") the simulation stepped to each frame and rendered. Writes
        ``output`` (default the settings' output; ``#`` = frame number): an .exr gets Blender's multilayer passes and a
        .png display picture beside it. ``spp``, ``width``, ``height`` override the settings for this render.
        Returns {image (the last PNG), exr, frames, seconds, notes}."""
        from dataclasses import replace

        from ..render import orrun as O
        from .commands import CommandError

        rs = self.scene.render
        over = {k: v for k, v in (("spp", spp), ("width", width), ("height", height)) if v}
        rs = replace(rs, **over, **({"output": output} if output else {}))
        try:
            check_render_settings(rs)
            todo = parse_frames(frames) if frames else []
        except (ValueError, TypeError) as e:
            raise CommandError(str(e)) from None
        settings = O.Settings.of(rs.__dict__)
        cam = shot_camera(rs.camera)
        rows = []
        if todo:
            sim = self._ensure_sim()
            if todo[0] < sim.frame:  # stepping back would clear the recorded frames: the caller decides
                raise CommandError(f"frame {todo[0]} is before the current frame {sim.frame}: call reset first "
                                   "(it clears the recorded frames), or render frames from here on")
        blur = settings.shutter if settings.motion_blur else 0.0
        snaps: dict[int, Any] = {}  # motion blur: recorded neighbour frames (the sim only steps forward)

        def keep() -> None:
            from .snapshot import snapshot

            if blur > 0.0 and self.sim is not None:
                snaps[int(self.sim.frame)] = snapshot(self, full=True)

        for f in todo or [None]:
            if f is not None:
                n = f - self.sim.frame
                if blur > 0.0 and n > 1:
                    self.step(n - 1)
                    keep()
                    n = 1
                if n > 0:
                    self.step(n)
            shot = O.shot_from_engine(self, camera=cam)
            nxt = None
            if blur > 0.0 and f is not None:  # step once more for where things go next (a render of frames only)
                snaps[shot.frame] = shot.snap
                self.step(1)
                keep()
                nxt = snaps.get(shot.frame + 1)
            scene, notes = O.build_motion_scene(shot, settings.width, settings.height, blur,
                                                snaps.get(shot.frame - 1), nxt)
            if not O.has_content(scene):
                raise CommandError("nothing to render: the scene is empty")
            base = getattr(self, "renders_folder", None)  # the app's renders folder (Preferences > File Paths)
            exr, png = O.output_paths(rs.output, shot.frame, len(todo) > 1, base() if callable(base) else base)
            look = shot.look
            res = O.render_scene(scene, settings, exr, png, exposure=float(getattr(look, "exposure", 0.0)))
            res.pop("image", None)
            rows.append({"frame": shot.frame, **res, "notes": notes + res["notes"]})
        last = rows[-1]
        return {"image": last["png"], "exr": last.get("exr"), "width": settings.width, "height": settings.height,
                "frames": [r["frame"] for r in rows], "seconds": round(sum(r["seconds"] for r in rows), 2),
                "denoised": last["denoised"], "notes": sorted({str(n) for r in rows for n in _notes(r)}),
                "caption": f"Orrun Render film, {settings.spp} spp, frame {last['frame']}"
                           + (f" ({len(rows)} frames)" if len(rows) > 1 else "")}


def _notes(row: dict) -> list:
    n = row.get("notes")
    return list(n) if isinstance(n, (list, tuple, set)) else []
