# SPDX-License-Identifier: GPL-3.0-or-later
"""The render settings beyond the first ones (scene format 33): the frame, film, light paths, colour, files and time.

``scene.render.options`` holds only what differs from :data:`DEFAULTS`, so a scene that sets nothing renders as it always
did. One table feeds the checks, the commands, the settings window and docs/CAMERAS.md, so a setting can't exist in one
place only. ``blender`` is the name Blender gives it."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..camera.optics import ROLLING, n, pick, points, words, yes
from .params import ParamSpec

BIG = 1.0e6
FILTERS = ("box", "gaussian", "blackman_harris")
LOOKS = ("none", "very low contrast", "low contrast", "medium low contrast", "medium high contrast", "high contrast", "very high contrast",
         "punchy", "greyscale")  # fmt: skip
EXR_CODECS = ("zip", "zips", "piz", "rle", "none", "pxr24", "b44", "b44a", "dwaa", "dwab")
STILLS = (".exr", ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".webp", ".avif", ".dpx", ".cin", ".jp2")
VIDEOS = (".mp4", ".mov", ".mkv", ".webm")
STEREO_FILES = ("separate files", "side by side", "top and bottom", "red cyan glasses", "interlaced lines")


@dataclass(frozen=True)
class Option:
    group: str
    spec: ParamSpec
    default: Any
    blender: str = ""


def whole(label, lo, hi, soft, help="") -> ParamSpec:
    return ParamSpec(label, "", lo, hi, soft[0], soft[1], 1, 0, integer=True, help=help)


def limit(label, name) -> Option:
    return Option("Light paths", whole(label, -1, 1024, (-1, 12), "-1: only the total counts"), -1, name)


OPTIONS: dict[str, Option] = {
    # -- the frame
    "percent": Option("Frame", whole("Size", 1, 1000, (10, 200), "Percent of the width and height: 50 for quick tests"), 100, "Resolution %"),
    "pixel_aspect": Option("Frame", n("Pixel shape", "", 0.1, 10.0, (0.5, 2.0), 0.01, 4, "A pixel's width over its height, for old video and squeezed scope files"), 1.0, "Aspect X / Y"),
    "region": Option("Frame", yes("Render a region", "Only the part of the picture set below"), False, "Render Region"),
    "region_crop": Option("Frame", yes("Crop to the region", "The file holds the region alone"), False, "Crop to Render Region"),
    "region_x0": Option("Frame", n("Region left", "", 0.0, 1.0, (0.0, 1.0), 0.01), 0.0, "Border Min X"),
    "region_y0": Option("Frame", n("Region top", "", 0.0, 1.0, (0.0, 1.0), 0.01), 0.0, "Border Max Y"),
    "region_x1": Option("Frame", n("Region right", "", 0.0, 1.0, (0.0, 1.0), 0.01), 1.0, "Border Max X"),
    "region_y1": Option("Frame", n("Region bottom", "", 0.0, 1.0, (0.0, 1.0), 0.01), 1.0, "Border Min Y"),
    # -- time
    "frame_step": Option("Time", whole("Every", 1, 1000, (1, 10), "Renders every so many frames"), 1, "Step"),
    "time_old": Option("Time", whole("Stretch from", 1, 900, (1, 200), "100 to 200 plays the shot at half speed"), 100, "Time Remapping Old"),
    "time_new": Option("Time", whole("Stretch to", 1, 900, (1, 200)), 100, "Time Remapping New"),
    # -- the shutter
    "shutter_at": Option("Motion blur", pick("Shutter opens", ("start", "centre", "end")), "centre", "Position"),
    "shutter_curve": Option("Motion blur", words("Shutter curve", "time:open pairs, e.g. 0:0 0.2:1 0.8:1 1:0; empty is open throughout"), "", "Shutter Curve"),
    "blur_flow": Option("Motion blur", n("Smoke and water", "×", 0.0, 100.0, (0.0, 4.0), 0.05, 2, "How far smoke, fire, water and sand blur: 1 is their true speed, 0 keeps them sharp"), 1.0, "Velocity Scale"),
    "rolling": Option("Motion blur", pick("Rolling shutter", ROLLING), "off", "Rolling Shutter"),
    "rolling_share": Option("Motion blur", n("Line time", "", 0.001, 1.0, (0.01, 1.0), 0.01), 0.1, "Rolling Shutter Duration"),
    # -- film
    "floor": Option("Film", yes("Floor", "The solid floor the lighting brings, in the Lit and Rendered views and in renders. Off: what is under height zero shows"), True),
    "transparent": Option("Film", yes("See-through sky", "The background is left out and the file says where"), False, "Transparent"),
    "transparent_glass": Option("Film", yes("See-through glass", "Glass lets the empty background show"), False, "Transparent Glass"),
    "glass_roughness": Option("Film", n("Up to roughness", "", 0.0, 1.0, (0.0, 1.0), 0.01), 0.1, "Roughness Threshold"),
    "filter": Option("Film", pick("Pixel filter", FILTERS, "How samples near a pixel's edge count: box is as sharp as it gets, Blackman-Harris is Blender's"), "box", "Pixel Filter"),
    "filter_width": Option("Film", n("Filter width", "px", 0.01, 10.0, (0.5, 3.0), 0.05, 2), 1.5, "Width"),
    "film_exposure": Option("Film", n("Film exposure", "×", 0.0, 10.0, (0.0, 4.0), 0.05, 3, "Multiplies the light in every file, layered EXR too"), 1.0, "Film Exposure"),
    # -- sampling
    "light_threshold": Option("Sampling", n("Light threshold", "", 0.0, 1.0, (0.0, 0.1), 0.001, 4, "Lamps that add less than this are sampled by chance: faster with many lamps"), 0.0, "Light Threshold"),
    "animate_seed": Option("Sampling", yes("New noise every frame", "The seed changes with the frame, so noise doesn't stick to the screen"), False, "Animate Seed"),
    "denoise_quality": Option("Sampling", pick("Denoiser quality", ("high", "balanced", "fast")), "high", "Quality"),
    "denoise_guides": Option("Sampling", pick("Denoiser sees", ("colour and normals", "colour", "nothing"), "What else it looks at to keep edges and textures"), "colour and normals", "Passes"),
    "denoise_prefilter": Option("Sampling", pick("Denoiser cleans those", ("accurate", "fast", "none"), "Accurate cleans what it looks at first, by itself; fast along with the picture; none trusts it as it is"), "accurate", "Prefilter"),
    "view_samples": Option("Sampling", whole("Viewport samples", 0, 65536, (0, 1024), "How far a still view goes on; 0: 1,024"), 0, "Viewport Max Samples"),
    "view_denoise": Option("Sampling", yes("Denoise the viewport"), True, "Viewport Denoise"),
    # -- light paths
    "bounces_diffuse": limit("Matte bounces", "Diffuse"),
    "bounces_glossy": limit("Glossy bounces", "Glossy"),
    "bounces_glass": limit("Glass bounces", "Transmission"),
    "bounces_volume": limit("Fog bounces", "Volume"),
    "bounces_clear": limit("See-through layers", "Transparent"),
    "min_bounces": Option("Light paths", whole("Fewest bounces", 0, 1024, (0, 8), "Paths are never cut short by chance before this; 0 is automatic"), 0, "Min Light Bounces"),
    "reflective_caustics": Option("Light paths", yes("Reflected caustics", "Light that a mirror throws onto something matte"), True, "Reflective Caustics"),
    "refractive_caustics": Option("Light paths", yes("Glass caustics", "Light that glass gathers onto something matte"), True, "Refractive Caustics"),
    "filter_glossy": Option("Light paths", n("Blur glossy", "", 0.0, 100.0, (0.0, 2.0), 0.05, 2, "Softens sharp reflections after a matte bounce: fewer fireflies"), 0.0, "Filter Glossy"),
    "ao_bounces": Option("Light paths", whole("Fast sky light after", 0, 1024, (0, 8), "After this many bounces the sky's light is guessed from what is near; 0 is off"), 0, "Fast GI Bounces"),
    "ao_distance": Option("Light paths", n("Fast sky light looks", "m", 0.0, BIG, (0.0, 50.0), 0.1, 2), 10.0, "Distance"),
    "ao_factor": Option("Light paths", n("Fast sky light strength", "", 0.0, 100.0, (0.0, 2.0), 0.05, 2), 1.0, "Factor"),
    # -- colour
    "look": Option("Colour", pick("Look", LOOKS, "On the display picture only; a layered EXR stays as filmed"), "none", "Look"),
    "gamma": Option("Colour", n("Gamma", "", 0.01, 5.0, (0.5, 2.0), 0.05, 3), 1.0, "Gamma"),
    "curve": Option("Colour", words("Curve", "in:out pairs from 0 to 1 on the finished picture, e.g. 0:0 0.25:0.2 0.75:0.8 1:1", 2000), "", "Curves"),
    "curve_red": Option("Colour", words("Red curve", most=2000), "", "Curves"),
    "curve_green": Option("Colour", words("Green curve", most=2000), "", "Curves"),
    "curve_blue": Option("Colour", words("Blue curve", most=2000), "", "Curves"),
    "white_balance": Option("Colour", yes("White balance"), False, "White Balance"),
    "temperature": Option("Colour", n("White is", "K", 1000.0, 40000.0, (2500.0, 12000.0), 50.0, 0, "The light that should look white: 3200 for bulbs, 6500 for daylight"), 6500.0, "Temperature"),
    "tint": Option("Colour", n("Tint", "", -500.0, 500.0, (-100.0, 100.0), 1.0, 1, "Takes out green (above) or magenta (below)"), 10.0, "Tint"),
    # -- files
    "exr_codec": Option("Files", pick("EXR compression", EXR_CODECS, "ZIP, PIZ and RLE keep every number; DWAA and B44 are smaller and lose a little"), "zip", "Codec"),
    "exr_half": Option("Files", yes("Half-size EXR numbers", "16 bits in place of 32: half the size, fine for grading. Depth and masks stay 32"), False, "Color Depth"),
    "quality": Option("Files", whole("Picture quality", 1, 100, (50, 100), "JPEG, WebP, AVIF and JPEG 2000"), 90, "Quality"),
    "bits": Option("Files", pick("Bits a colour", ("8", "10", "12", "16"), "PNG and TIFF take 8 or 16, DPX 10 or 16, video 8 or 10"), "8", "Color Depth"),
    "video_codec": Option("Files", pick("Video", ("h264", "h265", "av1", "vp9", "prores", "dnxhr", "ffv1"), "ProRes and DNxHR for editing, FFV1 loses nothing"), "h264", "Video Codec"),
    "video_quality": Option("Files", whole("Video quality", 0, 100, (40, 100), "100 is as good as the codec gets"), 80, "Output Quality"),
    "video_keys": Option("Files", whole("Full picture every", 1, 1000, (1, 48), "Frames between full pictures: 1 is easiest to scrub"), 12, "Keyframe Interval"),
    "video_sound": Option("Files", words("Sound file", "A WAV that goes into the video", 4096), "", "Audio"),
    "overwrite": Option("Files", yes("Replace files that exist"), True, "Overwrite"),
    "placeholders": Option("Files", yes("Mark frames taken", "Writes an empty file first, so several machines can share a shot"), False, "Placeholders"),
    "resume": Option("Files", yes("Go on after a stop", "Keeps the progress of a picture beside it while it renders: after a stop or a crash the same scene goes on from there"), True),
    "tile_size": Option("Frame", whole("Tile size", 0, 16384, (0, 4096), "Draws a picture in tiles of at most this many pixels a side, to save graphics memory. 0: only one that is too large"), 0, "Tile Size"),
    "metadata": Option("Files", yes("Write details into files", "Scene, frame, time, camera, lens, samples and render time, in EXR, PNG, JPEG and video files"), True, "Metadata"),
    "burn_in": Option("Files", yes("Burn text into the picture"), False, "Burn Into Image"),
    "burn_what": Option("Files", words("What to burn", "Any of: scene date time frame camera lens focus size samples seconds note"), "scene frame camera lens", "Include"),
    "burn_size": Option("Files", n("Text size", "%", 0.5, 20.0, (1.0, 6.0), 0.1, 1, "Of the picture's height"), 2.4, "Font Size"),
    "note": Option("Files", words("Note"), "", "Note"),
    "stereo_files": Option("Files", pick("3D pictures", STEREO_FILES), "separate files", "Stereo Mode"),
}  # fmt: skip
DEFAULTS = {k: o.default for k, o in OPTIONS.items()}
GROUPS = tuple(dict.fromkeys(o.group for o in OPTIONS.values()))
BURN = ("scene", "date", "time", "frame", "camera", "lens", "focus", "size", "samples", "seconds", "note")


def check(options) -> None:
    """ValueError when ``options`` holds something it can't."""
    if not isinstance(options, dict):
        raise ValueError("render options is a dict of settings")
    if bad := set(options) - set(OPTIONS):
        raise ValueError(f"unknown render options {sorted(bad)}")
    for k, v in options.items():
        OPTIONS[k].spec.check(f"render {k}", v)
    g = full(options)
    points(g["shutter_curve"])
    for k in ("curve", "curve_red", "curve_green", "curve_blue"):
        curve(g[k])
    if g["region"] and not (g["region_x0"] < g["region_x1"] and g["region_y0"] < g["region_y1"]):
        raise ValueError("the render region's left and top must be before its right and bottom")
    if bad := set(g["burn_what"].replace(",", " ").split()) - set(BURN):
        raise ValueError(f"burned text can't say {sorted(bad)}; choose from {' '.join(BURN)}")


def slim(options: dict) -> dict:
    return {k: v for k, v in options.items() if v != DEFAULTS[k]}


def full(options: dict | None) -> dict:
    return {**DEFAULTS, **(options or {})}


def of(render) -> dict:
    """Every option of a scene's render settings."""
    return full(getattr(render, "options", None))


def curve(text: str) -> tuple[tuple[float, float], ...]:
    out = []
    for part in text.replace(",", " ").split():
        try:
            a, b = (float(x) for x in part.split(":"))
        except ValueError:
            raise ValueError(f"a curve is in:out pairs like 0:0 0.5:0.6 1:1, not {part!r}") from None
        if not (-10.0 <= a <= 10.0 and -10.0 <= b <= 10.0):
            raise ValueError("a curve's points are from -10 to 10")
        out.append((a, b))
    if len({a for a, _ in out}) != len(out) or len(out) == 1:
        raise ValueError("a curve needs two points or more, each at another place")
    return tuple(sorted(out))


# -- the frame ------------------------------------------------------------------------------------------------------
def picture_size(render, own=None) -> tuple[int, int]:
    """(width, height) in pixels of the whole picture. ``own``: a camera's own size."""
    w, h = own or (render.width, render.height)
    p = of(render)["percent"]
    return (max(1, w * p // 100), max(1, h * p // 100)) if p != 100 else (int(w), int(h))


def region(render, w: int, h: int) -> tuple[int, int, int, int] | None:
    """(x, y, width, height) of the render region in pixels from the top left, or None for all of it."""
    g = of(render)
    if not g["region"]:
        return None
    x0, y0 = int(g["region_x0"] * w), int(g["region_y0"] * h)
    x1, y1 = max(x0 + 1, int(round(g["region_x1"] * w))), max(y0 + 1, int(round(g["region_y1"] * h)))
    return None if (x0, y0, x1, y1) == (0, 0, w, h) else (x0, y0, min(x1, w) - x0, min(y1, h) - y0)


def frame_pairs(render, frames: list[int]) -> list[tuple[int, int]]:
    """[(the file's number, the scene's frame)] for playing the scene frames ``frames`` with every-so-many and stretching."""
    g = of(render)
    have = sorted(set(frames))
    if not have:
        return []
    if g["time_old"] != g["time_new"]:
        old, new, known = g["time_old"], g["time_new"], set(have)
        first, last = -(-have[0] * new // old), -(-(have[-1] + 1) * new // old) - 1  # in whole numbers: every frame is held as long
        out = [(k, f) for k in range(first, last + 1) if (f := k * old // new) in known]
    else:
        out = [(f, f) for f in have]
    return out[::g["frame_step"]]


def there(paths) -> bool:
    """Whether all the files of a frame exist already."""
    return all(Path(p).exists() for p in paths)


def claim(paths, options: dict | None) -> bool:
    """Whether a frame's files (render/orrun.py ``frame_files``) should be made: not when they are there and Replace is off. With
    Mark frames taken empty files stand in for them until the render is done, so that another machine leaves the frame alone;
    ``unclaim`` them when it fails."""
    g, files = full(options), [Path(p) for p in paths]
    if not g["overwrite"] and there(files):
        return False
    if g["placeholders"]:
        for i, p in enumerate(files):
            p.parent.mkdir(parents=True, exist_ok=True)
            try:
                p.touch(exist_ok=g["overwrite"] or i > 0)
            except FileExistsError:
                return False
    return True


def unclaim(paths) -> None:
    """Takes away the empty files that stood in for a frame that was not made."""
    for p in map(Path, paths):
        if p.is_file() and p.stat().st_size == 0:
            p.unlink(missing_ok=True)
