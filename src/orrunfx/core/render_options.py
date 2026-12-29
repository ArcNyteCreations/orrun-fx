# SPDX-License-Identifier: GPL-3.0-or-later
"""The render settings beyond the first ones (scene format 33): the frame, film, light paths, colour, files and time.

``scene.render.options`` holds only what differs from :data:`DEFAULTS`, so a scene that sets nothing renders as it always
did. One table feeds the checks, the commands, the settings window and docs/CAMERAS.md, so a setting can't exist in one
place only. Labels are Blender's own (docs/UI_DESIGN.md)."""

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
VIEWS = ("AgX", "Standard", "ACES 2.0", "Raw")
DISPLAYS = ("sRGB", "Display P3")


@dataclass(frozen=True)
class Option:
    """One setting. ``group``: the box it sits in. ``blender``: Blender's name where the label's differs or says less.
    ``names``: what a list shows for its choices (default: :func:`params.choice_name`). ``off``: shown in place of the lowest number."""

    group: str
    spec: ParamSpec
    default: Any
    blender: str = ""
    names: tuple[str, ...] = ()
    off: str = ""
    needs: str = ""  # the switch that must be on for this one to matter: gray while it is off
    files: tuple[str, ...] = ()  # the file endings it is about: not shown for another File Format


VIDEOS = (".mp4", ".mov", ".mkv", ".webm")
FORMATS = {".exr": "OpenEXR", ".png": "PNG", ".jpg": "JPEG", ".jp2": "JPEG 2000", ".tif": "TIFF", ".webp": "WebP", ".avif": "AVIF", ".dpx": "DPX",
           ".cin": "Cineon", ".mp4": "MPEG-4", ".mov": "QuickTime", ".mkv": "Matroska", ".webm": "WebM"}  # what the File Format list shows


def ending(path: str) -> str:
    """The file ending a render's path asks for, as FORMATS has it."""
    end = Path(path).suffix.lower()
    return {".jpeg": ".jpg", ".tiff": ".tif"}.get(end, end)


def whole(label, lo, hi, soft, help="") -> ParamSpec:
    return ParamSpec(label, "", lo, hi, soft[0], soft[1], 1, 0, integer=True, help=help)


def limit(label, name) -> Option:
    return Option("Light Paths", whole(label, -1, 1024, (-1, 12), "How many bounces of this kind; as many as Total when left alone"), -1, name, off="Max")


# The scene's own render settings (scene.RenderSettings), described the same way: one table for the page, in Blender's boxes.
FIELDS: dict[str, Option] = {
    "width": Option("Format", ParamSpec("Resolution X", "px", 16, 16384, 16, 4096, 2, 0, integer=True), 1920),
    "height": Option("Format", ParamSpec("Resolution Y", "px", 16, 16384, 16, 4096, 2, 0, integer=True), 1080),
    "noise_threshold": Option("Render Sampling", n("Noise Threshold", "", 0.0, 1.0, (0.0, 0.1), 0.005, 4, "A pixel stops once its noise is under this. 0.01 is Blender's default; Off gives every pixel every sample"), 0.0, off="Off"),
    "spp": Option("Render Sampling", whole("Max Samples", 1, 65536, (1, 4096)), 256),
    "min_samples": Option("Render Sampling", whole("Min Samples", 0, 65536, (0, 1024), "Samples every pixel gets before the noise threshold may stop it"), 0, off="Auto", needs="noise_threshold"),
    "time_limit": Option("Render Sampling", n("Time Limit", "s", 0.0, 604800.0, (0.0, 600.0), 1.0, 1, "Stops each frame after this long, however many samples it has"), 0.0, off="None"),
    "denoise": Option("Denoise", yes("Denoise", "Open Image Denoise; an EXR keeps the raw picture too"), True),
    "seed": Option("Advanced", whole("Seed", 0, 2**31 - 1, (0, 1000), "Another number gives another noise pattern"), 0),
    "spectral": Option("Advanced", yes("Spectral Rendering", "Renders wavelengths instead of red, green and blue: exact skin and dispersion, slower"), False),
    "max_bounces": Option("Light Paths", whole("Total", 0, 64, (0, 32), "The most bounces of any kind"), 8, "Total"),
    "clamp_direct": Option("Clamping", n("Direct Light", "", 0.0, BIG, (0.0, 20.0), 1.0, 2, "The most light one sample takes at its first hit: fewer fireflies, a little darker"), 0.0, "Clamping: Direct Light", off="Off"),
    "clamp_indirect": Option("Clamping", n("Indirect Light", "", 0.0, BIG, (0.0, 20.0), 1.0, 2, "The most light one sample takes after its first bounce. Blender's default is 10"), 0.0, "Clamping: Indirect Light", off="Off"),
    "motion_blur": Option("Motion Blur", yes("Motion Blur", "Moving things smear while the shutter is open"), False),
    "shutter": Option("Motion Blur", n("Shutter", "", 0.001, 2.0, (0.05, 1.0), 0.05, 3, "How long the shutter is open, in frames: 0.5 is a 180 degree film shutter"), 0.5, needs="motion_blur"),
    "display": Option("Color Management", pick("Display Device", DISPLAYS), "sRGB", names=DISPLAYS),
    "view": Option("Color Management", pick("View Transform", VIEWS, "How light becomes screen color. An EXR always keeps the plain linear light"), "AgX", names=VIEWS),
    "glare": Option("Glare", n("Strength", "", 0.0, 1.0, (0.0, 1.0), 0.05, 2, "How much light the lens spreads round very bright things: 0.1 a clear lens, 0.3 a misty one. It adds no light"), 0.0, "Glare node: Strength", off="Off"),
    "glare_size": Option("Glare", n("Size", "", 0.0, 0.5, (0.0, 0.2), 0.01, 3, "The halo's size, as a share of the picture"), 0.03, "Glare node: Size", needs="glare"),
    "glare_streaks": Option("Glare", whole("Streaks", 0, 16, (0, 16), "Points of the star round bright things: an iris with 6 blades gives 6"), 0, "Glare node: Streaks", off="None", needs="glare"),
    "glare_angle": Option("Glare", n("Streaks Angle", "°", -360.0, 360.0, (0.0, 180.0), 5.0, 1), 0.0, "Glare node: Streaks Angle", needs="glare_streaks"),
    "output": Option("Output", words("File Path", "# is the frame number. A relative path is inside the renders folder (Preferences > File Paths). .exr writes the passes and a .png beside it; .jpg .tif .webp .avif .dpx .cin .jp2 are pictures, .mp4 .mov .mkv .webm a video", 4096), "renders/shot_####.exr"),
}  # fmt: skip


OPTIONS: dict[str, Option] = {
    # -- the frame
    "percent": Option("Format", whole("Resolution %", 1, 1000, (10, 200), "Percent of the width and height: 50 for quick tests"), 100),
    "pixel_aspect": Option("Format", n("Pixel Aspect Ratio", "", 0.1, 10.0, (0.5, 2.0), 0.01, 4, "A pixel's width over its height, for old video and squeezed scope files"), 1.0, "Aspect X / Y"),
    "region": Option("Format", yes("Render Region", "Only the part of the picture set below"), False),
    "region_crop": Option("Format", yes("Crop to Render Region", "The file holds the region alone"), False, needs="region"),
    "region_x0": Option("Format", n("Region Left", "", 0.0, 1.0, (0.0, 1.0), 0.01), 0.0, "Border Min X", needs="region"),
    "region_y0": Option("Format", n("Region Top", "", 0.0, 1.0, (0.0, 1.0), 0.01), 0.0, "Border Max Y", needs="region"),
    "region_x1": Option("Format", n("Region Right", "", 0.0, 1.0, (0.0, 1.0), 0.01), 1.0, "Border Max X", needs="region"),
    "region_y1": Option("Format", n("Region Bottom", "", 0.0, 1.0, (0.0, 1.0), 0.01), 1.0, "Border Min Y", needs="region"),
    # -- time
    "frame_step": Option("Frame Range", whole("Step", 1, 1000, (1, 10), "Renders every so many frames"), 1, "Step"),
    "time_old": Option("Time Stretching", whole("Old", 1, 900, (1, 200), "100 to 200 plays the shot at half speed"), 100, "Old"),
    "time_new": Option("Time Stretching", whole("New", 1, 900, (1, 200)), 100, "New"),
    # -- the shutter
    "shutter_at": Option("Motion Blur", pick("Position", ("start", "centre", "end")), "centre", names=("Start on Frame", "Center on Frame", "End on Frame"), needs="motion_blur"),
    "shutter_curve": Option("Motion Blur", words("Shutter Curve", "time:open pairs, e.g. 0:0 0.2:1 0.8:1 1:0; empty is open throughout"), "", needs="motion_blur"),
    "blur_flow": Option("Motion Blur", n("Velocity Scale", "×", 0.0, 100.0, (0.0, 4.0), 0.05, 2, "How far smoke, fire, water and sand blur: 1 is their true speed, 0 keeps them sharp"), 1.0, needs="motion_blur"),
    "rolling": Option("Rolling Shutter", pick("Direction", ROLLING), "off", names=("None", "Top-Bottom", "Bottom-Top", "Left-Right", "Right-Left"), needs="motion_blur"),
    "rolling_share": Option("Rolling Shutter", n("Duration", "", 0.001, 1.0, (0.01, 1.0), 0.01), 0.1, needs="motion_blur"),
    # -- film
    "film_exposure": Option("Film", n("Exposure", "×", 0.0, 10.0, (0.0, 4.0), 0.05, 3, "Multiplies the light in every file, layered EXR too"), 1.0),
    "filter": Option("Film", pick("Pixel Filter", FILTERS, "How samples near a pixel's edge count: box is as sharp as it gets, Blackman-Harris is Blender's"), "box", names=("Box", "Gaussian", "Blackman-Harris")),
    "filter_width": Option("Film", n("Filter Width", "px", 0.01, 10.0, (0.5, 3.0), 0.05, 2), 1.5, "Width"),
    "transparent": Option("Film", yes("Transparent", "The background is left out and the file says where"), False),
    "transparent_glass": Option("Film", yes("Transparent Glass", "Glass lets the empty background show"), False, needs="transparent"),
    "glass_roughness": Option("Film", n("Roughness Threshold", "", 0.0, 1.0, (0.0, 1.0), 0.01), 0.1, needs="transparent_glass"),
    "floor": Option("Film", yes("Floor", "The solid floor the lighting brings, in the Lit and Rendered views and in renders. Off: what is under height zero shows"), True),
    # -- sampling
    "glass_samples": Option("Render Sampling", whole("Glass Samples", 0, 65536, (0, 4096), "Pixels that show glass go on to this many samples in a final render. Off, or no more than Max Samples: they stop with the rest"), 0, off="Off"),
    "light_threshold": Option("Lights", n("Light Threshold", "", 0.0, 1.0, (0.0, 0.1), 0.001, 4, "Lamps that add less than this are sampled by chance: faster with many lamps"), 0.0),
    "animate_seed": Option("Advanced", yes("Animate Seed", "The seed changes with the frame, so noise doesn't stick to the screen"), False),
    "denoise_quality": Option("Denoise", pick("Quality", ("high", "balanced", "fast")), "high", "Quality", needs="denoise"),
    "denoise_guides": Option("Denoise", pick("Passes", ("color and normals", "colour", "nothing"), "What else it looks at to keep edges and textures"), "color and normals", "Passes", names=("Albedo + Normal", "Albedo", "None"), needs="denoise"),
    "denoise_prefilter": Option("Denoise", pick("Prefilter", ("accurate", "fast", "none"), "Accurate cleans what it looks at first, by itself; fast along with the picture; none trusts it as it is"), "accurate", "Prefilter", names=("Accurate", "Fast", "None"), needs="denoise"),
    "view_samples": Option("Viewport Sampling", whole("Max Samples", 0, 65536, (0, 1024), "How far a still view goes on; 0: 1,024"), 0, "Viewport Max Samples", off="1024"),
    "view_denoise": Option("Viewport Sampling", yes("Denoise"), True, "Viewport Denoise"),
    # -- light paths
    "bounces_diffuse": limit("Diffuse", "Diffuse"),
    "bounces_glossy": limit("Glossy", "Glossy"),
    "bounces_glass": limit("Transmission", "Transmission"),
    "bounces_volume": limit("Volume", "Volume"),
    "bounces_clear": limit("Transparent", "Transparent"),
    "min_bounces": Option("Advanced", whole("Min Light Bounces", 0, 1024, (0, 8), "Paths are never cut short by chance before this; 0 is automatic"), 0, off="Auto"),
    "reflective_caustics": Option("Caustics", yes("Reflective Caustics", "Light that a mirror throws onto something matte"), True),
    "refractive_caustics": Option("Caustics", yes("Refractive Caustics", "Light that glass gathers onto something matte"), True),
    "filter_glossy": Option("Caustics", n("Filter Glossy", "", 0.0, 100.0, (0.0, 2.0), 0.05, 2, "Softens sharp reflections after a matte bounce: fewer fireflies"), 0.0, off="Off"),
    "ao_bounces": Option("Fast GI Approximation", whole("Bounces", 0, 1024, (0, 8), "After this many bounces the sky's light is guessed from what is near; 0 is off"), 0, "Fast GI Bounces", off="Off"),
    "ao_distance": Option("Fast GI Approximation", n("Distance", "m", 0.0, BIG, (0.0, 50.0), 0.1, 2), 10.0, "AO Distance", needs="ao_bounces"),
    "ao_factor": Option("Fast GI Approximation", n("Factor", "", 0.0, 100.0, (0.0, 2.0), 0.05, 2), 1.0, "AO Factor", needs="ao_bounces"),
    # -- colour
    "look": Option("Color Management", pick("Look", LOOKS, "On the display picture only; a layered EXR stays as filmed"), "none", names=("None", "Very Low Contrast", "Low Contrast", "Medium Low Contrast", "Medium High Contrast", "High Contrast", "Very High Contrast", "Punchy", "Grayscale")),
    "gamma": Option("Color Management", n("Gamma", "", 0.01, 5.0, (0.5, 2.0), 0.05, 3), 1.0),
    "curve": Option("Curves", words("Combined", "in:out pairs from 0 to 1 on the finished picture, e.g. 0:0 0.25:0.2 0.75:0.8 1:1", 2000), "", "Use Curves: C"),
    "curve_red": Option("Curves", words("Red", most=2000), "", "Use Curves: R"),
    "curve_green": Option("Curves", words("Green", most=2000), "", "Use Curves: G"),
    "curve_blue": Option("Curves", words("Blue", most=2000), "", "Use Curves: B"),
    "white_balance": Option("Color Management", yes("White Balance"), False),
    "temperature": Option("Color Management", n("Temperature", "K", 1000.0, 40000.0, (2500.0, 12000.0), 50.0, 0, "The light that should look white: 3200 for bulbs, 6500 for daylight"), 6500.0, needs="white_balance"),
    "tint": Option("Color Management", n("Tint", "", -500.0, 500.0, (-100.0, 100.0), 1.0, 1, "Takes out green (above) or magenta (below)"), 10.0, needs="white_balance"),
    # -- files
    "exr_codec": Option("Output", pick("Codec", EXR_CODECS, "ZIP, PIZ and RLE keep every number; DWAA and B44 are smaller and lose a little"), "zip", "Codec", names=("ZIP", "ZIPS", "PIZ", "RLE", "None", "Pxr24", "B44", "B44A", "DWAA", "DWAB"), files=(".exr",)),
    "exr_half": Option("Output", yes("Float (Half)", "Color Depth: 16 bits in place of 32, half the size and fine for grading. Depth and masks stay 32"), False, "Color Depth", files=(".exr",)),
    "quality": Option("Output", whole("Quality", 1, 100, (50, 100), "JPEG, WebP, AVIF and JPEG 2000"), 90, files=(".jpg", ".webp", ".avif", ".jp2")),
    "bits": Option("Output", pick("Color Depth", ("8", "10", "12", "16"), "PNG and TIFF take 8 or 16, DPX 10 or 16, video 8 or 10"), "8", files=(".png", ".tif", ".dpx", *VIDEOS)),
    "video_codec": Option("Encoding", pick("Video Codec", ("h264", "h265", "av1", "vp9", "prores", "dnxhr", "ffv1"), "ProRes and DNxHR for editing, FFV1 loses nothing"), "h264", names=("H.264", "H.265 / HEVC", "AV1", "VP9", "ProRes", "DNxHR", "FFV1"), files=VIDEOS),
    "video_quality": Option("Encoding", whole("Output Quality", 0, 100, (40, 100), "100 is as good as the codec gets"), 80, files=VIDEOS),
    "video_keys": Option("Encoding", whole("Keyframe Interval", 1, 1000, (1, 48), "Frames between full pictures: 1 is easiest to scrub"), 12, files=VIDEOS),
    "video_sound": Option("Encoding", words("Audio File", "A WAV that goes into the video", 4096), "", files=VIDEOS),
    "overwrite": Option("Output", yes("Overwrite"), True),
    "placeholders": Option("Output", yes("Placeholders", "Writes an empty file first, so several machines can share a shot"), False),
    "resume": Option("Output", yes("Resume", "Keeps the progress of a picture beside it while it renders: after a stop or a crash the same scene goes on from there"), True),
    "tile_size": Option("Performance", whole("Tile Size", 0, 16384, (0, 4096), "Draws a picture in tiles of at most this many pixels a side, to save graphics memory. 0: only one that is too large"), 0, off="Auto"),
    "metadata": Option("Metadata", yes("Include Metadata", "Scene, frame, time, camera, lens, samples and render time, in EXR, PNG, JPEG and video files"), True, "Metadata"),
    "burn_in": Option("Metadata", yes("Burn Into Image"), False),
    "burn_what": Option("Metadata", words("Include", "Any of: scene date time frame camera lens focus size samples seconds note"), "scene frame camera lens", needs="burn_in"),
    "burn_size": Option("Metadata", n("Font Size", "%", 0.5, 20.0, (1.0, 6.0), 0.1, 1, "Of the picture's height"), 2.4, needs="burn_in"),
    "note": Option("Metadata", words("Note"), ""),
    "stereo_files": Option("Stereoscopy", pick("Stereo Mode", STEREO_FILES), "separate files", names=("Individual", "Side-by-Side", "Top-Bottom", "Anaglyph", "Interlace")),
}  # fmt: skip
DEFAULTS = {k: o.default for k, o in OPTIONS.items()}
# the boxes in Blender's groups: its Output tab (what the picture is and where it goes), then its Render tab (how it is made)
OUTPUT = ("Format", "Frame Range", "Time Stretching", "Stereoscopy", "Output", "Encoding", "Metadata")
GROUPS = (*OUTPUT, "Viewport Sampling", "Render Sampling", "Denoise", "Lights", "Advanced", "Light Paths", "Clamping", "Caustics",
          "Fast GI Approximation", "Motion Blur", "Rolling Shutter", "Film", "Performance", "Color Management", "Curves", "Glare")  # fmt: skip
TITLES = {"Viewport Sampling": "Viewport", "Render Sampling": "Render"}  # what a box in another is called there
INSIDE = {"Encoding": "Output", "Time Stretching": "Frame Range", "Rolling Shutter": "Motion Blur", "Viewport Sampling": "Sampling", "Render Sampling": "Sampling", "Denoise": "Render Sampling", "Lights": "Sampling", "Advanced": "Sampling", "Clamping": "Light Paths",
          "Caustics": "Light Paths", "Fast GI Approximation": "Light Paths", "Curves": "Color Management"}  # a box in another's box, as Blender's subpanels  # fmt: skip
LAST = ("glass_samples", "shutter", "rolling", "rolling_share", "shutter_curve", "blur_flow", "seed", "animate_seed", "min_bounces", "spectral",
        "filter_glossy", "reflective_caustics", "refractive_caustics", "denoise_quality", "overwrite", "placeholders", "resume")  # after the rest of their box, in this order


def page(output: bool = False) -> dict[str, Option]:
    """Every render setting as the Render page shows them, or the Output page (``output``): box by box, the scene's own settings first in each."""
    every = {k: o for k, o in {**FIELDS, **OPTIONS}.items() if k != "floor" and (o.group in OUTPUT) == output}  # (it stands with the lighting's backdrop)
    order = {k: i for i, k in enumerate(LAST, 1)}
    return dict(sorted(every.items(), key=lambda kv: (GROUPS.index(kv[1].group), order.get(kv[0], 0))))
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
