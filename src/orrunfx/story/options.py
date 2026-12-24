# SPDX-License-Identifier: GPL-3.0-or-later
"""Every setting of a story, its cards, texts and sounds (docs/STORY.md): one table feeds the checks, the commands, the strip's
forms, the guide and the tests, so a setting can't exist in one place only. ``blender`` is the name Blender's sequencer gives it.

A story keeps only what differs from the default. A setting in :data:`MOVES` can also change over time: its ``keys`` are
``"seconds:value"`` pairs from the start of its card, text or sound."""

from __future__ import annotations

import re

from ..camera.optics import n, pick, words, yes
from ..core import render_options as RO
from ..core.params import LinesSpec, ParamSpec
from ..core.render_options import Option, whole

LONG = 24 * 3600.0  # seconds
FITS = ("fit", "fill", "stretch", "original")
FILTERS = ("auto", "nearest", "bilinear", "cubic", "smooth", "box")
CHANGES = ("cut", "crossfade", "light crossfade", "dip", "wipe", "double wipe", "iris", "clock", "slide", "push")
APPEAR = ("at once", "fade", "rise", "typed")
TAGS = ("none", "red", "orange", "yellow", "green", "blue", "purple", "pink", "brown", "grey")
_HEX = re.compile(r"#[0-9a-fA-F]{6}\Z")


class ColourSpec(ParamSpec):
    """A colour as #rrggbb."""

    def check(self, name: str, value) -> None:
        if not isinstance(value, str) or not _HEX.match(value):
            raise ValueError(f"{name} is a colour like #ff8800, got {value!r}")


class CurveSpec(ParamSpec):
    """in:out pairs."""

    def check(self, name: str, value) -> None:
        super().check(name, value)
        pairs(value, name)


def colour(label, help="") -> ParamSpec:
    return ColourSpec(label, text=True, max_len=7, help=help)


def rgb(text: str) -> tuple[float, float, float]:
    return int(text[1:3], 16) / 255.0, int(text[3:5], 16) / 255.0, int(text[5:7], 16) / 255.0


def pairs(text: str, name: str = "a curve") -> tuple[tuple[float, float], ...]:
    """``"0:1 2.5:3"`` as points with rising first numbers; ValueError when it isn't that."""
    out: list[tuple[float, float]] = []
    for part in text.replace(",", " ").split():
        try:
            a, b = (float(x) for x in part.split(":"))
        except ValueError:
            raise ValueError(f"{name} is pairs like 0:1 2.5:3, not {part!r}") from None
        if not (abs(a) <= LONG and abs(b) <= 1e6):  # (nan fails too)
            raise ValueError(f"{name} holds a number out of range in {part!r}")
        out.append((a, b))
    out.sort()
    if len({a for a, _ in out}) != len(out):
        raise ValueError(f"{name} says two things at the same place")
    return tuple(out)


def seconds(label, help="", hi=LONG, soft=10.0) -> ParamSpec:
    return n(label, "s", 0.0, hi, (0.0, soft), 0.05, 3, help)


# -- cards -----------------------------------------------------------------------------------------------------------
_CARD = {
    "mute": Option("Card", yes("Leave out", "The card stays on the strip and is not in the video"), False, "Mute"),
    "lock": Option("Card", yes("Locked", "Nothing about the card can be changed until it is unlocked"), False, "Lock"),
    "tag": Option("Card", pick("Colour tag", TAGS), "none", "Color Tag"),
    "note": Option("Card", LinesSpec("Note", text=True, max_len=4000, help="For you: it is not in the video"), "", ""),
}
_CHANGE = {
    "change": Option("Change", pick("From the card before", CHANGES, "How the card before leads into this one; the two overlap for its length"), "cut", "Cross, Gamma Cross, Wipe"),
    "change_seconds": Option("Change", seconds("Takes", "Never longer than either card", 600.0, 3.0), 1.0, "Duration"),
    "change_colour": Option("Change", colour("Dips to", "For dip"), "#000000", ""),
    "change_angle": Option("Change", n("Direction", "°", -360.0, 360.0, (-180.0, 180.0), 5.0, 1, "0 goes to the right, 90 up"), 0.0, "Angle"),
    "change_soft": Option("Change", n("Soft edge", "", 0.0, 1.0, (0.0, 0.5), 0.01, 3, "A share of the picture"), 0.05, "Blur Width"),
    "change_inward": Option("Change", yes("Inward", "The new picture closes in from the sides"), False, "Direction"),
}
_FADES = {
    "fade_in": Option("Change", seconds("Fade in", "From the fade colour", 600.0, 3.0), 0.0, "Fades"),
    "fade_out": Option("Change", seconds("Fade out", "To the fade colour", 600.0, 3.0), 0.0, "Fades"),
    "fade_colour": Option("Change", colour("Fade colour"), "#000000", ""),
}
_SPEED = {
    "speed": Option("Time", n("Speed", "×", 0.01, 100.0, (0.1, 4.0), 0.05, 3, "2 plays twice as fast; sound goes along"), 1.0, "Speed Factor"),
    "retime": Option("Time", CurveSpec("Speed changes", text=True, max_len=40_000, help="card second:source second pairs in place of one speed: 0:0 2:2 4:2 5:4 plays, stands still, then runs"), "", "Retiming keys"),
    "retime_smooth": Option("Time", yes("Smooth speed changes"), False, "Retiming transition"),
    "reverse": Option("Time", yes("Backwards"), False, "Reverse Frames"),
    "hold_start": Option("Time", seconds("Hold first picture", "Stands still for this long before it plays"), 0.0, "Hold Offset Start"),
    "hold_end": Option("Time", seconds("Hold last picture", "Stands still for this long at the end"), 0.0, "Hold Offset End"),
    "blend_frames": Option("Time", yes("Blend frames", "In slow motion two pictures are mixed in place of showing one twice"), False, "Frame Interpolation"),
    "strobe": Option("Time", whole("Show every", 1, 1000, (1, 12), "Every so many pictures of the story a new one"), 1, "Strobe"),
}
_SHAPE = {
    "fit": Option("Picture", pick("Fit", FITS, "fit shows all of it, fill leaves no bars, original keeps its own size"), "fit", "Fit Method"),
    "zoom": Option("Picture", n("Zoom", "×", 0.001, 1000.0, (0.1, 5.0), 0.01, 4), 1.0, "Scale X, Y"),
    "zoom_x": Option("Picture", n("Wider", "×", 0.001, 1000.0, (0.1, 5.0), 0.01, 4), 1.0, "Scale X"),
    "zoom_y": Option("Picture", n("Taller", "×", 0.001, 1000.0, (0.1, 5.0), 0.01, 4), 1.0, "Scale Y"),
    "move_x": Option("Picture", n("Move sideways", "", -100.0, 100.0, (-1.0, 1.0), 0.01, 4, "In picture widths"), 0.0, "Offset X"),
    "move_y": Option("Picture", n("Move up", "", -100.0, 100.0, (-1.0, 1.0), 0.01, 4, "In picture heights"), 0.0, "Offset Y"),
    "turn": Option("Picture", n("Turn", "°", -36000.0, 36000.0, (-180.0, 180.0), 1.0, 2, "Anticlockwise"), 0.0, "Rotation"),
    "origin_x": Option("Picture", n("Zooms and turns about", "", 0.0, 1.0, (0.0, 1.0), 0.01, 3, "0 is the left edge, 1 the right"), 0.5, "Origin X"),
    "origin_y": Option("Picture", n("and, from below,", "", 0.0, 1.0, (0.0, 1.0), 0.01, 3), 0.5, "Origin Y"),
    "crop_left": Option("Picture", n("Cut off left", "", 0.0, 1.0, (0.0, 0.5), 0.01, 4, "A share of the picture"), 0.0, "Crop Left"),
    "crop_right": Option("Picture", n("Cut off right", "", 0.0, 1.0, (0.0, 0.5), 0.01, 4), 0.0, "Crop Right"),
    "crop_top": Option("Picture", n("Cut off top", "", 0.0, 1.0, (0.0, 0.5), 0.01, 4), 0.0, "Crop Top"),
    "crop_bottom": Option("Picture", n("Cut off bottom", "", 0.0, 1.0, (0.0, 0.5), 0.01, 4), 0.0, "Crop Bottom"),
    "flip_x": Option("Picture", yes("Mirror sideways"), False, "Mirror X"),
    "flip_y": Option("Picture", yes("Mirror upside down"), False, "Mirror Y"),
    "filter": Option("Picture", pick("Resize", FILTERS, "auto: cubic to enlarge, averaged to shrink"), "auto", "Filter"),
}
_COLOUR = {
    "brightness": Option("Colour", n("Brightness", "×", 0.0, 100.0, (0.0, 2.0), 0.01, 3), 1.0, "Multiply"),
    "bright": Option("Colour", n("Lighter", "", -1.0, 1.0, (-0.5, 0.5), 0.01, 3, "Adds to every tone"), 0.0, "Brightness modifier"),
    "contrast": Option("Colour", n("Contrast", "", -0.99, 0.99, (-0.5, 0.5), 0.01, 3), 0.0, "Contrast modifier"),
    "saturation": Option("Colour", n("Saturation", "×", 0.0, 10.0, (0.0, 2.0), 0.01, 3, "0 is black and white"), 1.0, "Saturation"),
    "temperature": Option("Colour", n("White is", "K", 1000.0, 40000.0, (2500.0, 12000.0), 50.0, 0, "The light that should look white: lower takes out orange"), 6500.0, "White Balance"),
    "tint": Option("Colour", n("Tint", "", -500.0, 500.0, (-100.0, 100.0), 1.0, 1, "Takes out green (above) or magenta (below)"), 0.0, "White Balance"),
    **{f"{k}_{c}": Option("Colour balance", n(f"{label} {name}", "", lo, hi, soft, 0.01, 3), rest, f"Color Balance {k.capitalize()}")
       for k, label, lo, hi, soft, rest in (("lift", "Shadows", -2.0, 2.0, (-0.5, 0.5), 0.0), ("gamma", "Midtones", 0.01, 10.0, (0.5, 2.0), 1.0), ("gain", "Highlights", 0.0, 10.0, (0.0, 2.0), 1.0))
       for c, name in (("r", "red"), ("g", "green"), ("b", "blue"))},
    "curve": Option("Colour", CurveSpec("Curve", text=True, max_len=2000, help="in:out pairs from 0 to 1, e.g. 0:0 0.25:0.2 0.75:0.8 1:1"), "", "Curves"),
    "curve_red": Option("Colour", CurveSpec("Red curve", text=True, max_len=2000), "", "Curves"),
    "curve_green": Option("Colour", CurveSpec("Green curve", text=True, max_len=2000), "", "Curves"),
    "curve_blue": Option("Colour", CurveSpec("Blue curve", text=True, max_len=2000), "", "Curves"),
    "opacity": Option("Colour", n("Opacity", "", 0.0, 1.0, (0.0, 1.0), 0.01, 3, "Over the background colour"), 1.0, "Opacity"),
}  # fmt: skip
_BACK = {"background": Option("Picture", colour("Background", "Behind a picture that doesn't fill the frame"), "#000000", "Color")}
_VOICE = {
    "volume": Option("Sound", n("Volume", "×", 0.0, 100.0, (0.0, 2.0), 0.05, 3), 1.0, "Volume"),
    "silent": Option("Sound", yes("Silent"), False, "Mute"),
    "pan": Option("Sound", n("Left to right", "", -1.0, 1.0, (-1.0, 1.0), 0.05, 3), 0.0, "Pan"),
    "mono": Option("Sound", yes("Mono", "Both sides hear the same"), False, "Mono"),
    "keep_pitch": Option("Sound", yes("Keep the pitch", "At another speed voices don't get higher or lower"), True, "Preserve Pitch"),
    "pitch": Option("Sound", n("Pitch", "semitones", -48.0, 48.0, (-12.0, 12.0), 0.5, 2), 0.0, "Pitch modifier"),
    "bass": Option("Sound", n("Bass", "dB", -60.0, 30.0, (-24.0, 12.0), 0.5, 1, "Below 250 Hz"), 0.0, "Equalizer"),
    "middle": Option("Sound", n("Middle", "dB", -60.0, 30.0, (-24.0, 12.0), 0.5, 1, "About 1 kHz"), 0.0, "Equalizer"),
    "treble": Option("Sound", n("Treble", "dB", -60.0, 30.0, (-24.0, 12.0), 0.5, 1, "Above 4 kHz"), 0.0, "Equalizer"),
    "echo": Option("Sound", n("Echo", "", 0.0, 0.95, (0.0, 0.8), 0.05, 2, "How loud each repeat is after the one before"), 0.0, "Echo modifier"),
    "echo_seconds": Option("Sound", n("Echo after", "s", 0.001, 10.0, (0.05, 1.0), 0.01, 3), 0.3, "Echo delay"),
}
_SOUND_FADES = {
    "sound_fade_in": Option("Sound", seconds("Sound fades in", "", 600.0, 5.0), 0.0, "Fades"),
    "sound_fade_out": Option("Sound", seconds("Sound fades out", "", 600.0, 5.0), 0.0, "Fades"),
}

# -- text ------------------------------------------------------------------------------------------------------------
_TEXT = {
    "text": Option("Text", LinesSpec("Text", text=True, max_len=10000, help="[b]bold[/b], [i]italic[/i], [u]underlined[/u] and [sc]small capitals[/sc] work"), "", "Text"),
    "font": Option("Text", words("Font", "Inter, Rajdhani, Cinzel, EB Garamond, or a font file", 4096), "", "Font"),
    "bold": Option("Text", yes("Bold"), False, "Bold"),
    "italic": Option("Text", yes("Italic"), False, "Italic"),
    "size": Option("Text", n("Size", "%", 0.1, 500.0, (1.0, 30.0), 0.5, 2, "Of the picture's height"), 8.0, "Size"),
    "colour": Option("Text", colour("Colour"), "#ffffff", "Color"),
    "text_opacity": Option("Text", n("Text opacity", "", 0.0, 1.0, (0.0, 1.0), 0.01, 3), 1.0, "Opacity"),
    "line_spacing": Option("Text", n("Line spacing", "×", 0.0, 20.0, (0.5, 3.0), 0.05, 3), 1.0, "Line Spacing"),
    "letter_spacing": Option("Text", n("Letter spacing", "×", 0.0, 20.0, (0.5, 3.0), 0.05, 3), 1.0, ""),
    "align": Option("Text", pick("Lines", ("left", "middle", "right", "justify")), "middle", "Alignment X"),
    "x": Option("Text", n("Across", "", -10.0, 10.0, (0.0, 1.0), 0.01, 4, "0 is the left edge, 1 the right"), 0.5, "Location X"),
    "y": Option("Text", n("Up", "", -10.0, 10.0, (0.0, 1.0), 0.01, 4, "0 is the bottom, 1 the top"), 0.5, "Location Y"),
    "anchor_x": Option("Text", pick("That place is its", ("left", "middle", "right")), "middle", "Anchor X"),
    "anchor_y": Option("Text", pick("and its", ("top", "middle", "bottom")), "middle", "Anchor Y"),
    "wrap": Option("Text", n("Wraps at", "", 0.0, 10.0, (0.0, 1.0), 0.01, 3, "In picture widths; 0 never"), 0.85, "Wrap Width"),
    "shadow": Option("Text look", yes("Shadow"), False, "Shadow"),
    "shadow_colour": Option("Text look", colour("Shadow colour"), "#000000", "Shadow Color"),
    "shadow_opacity": Option("Text look", n("Shadow opacity", "", 0.0, 1.0, (0.0, 1.0), 0.05, 3), 0.7, "Shadow Color"),
    "shadow_angle": Option("Text look", n("Shadow falls", "°", -360.0, 360.0, (-180.0, 180.0), 5.0, 1, "0 to the right, -90 down"), -45.0, "Shadow Angle"),
    "shadow_far": Option("Text look", n("Shadow distance", "", 0.0, 10.0, (0.0, 0.5), 0.01, 3, "In lines"), 0.06, "Shadow Offset"),
    "shadow_blur": Option("Text look", n("Shadow blur", "", 0.0, 10.0, (0.0, 0.5), 0.01, 3, "In lines"), 0.06, "Shadow Blur"),
    "outline": Option("Text look", n("Outline", "", 0.0, 1.0, (0.0, 0.2), 0.005, 4, "In lines; 0 has none"), 0.0, "Outline Width"),
    "outline_colour": Option("Text look", colour("Outline colour"), "#000000", "Outline Color"),
    "box": Option("Text look", yes("Box behind"), False, "Box"),
    "box_colour": Option("Text look", colour("Box colour"), "#000000", "Box Color"),
    "box_opacity": Option("Text look", n("Box opacity", "", 0.0, 1.0, (0.0, 1.0), 0.05, 3), 0.6, "Box Color"),
    "box_margin": Option("Text look", n("Box margin", "", 0.0, 10.0, (0.0, 1.0), 0.05, 3, "In lines"), 0.3, "Box Margin"),
    "box_round": Option("Text look", n("Box roundness", "", 0.0, 1.0, (0.0, 1.0), 0.05, 3), 0.2, "Box Roundness"),
    "appear": Option("Text", pick("Appears", APPEAR), "at once", ""),
    "appear_seconds": Option("Text", seconds("Appears in", "", 600.0, 3.0), 0.5, ""),
    "leave_seconds": Option("Text", seconds("Fades away in", "", 600.0, 3.0), 0.0, ""),
}  # fmt: skip


def _from(options: dict, **defaults) -> dict:
    """The same settings with other defaults."""
    from dataclasses import replace

    return {k: replace(o, default=defaults[k]) if k in defaults else o for k, o in options.items()}


def _last(options: dict) -> dict:
    """Groups in one order whatever the order the tables were put together in."""
    order = ("Card", "Text", "Text look", "Time", "Picture", "Colour", "Colour balance", "Change", "Sound")
    return dict(sorted(options.items(), key=lambda kv: order.index(kv[1].group)))


SCENE = _last({
    **_CARD,
    "camera": Option("Time", words("Camera", "A camera of the scene by name; empty: the ones it cuts between", 128), "", "Camera Override"),
    "first": Option("Time", whole("First frame", 0, 10**7, (0, 1000)), 0, "Frame Start"),
    "last": Option("Time", whole("Last frame", 0, 10**7, (0, 1000)), 95, "Frame End"),
    **_SPEED, **_SHAPE, **_BACK, **_COLOUR, **_CHANGE, **_FADES, **_VOICE, **_SOUND_FADES,
})  # fmt: skip
VIDEO = _last({
    **_CARD,
    "from": Option("Time", seconds("Starts at", "Of the file"), 0.0, "Content Trim Start"),
    "to": Option("Time", seconds("Ends at", "Of the file; 0 is its end"), 0.0, "Content Trim End"),
    **_SPEED, **_SHAPE, **_BACK, **_COLOUR, **_CHANGE, **_FADES, **_VOICE, **_SOUND_FADES,
})  # fmt: skip
PICTURE = _last({
    **_CARD,
    "seconds": Option("Time", n("Shows for", "s", 0.001, LONG, (0.1, 20.0), 0.1, 3), 4.0, "Duration"),
    **_SHAPE, **_BACK, **_COLOUR, **_CHANGE, **_FADES,
})  # fmt: skip
SEQUENCE = _last({
    **_CARD,
    "first": Option("Time", whole("First number", 0, 10**9, (0, 1000)), 0, "Frame Start"),
    "last": Option("Time", whole("Last number", 0, 10**9, (0, 1000)), 0, "Frame End"),
    "pictures_a_second": Option("Time", n("Pictures a second", "", 0.01, 1000.0, (1.0, 60.0), 1.0, 3), 24.0, "Frame Rate"),
    **_SPEED, **_SHAPE, **_BACK, **_COLOUR, **_CHANGE, **_FADES,
})  # fmt: skip
TITLE = _last({
    **_CARD,
    "seconds": Option("Time", n("Shows for", "s", 0.001, LONG, (0.1, 20.0), 0.1, 3), 3.0, "Duration"),
    **_TEXT, **_BACK,
    "background_low": Option("Picture", words("Lower background", "A second colour (#rrggbb) at the bottom that the first runs into; empty: one colour", 7), "", ""),
    **_CHANGE, **_FADES,
})  # fmt: skip
CARDS = {"scene": SCENE, "video": VIDEO, "picture": PICTURE, "sequence": SEQUENCE, "title": TITLE}

_WHEN = {
    "start": Option("Time", n("Starts at", "s", -LONG, LONG, (0.0, 60.0), 0.1, 3, "Of the card it is on, or of the story"), 0.0, "Frame Start"),
    "mute": Option("Time", yes("Leave out"), False, "Mute"),
}
TEXT = {**_from(_TEXT, size=6.0, y=0.14), **_WHEN,
        "seconds": Option("Time", n("Shows for", "s", 0.001, LONG, (0.1, 20.0), 0.1, 3), 3.0, "Duration")}  # fmt: skip
SOUND = {
    **_WHEN,
    "from": Option("Time", seconds("Plays from", "Of the file"), 0.0, "Content Trim Start"),
    "seconds": Option("Time", seconds("Plays for", "In the story; 0: to its end, or with Repeat to the story's"), 0.0, "Duration"),
    "speed": _SPEED["speed"],
    "repeat": Option("Time", yes("Repeat"), False, ""),
    **{k: v for k, v in _VOICE.items() if k != "silent"}, **_SOUND_FADES,
    "gives_way": Option("Sound", n("Gives way to speech", "dB", 0.0, 60.0, (0.0, 24.0), 1.0, 1, "This much quieter while someone in a card speaks or a sound marked as speech plays"), 0.0, ""),
    "speech": Option("Sound", yes("Is speech", "Music gives way to it"), False, ""),
}  # fmt: skip
STORY = {
    "width": Option("Video", whole("Width", 16, 16384, (640, 3840)), 1920, "Resolution X"),
    "height": Option("Video", whole("Height", 16, 16384, (360, 2160)), 1080, "Resolution Y"),
    "fps": Option("Video", n("Pictures a second", "", 1.0, 240.0, (12.0, 60.0), 1.0, 3), 24.0, "Frame Rate"),
    "output": Option("Video", words("Video file", "Beside the story: .mp4, .mov, .mkv, .webm, or pictures like film_####.png", 4096), "", "Output Path"),
    "samples": Option("Shots", whole("Samples", 0, 65536, (0, 1024), "Of every scene; 0: each scene's own"), 0, "Samples"),
    "draft_height": Option("Shots", whole("Draft height", 64, 2160, (180, 720)), 360, "Proxy size"),
    "draft_samples": Option("Shots", whole("Draft samples", 1, 1024, (1, 64)), 16, ""),
    "subtitles_said": Option("Subtitles", yes("Write what characters say", "The words of the lines in the scenes, where they are spoken"), True, ""),
    "subtitles_shown": Option("Subtitles", yes("In the picture"), True, ""),
    "subtitles_file": Option("Subtitles", pick("Also as a file", ("none", "srt", "vtt")), "srt", "Export Subtitles"),
    "loudness": Option("Sound", n("Loudness", "LUFS", -70.0, 0.0, (-30.0, 0.0), 1.0, 1, "The whole film brought to this level: -14 for the web, -23 for television; 0 leaves it as mixed"), 0.0, ""),
    "volume": Option("Sound", n("Volume", "×", 0.0, 100.0, (0.0, 2.0), 0.05, 3), 1.0, "Volume"),
    **{k: RO.OPTIONS[k] for k in ("bits", "video_codec", "video_quality", "video_keys", "quality")},
}
SUBTITLE = {k: v for k, v in _from(_TEXT, size=5.0, y=0.06, anchor_y="bottom", outline=0.06, wrap=0.8, shadow=True).items() if k != "text"}

_STILL = {"wrap", "appear_seconds", "leave_seconds", "echo", "echo_seconds", "pitch", "bass", "middle", "treble"}  # numbers that hold for the whole card
MOVES = frozenset(k for k, o in {**_SHAPE, **_COLOUR, **_VOICE, **_TEXT}.items() if k not in _STILL and not (o.spec.text or o.spec.toggle or o.spec.choices))


def defaults(table: dict) -> dict:
    return {k: o.default for k, o in table.items()}


def check(table: dict, values, what: str) -> None:
    if not isinstance(values, dict):
        raise ValueError(f"the settings of {what} are names and values")
    if bad := [k for k in values if k not in table]:
        raise ValueError(f"{what} has no setting {', '.join(map(repr, bad))}; it has {', '.join(table)}")
    for k, v in values.items():
        table[k].spec.check(f"{what}: {k}", v)
    low = values.get("background_low")
    if low and not _HEX.match(low):
        raise ValueError(f"{what}: background_low is a colour like #ff8800, got {low!r}")


def check_keys(table: dict, keys, what: str) -> None:
    if not isinstance(keys, dict):
        raise ValueError(f"the keys of {what} are {{setting: 'seconds:value ...'}}")
    for k, text in keys.items():
        if k not in table or k not in MOVES:
            raise ValueError(f"{what}: {k!r} can't change over time; these can: {', '.join(x for x in table if x in MOVES)}")
        if not isinstance(text, str) or len(text) > 100_000:
            raise ValueError(f"{what}: the keys of {k} are a text like 0:1 2.5:3")
        points = pairs(text, f"{what}: the keys of {k}")
        if not points:
            raise ValueError(f"{what}: the keys of {k} are empty")
        for _t, v in points:
            table[k].spec.check(f"{what}: {k}", v)


def slim(table: dict, values: dict) -> dict:
    return {k: v for k, v in values.items() if v != table[k].default}
