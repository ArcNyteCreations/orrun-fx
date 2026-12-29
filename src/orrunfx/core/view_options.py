# SPDX-License-Identifier: GPL-3.0-or-later
"""What the viewport shows while it looks through a camera (scene format 33): frame, guides, safe areas, sensor, sharpness and a
picture behind the shot. ``scene.render.viewing`` holds what differs from
:data:`DEFAULTS`. Nothing here changes a render."""

from __future__ import annotations

from ..camera.optics import n, pick, words, yes
from .render_options import Option, whole

ASPECTS = ("off", "9:16", "4:5", "1:1", "4:3", "1.43", "16:9", "1.85", "1.90", "2.20", "2.39", "2.76", "own")

# these stand on the selected camera's page, as in Blender; the rest ("Overlays") in View > Overlays
ON_CAMERA = ("Background Images", "Safe Areas", "Viewport Display", "Composition Guides", "Frame in View", "Focus Preview", "Stereoscopy")

OPTIONS: dict[str, Option] = {
    # -- the frame
    "fill": Option("Frame in View", n("Zoom", "", 0.1, 4.0, (0.3, 1.0), 0.01, 2, "How much of the view the camera's picture takes"), 0.88, "Camera view zoom"),
    "offset_x": Option("Frame in View", n("Offset X", "", -4.0, 4.0, (-0.5, 0.5), 0.01, 2), 0.0, "Camera view offset"),
    "offset_y": Option("Frame in View", n("Offset Y", "", -4.0, 4.0, (-0.5, 0.5), 0.01, 2), 0.0, "Camera view offset"),
    "surround": Option("Viewport Display", n("Passepartout", "", 0.0, 1.0, (0.0, 1.0), 0.05, 2, "Darkens what the picture leaves out; 1 hides it"), 0.5, "Passepartout"),
    "border": Option("Frame in View", yes("Border"), True, "Camera frame"),
    "say": Option("Frame in View", yes("Frame Name"), True, "Show Name"),
    "crop": Option("Frame in View", pick("Action Crop", ASPECTS, "A second shape inside the frame: keep the action in 2.39 while the picture is IMAX, or in 9:16 for phones"), "off", ""),
    "crop_own": Option("Frame in View", n("Crop Aspect", "", 0.1, 10.0, (0.5, 3.0), 0.01, 3, "Width over height"), 2.0, ""),
    "crop_y": Option("Frame in View", n("Crop Offset Y", "", -1.0, 1.0, (-1.0, 1.0), 0.05, 2, "-1 at the bottom, 1 at the top"), 0.0, ""),
    # -- composition guides
    "thirds": Option("Composition Guides", yes("Thirds"), False, "Thirds"),
    "centre": Option("Composition Guides", yes("Center"), False, "Center"),
    "diagonals": Option("Composition Guides", yes("Center Diagonal"), False, "Center Diagonal"),
    "golden": Option("Composition Guides", yes("Golden Ratio"), False, "Golden Ratio"),
    "golden_a": Option("Composition Guides", yes("Golden Triangle A"), False, "Golden Triangle A"),
    "golden_b": Option("Composition Guides", yes("Golden Triangle B"), False, "Golden Triangle B"),
    "harmony_a": Option("Composition Guides", yes("Harmonious Triangle A"), False, "Harmonious Triangle A"),
    "harmony_b": Option("Composition Guides", yes("Harmonious Triangle B"), False, "Harmonious Triangle B"),
    "guide_strength": Option("Composition Guides", n("Opacity", "", 0.0, 1.0, (0.0, 1.0), 0.05, 2), 0.5, "Composition Guides Color"),
    # -- safe areas
    "safe": Option("Safe Areas", yes("Safe Areas", "Where old and new screens are sure to show text and action"), False, "Safe Areas"),
    "safe_title_x": Option("Safe Areas", n("Title Safe Margins X", "", 0.0, 1.0, (0.0, 0.3), 0.005, 3, "Share of the half picture left free"), 0.1, "Title Safe Margins"),
    "safe_title_y": Option("Safe Areas", n("Title Safe Margins Y", "", 0.0, 1.0, (0.0, 0.3), 0.005, 3), 0.05, "Title Safe Margins"),
    "safe_action_x": Option("Safe Areas", n("Action Safe Margins X", "", 0.0, 1.0, (0.0, 0.3), 0.005, 3), 0.035, "Action Safe Margins"),
    "safe_action_y": Option("Safe Areas", n("Action Safe Margins Y", "", 0.0, 1.0, (0.0, 0.3), 0.005, 3), 0.035, "Action Safe Margins"),
    "safe_centre": Option("Safe Areas", yes("Center-Cut Safe Areas", "The same for the 4:3 middle of a wide picture"), False, "Center-Cut Safe Areas"),
    "safe_centre_title_x": Option("Safe Areas", n("Center Title X", "", 0.0, 1.0, (0.0, 0.5), 0.005, 3), 0.175, "Center Title Safe Margins"),
    "safe_centre_title_y": Option("Safe Areas", n("Center Title Y", "", 0.0, 1.0, (0.0, 0.5), 0.005, 3), 0.05, "Center Title Safe Margins"),
    "safe_centre_action_x": Option("Safe Areas", n("Center Action X", "", 0.0, 1.0, (0.0, 0.5), 0.005, 3), 0.15, "Center Action Safe Margins"),
    "safe_centre_action_y": Option("Safe Areas", n("Center Action Y", "", 0.0, 1.0, (0.0, 0.5), 0.005, 3), 0.05, "Center Action Safe Margins"),
    # -- sharpness
    "sharp": Option("Focus Preview", pick("Type", ("off", "highlight", "blur"), "Highlight colors what is sharp, like a camera monitor's peaking; blur is a quick preview of the depth of field"), "off", "Depth of Field (viewport)"),
    "sharp_size": Option("Focus Preview", n("Sharpness Limit", "px", 0.1, 50.0, (0.5, 5.0), 0.1, 1, "Of the finished picture: a dot blurred less than this counts as sharp"), 1.5, ""),
    "sharp_colour": Option("Focus Preview", pick("Peaking Color", ("red", "green", "blue", "yellow", "white")), "red", ""),
    "limits": Option("Viewport Display", yes("Limits", "Draws where each camera focuses and where it starts and stops seeing"), False, "Limits"),
    # -- cameras in the scene
    "bodies": Option("Overlays", yes("Cameras"), True, "Extras"),
    "body_size": Option("Viewport Display", n("Size", "m", 0.001, 1000.0, (0.05, 2.0), 0.05, 3), 0.4, "Display Size"),
    "names": Option("Viewport Display", yes("Name"), True, "Name"),
    "paths": Option("Overlays", yes("Motion Path", "The line the camera in use takes over the play range"), True, "Motion Path"),
    "sensor": Option("Viewport Display", yes("Sensor", "Its whole sensor in the camera's view, when the picture is a part of it"), False, "Sensor"),
    "stereo_plane": Option("Stereoscopy", yes("Convergence Plane"), False, "Convergence Plane"),
    "stereo_volume": Option("Stereoscopy", yes("Convergence Volume"), False, "Convergence Volume"),
    "eye": Option("Stereoscopy", pick("Stereo Eye", ("middle", "left", "right", "red cyan glasses")), "middle", "Stereo 3D eye"),
    "lamps": Option("Overlays", yes("Lights", "Draws every lamp where it stands; a click picks it"), True, "Extras"),
    # -- a picture in the camera's view
    "picture": Option("Background Images", words("Image", "A file, a numbered sequence (name_####.png) or a video: a storyboard or real footage to match", 4096), "", "Background Images"),
    "picture_front": Option("Background Images", yes("In Front"), False, "Depth"),
    "picture_strength": Option("Background Images", n("Opacity", "", 0.0, 1.0, (0.0, 1.0), 0.05, 2), 0.5, "Opacity"),
    "picture_fit": Option("Background Images", pick("Frame Method", ("stretch", "fit", "crop")), "fit", "Frame Method"),
    "picture_x": Option("Background Images", n("Offset X", "", -10.0, 10.0, (-1.0, 1.0), 0.01, 3), 0.0, "Offset"),
    "picture_y": Option("Background Images", n("Offset Y", "", -10.0, 10.0, (-1.0, 1.0), 0.01, 3), 0.0, "Offset"),
    "picture_turn": Option("Background Images", n("Rotation", "°", -360.0, 360.0, (-180.0, 180.0), 1.0, 1), 0.0, "Rotation"),
    "picture_scale": Option("Background Images", n("Scale", "×", 0.001, 100.0, (0.1, 3.0), 0.05, 3), 1.0, "Scale"),
    "picture_flip_x": Option("Background Images", yes("Flip X"), False, "Flip X"),
    "picture_flip_y": Option("Background Images", yes("Flip Y"), False, "Flip Y"),
    "picture_start": Option("Background Images", whole("Start Frame", -100000, 100000, (0, 240), "The scene's frame that shows the sequence's or video's first picture"), 0, "Start Frame"),
}  # fmt: skip
DEFAULTS = {k: o.default for k, o in OPTIONS.items()}
GROUPS = tuple(dict.fromkeys(o.group for o in OPTIONS.values()))
RATIOS = {"9:16": 9 / 16, "4:5": 0.8, "1:1": 1.0, "4:3": 4 / 3, "1.43": 1.43, "16:9": 16 / 9, "1.85": 1.85, "1.90": 1.9, "2.20": 2.2,
          "2.39": 2.39, "2.76": 2.76}  # fmt: skip


def check(options) -> None:
    if not isinstance(options, dict):
        raise ValueError("view settings are a dict")
    if bad := set(options) - set(OPTIONS):
        raise ValueError(f"unknown view settings {sorted(bad)}; valid: {sorted(OPTIONS)}")
    for k, v in options.items():
        OPTIONS[k].spec.check(f"view {k}", v)


def slim(options: dict) -> dict:
    return {k: v for k, v in options.items() if v != DEFAULTS[k]}


def of(scene) -> dict:
    return {**DEFAULTS, **(getattr(getattr(scene, "render", None), "viewing", None) or {})}


def crop_ratio(g: dict) -> float | None:
    return None if g["crop"] == "off" else float(g["crop_own"]) if g["crop"] == "own" else RATIOS[g["crop"]]


# -- the lines drawn over a camera's picture --------------------------------------------------------------------------
def guide_lines(g: dict, aspect: float) -> list[tuple[float, float, float, float]]:
    """[(x0, y0, x1, y1)] in the frame, 0..1 from its top left. ``aspect`` is its width over its height."""
    out: list[tuple[float, float, float, float]] = []

    def both(*at):
        for a in at:
            out.extend(((a, 0.0, a, 1.0), (0.0, a, 1.0, a)))

    if g["thirds"]:
        both(1 / 3, 2 / 3)
    if g["centre"]:
        both(0.5)
    if g["golden"]:
        phi = (5.0**0.5 - 1.0) / 2.0
        both(1.0 - phi, phi)
    if g["diagonals"]:
        out.extend(((0.0, 0.0, 1.0, 1.0), (0.0, 1.0, 1.0, 0.0)))
    # golden triangles: a diagonal, and from the other corners the lines that meet it at a right angle (on the screen)
    foot = 1.0 / (1.0 + aspect * aspect)  # along the diagonal from the corner its short side stands on
    for on, flip in ((g["golden_a"], False), (g["golden_b"], True)):
        if on:
            t = 1.0 - foot
            for a, b, c, d in ((0.0, 0.0, 1.0, 1.0), (1.0, 0.0, t, t), (0.0, 1.0, 1.0 - t, 1.0 - t)):
                out.append((a, 1.0 - b, c, 1.0 - d) if flip else (a, b, c, d))
    # harmony: a diagonal, and from the other corners lines to the long sides where a square on the short side ends
    s = min(aspect, 1.0 / aspect)
    for on, flip in ((g["harmony_a"], False), (g["harmony_b"], True)):
        if on:
            legs = ((0.0, 1.0, s, 0.0), (1.0, 0.0, 1.0 - s, 1.0)) if aspect >= 1.0 else ((0.0, 1.0, 1.0, 1.0 - s), (1.0, 0.0, 0.0, s))
            for a, b, c, d in ((0.0, 0.0, 1.0, 1.0), *legs):
                out.append((a, 1.0 - b, c, 1.0 - d) if flip else (a, b, c, d))
    return out


def safe_boxes(g: dict) -> list[tuple[float, float, float, float]]:
    """[(x0, y0, x1, y1)] of the safe areas in the frame, 0..1. Margins are shares of the half picture, as Blender counts."""
    pairs = []
    if g["safe"]:
        pairs += [(g["safe_title_x"], g["safe_title_y"]), (g["safe_action_x"], g["safe_action_y"])]
        if g["safe_centre"]:
            pairs += [(g["safe_centre_title_x"], g["safe_centre_title_y"]), (g["safe_centre_action_x"], g["safe_centre_action_y"])]
    return [(0.5 * x, 0.5 * y, 1.0 - 0.5 * x, 1.0 - 0.5 * y) for x, y in pairs]


def crop_box(g: dict, aspect: float) -> tuple[float, float, float, float] | None:
    r = crop_ratio(g)
    if r is None:
        return None
    w, h = (1.0, aspect / r) if r >= aspect else (r / aspect, 1.0)
    x, y = 0.5 * (1.0 - w), 0.5 * (1.0 - h) * (1.0 - g["crop_y"])
    return x, y, x + w, y + h


__all__ = ["ASPECTS", "DEFAULTS", "GROUPS", "OPTIONS", "check", "crop_box", "crop_ratio", "guide_lines", "of", "safe_boxes", "slim"]
