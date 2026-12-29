# SPDX-License-Identifier: GPL-3.0-or-later
"""The settings of a camera's body, lens and focus, and the renderer's camera they make.

A camera as everything reads it is ``{eye, target, up, fov}`` with, when its lens has more to say, ``lens``: a flat dict of
the settings below that differ from a plain camera (:data:`SPECS`). The same dict is what the render settings' own camera
may hold, so a camera without nodes has every setting too."""

from __future__ import annotations

import json
import math

import numpy as np

from ..core.params import ParamSpec

BIG = 1.0e6
# (label, width mm, height mm): the picture area of real cameras, from their makers' data sheets and SMPTE/ISO gates
SENSORS = {
    "custom": None,
    "full_frame": (36.0, 24.0),
    "super_35": (24.89, 18.66),
    "academy_35": (21.95, 16.0),
    "vistavision": (37.72, 24.92),
    "65mm_5_perf": (52.63, 23.01),
    "imax_15_70": (70.41, 52.63),
    "super_16": (12.52, 7.41),
    "super_8": (5.79, 4.01),
    "alexa_35": (27.99, 19.22),
    "alexa_mini_lf": (36.70, 25.54),
    "alexa_65": (54.12, 25.58),
    "red_vv": (40.96, 21.60),
    "sony_venice": (36.2, 24.1),
    "aps_c": (23.6, 15.7),
    "micro_four_thirds": (17.3, 13.0),
    "one_inch": (13.2, 8.8),
    "phone": (9.8, 7.3),
}
KINDS = ("perspective", "orthographic", "equirectangular", "cube_face", "mirror_ball", "fisheye", "fisheye_equisolid",
         "fisheye_polynomial", "cylindrical", "custom")
ROLLING = ("off", "top_bottom", "bottom_top", "left_right", "right_left")
FITS = ("auto", "horizontal", "vertical")


def n(label, unit="", lo=-BIG, hi=BIG, soft=(0.0, 1.0), step=0.01, dec=3, help="", zero="") -> ParamSpec:
    return ParamSpec(label, unit, lo, hi, soft[0], soft[1], step, dec, help=help, zero=zero)


def yes(label, help="") -> ParamSpec:
    return ParamSpec(label, toggle=True, help=help)


def pick(label, options, help="") -> ParamSpec:
    return ParamSpec(label, choices=tuple(options), help=help)


def words(label, help="", most=400) -> ParamSpec:
    return ParamSpec(label, text=True, max_len=most, help=help)


# name -> (spec, value of a plain camera). Blender's words in the help where its label differs.
BODY = {
    "sensor": (pick("Sensor", SENSORS, "The picture area of a real camera; Custom uses the two sizes below"), "custom"),
    "sensor_width": (n("Sensor Width", "mm", 0.1, 1000.0, (5.0, 80.0), 0.1, 2), 36.0),
    "sensor_height": (n("Sensor Height", "mm", 0.1, 1000.0, (4.0, 60.0), 0.1, 2), 24.0),
    "sensor_fit": (pick("Sensor Fit", FITS, "Which side of the sensor fills the picture; Auto takes the picture's longer side"), "auto"),
    "shift_x": (n("Shift X", "", -10.0, 10.0, (-1.0, 1.0), 0.01, 3, "Slides the picture without turning the camera, in picture widths"), 0.0),
    "shift_y": (n("Shift Y", "", -10.0, 10.0, (-1.0, 1.0), 0.01, 3, "Keeps tall buildings straight, in picture widths"), 0.0),
    "near": (n("Clip Start", "m", 0.0, BIG, (0.0, 1.0), 0.01, 3, "Nothing closer is seen"), 0.0),
    "far": (n("Clip End", "m", 0.0, BIG, (0.0, 1000.0), 1.0, 2, "Nothing farther is seen; 0 is no limit", "None"), 0.0),
    "exposure": (n("Exposure", "stops", -32.0, 32.0, (-5.0, 5.0), 0.1, 2, "This camera alone, on top of the scene's exposure"), 0.0),
    "own_shutter": (yes("Override Shutter", "Use the shutter settings below in place of the render settings'"), False),
    "shutter_angle": (n("Shutter Angle", "°", 0.1, 720.0, (11.25, 360.0), 1.0, 1, "180 is the film look: open for half the frame. 360 smears, 45 is crisp and nervous"), 180.0),
    "shutter_at": (pick("Shutter Position", ("start", "centre", "end"), "Where the open time sits against the frame"), "centre"),
    "shutter_curve": (words("Shutter Curve", "How open the shutter is over its time, as time:open pairs, e.g. 0:0 0.2:1 0.8:1 1:0; empty is open throughout"), ""),
    "rolling": (pick("Rolling Shutter", ROLLING, "Reads the picture line by line, as phones and many video cameras do: fast things lean"), "off"),
    "rolling_share": (n("Rolling Shutter Duration", "", 0.001, 1.0, (0.01, 1.0), 0.01, 3, "How long each line is open, as a share of the shutter"), 0.1),
}  # fmt: skip
LENS = {
    "kind": (pick("Type", KINDS, "Perspective, or a panorama for domes, headsets and lighting maps"), "perspective"),
    "lens_unit": (pick("Lens Unit", ("millimetres", "angle")), "millimetres"),
    "focal": (n("Focal Length", "mm", 0.5, 10000.0, (12.0, 200.0), 1.0, 1, "18 wide, 35 to 50 natural, 85 and up for faces, 200 squeezes distance"), 50.0),
    "angle": (n("Field of View", "°", 1.0, 170.0, (10.0, 120.0), 1.0, 2, "Across the side the sensor fits"), 39.6),
    "ortho_scale": (n("Orthographic Scale", "m", 1e-4, BIG, (0.1, 50.0), 0.1, 3), 6.0),
    "squeeze": (n("Anamorphic Squeeze", "×", 1.0, 3.0, (1.0, 2.0), 0.05, 2, "Sees this much wider and makes the blur oval, as scope lenses do"), 1.0),
    "tilt": (n("Tilt", "°", -45.0, 45.0, (-15.0, 15.0), 0.5, 2, "Leans the plane that is sharp: miniature looks, or a whole table sharp"), 0.0),
    "tilt_roll": (n("Tilt Direction", "°", -360.0, 360.0, (-180.0, 180.0), 1.0, 1, "0 leans it back, 90 to the side"), 0.0),
    "k1": (n("Distortion", "", -1.0, 1.0, (-0.3, 0.3), 0.005, 4, "Above 0 bends lines outward (barrel), below 0 inward (pincushion)"), 0.0),
    "k2": (n("Distortion K2", "", -1.0, 1.0, (-0.2, 0.2), 0.005, 4), 0.0),
    "k3": (n("Distortion K3", "", -1.0, 1.0, (-0.2, 0.2), 0.005, 4), 0.0),
    "uneven_x": (n("Tangential Distortion X", "", -1.0, 1.0, (-0.2, 0.2), 0.005, 4, "Extra bending across only, as anamorphic lenses have"), 0.0),
    "uneven_y": (n("Tangential Distortion Y", "", -1.0, 1.0, (-0.2, 0.2), 0.005, 4), 0.0),
    "decentre_x": (n("Principal Point X", "", -0.5, 0.5, (-0.1, 0.1), 0.005, 4), 0.0),
    "decentre_y": (n("Principal Point Y", "", -0.5, 0.5, (-0.1, 0.1), 0.005, 4), 0.0),
    "distortion_map": (words("Distortion Map", "An ST map from a compositor: red and green say where each pixel looks", 4096), ""),
    "fringe": (n("Chromatic Aberration", "%", -10.0, 10.0, (0.0, 1.0), 0.05, 3, "Red pictures larger than blue: colored edges near the corners"), 0.0),
    "fringe_depth": (n("Axial Chromatic Aberration", "%", -20.0, 20.0, (0.0, 3.0), 0.05, 3, "Red focuses farther than blue: colored edges on blurred things"), 0.0),
    "natural_dark": (n("Natural Vignetting", "", 0.0, 1.0, (0.0, 1.0), 0.05, 2, "1 is what any simple lens does"), 0.0),
    "cats_eye": (n("Optical Vignetting", "", 0.0, 1.0, (0.0, 1.0), 0.05, 2, "The barrel cuts the blur's circles near the corners"), 0.0),
    "breathing": (n("Focus Breathing", "", 0.0, 2.0, (0.0, 1.0), 0.05, 2, "The picture grows a little as focus comes closer; 1 is a simple lens"), 0.0),
    "fisheye_fov": (n("Field of View", "°", 1.0, 3600.0, (90.0, 360.0), 1.0, 1), 180.0),
    "fisheye_mm": (n("Lens", "mm", 0.1, 100.0, (4.0, 20.0), 0.1, 2), 10.5),
    "fisheye_poly": (words("Fisheye Polynomial", "K0 to K4 with a space between"), ""),
    "latitude_min": (n("Min Latitude", "°", -90.0, 90.0, (-90.0, 90.0), 1.0, 1), -90.0),
    "latitude_max": (n("Max Latitude", "°", -90.0, 90.0, (-90.0, 90.0), 1.0, 1), 90.0),
    "longitude_min": (n("Min Longitude", "°", -360.0, 360.0, (-180.0, 180.0), 1.0, 1), -180.0),
    "longitude_max": (n("Max Longitude", "°", -360.0, 360.0, (-180.0, 180.0), 1.0, 1), 180.0),
    "cylinder_min": (n("Min Height", "", -100.0, 100.0, (-2.0, 0.0), 0.05, 2), -1.0),
    "cylinder_max": (n("Max Height", "", -100.0, 100.0, (0.0, 2.0), 0.05, 2), 1.0),
    "code": (words("Camera Script", "Projection Custom: a Slang struct named Mine with CamRay ray(CamIn c) (docs/CAMERAS.md)", 20000), ""),
}  # fmt: skip
FOCUS = {
    "fstop": (n("F-Stop", "", 0.0, 256.0, (0.7, 22.0), 0.1, 2, "0 keeps everything sharp; 1.4 blurs a lot, 11 little", "All Sharp"), 0.0),
    "focus": (n("Focus Distance", "m", 0.0, BIG, (0.1, 100.0), 0.05, 3, "0 is the distance of the point the camera looks at", "Auto"), 0.0),
    "blades": (ParamSpec("Blades", "", 0, 32, 0, 12, 1, 0, integer=True, help="Under 3 the blur is round"), 0),
    "blade_rotation": (n("Rotation", "°", -360.0, 360.0, (-180.0, 180.0), 1.0, 1), 0.0),
    "blade_curvature": (n("Blade Curvature", "", 0.0, 1.0, (0.0, 1.0), 0.05, 2, "0 is a straight-sided shape, 1 a circle"), 0.0),
    "blur_ratio": (n("Ratio", "", 0.1, 10.0, (1.0, 2.0), 0.05, 2, "The blur's height over its width, on top of the lens's squeeze"), 1.0),
    "bokeh": (words("Bokeh Image", "A picture of the blur's shape: hearts, dust, onion rings", 4096), ""),
}  # fmt: skip
STEREO = {
    "stereo": (pick("Stereo Mode", ("off", "off_axis", "parallel", "toe_in"), "Off-axis shifts the sensors so both eyes meet at the depth point without keystone"), "off"),
    "eye_distance": (n("Interocular Distance", "mm", 0.0, BIG, (0.0, 100.0), 1.0, 1, "People's eyes are about 65 apart"), 65.0),
    "converge": (n("Convergence Plane Distance", "m", 0.001, BIG, (0.5, 50.0), 0.1, 2, "What sits here appears at the screen; nearer things come out of it"), 1.95),
    "pivot": (pick("Pivot Axis", ("left", "right", "centre")), "centre"),
    "spherical": (yes("Spherical Stereo", "Panoramas: every direction gets its own eye spacing"), False),
    "pole_merge": (yes("Pole Merge", "Closes the spacing looking straight up or down"), False),
    "pole_from": (n("Pole Merge Start Angle", "°", 0.0, 90.0, (0.0, 90.0), 1.0, 1), 60.0),
    "pole_to": (n("Pole Merge End Angle", "°", 0.0, 90.0, (0.0, 90.0), 1.0, 1), 75.0),
}  # fmt: skip
SPECS = {**BODY, **LENS, **FOCUS, **STEREO}
PLAIN: dict = {k: d for k, (_s, d) in SPECS.items()}


def check(lens) -> None:
    """ValueError when a camera's ``lens`` dict holds something it can't."""
    if not isinstance(lens, dict):
        raise ValueError("a camera's lens is a dict of settings")
    if bad := set(lens) - set(SPECS):
        raise ValueError(f"unknown lens settings {sorted(bad)}; valid: {sorted(SPECS)}")
    for k, v in lens.items():
        SPECS[k][0].check(f"camera {k}", v)
    points(lens.get("shutter_curve", ""))
    poly(lens.get("fisheye_poly", ""))


def slim(lens: dict) -> dict:
    """``lens`` without what a plain camera has."""
    return {k: v for k, v in lens.items() if k in PLAIN and v != PLAIN[k]}


def sensor_of(lens: dict) -> tuple[float, float]:
    got = SENSORS.get(lens.get("sensor", "custom"))
    return got or (float(lens.get("sensor_width", 36.0)), float(lens.get("sensor_height", 24.0)))


def points(text: str) -> tuple[tuple[float, float], ...]:
    """A shutter curve's text as points."""
    out = []
    for part in text.replace(",", " ").split():
        try:
            t, v = (float(x) for x in part.split(":"))
        except ValueError:
            raise ValueError(f"a shutter curve is time:open pairs like 0:0 0.5:1 1:0, not {part!r}") from None
        if not (0.0 <= t <= 1.0 and 0.0 <= v < math.inf):
            raise ValueError("a shutter curve's times go from 0 to 1 and its values from 0 up")
        out.append((t, v))
    if out and max(v for _, v in out) <= 0.0:
        raise ValueError("this shutter curve never opens")
    if len(out) == 1:
        raise ValueError("a shutter curve needs two points or more")
    return tuple(sorted(out))


def poly(text: str) -> tuple[float, ...]:
    if not text.strip():
        return ()
    try:
        k = tuple(float(x) for x in text.replace(",", " ").split())
    except ValueError:
        k = ()
    if len(k) != 5 or not all(math.isfinite(x) for x in k):
        raise ValueError("a fisheye polynomial is five numbers, K0 to K4")
    return k


def across(lens: dict, aspect: float) -> tuple[float, bool]:
    """(mm of sensor over the side it fits, whether that side is the picture's width). ``aspect``: width over height as seen."""
    w, h = sensor_of(lens)
    fit = lens.get("sensor_fit", "auto")
    if fit == "auto":  # Blender: the width's size goes on the longer side
        return w, aspect >= 1.0
    return (w, True) if fit == "horizontal" else (h, False)


def focal_of(lens: dict, aspect: float) -> float:
    """The focal length in mm, whichever way it is set."""
    if lens.get("lens_unit", "millimetres") == "angle":
        size, _ = across(lens, aspect)
        return 0.5 * size / math.tan(math.radians(0.5 * float(lens.get("angle", PLAIN["angle"]))))
    return float(lens.get("focal", 50.0))


def vertical_fov(lens: dict, aspect: float, focus: float = 0.0) -> float:
    """The picture's vertical angle in degrees; ``focus`` (metres) matters only with breathing."""
    size, wide = across(lens, aspect)
    f = focal_of(lens, aspect)
    b = float(lens.get("breathing", 0.0))
    if b > 0.0 and focus > 0.0:  # a simple lens moves away from the sensor to focus close: v = f d / (d - f)
        d = max(focus * 1000.0, 2.0 * f)
        f *= 1.0 + b * f / (d - f)
    half = 0.5 * size / f
    if wide:
        half *= float(lens.get("squeeze", 1.0)) / aspect
    return float(np.clip(math.degrees(2.0 * math.atan(half)), 0.05, 175.0))


def focal_for(lens: dict, aspect: float, fov: float) -> float:
    """The focal length whose vertical angle is ``fov`` degrees."""
    size, wide = across(lens, aspect)
    half = math.tan(math.radians(0.5 * fov))
    if wide:
        half *= aspect / float(lens.get("squeeze", 1.0))
    return 0.5 * size / half


def strain(lens: dict, wide: float, near: float | None = None) -> list[str]:
    """What a 3D pair would do to people's eyes on a cinema screen, in words (nothing when it is comfortable). ``wide``: the tangent
    of half the picture's horizontal angle; ``near``: how far away the nearest thing in it is (metres). Limits: the far distance no
    more than 1 % of the picture's width apart (on a 6.5 m screen that is the eyes' own spacing), near things no more than 3 %."""
    g = {**PLAIN, **lens}
    if g["stereo"] == "off" or g["spherical"]:
        return []
    if g["stereo"] == "parallel":
        return ["3D: parallel cameras put everything in front of the screen; shift the pictures together in the edit, or use off-axis"]
    across_ = 2.0 * g["converge"] * wide  # the picture's width at the depth point, in metres
    share, out = 0.001 * g["eye_distance"] / across_, []
    if share > 0.01:
        out.append(f"3D: the far distance is {100 * share:.1f} % of the picture's width apart; more than 1 % turns eyes outward on a cinema "
                   f"screen. Bring the eye spacing under {10.0 * across_:.0f} mm or move the depth point away")  # fmt: skip
    if near is not None and near > 0.0 and share * (g["converge"] / near - 1.0) > 0.03:
        out.append(f"3D: the nearest thing ({near:.2f} m) comes {100 * share * (g['converge'] / near - 1.0):.1f} % of the picture's width out of the "
                   "screen; over 3 % strains the eyes. Move the depth point closer or narrow the eye spacing")  # fmt: skip
    return out


def nearest(eye, forward, lo, hi) -> float:
    """How far in front of ``eye`` a box begins (metres)."""
    eye, forward = np.asarray(eye, float), np.asarray(forward, float)
    c = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])], float) - eye
    d = c @ forward / max(float(np.linalg.norm(forward)), 1e-12)
    return float(max(d.min(), 0.05)) if d.max() > 0.0 else math.inf


def picture(path: str, bend: bool = False) -> np.ndarray:
    """A blur picture (h, w), top row first, or a distortion picture's offsets (h, w, 2) in half widths, bottom row first."""
    from ..core import pictures

    a = pictures.texels(pictures.source("image", path, "data"))
    if not bend:
        return np.ascontiguousarray(a[::-1, :, :3].mean(-1), np.float32)
    h, w = a.shape[:2]
    u, v = np.meshgrid((np.arange(w) + 0.5) / w, (np.arange(h) + 0.5) / h)
    return np.stack([2.0 * (a[..., 0] - u), 2.0 * (a[..., 1] - v) * h / w], -1).astype(np.float32)


def film(lens: dict, frame: dict | None = None):
    """The renderer's ``CameraFilm`` for a camera's ``lens`` dict and the ``frame`` settings (pixel_aspect, region, filter,
    filter_width)."""
    from orrunrender.lens import CameraFilm

    g = {**PLAIN, **lens}
    c = CameraFilm(kind=g["kind"], ortho_scale=g["ortho_scale"], shift=(g["shift_x"], g["shift_y"]), clip=(g["near"], g["far"]),
                   blades=int(g["blades"]), blade_rotation=g["blade_rotation"], blade_curvature=g["blade_curvature"],
                   ratio=g["blur_ratio"] * g["squeeze"], tilt=g["tilt"], tilt_roll=g["tilt_roll"], distortion=(g["k1"], g["k2"], g["k3"]),
                   decentre=(g["decentre_x"], g["decentre_y"]), uneven=(g["uneven_x"], g["uneven_y"]), fringe=0.01 * g["fringe"],
                   fringe_depth=0.01 * g["fringe_depth"], cats_eye=g["cats_eye"], falloff=g["natural_dark"],
                   latitude=(g["latitude_min"], g["latitude_max"]), longitude=(g["longitude_min"], g["longitude_max"]),
                   fisheye_fov=g["fisheye_fov"], fisheye_mm=g["fisheye_mm"],
                   cylinder=(g["longitude_min"], g["longitude_max"], g["cylinder_min"], g["cylinder_max"]),
                   shutter_curve=points(g["shutter_curve"]), rolling=g["rolling"], rolling_share=g["rolling_share"], code=g["code"])  # fmt: skip
    if k := poly(g["fisheye_poly"]):
        c.fisheye_poly = (k[0], k[1], k[2], k[3], k[4])
    if g["bokeh"]:
        c.bokeh = picture(g["bokeh"])
    if g["distortion_map"]:
        c.distortion_map = picture(g["distortion_map"], True)
    for k, v in (frame or {}).items():
        setattr(c, k, v)
    return c


def key(cam: dict | None) -> str:
    return json.dumps(cam, sort_keys=True)
