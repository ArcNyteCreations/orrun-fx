# SPDX-License-Identifier: GPL-3.0-or-later
"""Ready shots: each is a short chain of ordinary camera nodes placed round a subject, to use as it is or to pull apart.

Distances are in subject sizes (its longest side), so a shot fits a cup or a tower. Nothing here is random or learnt: the
same subject gives the same nodes."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class Shot:
    label: str
    help: str
    round: float = 30.0  # degrees round the subject from its front (-Y)
    up: float = 8.0  # degrees above it
    away: float | None = None  # subject sizes away; None: far enough for the lens to hold it
    room: float = 1.35  # how much larger than the subject the picture is
    focal: float = 35.0
    aim: float = 0.5  # where on the subject it looks: 0 its foot, 1 its top
    size: tuple[int, int] = (0, 0)
    body: dict = field(default_factory=dict)
    chain: tuple[tuple[str, dict], ...] = ()  # node type, settings; "$subject", "$size" and "$away" are filled in


_FOCUS = ("camera_focus", {"on": "object", "object": "$subject", "fstop": 2.8, "blades": 9, "blade_curvature": 0.4})
_OPERATE = ("camera_operator", {"follow": "$subject"})
SHOTS: dict[str, Shot] = {
    "plain": Shot("Default Camera", "A 35 mm camera that holds the subject, everything sharp"),
    "portrait": Shot("Portrait", "85 mm, close and soft behind, held by hand", up=2.0, room=0.75, focal=85.0, aim=0.8,
                     chain=(("camera_focus", {**_FOCUS[1], "fstop": 1.8}), ("camera_shake", {"shake": "handheld_still", "strength": 0.6}))),
    "interview": Shot("Interview", "50 mm on a tripod, the subject on a third", round=20.0, up=0.0, room=1.1, focal=50.0, aim=0.7,
                      chain=(_FOCUS, ("camera_operator", {"follow": "$subject", "at_x": -0.33, "dead": 0.2}))),
    "handheld follow": Shot("Handheld Follow", "Walks behind the subject and reacts a moment late", round=170.0, up=10.0, focal=28.0, room=1.6,
                            chain=(_FOCUS, ("camera_rig", {"rig": "steadicam", "follow": "$subject"}), _OPERATE, ("camera_shake", {"shake": "walking"}))),
    "steadicam follow": Shot("Steadicam Follow", "Glides along beside the subject", round=70.0, up=5.0, focal=32.0, room=1.6,
                             chain=(_FOCUS, ("camera_rig", {"rig": "steadicam", "follow": "$subject"}), _OPERATE, ("camera_shake", {"shake": "handheld_still", "strength": 0.4}))),
    "push in": Shot("Slow Push In", "Three seconds towards the subject: something matters", up=3.0, focal=40.0, room=1.7,
                    chain=(_FOCUS, ("camera_move", {"move": "push in", "amount": "$away*0.4", "length": 96.0}))),
    "crane reveal": Shot("Crane Reveal", "Rises and looks down to show the place", round=0.0, up=4.0, focal=24.0, room=1.6,
                         chain=(("camera_rig", {"rig": "crane"}), ("camera_move", {"move": "rise and look down", "amount": "$size*2.5", "length": 120.0}))),
    "orbit": Shot("Orbit", "A quarter turn round the subject", focal=35.0, room=1.5,
                  chain=(_FOCUS, ("camera_move", {"move": "orbit", "amount": 90.0, "length": 120.0}))),
    "vertigo": Shot("Vertigo", "The room stretches while the subject keeps its size", round=0.0, up=2.0, focal=35.0, room=1.2,
                    chain=(("camera_move", {"move": "dolly zoom", "amount": 2.2, "length": 72.0}),)),
    "whip pan": Shot("Whip Pan", "Snaps round to the subject", focal=35.0, chain=(("camera_move", {"move": "whip pan", "amount": 80.0, "length": 9.0}),)),
    "car mount": Shot("Car Mount", "Bolted to the subject and rattling with the road", round=205.0, up=12.0, focal=24.0, room=1.5,
                      chain=(("camera_rig", {"rig": "car mount", "follow": "$subject", "turn": True}), ("camera_shake", {"shake": "rough_road"}))),
    "drone": Shot("Drone", "High behind, leaning into its turns", round=180.0, up=30.0, focal=24.0, room=2.6,
                  chain=(("camera_rig", {"rig": "drone", "follow": "$subject", "bank": 0.8}), _OPERATE)),
    "giant": Shot("Make It Huge", "Low, wide and slow, and the ground shakes with its weight", round=15.0, up=-3.0, focal=24.0, room=1.25, aim=0.6,
                  chain=(("camera_impact", {}), ("camera_shake", {"shake": "handheld_still", "strength": 0.5}))),
    "miniature": Shot("Miniature", "From above with a leaning lens: a real place looks like a model", up=42.0, focal=60.0, room=1.6,
                      chain=(("camera_lens", {"focal": 60.0, "tilt": 8.0}), ("camera_focus", {"fstop": 1.0}))),
    "scope": Shot("Anamorphic Scope", "A 2.39 picture with oval blur and a little of the lens's bend", focal=50.0, room=1.4, size=(2048, 858),
                  chain=(("camera_lens", {"focal": 50.0, "squeeze": 2.0, "k1": 0.02, "uneven_x": 0.015, "cats_eye": 0.4, "natural_dark": 0.3}), _FOCUS)),
    "imax": Shot("IMAX 1.43", "The tallest cinema picture, as shown from 15-perf 70 mm film. Keep the action in the 2.39 crop for other screens", focal=50.0,
                 room=1.8, size=(4096, 2864), body={"sensor": "imax_15_70"}, chain=(("camera_focus", {"fstop": 5.6}),)),
    "imax digital": Shot("IMAX 1.90", "The picture of digital IMAX screens", focal=50.0, room=1.7, size=(4096, 2160), body={"sensor": "alexa_65"},
                         chain=(("camera_focus", {"fstop": 4.0}),)),
    "3d": Shot("3D Pair", "Two cameras an eye's width apart, the subject at the screen", focal=35.0, room=1.5,
               chain=(("camera_stereo", {"converge": "$away", "eye_distance": "$eyes"}),)),
    "phone": Shot("Phone Video", "Upright, all sharp, and it wobbles as phones do", focal=26.0, up=4.0, room=1.4, size=(1080, 1920),
                  body={"rolling": "top_bottom", "rolling_share": 0.2}, chain=(("camera_shake", {"shake": "handheld_restless"}),)),
}  # fmt: skip


def build(name: str, subject: str, centre, extent, aspect: float) -> tuple[list[tuple[str, dict]], tuple[int, int]]:
    """([(node type, settings)] from Camera Body to Lens and on, the picture's size) for a shot of what sits at ``centre``
    with the box ``extent``."""
    s = SHOTS[name]
    if s.size[0]:
        aspect = s.size[0] / s.size[1]
    extent = np.maximum(np.asarray(extent, float), 1e-3)
    size = float(extent.max())
    centre = np.asarray(centre, float)
    look = centre + np.array([0.0, 0.0, (s.aim - 0.5) * extent[2]])
    from . import optics as O

    lens = {"focal": s.focal, **{k: v for t, p in s.chain if t == "camera_lens" for k, v in p.items()}}
    flat = {**s.body, **{k: v for k, v in lens.items() if k in O.PLAIN}}
    half = math.tan(math.radians(0.5 * O.vertical_fov(O.slim(flat), aspect)))
    wide = float(math.hypot(extent[0], extent[1]))
    away = s.away * size if s.away else 0.5 * s.room * max(float(extent[2]), wide / aspect) / half + 0.5 * wide
    a, e = math.radians(s.round), math.radians(s.up)
    eye = look + away * np.array([math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e)])
    eye[2] = max(eye[2], centre[2] - 0.5 * extent[2] + 0.02 * size)
    fill: dict = {"$subject": subject, "$size": size, "$away": away, "$eyes": min(65.0, 1000.0 * away / 30.0)}

    def value(v):
        if not isinstance(v, str) or not v.startswith("$"):
            return v
        k, _, by = v.partition("*")
        return round(fill[k] * float(by), 4) if by else round(fill[k], 4) if isinstance(fill[k], float) else fill[k]

    out: list[tuple[str, dict]] = [("camera_body", {"position": [round(float(x), 4) for x in eye], "target": [round(float(x), 4) for x in look], **s.body}),
                                   ("camera_lens", lens)]
    for t, p in s.chain:
        if t == "camera_lens":
            continue
        got = {k: value(v) for k, v in p.items()}
        if not subject:  # nothing to follow or focus on: the point stands in
            if t == "camera_rig" and "follow" in got:
                got.pop("follow")
            elif t == "camera_operator":
                got.pop("follow", None)
                got["point"] = out[0][1]["target"]
            elif t == "camera_focus" and got.get("on") == "object":
                got.pop("object")
                got.update(on="point", point=out[0][1]["target"])
        if t == "camera_rig" and got.get("rig") == "crane":  # the body is the crane's foot: behind the camera, so the shot starts as framed
            d = np.asarray(look, float) - np.asarray(eye, float)
            swing, lift, arm = math.atan2(d[0], d[1]), math.radians(got.get("lift", 20.0)), got.get("arm", 4.0)
            foot = np.asarray(eye, float) - arm * np.array([math.sin(swing) * math.cos(lift), math.cos(swing) * math.cos(lift), math.sin(lift)])
            out[0][1]["position"] = [round(float(x), 4) for x in foot]
            got.update(arm=arm, lift=math.degrees(lift), swing=round(math.degrees(swing), 3))
        out.append((t, got))
    return out, s.size


__all__ = ["SHOTS", "Shot", "build"]
