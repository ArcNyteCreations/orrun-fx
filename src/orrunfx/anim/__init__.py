# SPDX-License-Identifier: GPL-3.0-or-later
"""One animation core for every animated thing (docs/plans/rig-foundation.md D4-D6).

Frames internally (fractional frames allowed), seconds only at the edges. ``evaluate``/``velocity`` are pure
functions of (store, t); ``dirty_range`` says which frames an edit can change (the shared sim cache re-runs from
its first frame). Numpy only; never imports the character core."""

from . import curve, keys
from .curve import CurveError, ease, sample
from .keys import Key, KeyError_
from .pose import OwnerPose, owner_pose
from .store import (
    StoreError,
    channel_paths,
    check,
    dirty_channels,
    dirty_range,
    empty,
    evaluate,
    frame_span,
    frames_to_seconds,
    path,
    rescale_fps,
    seconds_to_frames,
    set_key,
    split_path,
    velocity,
)

__all__ = [
    "CurveError", "Key", "KeyError_", "OwnerPose", "StoreError", "channel_paths", "check", "curve", "dirty_channels",
    "dirty_range", "ease", "empty", "evaluate", "frame_span", "frames_to_seconds", "keys", "owner_pose", "path",
    "rescale_fps", "sample", "seconds_to_frames", "set_key", "split_path", "velocity",
]  # fmt: skip
