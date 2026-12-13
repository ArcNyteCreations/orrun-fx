# SPDX-License-Identifier: GPL-3.0-or-later
"""One list of the words the app shows for a feature, so the Lens, shelf, ring and tooltips never disagree
(design system doc, "Shared data"). Keys: "command.x", "tip.x", "word.x"."""

from __future__ import annotations

RIG = {  # posing a character on the body (rig_controls, rig_lens, the shelf's Rig tab)
    "tool": "Pose",
    "tool_tip": "Pose the selected character: drag a joint or a hand or foot; it never bends past what the body allows",
    "key": "Key pose",
    "key_tip": "Key the character's pose at this frame (replaces a key already there)",
    "reset": "Rest pose",
    "reset_tip": "Put the character back in its rest pose at this frame",
    "mirror": "Mirror",
    "mirror_tip": "Copy the left side's pose to the right side",
    "room": "room",
}

NAMES = {
    "command.pose": RIG["tool"],
    "command.key_pose": RIG["key"],
    "command.rest_pose": RIG["reset"],
    "command.mirror_pose": RIG["mirror"],
    "word.room": RIG["room"],
}
