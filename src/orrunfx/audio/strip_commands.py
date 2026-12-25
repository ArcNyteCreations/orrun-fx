# SPDX-License-Identifier: GPL-3.0-or-later
"""``add_sound``, ``set_sound``, ``remove_sound`` and ``list_sounds``: the sounds of the scene's timeline (audio/strips.py). Mixed into
the Engine."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from . import strips as ST
from .mixdown import RATE, SoundError, read

STRIP_COMMANDS = ("add_sound", "set_sound", "remove_sound", "list_sounds")
STRIP_READS = ("list_sounds",)


def _err(msg: str):
    from ..core.commands import CommandError

    return CommandError(msg)


class StripCommands:
    if TYPE_CHECKING:
        scene: Any

        def _checkpoint(self, label: str) -> None: ...

    def add_sound(self, file: str, frame: float = 0.0, name: str = "", values: dict | None = None) -> dict[str, Any]:
        """Put a sound file (WAV, MP3, OGG, FLAC, or a video's sound) on the timeline from ``frame`` on. It plays with the scene in the
        app and goes into rendered videos. ``values``: more settings, as set_sound takes. A character's line goes with character_say
        instead, so that the face moves with it. Returns its id and length in frames. One undo step."""
        file = str(ST.path_of(file)) if isinstance(file, str) else file
        ids = {x["id"] for x in self.scene.sounds}
        id_ = next(f"sound{n}" for n in range(1, len(ids) + 2) if f"sound{n}" not in ids)
        new = self._sound({"id": id_, "file": file, "start": frame, "name": name, **(values or {})})
        try:
            long = len(read(new["file"])) / RATE * float(self.scene.settings.fps)
        except (SoundError, ValueError, OSError) as e:
            raise _err(str(e)) from None
        if not long:
            raise _err(f"{ST.label(new)} holds no sound")
        if len(ids) >= ST.MOST:
            raise _err(f"a scene has at most {ST.MOST} sounds")
        self._checkpoint(f"add sound {ST.label(new)}")
        self.scene.sounds = [*self.scene.sounds, new]
        return {"id": id_, "frames": round(long, 3)}

    def set_sound(self, sound: str, values: dict) -> dict[str, Any]:
        """Change settings of a sound on the timeline (its id, from list_sounds): "start" (the frame its file starts at), "offset_start" and
        "offset_end" (frames left out at its beginning and end; the rest stays where it is), "volume" (1 as recorded), "pan" (-1 left
        to 1 right), "mute", "name", "file". None takes a setting back to its default. One undo step."""
        i = self._sound_at(sound)
        if not isinstance(values, dict) or not values or "id" in values:
            raise _err("values is a {setting: value} map; a sound keeps its id")
        new = self._sound({k: v for k, v in {**self.scene.sounds[i], **values}.items() if v is not None})
        self._checkpoint(f"sound {ST.label(new)}")
        self.scene.sounds = [*self.scene.sounds[:i], new, *self.scene.sounds[i + 1 :]]
        return new

    def remove_sound(self, sound: str) -> dict[str, Any]:
        """Take a sound off the timeline; its file stays. One undo step."""
        i = self._sound_at(sound)
        self._checkpoint(f"remove sound {ST.label(self.scene.sounds[i])}")
        self.scene.sounds = [*self.scene.sounds[:i], *self.scene.sounds[i + 1 :]]
        return {"sounds": [x["id"] for x in self.scene.sounds]}

    def list_sounds(self) -> dict[str, Any]:
        """What is heard on the timeline: ``sounds`` with every setting, and ``lines``, what characters say (character_say makes those).
        Frames are the scene's."""
        full = [{"id": x["id"], "file": x["file"], **{k: ST.of(x, k) for k in ST.FIELDS}} for x in self.scene.sounds]
        return {"sounds": full, "lines": ST.lines(self.scene)}

    def _sound_at(self, sound: str) -> int:
        i = next((i for i, x in enumerate(self.scene.sounds) if x["id"] == sound), None)
        if i is None:
            raise _err(f"there is no sound {sound!r}; there is {', '.join(x['id'] for x in self.scene.sounds) or 'none'}")
        return i

    @staticmethod
    def _sound(x: dict) -> dict:
        try:
            return ST.check(x)
        except ValueError as e:
            raise _err(str(e)) from None
