# SPDX-License-Identifier: GPL-3.0-or-later
"""Playblast (anatomical rig A7): play the shot frame by frame and save each frame as a picture.

Each frame the characters are posed by the live flesh process at the crowd tier (the skinned muscle and fat
field with the frame's muscle activations, no sim), so a playblast needs no cook and runs about as fast as
the flesh poses; ``source="cache"`` shows the cooked frames instead, as the viewport has them. The pictures
are what the viewport shows (its camera, shading and overlays), saved as ``<name>_0001.png`` ... in a new
folder under Preferences > File Paths > Renders, with ``playblast.json`` (frames, fps, the speed it ran at).

It steps on the window's event loop (one frame per timer tick), so the window stays live and Esc or a second
Playblast stops it. Effort worked out from the motion (activation "motion") is done first, on a thread. Nothing here touches the scene or undo.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from PySide6.QtCore import QObject, QTimer

from .view_image import view_image

SOURCES = ("pose", "cache")


class Playblast(QObject):
    def __init__(self, window, start: int, end: int, folder: Path, source: str = "pose", stem: str = "playblast"):
        super().__init__(window)
        if source not in SOURCES:
            raise ValueError(f"source must be one of {SOURCES}")
        self.w = window
        self.start, self.end = int(start), int(end)
        self.folder = Path(folder)
        self.source = source
        self.stem = stem
        self.frame = self.start
        self.written: list[str] = []
        self.posed: list[str] = []  # characters posed live (the rest show their cooked frame)
        self.error: str | None = None
        self.done = False
        self._t0 = 0.0
        self.seconds = 0.0
        self._was = (window.slider.value(), dict(getattr(window.viewport, "live_characters", None) or {}))

    def run(self) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        self._t0 = time.perf_counter()
        self._prepare()
        QTimer.singleShot(0, self, self._step)

    def _prepare(self) -> None:
        """Characters whose effort comes from the motion: worked out first on a thread (a whole shot can take
        seconds), so the frames never wait on it on the window's thread."""
        import dataclasses
        import threading

        from ..solvers.character import motion_activation

        eng = self.w.engine
        fps = float(eng.scene.settings.fps)
        need = [dataclasses.replace(c) for c in eng.scene.characters if c.activation == "motion" and c.keys]
        if self.source != "pose" or not need:
            return

        def work():
            for c in need:
                try:
                    motion_activation(c, fps)
                except Exception:  # noqa: BLE001, S112 - that body plays with its keyed muscles only
                    continue

        self._prep = threading.Thread(target=work, name="playblast-effort", daemon=True)
        self._prep.start()

    def cancel(self) -> None:
        if not self.done:
            self.error = self.error or "stopped"
            self._finish()

    @property
    def fps(self) -> float:
        """Frames written per second of wall time."""
        return len(self.written) / self.seconds if self.seconds > 0 else 0.0

    def _step(self) -> None:
        if self.done:
            return
        prep = getattr(self, "_prep", None)
        if prep is not None and prep.is_alive():
            QTimer.singleShot(50, self, self._step)
            return
        w = self.w
        try:
            w.slider.setValue(self.frame)
            if self.source == "pose":
                w.viewport.live_characters = self._posed(self.frame)
            w.viewport.update()
            img = view_image(w.viewport, plain=True)
            path = self.folder / f"{self.stem}_{self.frame:04d}.png"
            if not img.save(str(path)):
                raise OSError(f"could not write {path}")
            self.written.append(path.name)
        except Exception as e:  # noqa: BLE001 - say why and stop; frames written so far stay
            self.error = f"{type(e).__name__}: {e}"
            self._finish()
            return
        self.frame += 1
        if self.frame > self.end:
            self._finish()
        else:
            QTimer.singleShot(0, self, self._step)

    def _posed(self, frame: int) -> dict:
        """Every character posed for ``frame`` by the live flesh process (the skin only; surfels stay cooked)."""
        from ..core.liveflesh import HOLD, shared
        from ..solvers.character import activation_at, live_head, live_outfit, place_points, rig_flesh, root_at, worn_pose
        from .rig_controls import _flesh_device

        eng = self.w.engine
        fps = float(eng.scene.settings.fps)
        t = frame / fps
        proc, device, out = shared(), _flesh_device(), {}
        chars = [c for c in eng.scene.characters if c.name not in getattr(self.w.viewport, "hidden", ())][:HOLD]
        for c in chars:
            euler = worn_pose(c, eng.char_rig_pose(c.name, t)["euler"], t)
            flesh = rig_flesh(c.tier, c.flesh)
            pts, tris, _ms = proc.pose((c.name, c.package, tuple(c.position), flesh, device), euler,
                                       activation_at(c, t, fps, wait=False) or None)
            pts = place_points(pts, c.position, root_at(c, t))
            pts, hair = live_head(c, t, euler, pts)
            out[c.name] = {"mesh": {"points": pts, "triangles": tris}, "surfels": None, "source": "playblast", "hair": hair,
                           "outfit": live_outfit(c, t, euler)}
        self.posed = [c.name for c in chars]
        return out

    def _finish(self) -> None:
        self.done = True
        self.seconds = time.perf_counter() - self._t0
        info = {"frames": [self.start, self.frame - 1 if self.frame > self.start else self.start],
                "written": len(self.written), "fps_scene": float(self.w.engine.scene.settings.fps),
                "fps_ran": round(self.fps, 2), "source": self.source, "posed": self.posed, "error": self.error}
        try:
            from ..scene.scene import atomic_write_text

            atomic_write_text(self.folder / "playblast.json", json.dumps(info, indent=2))
        except OSError:
            pass
        frame, live = self._was
        if self.source == "pose":
            self.w.viewport.live_characters = live
        self.w.slider.setValue(frame)
        self.w.viewport.update()
        self.w.playblast_done(self)


def new_folder(root: Path, stem: str) -> Path:
    """``<root>/<stem>_playblast_<date-time>`` (a second one in the same second gets a number)."""
    base = Path(root) / f"{stem}_playblast_{time.strftime('%Y%m%d-%H%M%S')}"
    path, n = base, 2
    while path.exists():
        path, n = base.with_name(f"{base.name}_{n}"), n + 1
    return path


__all__ = ["SOURCES", "Playblast", "new_folder"]
