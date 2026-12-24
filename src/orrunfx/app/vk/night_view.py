# SPDX-License-Identifier: GPL-3.0-or-later
"""The night sky (stars, milky way, moons) in Lit: the final renderer's sky, drawn over the world's.

The stars' cells and the moons' faces take a second or more to make the first time, so a thread makes them; until they
are ready Lit shows the sky it had. What a drag changes (where a moon is, its phase, its colour) is a few rows, sent
with every frame."""

from __future__ import annotations

import logging
import threading

import numpy as np

HEAVY = ("g_night_star", "g_night_cell", "g_night_map")


class NightPass:
    def __init__(self, raster):
        self.R = raster
        self.wait = False  # make the sky in the frame that asks for it (pictures and tests)
        self._bufs: dict | None = None
        self._made: tuple | None = None  # (arrays, the night they are for), as the buffers hold them
        self._next: tuple | None = None  # the same, just made by the thread
        self._thread: threading.Thread | None = None
        self._failed: tuple | None = None  # the key of a night that could not be made: not tried again

    def _make(self, night: dict) -> None:
        from .rendered import night_sky

        try:
            self._next = (night_sky().heavy(night), night)
        except Exception as e:  # noqa: BLE001 - the view goes on with the sky it has
            logging.getLogger(__name__).warning("Lit: the night sky could not be made: %s", e)
            self._failed = night_sky().heavy_key(night)

    def draw(self, look, inv_view_proj, px: float, time: float, view=None) -> None:
        """Add ``look``'s night to the target being drawn (over the sky, under everything else)."""
        from ...look.lighting import render_night
        from .raster import State
        from .rendered import night_sky

        night = render_night(look)
        if night is None:
            return
        sky = night_sky()
        want = sky.heavy_key(night)
        if self._next is not None:
            self._upload(*self._next)
            self._next = None
        if self._made is None or sky.heavy_key(self._made[1]) != want:
            wait = self.wait or bool(getattr(view, "_picture", False))  # a picture asked for has its sky
            if wait:
                self._make(night)
                if self._next is not None:
                    self._upload(*self._next)
                    self._next = None
            elif want != self._failed and (self._thread is None or not self._thread.is_alive()):
                self._thread = threading.Thread(target=self._make, args=(night,), name="night-sky", daemon=True)
                self._thread.start()
            if not wait and view is not None and want != self._failed:
                from PySide6.QtCore import QTimer

                QTimer.singleShot(150, view, view.update)  # look again when it may be ready
        if self._made is None or self._bufs is None:
            return
        # a sky whose surfaces are still being made keeps the old ones: rows() must match what the buffers hold
        shown = night if sky.heavy_key(self._made[1]) == want else self._made[1]
        spy = self.R.spy
        rows = self.R.buffer(sky.rows({**shown, "time": time}), cols=4)
        block = {"inv_view_proj": spy.float4x4(np.asarray(inv_view_proj, np.float32)), "px": float(px)}
        self.R.fullscreen("night", State(blend="add", depth_test=False, depth_write=False, normals=False),
                          {"N": {**block, "sky": {"rows": rows, **self._bufs}}})

    def _upload(self, arrays: dict, night: dict) -> None:
        old = self._made[0] if self._made else {}
        make = {"g_night_star": lambda a: self.R.static_buffer(a, cols=4),
                "g_night_cell": lambda a: self.R.static_buffer(a, np.int32),
                "g_night_map": lambda a: self.R.static_buffer(a, np.uint32)}
        names = dict(zip(HEAVY, ("star", "cell", "map"), strict=True))
        kept = self._bufs or {}
        self._bufs = {names[k]: kept[names[k]] if old.get(k) is arrays[k] else make[k](arrays[k]) for k in HEAVY}
        self._made = (arrays, night)
