# SPDX-License-Identifier: GPL-3.0-or-later
"""What the view needs worked out before it can draw, worked out off the window's thread (docs/plans/app-freezes.md).

The window thread only draws finished things. A frame's own ones (its water and sand packed for the card, the pieces of
what can break) are made by ``prepare`` on the thread the frame comes from. What takes long and belongs to no frame (a
person's skin colours) is asked of ``Ready``: it hands back what there is, starts the work if need be, and has the view
drawn again when that is done.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

from PySide6.QtCore import QObject

from .geo_jobs import GeoJobs

log = logging.getLogger(__name__)


def prepare(scene, snap):
    """``snap`` with what the view would otherwise work out while it draws. Called on the thread that made the frame."""
    from ..destruction import cuts

    lives(snap)
    try:
        cuts.tree_of(scene)
    except (ValueError, KeyError):  # (the build says so)
        pass
    return snap


def lives(snap) -> dict:
    """{body: LiveField} of a frame's sand, snow, mud and water, kept with the frame."""
    from .field_store import LiveField, NoSurface, TooBig, pack

    if getattr(snap, "lives", None) is None:
        made = {}
        for name, store in {**(snap.mpm_surfaces or {}), **(snap.liquid_surfaces or {})}.items():
            try:
                made[name] = LiveField(name, None, store, pack(store), True)
            except (NoSurface, TooBig):
                continue
        snap.lives = made
    return snap.lives


class Ready:
    """Values that are slow to make, by name and by what they are made from (``key``)."""

    def __init__(self, parent: QObject | None, changed: Callable[[], object], sync: bool | None = None):
        self.jobs = GeoJobs(sync, parent)
        self.changed = changed
        self._have: dict[str, tuple[Any, Any]] = {}  # name -> (key, value)
        self._asked: dict[str, Any] = {}
        self.failed: dict[str, str] = {}  # name -> why its last value can't be made

    def get(self, name: str, key, make: Callable[[], Any], now: bool = False):
        """The value for ``key``. While that is being made: the one before, or None; None too when it can't be made. ``now``: made
        here if it isn't yet."""
        got = self._have.get(name)
        if got is not None and got[0] == key:
            return got[1]

        def work():
            try:
                value = make()
                self.failed.pop(name, None)
                return value
            except Exception as e:  # a view never fails for one thing in it
                self.failed[name] = str(e) or type(e).__name__
                log.warning("not drawn: %s", name, exc_info=True)
                return None

        if now or self.jobs.sync:
            value = work()
            self._have[name] = (key, value)
            return value
        if name not in self._asked:  # one at a time: what is asked for when this is done comes next
            self._asked[name] = key

            def done(value) -> None:
                self._asked.pop(name, None)
                self._have[name] = (key, value)
                self.changed()

            self.jobs.submit("ready:" + name, work, done)
        return got[1] if got is not None else None

    def keep(self, names) -> None:
        """Forget all but ``names``."""
        for name in [n for n in self._have if n not in names]:
            del self._have[name]
            self.failed.pop(name, None)

    def close(self) -> None:
        self.jobs.close()
