# SPDX-License-Identifier: GPL-3.0-or-later
"""Snaps, clasps and press studs (``scene.Snap``): when each one shuts and opens, and how it pulls its halves together.

``SnapSet`` only keeps the clock and the state. The cloth solver tells it how far apart the halves are and asks what each
snap's spring should be now: its rest length and its stiffness."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

SNAP_GAP = 0.001  # m: how far apart a shut snap holds its two points at least
SNAP_SPEED = 0.5  # m/s: how fast a shutting snap draws them together
_SAME = 1.0e-9  # s: two times closer than this are the same moment


@dataclass
class SnapSet:
    snaps: list  # scene.Snap
    touch: float = SNAP_GAP  # m: how far apart a shut snap holds its halves (cloth lying on cloth: its thickness)
    shut: dict[str, tuple[float, np.ndarray]] = field(default_factory=dict)  # snap -> (when it engaged, from half a to half b then)
    missed: set[str] = field(default_factory=set)  # had to open before it ever shut
    last: dict[str, np.ndarray] = field(default_factory=dict)  # from half a to half b at the last look

    def __post_init__(self) -> None:
        for sn in self.snaps:
            if sn.distance <= 0 or sn.stiffness <= 0:
                raise ValueError(f"snap {sn.name!r}: distance and stiffness must be positive")

    def reset(self) -> None:
        self.shut, self.missed, self.last = {}, set(), {}

    def saved(self) -> tuple:
        return dict(self.shut), set(self.missed), dict(self.last)

    def restore(self, saved: tuple) -> None:
        shut, missed, last = saved
        self.shut, self.missed, self.last = dict(shut), set(missed), dict(last)

    def look(self, t: float, apart: np.ndarray) -> None:
        """At time ``t`` the halves lie ``apart`` (one vector a snap, from half a to half b): note the snaps that shut now."""
        for sn, r1 in zip(self.snaps, np.asarray(apart, float), strict=True):
            r0, self.last[sn.name] = self.last.get(sn.name, r1), r1.copy()
            if sn.name in self.shut or sn.name in self.missed:
                continue
            if sn.release_time is not None and t >= sn.release_time - _SAME:
                self.missed.add(sn.name)
                continue
            if sn.engage_time is not None:
                if t >= sn.engage_time - _SAME:
                    self.shut[sn.name] = (float(sn.engage_time), r1.copy())
                continue
            # the nearest they came since the last look: they may pass each other between two
            step = r1 - r0
            k = float(np.clip(-(r0 @ step) / max(float(step @ step), 1e-30), 0.0, 1.0))
            if np.linalg.norm(r0 + k * step) <= sn.distance:
                self.shut[sn.name] = (t, r1.copy())

    def holds(self, sn, t: float) -> bool:
        return sn.name in self.shut and (sn.release_time is None or t < sn.release_time - _SAME)

    def gap(self, sn, t: float) -> float:
        """How far apart the snap wants its halves at ``t`` [m]: it closes at a steady pace from where it engaged."""
        when, apart = self.shut[sn.name]
        return max(self.touch, float(np.linalg.norm(apart)) - SNAP_SPEED * max(0.0, t - when))

    def springs(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        """Rest length [m] and stiffness [N/m] of every snap at ``t``; an open one pulls with nothing."""
        on = [self.holds(sn, t) for sn in self.snaps]
        return (np.array([self.gap(sn, t) if h else 0.0 for sn, h in zip(self.snaps, on, strict=True)], np.float32),
                np.array([sn.stiffness if h else 0.0 for sn, h in zip(self.snaps, on, strict=True)], np.float32))

    def busy(self, t: float, dt: float) -> bool:
        """Whether a snap may shut, close further or open in the ``dt`` after ``t``, so the solver must look often."""
        for sn in self.snaps:
            if sn.release_time is not None and t - _SAME <= sn.release_time < t + dt:
                return True
            if sn.name in self.missed:
                continue
            if sn.name in self.shut:
                if self.holds(sn, t) and self.gap(sn, t) > self.touch:
                    return True
            elif sn.engage_time is None or sn.engage_time < t + dt:
                return True
        return False

    def state(self, name: str, t: float, gap: float) -> dict:
        """Whether a snap is shut, when it engaged (None: not yet), and how far apart its halves are."""
        sn = next(x for x in self.snaps if x.name == name)
        event = self.shut.get(name)
        return {"engaged": self.holds(sn, t), "engaged_at": None if event is None else event[0],
                "released": event is not None and not self.holds(sn, t), "gap": gap}
