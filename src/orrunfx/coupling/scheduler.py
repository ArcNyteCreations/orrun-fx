# SPDX-License-Identifier: GPL-3.0-or-later
"""One clock for every solver.

A frame is split into ``sync_steps`` sync intervals. At the start of each
interval the coupler pushes colliders; each solver then runs its share of its
own substeps; at the end the coupler pulls reaction forces. Solver order is
fixed (the order they were registered) so runs are repeatable.

Solvers with ``substeps = 0`` are driven by time instead (keyframed
colliders): before each interval they get ``advance_to(t)``.
"""

from __future__ import annotations

import math

from .coupler import Coupler

MIN_SYNC_FPS = 24.0  # coupling handovers never happen less often than at 24 fps


class Scheduler:
    def __init__(
        self,
        solvers: dict,
        coupler: Coupler,
        fps: float,
        sync_steps: int | None = None,
        handovers: int = 0,
    ):
        """``handovers``: the fewest sync steps a frame (0: as the solvers' substeps give)."""
        self.solvers = solvers  # insertion-ordered
        self.coupler = coupler
        self.fps = fps
        stepped = [s for s in solvers.values() if s.substeps > 0]
        self.timed = [s for s in solvers.values() if s.substeps == 0]
        if not stepped and not self.timed:
            raise ValueError("no solver to step")
        self.sync_steps = sync_steps or (min(s.substeps for s in stepped) if stepped else 1)
        self.handovers = int(handovers)
        self.stepped = stepped
        for s in stepped:
            if s.substeps % self.sync_steps:
                raise ValueError(
                    f"solver {s.name!r}: substeps ({s.substeps}) must be a multiple of sync_steps ({self.sync_steps})"
                )
        for s in solvers.values():
            tell = getattr(s, "set_splits", None)
            if tell is not None:
                tell(self.frame_splits())
        self.frame = 0
        self.time = 0.0
        self.activity = None

    @property
    def frame_dt(self) -> float:
        return 1.0 / self.fps

    def frame_splits(self) -> int:
        """How many times each frame's sync steps are repeated: 1 at 24 fps and above, more for longer frames.

        Lagged coupling hands forces over once per sync step, so the handover rate must not drop below
        what 24 fps gives (at 1 fps a whole second of lag makes coupled bodies blow up)."""
        return max(1, math.ceil(self.frame_dt * MIN_SYNC_FPS - 1e-9), math.ceil(self.handovers / self.sync_steps))

    def solver_steps(self, s, sync_dt: float) -> int:
        """Substeps of solver ``s`` in one sync step: its own count, or more where its ``max_dt``
        needs shorter steps (fine fluid spacing, tiny rigid boxes). Only that solver pays for it."""
        n = s.substeps // self.sync_steps
        max_dt = getattr(s, "max_dt", None)
        if max_dt:
            n = max(n, math.ceil(sync_dt / max_dt - 1e-9))
        return n

    def step_frame(self) -> None:
        self._run_frame()
        for s in self.solvers.values():  # between frames: solvers put still parts to sleep (docs/SPARSE_SOLVERS.md)
            end = getattr(s, "end_frame", None)
            if end is not None:
                end(self.frame_dt)
        if self.activity is not None:
            self.activity.update(self.frame_dt)

    def _advance_clock(self) -> None:
        syncs = self.sync_steps * self.frame_splits()
        sync_dt = self.frame_dt / syncs
        for _ in range(syncs):  # the same sums as _run_frame, so times match exactly
            self.time += sync_dt
        self.frame += 1

    def _run_frame(self) -> None:
        syncs = self.sync_steps * self.frame_splits()
        sync_dt = self.frame_dt / syncs
        if len(self.stepped) == 1 and not self.timed and not self.coupler.rules and getattr(self.stepped[0], "joins_syncs", False):
            # nobody to hand anything to: the same substeps, all in one call
            s = self.stepped[0]
            n = self.solver_steps(s, sync_dt)
            s.step_many(sync_dt / n, n * syncs)
            s.after_steps()
            self._advance_clock()
            return
        for _ in range(syncs):
            for s in self.timed:
                s.advance_to(self.time)
            self.coupler.time = self.time
            self.coupler.push_colliders()
            for s in self.stepped:
                n = self.solver_steps(s, sync_dt)
                dt = sync_dt / n
                many = getattr(s, "step_many", None)
                if many is not None:  # one submit for all its substeps (the unified solid solver)
                    many(dt, n)
                else:
                    for _ in range(n):
                        s.step(dt)
                if hasattr(s, "after_steps"):
                    s.after_steps()
            self.coupler.pull_forces()
            self.time += sync_dt
        # time-driven solvers end the frame at its end time too, so their results (a character's skin)
        # belong to the same frame as everyone else's when it is read or cached
        for s in self.timed:
            if getattr(s, "frame_end", False):
                s.advance_to(self.time)
        self.frame += 1

    def reset(self) -> None:
        for s in self.solvers.values():
            s.reset()
        self.frame = 0
        self.time = 0.0
