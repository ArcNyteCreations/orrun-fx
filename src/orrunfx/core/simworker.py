# SPDX-License-Identifier: GPL-3.0-or-later
"""Bake worker: runs a simulation in its own process, so a solver crash or running out of memory can never
take the app (and the artist's open scene) down with it.

    python -m orrunfx.core.simworker --scene S.json --cache C.orc --end N [--rss-limit B] [--reserve B] [--gas-dir D]

It builds the scene, carries on from the last checkpoint in the frame cache when there is one, and steps to
frame N, writing every frame (and a checkpoint at most every CHECKPOINT_SECONDS) to the crash-safe cache.
With ``--gas-dir`` it also writes each frame's smoke and fire as ``gas_####.vdb`` there (the frame cache holds
no gas): File > Export > Smoke and Fire Sequence copies them, so the app never steps its own sim to export.
It prints one JSON object per line on stdout:

    {"frame": f, "end": N}                       after each frame
    {"done": f}                                  reached the end (exit 0)
    {"stopped": reason, "frame": f}              the memory guard stopped it after a checkpoint (exit 3)
    {"error": message, "frame": f}               the sim refused or failed (exit 2)

A hard crash (exit by a signal, an access violation) prints nothing more: the cache keeps every committed
frame and checkpoint, and the next bake carries on from there (Engine.bake).
"""

from __future__ import annotations

import argparse
import json
import os
import sys

EXIT_DONE, EXIT_ERROR, EXIT_STOPPED = 0, 2, 3


def _say(**msg) -> None:
    sys.stdout.write(json.dumps(msg) + "\n")
    sys.stdout.flush()


def run(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="orrunfx-simworker")
    p.add_argument("--scene", required=True)
    p.add_argument("--cache", required=True)
    p.add_argument("--end", type=int, required=True)
    p.add_argument("--rss-limit", type=int, default=None)
    p.add_argument("--reserve", type=int, default=None)
    p.add_argument("--checkpoint-seconds", type=float, default=None)
    p.add_argument("--gas-dir", default=None)
    a = p.parse_args(argv)

    from . import commands as C
    from .cache import CacheRecorder
    from .memguard import MemoryGuard
    from ..scene.scene import Scene

    every = a.checkpoint_seconds if a.checkpoint_seconds is not None else os.environ.get("ORRUNFX_CHECKPOINT_SECONDS")
    if every is not None:
        C.CHECKPOINT_SECONDS = float(every)
    crash_at = int(os.environ.get("ORRUNFX_TEST_CRASH_AT", "-1"))  # tests: die hard at this frame

    frame = 0
    try:
        e = C.Engine(Scene.load(a.scene))
        e.preview = False  # a bake is a cache: never the preview-only NeDO cloth backend (also the default)
        e.recorder = CacheRecorder(a.cache, resume=True)
        e._resume_recording = True  # keep the frames already baked, carry on from the last checkpoint
        e.build()
        frame = e.sim.frame
        guard = MemoryGuard(reserve=a.reserve, rss_limit=a.rss_limit, device=e.sim.device)
        while e.sim.frame < a.end:
            e.step(1)
            frame = e.sim.frame
            gas = e.sim.solvers.get("gas") if a.gas_dir else None
            if gas is not None:
                try:
                    gas.write_vdb(os.path.join(a.gas_dir, f"gas_{frame:04d}.vdb"))  # atomic: never half a file
                except OSError as ex:  # disk full: stop like the memory guard, so baking again carries on
                    e.recorder.record(e.sim, checkpoint=True)
                    e.recorder.close()
                    _say(stopped=f"could not write smoke frame {frame} ({ex.strerror or ex})", frame=frame)
                    return EXIT_STOPPED
            if frame == crash_at:
                os.abort()  # like a segfault in a solver: no cleanup runs
            _say(frame=frame, end=a.end)
            reason = guard.check()
            if reason is not None and frame < a.end:
                e.recorder.record(e.sim, checkpoint=True)  # the next bake carries on from here
                e.recorder.close()
                _say(stopped=reason, frame=frame)
                return EXIT_STOPPED
        if e.recorder.error:
            _say(error=e.recorder.error, frame=frame)
            return EXIT_ERROR
        e.recorder.record(e.sim, checkpoint=True)  # so a longer bake later carries on from the end
        e.recorder.close()
        _say(done=frame)
        return EXIT_DONE
    except Exception as ex:  # noqa: BLE001 - reported to the app, which stays up
        _say(error=f"{type(ex).__name__}: {ex}", frame=frame)
        return EXIT_ERROR


if __name__ == "__main__":
    sys.exit(run())
