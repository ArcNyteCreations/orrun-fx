# SPDX-License-Identifier: GPL-3.0-or-later
"""Runs the engine on a background thread so the UI never waits on a cook.

The UI sends commands as queued signals; the worker answers with frame
snapshots (plain numpy arrays) that the viewport draws.
"""

from __future__ import annotations

import os
import tempfile
import time
from pathlib import Path

from PySide6.QtCore import QObject, Signal, Slot

from ..cloth.commands import PATTERN_COMMANDS
from ..core import progress
from ..core.commands import Engine
from ..core.livesim import SimCrashed, SimError, SimProcess
from ..core.validate import MAX_STEP_FRAMES
from .snapshot import Snapshot, snapshot  # noqa: F401 - Snapshot is imported from here by the app and tests


REPORTS = ("bake",)  # commands whose progress the window shows (progress.report from the engine)


# edits after which an unsimulated scene is drawn again, so the 3D view shows the change at once
PREVIEW_AFTER = {"new_scene", "load_scene", "create_object", "delete_object", "set_param", "undo", "redo",
                 "translate_object", *PATTERN_COMMANDS}
# commands that change what the current frame shows without a rebuild: send that frame at once
LIVE = {"set_character_sliders": lambda a: a.get("final") is False}


class SimWorker(QObject):
    frameReady = Signal(object)  # Snapshot
    previewReady = Signal(object)  # Snapshot of an unsimulated scene after an edit (what will start)
    commandDone = Signal(str, object)  # command name, result
    failed = Signal(str)
    agentDone = Signal(str, object, str)  # command name, result, error ("" when it worked)
    agentProgress = Signal(int, int, str)  # done, total, message of the agent's running command
    # the sim process died at frame (first) and play carries on from frame (second, -1 when it could not
    # restart); the third is a file with the process's last log lines. The app itself is fine.
    simCrashed = Signal(int, int, str)
    progressed = Signal(str, int, int, str)  # the artist's long command (bake): name, done, total, message

    def __init__(self, engine: Engine, sim_process: bool | None = None):
        super().__init__()
        self.engine = engine
        # Play the sim in its own process (core/livesim.py), so a solver crash never closes the app.
        # Off unless asked for (ORRUNFX_SIM_PROCESS=1) until the Stage side of it lands.
        self.sim_process = os.environ.get("ORRUNFX_SIM_PROCESS") == "1" if sim_process is None else sim_process
        self.live: SimProcess | None = None
        self._live_scene: dict | None = None
        self._live_dir: Path | None = None
        # Steps sent with a cook id at or below this are abandoned between frames.
        # Written from the UI thread; a plain int write is atomic in CPython.
        self.cancelled_through = 0

    def cancel_through(self, cook_id: int) -> None:
        """Stop every cook with an id up to cook_id after its current frame (thread-safe)."""
        self.cancelled_through = max(self.cancelled_through, cook_id)

    @Slot(str, dict)
    def run_command(self, name: str, args: dict) -> None:
        try:
            result = self._run(name, args)
        except Exception as e:  # report to the UI instead of killing the thread
            self.failed.emit(f"{name}: {e}")
            return
        self.commandDone.emit(name, result)

    @Slot(str, object, object)
    def run_agent(self, name: str, args: dict, reply) -> None:
        """An agent's command, run in turn with the artist's (one queue, one engine, one undo history).

        ``reply`` (a concurrent Future) gets the result or the error, so the agent's tool call returns
        only once the change is in the scene; the UI hears about it the same way as for its own commands.
        """
        self.engine.actor = "Agent"
        self.agent_progress = {"command": name, "done": 0, "total": 0, "message": ""}
        try:
            with progress.reporting(self._agent_report):
                result = self._run(name, args)
        except Exception as e:
            self.agentDone.emit(name, None, f"{name}: {e}")
            reply.set_exception(e)
            return
        finally:
            self.engine.actor = ""
            self.agent_progress = None
        self.agentDone.emit(name, result, "")
        reply.set_result(result)

    agent_progress: dict | None = None  # read by the live link's server thread (GET /progress)

    def _agent_report(self, done: int, total: int, message: str) -> None:
        self.agent_progress = {**(self.agent_progress or {}), "done": done, "total": total, "message": message}
        self.agentProgress.emit(done, total, message)

    # -- the sim in its own process ----------------------------------------------------------------------
    def _live(self) -> SimProcess:
        """The sim process for the scene as it is now: any edit since it started restarts it from frame 0."""
        scene = self.engine.scene.to_dict()
        if self.live is not None and self.live.alive and scene == self._live_scene:
            return self.live
        self.shutdown()
        if self._live_dir is None:
            self._live_dir = Path(tempfile.mkdtemp(prefix="orrunfx-play-"))
        cache = self._live_dir / "play.orc"
        cache.unlink(missing_ok=True)  # another scene's frames must not be carried on
        self.live = SimProcess(self.engine.scene, cache=cache)
        self._live_scene = scene
        return self.live

    def shutdown(self) -> None:
        """Stop the sim process (on quit, and before a new one starts)."""
        if self.live is not None:
            self.live.close()
            self.live = None

    def _crashed(self, crash: SimCrashed) -> dict:
        log = (self._live_dir or Path(tempfile.gettempdir())) / "sim-crash.log"
        try:
            log.write_text(crash.log, encoding="utf-8")
        except OSError:
            pass
        try:
            snap = self.live.restart()  # carries on from the frame cache's last checkpoint
            resumed = snap.frame
            self.frameReady.emit(snap)
        except (SimCrashed, SimError):
            self.live = None
            resumed = -1
        self.simCrashed.emit(crash.frame, resumed, str(log))
        return {"crashed": True, "frame": crash.frame, "resumed_from": resumed, "log": str(log)}

    def _run_live(self, name: str, args: dict):
        try:
            live = self._live()
            if name == "build":
                self.frameReady.emit(live.snapshot)
                return live.call("get_scene_stats")
            if name == "reset":
                self.frameReady.emit(live.reset())
                return live.call("get_scene_stats")
            cook, frames = args.get("cook", 0), args.get("frames", 1)
            if not isinstance(frames, int) or isinstance(frames, bool) or frames < 1 or frames > MAX_STEP_FRAMES:
                return self.engine.step(frames)  # the engine explains what it takes
            tell = progress.current()
            for k in range(frames):
                if cook and cook <= self.cancelled_through:
                    return {"cancelled": True, **live.call("get_scene_stats")}
                live.step(1, on_frame=self.frameReady.emit)
                if live.stopped:
                    return {"stopped": live.stopped, **live.call("get_scene_stats")}
                if tell is not None:
                    tell(k + 1, frames, f"frame {live.frame}")
            return live.call("get_scene_stats")
        except SimCrashed as crash:
            return self._crashed(crash)
        except SimError as e:
            raise RuntimeError(str(e)) from None

    def _run(self, name: str, args: dict):
        if self.sim_process and name in ("step", "build", "reset"):
            return self._run_live(name, args)
        if name == "step":
            # one snapshot per frame, so every frame is cached for scrubbing (and the viewport moves live)
            cook, frames = args.get("cook", 0), args.get("frames", 1)
            if not isinstance(frames, int) or isinstance(frames, bool) or frames < 1 or frames > MAX_STEP_FRAMES:
                return self.engine.step(frames)  # the engine explains what it takes
            result = None
            tell = progress.current()
            for k in range(frames):
                if cook and cook <= self.cancelled_through:
                    return {"cancelled": True, **self.engine.get_scene_stats()}
                t0 = time.perf_counter()
                with progress.reporting(None):  # report the whole call, not each one-frame step
                    result = self.engine.step(1)
                self.frameReady.emit(snapshot(self.engine, (time.perf_counter() - t0) * 1000.0))
                if tell is not None:
                    tell(k + 1, frames, f"frame {self.engine.sim.frame}")
            return result
        # frames a command steps on its own (contact_sheet) play in the viewport like a cook
        self.engine.frame_hook = lambda: self.frameReady.emit(snapshot(self.engine))
        report = None
        if name in REPORTS and progress.current() is None:  # the artist's long command says how far it is
            report = progress.reporting(lambda d, t, m: self.progressed.emit(name, d, t, m))
        try:
            if report is not None:
                with report:
                    result = getattr(self.engine, name)(**args)
            else:
                result = getattr(self.engine, name)(**args)
        finally:
            self.engine.frame_hook = None
        if self.engine.sim is not None and (name in ("build", "reset") or LIVE.get(name, lambda a: False)(args)):
            self.frameReady.emit(snapshot(self.engine))
        elif self.engine.sim is None and name in PREVIEW_AFTER:
            self.previewReady.emit(snapshot(self.engine))
        return result
