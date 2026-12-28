# SPDX-License-Identifier: GPL-3.0-or-later
"""Runs the engine on a background thread so the UI never waits on a cook.

The UI sends commands as queued signals; the worker answers with frame
snapshots (plain numpy arrays) that the viewport draws.
"""

from __future__ import annotations

import logging
import os
import tempfile
import time
from pathlib import Path

from PySide6.QtCore import QObject, Signal, Slot

from ..cloth.commands import PATTERN_COMMANDS
from ..core import progress, simcache
from ..core.commands import BAKE_LOG, Engine, _same_scene
from ..core.livesim import SimCrashed, SimError, SimProcess
from ..core.validate import MAX_STEP_FRAMES
from .ready import prepare
from .snapshot import Snapshot, snapshot  # noqa: F401 - Snapshot is imported from here by the app and tests

log = logging.getLogger(__name__)

REPORTS = ("bake", "flesh_setup", "flesh_test", "fit_outfit", "terrain_start")  # commands whose progress the window shows (progress.report from the engine)


STOPPED = "Stopped. Nothing was changed"  # how the message of a command ends that the artist stopped

# edits after which an unsimulated scene is drawn again, so the 3D view shows the change at once
PREVIEW_AFTER = {"new_scene", "load_scene", "create_object", "delete_object", "set_param", "undo", "redo",
                 "translate_object", "dress", "fit_outfit", "take_off_outfit", "load_outfit", *PATTERN_COMMANDS}
# commands that change what the current frame shows without a rebuild: send that frame at once
LIVE = {"set_character_sliders": lambda a: a.get("final") is False}
# commands that read or write the engine's frame cache: with sims in their own process, the play process hands
# a cache it carried on (after a bake or a recovery) back to the engine before one of these runs
RECORDER_COMMANDS = {"bake", "export_cache", "export_baked_gas", "start_recording", "run", "fit_outfit"}  # (a fitting runs its own simulation)


def nothing_to_play(message: str) -> bool:
    """Whether a command failed only because the scene has shapes alone, which don't move: nothing went wrong. (The sim's own
    process puts the error's kind before its words.)"""
    return message.startswith("build: ") and message.endswith("scene is empty")


def sim_process_default() -> bool:
    """Sims play in their own process unless ORRUNFX_SIM_PROCESS is 0/off/false (B15)."""
    return os.environ.get("ORRUNFX_SIM_PROCESS", "1").strip().lower() not in ("0", "off", "false", "no")


def crash_log_path() -> Path:
    """Where a crashed sim process's last output is kept: the app's log folder, one file per crash, so it is
    still there after the app restarts."""
    from .errors import log_dir

    return log_dir() / time.strftime("sim-crash-%Y%m%d-%H%M%S.log")


class SimWorker(QObject):
    frameReady = Signal(object)  # Snapshot
    previewReady = Signal(object)  # Snapshot of an unsimulated scene after an edit (what will start)
    commandDone = Signal(str, object)  # command name, result
    failed = Signal(str)
    agentDone = Signal(str, object, str)  # command name, result, error ("" when it worked)
    agentOpened = Signal(str)  # an agent opened another scene (its file, "" without one): comes before agentDone
    agentProgress = Signal(int, int, str)  # done, total, message of the agent's running command
    # the sim process died at frame (first) and play carries on from frame (second, -1 when it could not
    # restart); the third is a file with the process's last log lines. The app itself is fine.
    simCrashed = Signal(int, int, str)
    progressed = Signal(str, int, int, str)  # the artist's long command (REPORTS): name, done, total, message
    began = Signal(str, object)  # the worker takes up a command of the artist's: name, arguments
    at = Signal(str, int, int, str, object)  # how far it is: name, done, total, message, step (progress.where)
    bodyShaped = Signal(str, object, object)  # an import's body has its skeleton: name, points, triangles

    def __init__(self, engine: Engine, sim_process: bool | None = None):
        super().__init__()
        self.engine = engine
        # Play the sim in its own process (core/livesim.py), so a solver crash never closes the app.
        # On by default; ORRUNFX_SIM_PROCESS=0 plays it in this process (as before 0.1).
        self.sim_process = sim_process_default() if sim_process is None else sim_process
        self.live: SimProcess | None = None
        self._live_scene: tuple | None = None  # (scene, engine.changes) the play process was built from
        self._live_dir: Path | None = None
        self._borrowed: Path | None = None  # the engine's frame cache the play process carries on, if any
        self._restored = None  # the engine's recorder when it is a bake brought back with its scene (_after_open)
        engine.before_open, engine.after_open = self._before_open, self._after_open
        self._play_scene: dict | None = None  # the scene the frames in play.orc were cooked from
        # the last frame the last load kept of play.orc's run (an edit's resume), None when it started over or
        # carried on another file: the app puts its frames before the resume back only when this is set
        self.kept_play: int | None = None
        if self.sim_process:
            engine.sim_elsewhere = lambda: self.sim_frame  # drag and pinch act at the play process's frame
        # Steps sent with a cook id at or below this are abandoned between frames.
        # Written from the UI thread; a plain int write is atomic in CPython.
        self.cancelled_through = 0
        self.unwanted = ""  # a long command (REPORTS) the window wants stopped
        # The newest build the window asked for (its ``ask`` number). An older one still in the queue is of a scene
        # that has been edited since: it is passed over, so quick edits cost one build and not one each.
        self.newest_build = 0
        self._people: set[str] = set()  # the scene's people whose files were read (_read_people)
        self._passed_over = False  # a build was, so the window has put its frames away: the next one loads again

    @property
    def sim_frame(self) -> int:
        """The frame the simulation is at, wherever it runs (safe from the UI thread: a plain int read).
        In process mode the app's engine never builds the sim, so never read ``engine.sim`` for this."""
        if self.sim_process:
            live = self.live
            return live.frame if live is not None else 0
        sim = self.engine.sim
        return sim.frame if sim is not None else 0

    def stop_command(self, name: str) -> None:
        """Stop the command under way if it is this one, where it can be stopped (thread-safe)."""
        self.unwanted = name

    def cancel_through(self, cook_id: int) -> None:
        """Stop every cook with an id up to cook_id after its current frame (thread-safe)."""
        self.cancelled_through = max(self.cancelled_through, cook_id)

    @Slot(str, dict)
    def run_command(self, name: str, args: dict) -> None:
        self.unwanted = ""
        self.began.emit(name, args)
        try:
            result = self._run(name, args)
        except progress.Stopped:
            self.failed.emit(f"{name}: {STOPPED}")
            return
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
        opened = self.engine.opened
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
        if self.engine.opened != opened:
            self.agentOpened.emit(str(self.engine.scene_path or ""))
        self.agentDone.emit(name, result, "")
        reply.set_result(result)

    agent_progress: dict | None = None  # read by the live link's server thread (GET /progress)

    def _agent_report(self, done: int, total: int, message: str) -> None:
        self.agent_progress = {**(self.agent_progress or {}), "done": done, "total": total, "message": message}
        self.agentProgress.emit(done, total, message)

    # -- the sim in its own process ----------------------------------------------------------------------
    def _live(self) -> SimProcess:
        """The sim process for the scene as it is now: any edit since it was loaded loads the new scene into the
        same process, from frame 0 (a new process only after a crash, or when none is running)."""
        # the scene object and its count of finished edits, not a deep compare of the whole scene every step (B17)
        key = (self.engine.scene, self.engine.changes)
        if self.live is not None and self.live.alive and self._live_scene is not None and key[1] == self._live_scene[1]:
            if key[0] is self._live_scene[0]:
                return self.live
            if self.engine.scene.to_dict() == self.live.scene_dict:  # a refused edit rolled back to a copy
                self._live_scene = key
                return self.live
        elif self.live is not None and self.live.alive and self._live_scene is not None and not self._passed_over \
                and _sans_render(self.engine.scene.to_dict()) == _sans_render(self.live.scene_dict or {}):
            self._live_scene = key  # only render settings changed: the sim and its frames stay
            return self.live
        self._live_scene = None
        self._passed_over = False
        if self.live is not None and self.live.alive and self.live.stopped:
            self.live.close()  # the memory guard stopped play: the next scene gets a fresh process
            self.live = None
        if self.live is not None and self.live.alive:
            try:
                self.live.unload()  # last checkpoint into a borrowed cache; the file is closed
            except (SimCrashed, SimError):
                self.live.kill()
                self.live = None
        elif self.live is not None:
            self.live.kill()
            self.live = None
        self._give_back()
        rec = self.engine.recorder
        baked = getattr(rec, "path", None) if rec is not None else None
        # (one brought back with its scene stays put instead: an opened scene plays from frame 0, beside its bake)
        if (rec is not None and baked is not None and self.engine._resume_recording and rec is not self._restored
                and _same_scene(Path(baked).with_suffix(".scene.json"), self.engine.scene)):
            # a baked (or recovered) cache of this scene: play carries on from its last checkpoint, as it does
            # in the app's own process; the engine gets the file back in shutdown()
            rec.close()
            cache = self._borrowed = Path(baked)
            self.engine.recorder = None
            kept = None
        else:
            if self._live_dir is None:
                self._live_dir = Path(tempfile.mkdtemp(prefix="orrunfx-play-"))
            cache = self._live_dir / "play.orc"
            # an edit keeps the frames before the first one it changes: the file is cut after the newest checkpoint
            # before it and play carries on from there; another scene's frames are never carried on (core/simcache.py)
            kept = simcache.prepare_resume(cache, self._play_scene, self.engine.scene, self.engine.scene.settings.fps)
        self.kept_play = None
        try:
            if self.live is not None:
                self.live.load(self.engine.scene, cache=cache)
            else:
                self.live = SimProcess(self.engine.scene, cache=cache)
        except SimCrashed:
            if self.live is not None:
                self.live.kill()
            self.live = None
            self._give_back()
            raise
        except BaseException:
            if self.live is not None and self.live.alive:
                try:
                    self.live.unload()  # a refused scene may have opened a borrowed cache
                except (SimCrashed, SimError):
                    self.live.kill()
                    self.live = None
            self._give_back()
            raise
        self._live_scene = key
        self._play_scene = self.live.scene_dict if self._borrowed is None else None
        self.kept_play = kept if self._borrowed is None else None
        return self.live

    def shutdown(self) -> None:
        """Stop the sim process (on quit, and before a new one starts)."""
        if self.live is not None:
            self.live.close()
            self.live = None
        self._give_back()

    def _give_back(self) -> None:
        """The frame cache the play process borrowed goes back to the engine (export_cache, bake, recording)."""
        path, self._borrowed = self._borrowed, None
        if path is None or self.engine.recorder is not None or not path.exists():
            return
        from ..core.cache import CacheRecorder

        try:
            self.engine.recorder = CacheRecorder(path, resume=True)
            self.engine._resume_recording = True
        except (OSError, ValueError):
            self.engine.recorder = None

    def _crashed(self, crash: SimCrashed) -> dict:
        log = crash_log_path()
        try:
            log.parent.mkdir(parents=True, exist_ok=True)
            log.write_text(f"The simulation process stopped at frame {crash.frame} (exit code {crash.exit_code}).\n"
                           f"Its last output:\n\n{crash.log}", encoding="utf-8")
        except OSError:
            log = Path(tempfile.gettempdir()) / log.name
            try:
                log.write_text(crash.log, encoding="utf-8")
            except OSError:
                pass
        try:
            if self.live is None:  # it died while loading the scene: nothing to carry on from
                raise SimError("no process")
            snap = self.live.restart()  # carries on from the frame cache's last checkpoint
            resumed = snap.frame
            self._show(snap)
        except (SimCrashed, SimError):
            self.live = None
            self._give_back()
            resumed = -1
        self.simCrashed.emit(crash.frame, resumed, str(log))
        return {"crashed": True, "frame": crash.frame, "resumed_from": resumed, "log": str(log)}

    # -- a saved scene's bake, put away when the scene is left and brought back when it is opened (recovery.py) ------
    def _before_open(self) -> None:
        from .recovery import keep_frames

        if self._borrowed is not None:
            self.shutdown()  # the cache's frames and last checkpoint go back to the engine first
        keep_frames(self.engine, self.engine.autosave_path, self.engine.scene_path)

    def _after_open(self) -> dict:
        from .recovery import restore_frames

        e = self.engine
        got = restore_frames(e, e.autosave_path, e.scene_path)
        self._restored = e.recorder if got else None
        e._resume_recording = bool(got)  # a sim built in this process carries the bake on: a fresh start empties it
        return got

    def _run_live(self, name: str, args: dict):
        try:
            live = self._live()
            if name == "build":
                self._show(live.snapshot)
                return live.call("get_scene_stats")
            if name == "reset":
                if self._borrowed is not None:  # the play process holds the baked frames: it has no log of its own
                    BAKE_LOG.info("reset cleared the frames in %s", self._borrowed)
                self._show(live.reset())
                return live.call("get_scene_stats")
            cook, frames = args.get("cook", 0), args.get("frames", 1)
            if not isinstance(frames, int) or isinstance(frames, bool) or frames < 1 or frames > MAX_STEP_FRAMES:
                return self.engine.step(frames)  # the engine explains what it takes
            tell = progress.current()
            for k in range(frames):
                if cook and cook <= self.cancelled_through:
                    return {"cancelled": True, **live.call("get_scene_stats")}
                live.step(1, on_frame=self._show)
                if live.stopped:
                    return {"stopped": live.stopped, **live.call("get_scene_stats")}
                if tell is not None:
                    tell(k + 1, frames, f"frame {live.frame}")
                e = self.engine
                if e.autosave_path is not None and time.monotonic() - e._autosaved_at > e.autosave_seconds:
                    e._write_autosave()  # the recovery copy says how far play got, as in-process play does
            return live.call("get_scene_stats")
        except SimCrashed as crash:
            return self._crashed(crash)
        except SimError as e:
            raise RuntimeError(str(e)) from None

    def _tell(self, name: str) -> progress.Reporter:
        """Passes a command's reports to the window: all of a REPORTS command's, and a few a second for the progress card."""
        at, said = 0.0, None  # when it last told the window, and which step

        def tell(done: int, total: int, message: str) -> None:
            if name in REPORTS:
                self.progressed.emit(name, done, total, message)
            nonlocal at, said
            now, step = time.monotonic(), progress.where()
            if step != said and (step is None or said is None or step[1] < 20) or now - at >= 0.1:
                at, said = now, step
                self.at.emit(name, done, total, message, step)

        return tell

    def _read_people(self) -> None:
        """Reads the people a command made or changed: the window and its background jobs all want them next, and whoever
        comes first would make the window wait."""
        from ..character.core.package import held_character

        now = {c.package for c in self.engine.scene.characters}  # (a changed person is a new version, in a file of its own)
        for package in now - self._people:
            try:
                held_character(package)
            except Exception:  # noqa: BLE001 - whoever needs the person says what is wrong with the file
                log.debug("could not read %s ahead", package, exc_info=True)
        self._people = now

    def _show(self, snap: Snapshot) -> None:
        self.frameReady.emit(prepare(self.engine.scene, snap))

    def ask_build(self) -> dict:
        """The arguments of a build asked for now (from the UI thread)."""
        self.newest_build += 1
        return {"ask": self.newest_build}

    def _run(self, name: str, args: dict):
        if name == "build" and "ask" in args:
            if args["ask"] < self.newest_build:
                self._passed_over = True
                return {"superseded": True}
            args = {k: v for k, v in args.items() if k != "ask"}
        if self.sim_process and name in ("step", "build", "reset"):
            return self._run_live(name, args)
        if self.sim_process and (self._borrowed is not None and name in RECORDER_COMMANDS or name == "fit_outfit"):
            self.shutdown()  # the cache's frames and last checkpoint go back to the engine first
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
                self._show(snapshot(self.engine, (time.perf_counter() - t0) * 1000.0))
                if tell is not None:
                    tell(k + 1, frames, f"frame {self.engine.sim.frame}")
            return result
        # frames a command steps on its own (contact_sheet) play in the viewport like a cook
        self.engine.frame_hook = lambda: self._show(snapshot(self.engine))
        self.engine.body_hook = self.bodyShaped.emit
        report = None
        if progress.current() is None:  # the artist's command says how far it is
            report = progress.reporting(self._tell(name), lambda: self.unwanted == name, nodes=name not in REPORTS)
        try:
            if report is not None:
                with report:
                    result = getattr(self.engine, name)(**args)
            else:
                result = getattr(self.engine, name)(**args)
        finally:
            self.engine.frame_hook = self.engine.body_hook = None
        self._read_people()
        if self.engine.sim is not None and (name in ("build", "reset") or LIVE.get(name, lambda a: False)(args)):
            self._show(snapshot(self.engine))
        elif self.engine.sim is None and (name in PREVIEW_AFTER or LIVE.get(name, lambda a: False)(args)):
            self.previewReady.emit(prepare(self.engine.scene, snapshot(self.engine)))
        return result


def _sans_render(d: dict) -> dict:
    """A scene dict without its final render settings, lighting, matched points and how cloth is drawn (they never change the simulation)."""
    from ..core.simcache import undrawn

    return undrawn({k: v for k, v in d.items() if k not in ("render", "lighting", "matches")})
