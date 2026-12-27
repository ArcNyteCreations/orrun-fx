# SPDX-License-Identifier: GPL-3.0-or-later
"""Ready motions, still poses and simple directions for people (plan: docs/plans/motion-shelf.md, guide: docs/MOTIONS.md).

``character_motion`` and ``character_pose`` play what is on the shelf; ``character_walk_to``, ``character_turn_to``,
``character_sit_on`` and ``character_stand_up`` tell someone what to do. Each goes on from the pose they are in at that
frame, writes one pose key a scene frame, replaces the keys after it and is one undo step. Times are scene frames; the
ground is level, at the character's own height."""

from __future__ import annotations

import dataclasses
import math
from typing import TYPE_CHECKING, Any

import numpy as np

from . import moves as M
from . import going, places
from .perform import LOOK, POSTURE, _err, _number

ACT_READS = ("list_character_motions", "list_character_poses")
ACT_EDITS = ("character_motion", "character_pose", "character_walk_to", "character_turn_to", "character_sit_on",
              "character_stand_up")  # fmt: skip
ACT_COMMANDS = ACT_READS + ACT_EDITS
SETTLE = 8  # frames over which what the fitting can't take over from the pose before goes
PERSONAL = 0.9  # metres between two people who walk up to each other
WIDER = (0.0, 0.12, 0.25, 0.4)  # metres further from a corner that a walk would cut, one after another
MOVING = 0.25  # metres a second the hips go at least when someone is on the move, not standing
CLEAR = 0.45  # metres kept from an object walked up to


@dataclasses.dataclass
class _Mover:
    """A person at the frame where a direction starts."""

    c: Any
    lim: Any
    body: M.Body
    fps: float
    time: float  # seconds
    fresh: bool  # nothing to go on from: they simply are where the motion starts
    q: np.ndarray
    was: M.Acting
    start: np.ndarray  # (x, y) of the hips
    came: M.Acting  # ``was``, and if they are on the move the two frames before it


def _nice(x) -> list[float]:
    return [round(float(v), 4) for v in x]


class ActingCommands:
    """Mixed into the Engine before PerformCommands."""

    if TYPE_CHECKING:
        scene: Any

        def _find(self, name: str) -> Any: ...
        def _tools_write(self, label: str, c, **fields) -> None: ...

        sim: Any
        motion: Any

        def brick_gen(self, name: str) -> Any: ...
        def _note_motion(self) -> None: ...
        def shape_boxes(self, frame: float = 0.0) -> dict: ...

    # -- reads ----------------------------------------------------------------------------------------------------
    def list_character_motions(self) -> dict[str, Any]:
        """The ready motions: name, ``group`` (standing, hands, work, feelings, sitting, fight, going), what it is,
        seconds, whether it loops, the speed in m/s of those that go somewhere (these are the gaits of
        ``character_walk_to``), and whom to credit."""
        keep = ("name", "group", "about", "seconds", "loop", "speed", "credit")
        return {"motions": [{k: m[k] for k in keep if k in m} for m in M.shelf().values()]}

    def list_character_poses(self) -> dict[str, Any]:
        """The still poses for ``character_pose``: name, what it is, and whom to credit."""
        return {"poses": [{k: p[k] for k in ("name", "about", "credit") if k in p} for p in M.poses().values()]}

    def _another_kind(self, name: str) -> bool:
        from .commands import _rig_limits

        c = next((x for x in self.scene.characters if x.name == name), None)
        try:
            return c is not None and M.body(_rig_limits(c.package, c.limits)) is None
        except M.CantMove:
            return True

    # -- helpers --------------------------------------------------------------------------------------------------
    def _mover(self, name: str, frame: float | None, clean: bool = False) -> _Mover:
        """``frame`` None: when their motion ends. ``clean``: at their first key start afresh, not from the pose there."""
        from ..solvers.character import pose_at, pose_dofs, root_at
        from .commands import _rig_limits

        c = next((x for x in self.scene.characters if x.name == name), None)
        if c is None:
            raise _err(f"no character named {name!r}")
        fps = float(self.scene.settings.fps)
        times = [float(k.time) for k in c.keys]
        if frame is None:
            t = math.ceil(round(max(times, default=0.0) * fps, 4)) / fps
        else:
            t = _number("frame", frame, 0.0, 1e6) / fps
        if c.blend not in ("limits", "channels"):
            if any(x < t - 1e-6 for x in times):
                raise _err(f"{name} blends poses by {c.blend!r}: set blend to 'limits' first")
        lim = _rig_limits(c.package, c.limits)
        try:
            b = M.body(lim)
        except M.CantMove as e:
            raise _err(f"{name}: {e}") from None
        # layers go on playing on top of new keys, except the posture that belongs to the keys before
        bare = dataclasses.replace(c, layers=[x for x in c.layers if x["name"] == POSTURE])
        root = root_at(bare, t)
        yaw = root[3] if root else 0.0
        q = np.asarray(pose_dofs(lim, pose_at(bare, t, lim)), float).reshape(-1) if times else np.zeros(lim.D)
        was = M.now(b, q, root)
        start = np.round(was.pel[0, :2], 4)  # to a tenth of a millimetre: keys are rounded, and put on again it must not creep
        fresh = not times or (clean and min(times) >= t - 1e-6)
        if fresh:
            was = M.stand_at(b, "stand", start, math.radians(yaw))
            q = np.zeros(lim.D)
        came = was
        if not fresh and t - 2 / fps >= min(times) - 1e-6:
            before = [
                M.now(b, pose_dofs(lim, pose_at(bare, x, lim)), root_at(bare, x)) for x in (t - 2 / fps, t - 1 / fps)
            ]
            if np.linalg.norm(was.pel[0, :2] - before[0].pel[0, :2]) * fps / 2 > MOVING:
                came = M.cat([*before, was])
                came.yaw = np.unwrap(came.yaw)
        return _Mover(c, lim, b, fps, t, fresh, q, was, start, came)

    def _move(self, m: _Mover, a: M.Acting, label: str, release: bool = False) -> dict[str, Any]:
        """Fit ``a`` to the body and write it as keys from the mover's frame; what was there after it goes."""
        from ..anim import keys as K
        from ..anim.curve import value_at
        from .commands import _key_poses, _warm_key_reach
        from .perform import _put

        c = m.c
        try:
            Q, root, down = M.fit(m.body, a, m.fps, None if m.fresh else (m.q, SETTLE), going=release)
        except M.CantMove as e:
            raise _err(f"{c.name}: {e}") from None
        poses = _key_poses(m.lim, Q, c.blend == "channels")
        new: list[dict[str, Any]] = [{"time": round(m.time + i / m.fps, 7), "pose": p, "root": [round(float(x), 6) for x in r]}
               for i, (p, r) in enumerate(zip(poses, root, strict=True))]  # fmt: skip
        old = [dataclasses.asdict(k) for k in c.keys]
        kept = [k for k in old if k["time"] < m.time - 1e-6]
        layers = []
        at = m.time * float(c.fps)
        for ly in c.layers:
            ly = {**ly, "channels": dict(ly["channels"])}
            if ly["name"] == POSTURE:
                if not kept:
                    continue
                step = float(c.fps) / m.fps
                ly["channels"] = {n: [*_put(ch, [K.make(max(at - step, 0.0), float(value_at(ch, max(at - step, 0.0))), "linear"),
                                                 K.make(at, 0.0, "linear")], max(at - step, 0.0), 1e12)]
                                  for n, ch in ly["channels"].items()}  # fmt: skip
            elif ly["name"] == LOOK and release:  # the gaze that was held goes along with the body
                end = at + 0.5 * float(c.fps)
                ly["channels"] = {n: _put(ch, [K.make(at, float(value_at(ch, at)), "ease"), K.make(end, 0.0, "ease")], at, 1e12)
                                  for n, ch in ly["channels"].items()}  # fmt: skip
            layers.append(ly)
        contacts, live = (
            [{**x, "end": min(float(x["end"]), at)} for x in spans if float(x["start"]) < at - 1e-6]
            for spans in (c.contacts, c.live)
        )
        fields: dict[str, Any] = {"keys": [*kept, *new], "layers": layers, "contacts": contacts, "live": live}
        if c.blend not in ("limits", "channels"):
            fields["blend"] = "limits"
        self._tools_write(label, c, **fields)
        if "blend" in fields:
            c.blend = "limits"
        _warm_key_reach(m.lim, [k["pose"] for k in new])
        place = np.asarray(c.position, float)
        end = a.pel[-1] + place
        return {"name": c.name, "start": m.time * m.fps, "end": round((m.time + (len(new) - 1) / m.fps) * m.fps, 4),
                "keys": len(new), "replaced": len(old) - len(kept), "at": _nice(end[:2]),
                "facing": round(math.degrees(M.wrap(float(a.yaw[-1]))), 1), "feet_off_mm": self._feet_off(m, Q, root, down)}  # fmt: skip

    @staticmethod
    def _feet_off(m: _Mover, Q, root, down) -> float:
        """The furthest a standing foot moves from where it stands, in mm."""
        ix = [m.body.ix["l_ball"], m.body.ix["r_ball"]]
        t = m.lim.world(Q, joints=ix)[1][:, ix]
        t = np.einsum("fab,fkb->fka", M.rz(np.radians(root[:, 3])), t) + root[:, None, :3]
        worst = 0.0
        for k in (0, 1):
            for lo, hi in M._runs(down[:, k]):
                p = t[lo : hi + 1, k, :2]
                worst = max(worst, float(np.linalg.norm(p - np.median(p, axis=0), axis=1).max()))
        return round(1000 * worst, 1)

    def _place_person(self, m: _Mover, what, label: str = "target") -> tuple[np.ndarray, Any]:
        """(x, y, z) in the character's own space of a point or an object, and the object's proxy (None for a point)."""
        off = np.asarray(m.c.position, float)
        if isinstance(what, str):
            if what == m.c.name:
                raise _err(f"{label}: {what} can't be told to go to themselves")
            other = next((x for x in self.scene.characters if x.name == what), None)
            if other is not None:
                from ..solvers.character import root_at

                r = root_at(other, m.time) or (0.0, 0.0, 0.0, 0.0)
                return np.asarray(other.position, float) + np.asarray(r[:3], float) - off, other
            got = next((p for p in self._proxies_at(self._scene_frame(m)) if p.name == what), None)
            if got is None:
                got = (places.shape(self, what, self._scene_frame(m)) or (None, None))[1]
            if got is None:
                self._find(what)
            if got is None:
                raise _err(f"{what!r} has no place in the scene; give [x, y]")
            return 0.5 * (got.lo + got.hi) - off, got
        try:
            p = [_number(label, v, -1e5, 1e5) for v in what]
        except TypeError:
            p = []
        if len(p) not in (2, 3):
            raise _err(f"{label} is [x, y] or [x, y, z] in metres, or an object's name")
        return np.array([*p, off[2]][:3]) - off, None

    def _scene_frame(self, m: _Mover) -> float:
        return m.time * float(self.scene.settings.fps)

    def _places_at(self, frame: float):
        from ..core import nodegraph as G
        from ..core.attach import Places

        return Places(self.scene.graph or G.empty(), self.scene, frame, self.motion)

    def _box_at(self, b, frame: float) -> np.ndarray | None:
        """The corners of a box at a scene frame: where its keys and what it hangs on have it, or where the simulation
        carried it, as far as that has run."""
        from ..core.attach import quat_matrix
        from ..scene.scene_map import oriented_box

        if hasattr(b, "keys"):
            at = self._places_at(frame).place(b.name) if b.keys else None
            return None if at is None else oriented_box(at[:3, 3], at[:3, :3], b.half_extents)
        start = b.start_pose()
        x, q = self.motion.at(b.name, frame), self.motion.turn_at(b.name, frame)
        return oriented_box(start[:3] if x is None else x, quat_matrix(start[3:] if q is None else q), b.half_extents)

    def _proxies_at(self, frame: float) -> list:
        """The scene map's things (scene/scene_map.py) where they are at a scene frame."""
        from ..scene import scene_map as SM

        if self.sim is not None and self.sim.frame not in self.motion.frames:
            self._note_motion()
        shown = {b.name: self._box_at(b, frame) for b in (*self.scene.rigid_boxes, *self.scene.animated_boxes)}
        return SM.proxies(self.scene, {k: v for k, v in shown.items() if v is not None}, brick_gen=self.brick_gen)

    def _box_path(self, name: str, frames: np.ndarray) -> np.ndarray | None:
        """The corners (F, 8, 3) of a box that moves during ``frames``; None for what stands still."""
        from ..core import nodegraph as G
        from ..core.attach import last_frame

        for b in self.scene.animated_boxes:
            if b.name == name and b.keys:
                if last_frame(self.scene, self.scene.graph or G.empty(), name) <= frames[0]:
                    return None
                return np.array([self._box_at(b, f) for f in frames])
        rows = self.motion.frames
        for b in self.scene.rigid_boxes:
            if b.name == name and any(name in rows.get(int(f), ()) for f in frames[1:]):
                return np.array([self._box_at(b, f) for f in frames])
        return None

    def _facing(self, m: _Mover, facing, at: np.ndarray) -> float | None:
        """Radians for ``facing``: None, degrees, a point or an object seen from ``at``."""
        if facing is None:
            return None
        if isinstance(facing, int | float) and not isinstance(facing, bool):
            return math.radians(_number("facing", facing, -3600.0, 3600.0))
        d = self._place_person(m, facing, "facing")[0][:2] - at[:2]
        if np.linalg.norm(d) < 0.05:
            return None
        return float(np.arctan2(d[0], -d[1]))

    # -- ready motions ---------------------------------------------------------------------------------------------
    def character_motion(self, name: str, motion: str = "stand", frame: float | None = None, seconds: float = 0.0,
                         speed: float = 1.0, mirror: bool = False, reverse: bool = False, blend: float = 0.4,
                         in_place: bool = False) -> dict[str, Any]:  # fmt: skip
        """Person ``name`` does a ready motion (``list_character_motions``: walk, wave, hug, pick_up, box...) from
        ``frame`` (None: when their motion so far ends), going over from the pose they are in within ``blend`` seconds.
        It is motion capture of real people, fitted to this body's own measures: standing feet stay where they stand and
        no joint bends too far. ``seconds``: how long, a looping motion as often as it takes, another its first part (0:
        once). ``speed`` 0.25 to 4, ``mirror`` left for right, ``reverse`` backwards, ``in_place`` a walk that stays on
        the spot. Keys after ``frame`` are replaced. One undo step."""
        shelf = M.shelf()
        if motion not in shelf:
            raise _err(f"no motion {motion!r}; there is {', '.join(sorted(shelf))}")
        about = shelf[motion]
        long = _number("seconds", seconds, 0.0, 3600.0)
        k = _number("speed", speed, 0.25, 4.0)
        over = _number("blend", blend, 0.0, 10.0)
        if motion == "stand" and self._another_kind(name):  # an animal: the clip retargeted limb by limb, as before
            return super().character_motion(name, motion, frame or 0.0, seconds)  # ty: ignore[missing-attribute]
        m = self._mover(name, frame, clean=True)
        a, fps = M.carry(m.body, motion)
        if mirror:
            a = a.mirrored()
        if reverse:
            a = a.reversed()
        if in_place and "speed" in about:
            go = (a.pel[-1, :2] - a.pel[0, :2]) * np.linspace(0.0, 1.0, len(a))[:, None]
            a.pel[:, :2] -= go
            a.ball[..., :2] -= go[:, None]
            a.down[:] = False
        once = (len(a) - 1) / fps / k
        if long and about["loop"] and long > once:
            a = M.repeat(a, long / once)
        end = min(long, (len(a) - 1) / fps / k) if long else (len(a) - 1) / fps / k
        a = a.at(np.arange(max(1, math.floor(end * m.fps + 1e-6)) + 1) / m.fps * fps * k)
        if m.fresh:
            turn = float(m.was.yaw[0]) - (
                float(a.yaw[0]) if m.c.keys else 0.0
            )  # put on again it starts at the same place
            a = a.moved(turn, (0.0, 0.0, 0.0))
            a = a.moved(0.0, (*(m.start - a.pel[0, :2]), 0.0))
            a = M.plant(a, m.fps)
        else:
            a = M.follow(m.was, a, m.fps, over)
        out = self._move(m, a, f"{motion} motion on {name}")
        return {**out, "motion": motion, "credit": about["credit"]}

    def character_pose(self, name: str, pose: str = "relaxed", frame: float | None = None, seconds: float = 0.6,
                       amount: float = 1.0, mirror: bool = False, part: str = "whole") -> dict[str, Any]:  # fmt: skip
        """Person ``name`` takes a still pose (``list_character_poses``) over ``seconds`` from ``frame`` (None: when their
        motion so far ends); someone without any motion simply stands in it. ``amount`` 0 to 1 is how far they go into it
        from the pose they are in, ``mirror`` left for right, ``part`` "whole", "upper" (trunk, arms and head) or "lower"
        (hips and legs). The feet step over if they have to. Keys after ``frame`` are replaced. One undo step."""
        if pose not in M.poses():
            raise _err(f"no pose {pose!r}; there is {', '.join(sorted(M.poses()))}")
        if part not in ("whole", "upper", "lower"):
            raise _err("part is whole, upper or lower")
        w = _number("amount", amount, 0.0, 1.0)
        over = _number("seconds", seconds, 0.0, 60.0)
        m = self._mover(name, frame)
        a = M.carry(m.body, f"pose:{pose}")[0][0]
        if mirror:
            a = a.mirrored()
        a = a.moved(float(m.was.yaw[0] - a.yaw[0]), (0.0, 0.0, 0.0))
        a = a.moved(0.0, (*(M._middle(m.was) - M._middle(a)), 0.0))
        lower = ("pel", "yaw", "ball", "foot", "knee", "down")
        if part != "whole":
            for f in dataclasses.fields(M.Acting):
                if (f.name in lower) == (part == "upper"):
                    setattr(a, f.name, getattr(m.was, f.name).copy())
        if part == "upper":
            a.low[:] = 100.0  # the hands stay as high as the legs leave them
        if w < 1.0:
            a = M.mix(m.was, a, w)
            a.down[:] = a.ball[..., 2] < m.body.ball_z + 0.02
        if not m.fresh and over > 0:
            a = M.follow(m.was, a, m.fps, over)
        elif not m.fresh:
            m.fresh = True
        return {**self._move(m, a, f"{pose} pose on {name}"), "pose": pose, "credit": M.poses()[pose]["credit"]}

    # -- directions ------------------------------------------------------------------------------------------------
    def _gait(self, gait: str) -> None:
        going = [n for n, x in M.shelf().items() if "speed" in x]
        if gait not in going:
            raise _err(f"no way of walking {gait!r}; there is {', '.join(sorted(going))}")

    def character_walk_to(self, name: str, target: list | str, frame: float | None = None, gait: str = "walk", speed: float = 1.0,
                          via: list | None = None, facing: float | list | str | None = None, distance: float | None = None) -> dict[str, Any]:  # fmt: skip
        """Person ``name`` walks to ``target`` ([x, y] in metres, an object or another person, where it is then) from ``frame`` (None: when
        their motion so far ends), and stands there: the strides are fitted so that they arrive exactly. ``gait``: walk,
        run, sneak, limp... (the motions of ``list_character_motions`` with a speed); ``speed`` 0.5 to 2 times its own.
        ``via``: points to pass on the way. ``facing`` at the end: degrees (0 looks along -Y, 90 along +X), or a point,
        object or person to face (None: the way they came; an object or person walked to is faced). ``distance``: how far
        from an object's side or a person to stop. They go round the object they are sent to; what else is in the way is
        named in ``in_the_way``. Keys after ``frame`` are replaced. One undo step."""
        self._gait(gait)
        k = _number("speed", speed, 0.5, 2.0)
        m = self._mover(name, frame)
        here = m.was.pel[0, :2]
        to, obj = self._place_person(m, target)
        way = [self._place_person(m, p, "via")[0][:2] for p in (via or [])]
        come = way[-1] if way else here
        foot, legs, near = None, [here, *way], 0.0
        if obj is not None:
            boxed = hasattr(obj, "lo")
            gap = _number("distance", distance, 0.0, 100.0) if distance is not None else (CLEAR if boxed else PERSONAL)
            if boxed:
                foot = places.footprint(obj, np.asarray(m.c.position, float))
                spot = places.beside(foot, come, gap)
                legs, near = [here, *way, spot], min(gap, 0.3)
            else:
                d = come - to[:2]
                spot = to[:2] + d * min(1.0, gap / max(float(np.linalg.norm(d)), 1e-9))
            yaw = self._facing(m, facing, spot)
            if yaw is None and np.linalg.norm(to[:2] - spot) > 0.02:
                yaw = float(np.arctan2(to[0] - spot[0], spot[1] - to[1]))
        else:
            spot = to[:2]
            if distance:
                d = come - spot
                spot = spot + d * min(
                    1.0, _number("distance", distance, 0.0, 100.0) / max(float(np.linalg.norm(d)), 1e-9)
                )
            yaw = self._facing(m, facing, spot)
        try:
            go = lambda pts: M.walk(m.body, m.came, pts, yaw, m.fps, gait, k)  # noqa: E731
            a = go(np.array([*way, spot])) if foot is None else self._walk_round(go, legs, foot, near)
        except M.CantMove as e:
            raise _err(f"{name}: {e}") from None
        skip = {name, *([target] if isinstance(target, str) else [])}
        met = self._in_the_way(m, a, skip)  # (before the edit, which drops what was simulated)
        out = self._move(m, a, f"{name} goes to {target if isinstance(target, str) else 'a place'}", release=True)
        return {**out, "gait": gait, "credit": going.credit(gait), "in_the_way": met}

    @staticmethod
    def _walk_round(go, legs: list, foot: np.ndarray, gap: float) -> M.Acting:
        """The walk ``go`` makes of the points to pass, from ``legs[0]`` by the others to the last, round the outline ``foot``. The
        strides that fit best can cut a corner, so when the hips end up going through it the way is laid further out."""
        best, least = None, np.inf
        for more in WIDER:
            way: list[np.ndarray] = []
            for p, q in zip(legs, legs[1:], strict=False):
                way += [*places.around(p, q, foot, gap + more), q]
            a = go(np.array(way))
            through = places.goes_through(foot, a.pel[:, :2])
            if through < least:
                best, least = a, through
            if least == 0.0:
                break
        assert best is not None
        return best

    def _in_the_way(self, m: _Mover, a: M.Acting, skip: set) -> list[str]:
        """Who and what someone walks through (objects higher than a step and lower than their head)."""
        from ..solvers.character import root_at

        off = np.asarray(m.c.position, float)
        path = a.pel[:, :2]
        gone = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
        fine = np.linspace(0.0, gone[-1], max(2, int(gone[-1] / 0.01)))  # a thin wall between two frames counts too
        line = np.stack([np.interp(fine, gone, path[:, i]) for i in (0, 1)], 1)
        out, people = [], {c.name for c in self.scene.characters}
        for other in self.scene.characters:
            if other.name in skip:
                continue
            at = np.array([(root_at(other, m.time + i / m.fps) or (0.0, 0.0))[:2] for i in range(len(a))])
            apart = at + np.asarray(other.position, float)[:2] - off[:2] - path
            if (np.linalg.norm(apart, axis=1) < 0.35).any():
                out.append(other.name)
        frames = self._scene_frame(m) + np.arange(len(a)) * float(self.scene.settings.fps) / m.fps
        for p in self._proxies_at(frames[0]):
            if p.name in skip or p.name in people or p.kind in places.NOT_SOLID:
                continue
            if (moving := self._box_path(p.name, frames)) is not None:
                if places.box_meets(moving - off, path, 0.12, m.body.height):
                    out.append(p.name)
                continue
            for box in p.boxes:
                q = box - off
                if q[:, 2].max() < 0.12 or q[:, 2].min() > m.body.height:
                    continue
                if places.inside(places.hull(q[:, :2]), line).any():
                    out.append(p.name)
                    break
        from ..core import scene_objects as SO
        from ..core.attach import last_frame

        for key, (lo, hi) in self.shape_boxes(frames[0]).items():
            label = SO.label(self.scene.graph, key)
            if key in skip or label in skip or max(hi - lo) > places.ENDLESS:
                continue
            if last_frame(self.scene, self.scene.graph, key) > frames[0]:
                at = [self._places_at(f).place(key) for f in frames]
                made = places.shape(self, key, frames[0]) if all(x is not None for x in at) else None
                if made and places.shape_meets(
                    made[0], off, np.array(at) @ np.linalg.inv(at[0]), path, 0.12, m.body.height
                ):
                    out.append(label)
                continue
            a0, a1 = lo - off, hi - off
            near = ((line > a0[:2] - 0.05) & (line < a1[:2] + 0.05)).all(1).any()
            if not near or a1[2] < 0.12 or a0[2] > m.body.height:
                continue
            made = places.shape(self, key, self._scene_frame(m))
            if made and places.crossed(made[0], off, line, 0.12, m.body.height):
                out.append(label)
        return out

    def character_turn_to(self, name: str, target: float | list | str, frame: float | None = None) -> dict[str, Any]:
        """Person ``name`` turns on the spot, as people were recorded doing it, to face ``target``: a point [x, y], an object, a person, or
        degrees (0 looks along -Y, 90 along +X), from ``frame`` (None: when their motion so far ends). Keys after
        ``frame`` are replaced. One undo step."""
        m = self._mover(name, frame)
        yaw = self._facing(m, target, m.was.pel[0])
        if yaw is None:
            raise _err("the target is where they stand; there is nothing to turn to")
        y0 = float(m.was.yaw[0])
        spot = m.was.pel[0, :2]
        if len(m.came) > 1:  # on the move they need a few steps to come to a stand
            v = (m.came.pel[-1, :2] - m.came.pel[0, :2]) * m.fps / 2
            spot = spot + v * (0.3 + 0.2 * float(np.linalg.norm(v)))
        try:
            a = M.step_over(m.body, m.came, spot, y0 + M.wrap(yaw - y0), m.fps)
        except M.CantMove as e:
            raise _err(f"{name}: {e}") from None
        return {**self._move(m, a, f"{name} turns", release=True), "credit": going.credit("walk")}

    def character_sit_on(self, name: str, seat: list | str, frame: float | None = None, seconds: float = 2.0,
                         facing: float | list | str | None = None, gait: str = "walk") -> dict[str, Any]:  # fmt: skip
        """Person ``name`` sits down on ``seat``: an object (a chair, a bench, a box, a rock) or a point [x, y, z] on top of
        something, from ``frame`` (None: when their motion so far ends). They walk there first (``gait``), turn round, sit
        down and stay for ``seconds``. On an object the seat is its largest level part at a height they can sit at; they
        sit with their back to its backrest, or without one on the side they come from. ``facing`` (degrees, a point or
        an object) says otherwise. ``character_stand_up`` gets them up again. Keys after ``frame`` are replaced. One undo
        step."""
        self._gait(gait)
        stay = _number("seconds", seconds, 0.0, 3600.0)
        m = self._mover(name, frame)
        b, here = m.body, m.was.pel[0, :2]
        to, obj = self._place_person(m, seat, "seat")
        lowest, highest = (
            b.ankle_z + 0.3 * b.leg - 0.05 * b.height,
            1.08 * float(M.stand_at(b, "stand", (0, 0), 0.0).pel[0, 2]) - 0.05 * b.height,
        )
        yaw = self._facing(m, facing, to) if obj is None else None
        if obj is None:
            if not isinstance(seat, str) and len(seat) != 3:
                raise _err("seat is a point [x, y, z] on top of something, or an object's name")
            spot = to
            if yaw is None:  # towards where they come from
                d = here - to[:2]
                yaw = float(np.arctan2(d[0], -d[1])) if np.linalg.norm(d) > 0.05 else float(m.was.yaw[0])
            foot = None
        else:
            if not hasattr(obj, "lo"):
                raise _err("people can't sit on people")
            made = places.shape(self, str(seat), self._scene_frame(m)) if obj.kind == "shape" else None
            solid, off = made[0] if made else self._find(str(seat)), np.asarray(m.c.position, float)
            got = places.seat(solid, obj, off, here, lowest, highest, b, None)
            if got is not None and facing is not None:
                yaw = self._facing(m, facing, got[0])
                got = places.seat(solid, obj, off, here, lowest, highest, b, yaw)
            if got is None:
                raise _err(
                    f"{seat} has no level part between {lowest:.2f} and {highest:.2f} m high to sit on; give a point [x, y, z]"
                )
            spot, yaw, foot = got
        fwd = np.array([math.sin(yaw), -math.cos(yaw)])
        stand = M.seat_spot(b, spot, yaw)
        parts, was = [], m.was
        try:
            y0 = float(was.yaw[0])
            if np.linalg.norm(stand - here) > 0.35 * b.leg:
                front = stand + 0.2 * b.leg * fwd
                go = lambda pts: M.walk(b, m.came, pts, yaw, m.fps, gait, spot=stand)  # noqa: E731
                parts.append(go(front[None]) if foot is None else self._walk_round(go, [here, front], foot, 0.25))
            elif np.linalg.norm(stand - was.pel[0, :2]) > 0.03 or abs(M.wrap(yaw - y0)) > 0.08:
                parts.append(M.step_over(b, m.came, stand, y0 + M.wrap(yaw - y0), m.fps))
            was = parts[-1][-1] if parts else was
            parts.append(M.sit(b, was, spot, m.fps))
            sat = sum(len(p) - 1 for p in parts)
            if stay:
                parts.append(M.stay_seated(b, parts[-1][-1], stay, m.fps))
            a = M.chain(parts)
        except M.CantMove as e:
            raise _err(f"{name}: {e}") from None
        met = self._in_the_way(m, a, {name, *([seat] if isinstance(seat, str) else [])})
        out = self._move(m, a, f"{name} sits down", release=True)
        return {**out, "seat": _nice(spot + np.asarray(m.c.position, float)), "seated_from": round(m.time * m.fps + sat, 4),
                "in_the_way": met, "credit": going.credit(gait)}  # fmt: skip

    def character_stand_up(self, name: str, frame: float | None = None) -> dict[str, Any]:
        """Person ``name`` gets up from their seat from ``frame`` (None: when their motion so far ends) and stands at
        ease. Keys after ``frame`` are replaced. One undo step."""
        m = self._mover(name, frame)
        bent = [float(m.q[m.body.dof[f"{s}_upleg", "flexion"]]) - m.body.front for s in M.SIDES]
        if m.fresh or min(bent) < 35.0:  # degrees the thighs are lifted
            raise _err(f"{name} isn't sitting at that frame")
        return self._move(m, M.rise(m.body, m.was, m.fps), f"{name} stands up")


__all__ = ["ACT_COMMANDS", "ACT_EDITS", "ACT_READS", "ActingCommands"]
