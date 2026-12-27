# SPDX-License-Identifier: GPL-3.0-or-later
"""Commands that turn any mesh into something to pose (docs/POSING.md, "Creatures of your own"): lay a ready skeleton in it, move
the joints to fit, work the skin out again; or bring a rigged file in with its own bones and motions."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from . import creature as CR
from . import own_bones as OB
from . import rig_settings as RS

CREATURE_COMMANDS = ("list_creatures", "make_creature", "creature_joints", "move_creature_joint", "fit_creature", "import_rigged", "own_motions", "play_own_motion")
CREATURE_READS = ("list_creatures", "creature_joints", "own_motions")
KINDS = {
    "biped": ("Person or two-legged figure", "Two legs, two arms, upright. A real person comes in better with Import Body."),
    "quadruped": ("Four legs", "Any four-legged animal: spine, neck, head, jaw and tail"), "horse": ("Horse", "Long neck held high, one hoof a leg; also deer and cattle"),
    "cat": ("Cat", "Long soft back, bent legs, long tail; also lion and leopard"), "wolf": ("Wolf or dog", "Deep chest, long legs on toes; also fox and bear"),
    "bird": ("Bird", "Wings, two legs and a tail fan; wings held out work best"), "fish": ("Fish", "A body that swings side to side, and front fins"),
    "serpent": ("Snake", "One long body of many joints"), "tail": ("Tail", "A tail by itself"), "tentacle": ("Tentacle", "A tentacle or trunk that stands on its base"),
    "hexapod": ("Insect, six legs", "Three pairs of legs on a three-part body"), "winged": ("Two legs with wings", "An upright body with arms and a pair of wings"),
    "centaur": ("Centaur", "A four-legged body with an upright chest and arms"),
}  # fmt: skip
LIBRARY, NODE = "library:", "node:"


def _err(msg: str):
    from ..core.commands import CommandError

    return CommandError(msg)


class CreatureCommands:
    """Mixed into Engine with ControlCommands."""

    if TYPE_CHECKING:
        scene: Any

        def _find(self, name: str) -> Any: ...
        def _rig_character(self, name: str) -> dict: ...
        def _tools_on(self, name: str) -> Any: ...
        def _tools_write(self, label: str, c, **fields) -> None: ...
        def _creator_label(self, label: str) -> None: ...
        def create_object(self, kind: str, name: str, **fields) -> Any: ...

    # -- from a mesh ----------------------------------------------------------------------------------------------------
    def list_creatures(self) -> dict[str, Any]:
        """The ready skeletons for ``make_creature``: {id, name, about, joints}."""
        from .core.rig.plans import expand_mirrors, template

        return {"creatures": [{"id": k, "name": n, "about": a, "joints": len(expand_mirrors(template(k).joints)) - 1} for k, (n, a) in KINDS.items()]}

    def make_creature(self, name: str, template: str, source: str, turn: int = 0, height_m: float = 0.0, muscles: bool = True, look: bool = True,
                      tier: str = "background", position: list | None = None) -> dict[str, Any]:  # fmt: skip
        """Make a character to pose from any mesh: a ready skeleton (``template``, from list_creatures) is sized to it, each joint is put
        in the middle of the flesh, and the skin gets its shares of every bone. ``source``: a mesh file (OBJ, glTF, FBX, USD, Alembic),
        "library:<model>" for a ready-made model that was fetched, or "node:<id>" for a shape in the scene. It must stand as the skeleton
        does (four legs on the ground, wings or arms away from the body) and face the front; ``turn`` (0, 90, 180, 270) turns it so.
        ``height_m`` scales it; 0 keeps its size. ``muscles`` also grows muscles on the bones. ``look`` keeps its colours and textures. Then
        move joints with move_creature_joint and work the skin out again with fit_creature. Up to a minute. One undo step."""
        from .core.rig.plans import template as plan_of

        if template not in KINDS:
            raise _err(f"template must be one of {', '.join(KINDS)}; got {template!r}")
        self._creature_name(name, tier)
        if height_m and not 0.005 <= height_m <= 200:
            raise _err("height_m must be 0.005 to 200, or 0 to keep the size")
        with tempfile.TemporaryDirectory(prefix="orrunfx-creature-") as tmp:
            try:
                file, there = self._creature_file(source, tmp)
                p, f, got = _mesh_of(file, look)
                p, at = _standing(p, f, turn, float(height_m))
                room = CR.inside(p, f)
                plan = CR.laid(plan_of(template), p, f, room)
                package, notes = self._creature_publish(name, template, plan, p, f, room, muscles, got, f"creature from {Path(file).name}")
            except (ValueError, OSError) as e:
                raise _err(f"{source}: {e}") from None
        where = list(position) if position is not None else at.tolist() if there else [0.0, 0.0, 0.0]
        self.create_object("character", name, package=package, tier=tier, position=where)
        self._creator_label(f"creature {name}")
        return {"name": name, "package": package, "template": template, "joints": len(plan.joints) - 1, "points": len(p), "notes": notes}

    def creature_joints(self, name: str) -> dict[str, Any]:
        """The joints of a creature made here, as they would be laid now: [{joint, parent, label, position (metres, from the creature's own
        origin at rest), moved}], its ``template`` and whether any was ``moved`` since the skin was last worked out."""
        c, kept = self._creature_of(name)
        from .controls import label
        from .core.rig.plans import expand_mirrors

        moved = c.rig.get("creature") or {}
        rows = [{"joint": j["name"], "parent": j["parent"] or "", "label": label(j["name"]), "position": [round(float(x), 5) for x in j["pos"]],
                 "moved": j["name"] in moved} for j in expand_mirrors(_moved(kept["joints"], moved)) if j["parent"]]  # fmt: skip
        return {"name": name, "template": kept["template"], "joints": rows, "moved": bool(moved)}

    def move_creature_joint(self, name: str, joint: str, position: list, mirror: bool = True) -> dict[str, Any]:
        """Put one joint of a creature somewhere else in its body at rest (metres, from the creature's own origin). ``mirror``: the same
        joint on the other side goes along; a middle joint then stays on the middle. The bones show it at once, the skin follows after
        fit_creature. One undo step."""
        c, kept = self._creature_of(name)
        try:
            p = [float(x) for x in position]
        except (TypeError, ValueError):
            p = []
        if len(p) != 3 or not np.isfinite(p).all() or max(map(abs, p)) > 1e4:
            raise _err(f"position is [x, y, z] in metres, got {position!r}")
        rows = self.creature_joints(name)["joints"]
        have = {r["joint"] for r in rows}
        if joint not in have:
            raise _err(f"{name} has no joint {joint!r}")
        moved = dict(c.rig.get("creature") or {})
        other = joint[:-2] + {".L": ".R", ".R": ".L"}.get(joint[-2:], "")
        if joint[-2:] in (".L", ".R"):
            if other in have:  # moved by itself, the other side stays where it is
                moved[other] = [-p[0], p[1], p[2]] if mirror else next(r["position"] for r in rows if r["joint"] == other)
        elif mirror:
            p[0] = 0.0
        moved[joint] = p
        self._tools_write(f"move {joint} of {name}", c, rig={**c.rig, "creature": moved})
        return self.creature_joints(name)

    def fit_creature(self, name: str, template: str = "", muscles: bool | None = None) -> dict[str, Any]:
        """Work a creature's skin, limits and muscles out again with its joints where they were moved to. ``template``: start over with
        another ready skeleton instead. Poses stay, but for joints the new one doesn't have. One undo step."""
        from .core.package import read_character
        from .core.rig.plans import expand_mirrors
        from .core.rig.plans import template as plan_of

        from ..solvers.character import rig_limits

        c, kept = self._creature_of(name)
        if template and template not in KINDS:
            raise _err(f"template must be one of {', '.join(KINDS)}; got {template!r}")
        ch = read_character(c.package)
        p, f = np.asarray(ch.body.points, float), np.asarray(ch.body.face_indices, np.int64).reshape(-1, 3)
        with_muscles = bool(kept.get("muscles", True)) if muscles is None else bool(muscles)
        try:
            room = CR.inside(p, f)
            plan = CR.laid(plan_of(template), p, f, room) if template else CR.Laid(kept["template"], _moved(kept["joints"], c.rig.get("creature") or {}))
            package, _ = self._creature_publish(ch.name, template or kept["template"], plan, p, f, room, with_muscles, None, "joints moved", like=c.package)
        except (ValueError, OSError) as e:
            raise _err(f"{name}: {e}") from None
        rig = {k: v for k, v in c.rig.items() if k != "creature" and not (template and k in ("weights", "weight_locks"))}
        fields: dict[str, Any] = {"package": package, "rig": rig}
        if template and template != kept["template"]:  # joints the new skeleton has no more take their keys along
            gone = {j["name"] for j in expand_mirrors(kept["joints"])} - {j["name"] for j in expand_mirrors(plan.joints)}
            fields["keys"] = [{"time": k.time, "pose": {j: v for j, v in k.pose.items() if j not in gone}, "root": k.root} for k in c.keys]
            lim = rig_limits(package, c.limits)
            channels = {k: v for k, v in c.channels.items() if k.rsplit(".", 1)[0] not in gone}
            fields["rig"], fields["channels"] = RS.kept_for(rig, channels, lim.sk.joints, RS.limbs(lim))
        self._tools_write(f"fit {name}", c, **fields)
        return {"name": name, "package": package, "template": template or kept["template"]}

    # -- rigged already -------------------------------------------------------------------------------------------------
    def import_rigged(self, name: str, source: str, turn: int = 0, height_m: float = 0.0, look: bool = True, motion: str = "", tier: str = "background",
                      position: list | None = None) -> dict[str, Any]:  # fmt: skip
        """Bring a rigged file (FBX, glTF, USD) in as a character that keeps its own bones, skin shares and motions. ``source``: the file, or
        "library:<model>" for a fetched ready-made animal or monster. ``turn`` (0, 90, 180, 270) makes it face the front, ``height_m`` scales it (0
        keeps its size). ``motion``: the one of its motions to play from the start ("" for the first, "none" for none); play_own_motion
        plays another. Every bone turns three ways without limits. One undo step."""
        from .core.package import publish

        self._creature_name(name, tier)
        if height_m and not 0.005 <= height_m <= 200:
            raise _err("height_m must be 0.005 to 200, or 0 to keep the size")
        with tempfile.TemporaryDirectory(prefix="orrunfx-rigged-") as tmp:
            try:
                file, _there = self._creature_file(source, tmp)
                rig, got = OB.read_rig(file, turn=_quarter(turn), look=Path(tmp) if look else None)
                tall = float(np.ptp(rig.points[np.unique(rig.tris), 2]))
                rig = OB.whole(OB.placed(rig, height_m / tall if height_m else 1.0))
                ch = OB.character(name, rig)
                clips, off = {}, 0.0
                for k, M in rig.clips.items():
                    q, root, far = OB.motion(rig, ch, M)
                    clips[k], off = (q, root), max(off, far)
                if motion not in ("", "none") and motion not in clips:
                    raise ValueError(f"it has no motion {motion!r}; it has: {', '.join(clips) or 'none'}")
                package = str(publish(ch, _home(), note=f"rigged file {Path(file).name}").path)
                OB.save_clips(package, rig.fps, clips)
                notes = [*rig.notes, *_bake(package, rig.points, rig.tris, got)]
            except (ValueError, OSError) as e:
                raise _err(f"{source}: {e}") from None
        if off > 0.002:
            notes.append(f"the file also slides or stretches single bones, which a body here does not do: up to {1000 * off:.0f} mm away from the file")
        self.create_object("character", name, package=package, tier=tier, position=list(position or [0.0, 0.0, 0.0]))
        came = self._undo[-1]  # ty: ignore[missing-attribute]
        if clips and motion != "none":
            self.play_own_motion(name, motion or next(iter(clips)))
            self._undo[:] = [*(x for x in self._undo[:-1] if x is not came), came]  # ty: ignore[missing-attribute]  # one step, however many old ones a full history dropped
        self._creator_label(f"import rigged {name}")
        return {"name": name, "package": package, "joints": len(rig.names), "motions": {k: len(q) for k, (q, _r) in clips.items()}, "off_mm": round(1000 * off, 2), "notes": notes}

    def own_motions(self, name: str) -> dict[str, Any]:
        """The motions a rigged file brought along with character ``name``: [{name, seconds}]."""
        fps, clips = OB.load_clips(self._rig_character(name)["package"])
        return {"name": name, "motions": [{"name": k, "seconds": round((len(q) - 1) / fps, 3)} for k, (q, _r) in clips.items()]}

    def play_own_motion(self, name: str, motion: str, start: float = 0.0, repeat: int = 1, every: int = 1) -> dict[str, Any]:
        """Put one of a rigged file's own motions (own_motions lists them) on its character as pose keys from scene frame ``start``, one every
        ``every`` frames, ``repeat`` times over; keys that were there go. A motion that goes somewhere goes on from where it got to.
        One undo step."""
        from .commands import _key_poses, _warm_key_reach

        c, lim, _s = self._tools_on(name)
        fps, clips = OB.load_clips(c.package)
        if motion not in clips:
            raise _err(f"{name} has no motion {motion!r} of its own; it has: {', '.join(clips) or 'none'}")
        if not 1 <= int(repeat) <= 200 or not 1 <= int(every) <= 100 or not 0 <= float(start) <= 1e6:
            raise _err("repeat is 1 to 200, every 1 to 100, start a frame from 0")
        q, root = clips[motion]
        if q.shape[1] != lim.D:
            raise _err(f"{name}'s bones have changed since the file came in")
        show = float(self.scene.settings.fps)
        long = (len(q) - 1) / fps
        at = np.arange(0.0, long * show * int(repeat) + 1e-6, int(every))
        if len(at) > 20000:
            raise _err("that is more than 20,000 keys")
        turns, within = np.divmod(at / show, long) if long > 0 else (np.zeros(1), np.zeros(1))
        end = (turns >= repeat) if long > 0 else np.zeros(len(at), bool)
        turns, within = np.where(end, repeat - 1, turns), np.where(end, long, within)
        x, frames = within * fps, np.arange(len(q))
        Q = np.stack([np.interp(x, frames, q[:, k]) for k in range(q.shape[1])], 1)
        r = np.stack([np.interp(x, frames, root[:, k]) for k in range(4)], 1)
        gone = root[-1, :2] - root[0, :2]
        if np.linalg.norm(gone) > 0.05 * max(float(np.ptp(lim.bind[:, 2, 3])), 1e-6):
            r[:, :2] += turns[:, None] * gone
        t = (float(start) + at) / show
        new: list[dict] = [{"time": float(a), "pose": p, "root": [float(v) for v in b]} for a, p, b in zip(t, _key_poses(lim, Q, True), r, strict=True)]
        old: list[dict] = [{"time": k.time, "pose": k.pose, "root": k.root} for k in c.keys if not t[0] - 1e-6 <= k.time <= t[-1] + 1e-6]
        self._tools_write(f"{motion} on {name}", c, keys=sorted([*old, *new], key=lambda k: k["time"]))
        _warm_key_reach(lim, [k["pose"] for k in new])
        return {"name": name, "motion": motion, "keys": len(new), "start": float(start), "end": float(start + at[-1])}

    # -- parts ----------------------------------------------------------------------------------------------------------
    def _creature_name(self, name: str, tier: str) -> None:
        from .creator_commands import TIERS

        if tier not in TIERS:
            raise _err(f"tier must be one of {TIERS}")
        if not name:
            raise _err("give it a name")
        if name in self.scene.object_names():
            raise _err(f"object {name!r} already exists")

    def _creature_of(self, name: str):
        c, _lim, _s = self._tools_on(name)
        kept = CR.kept(c.package)
        if kept is None:
            raise _err(f"{name} was not made from a ready skeleton, so its joints stay where they are")
        return c, kept

    def _creature_file(self, source: str, tmp: str) -> tuple[Path, bool]:
        """(the mesh file ``source`` names, whether it stands somewhere in the scene already)."""
        if source.startswith(LIBRARY):
            from ..library import props

            key = source[len(LIBRARY) :]
            got = props.nearest(key) if key in props.props() else None
            if got is None:
                raise ValueError("fetch this model in the Library first" if key in props.props() else "the Library has no such model")
            return got[1], False
        if source.startswith(NODE):
            from ..interchange import usd_io
            from ..interchange.gather import _shape_at
            from ..interchange.model import Doc, Node

            doc = Doc()
            node = source[len(NODE) :]
            mesh = _shape_at(self, node, 0.0, doc)["mesh"]
            if mesh is None:
                raise ValueError("that shape has no surface")
            doc.add(Node("shape", -1, np.eye(4), mesh))
            to = Path(tmp) / f"{node.replace('/', '_')}.usdc"
            usd_io.write(doc, to)
            return to, True
        p = Path(source)
        if not p.is_file():
            raise ValueError("no such file")
        return p, False

    def _creature_publish(self, name, template, plan, p, f, room, muscles, look, note, like: str = "") -> tuple[str, list[str]]:
        import shutil

        from . import body_look
        from .core.package import publish

        ch = CR.made(name, plan, p, f, room, muscles)
        package = str(publish(ch, _home(), note=note).path)
        CR.keep(package, plan, template, muscles)
        if like:
            old = Path(like).parent / body_look.FOLDER
            if old.is_dir():  # the same mesh: its look as it was
                shutil.copytree(old, Path(package).parent / body_look.FOLDER)
            return package, []
        return package, _bake(package, p, f, look)


def _home() -> Path:
    from .creator_commands import characters_dir

    return characters_dir()


def _quarter(turn) -> int:
    if turn not in (0, 90, 180, 270):
        raise ValueError(f"turn is 0, 90, 180 or 270, got {turn!r}")
    return int(turn)


def _moved(joints: list[dict], moved: dict) -> list[dict]:
    """A plan's joints with the ones that were moved in their new places; a right joint that went its own way keeps it in "right"."""
    out = []
    for j in joints:
        j = dict(j)
        if j["name"] in moved:
            j["pos"] = list(moved[j["name"]])
        right = moved.get(j["name"][:-2] + ".R") if j.get("mirror") else None
        if right is not None:
            j["right"] = list(right)
        if j.get("right") and np.allclose(j["right"], [-j["pos"][0], *j["pos"][1:]], atol=1e-9):
            del j["right"]
        out.append(j)
    return CR.settled(out)


def _mesh_of(file: Path, look: bool):
    """(points in metres and Z up, triangles, its look or None) of a mesh file."""
    from .import_body import read_body

    with tempfile.TemporaryDirectory(prefix="orrunfx-mesh-") as tmp:
        if file.suffix.lower() == ".obj":
            p, f = read_body(file)
            p = np.asarray(p, float)
            size = np.ptp(p[np.unique(f)], axis=0)
            if size[1] > 1.2 * size[2]:
                p = np.stack([p[:, 0], -p[:, 2], p[:, 1]], 1)
        else:
            from ..interchange.props import body_usd

            file = body_usd(file, tmp)
            p, f = read_body(file)
        got = None
        if look:
            from .look_read import read_look

            try:
                got = read_look(file)
            except Exception as e:  # noqa: BLE001 - an odd texture must not lose the mesh
                got = f"its textures were not brought in: {e or type(e).__name__}"
    p, f = np.asarray(p, float), np.asarray(f, np.int64)
    if len(f) < 4:
        raise ValueError("it holds no surface to speak of")
    return p, f, got


def _standing(p: np.ndarray, f: np.ndarray, turn: int, height_m: float) -> tuple[np.ndarray, np.ndarray]:
    """(the mesh facing the front, its feet on the ground and its middle over the origin, where that origin was)."""
    c, s = {0: (1, 0), 90: (0, 1), 180: (-1, 0), 270: (0, -1)}[_quarter(turn)]
    used = np.unique(f)
    q = np.stack([c * p[:, 0] - s * p[:, 1], s * p[:, 0] + c * p[:, 1], p[:, 2]], 1)
    lo, hi = q[used].min(0), q[used].max(0)
    if not (hi - lo).min() > 0:
        raise ValueError("the mesh is flat")
    at = np.array([0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]), lo[2]])
    q = (q - at) * (height_m / (hi[2] - lo[2]) if height_m else 1.0)
    return q, np.array([c * at[0] + s * at[1], -s * at[0] + c * at[1], at[2]])


def _bake(package: str, p, f, look) -> list[str]:
    from . import body_look

    if look is None:
        return []
    if isinstance(look, str):
        return [look]
    try:
        got = body_look.bake(package, p, f, look, skin=False)
        return list((got or {}).get("notes", []))
    except Exception as e:  # noqa: BLE001 - the creature itself is in
        return [f"its textures were not brought in: {e or type(e).__name__}"]
