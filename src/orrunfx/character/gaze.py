# SPDX-License-Identifier: GPL-3.0-or-later
"""Looking at something: eyes first, the head after them, and the eyes holding the target while the body moves.

``look`` returns the channels of a character's "look at" layer: additive turns of neck and head, and the eyeLook shapes
(which turn the eyeballs and take the lids along, ``face.py``)."""

from __future__ import annotations

import numpy as np

from .face import CHANNEL, TURN

HEAD = ("c_neck", "c_head")
SHARE = (0.4, 0.6)  # how neck and head split the head's turn
MOST_HEAD = (65.0, 45.0)  # degrees sideways, up or down, that neck and head turn together
EYES = {"side": 28.0, "up": 14.0, "down": 20.0}  # degrees people let their eyes turn before the head takes over
SACCADE = 0.05  # seconds the eyes take to get there
HEAD_LATE = 0.10  # seconds the head starts after the eyes
ARM_CLEAR = 0.09  # of the arm's length: how much further from the body than on the captured person


class CantLook(ValueError):
    pass


def _world(c, t: float):
    from splatchar.flesh.pose import world_from_spec

    from ..solvers.character import load_character, pose_at, root_at, root_matrix

    ch = load_character(c)
    w = world_from_spec(ch, pose_at(c, t))
    r = root_at(c, t)
    return ch, w if r is None else np.einsum("ab,jbc->jac", root_matrix(r), w)


def _head(ch, world):
    """(turn of the head from rest (3, 3), joint matrix) in the character's space."""
    i = list(ch.skeleton.joints).index("c_head")
    return world[i, :3, :3] @ np.linalg.inv(ch.skeleton.bind[i])[:3, :3], world[i] @ np.linalg.inv(ch.skeleton.bind[i])


class StillFace:
    """Where the eyes are on someone whose face doesn't move."""

    def __init__(self, eyes: list):
        self.eyes = eyes  # [(name, place)], as face.Face has them


def still_face(c) -> StillFace:
    from ..solvers.character import load_character

    ch = load_character(c)
    names = list(ch.skeleton.joints)
    if not {*HEAD, "l_eye", "r_eye"} <= set(names):
        raise CantLook("this body has no neck, head and eyes to look with")
    return StillFace([(n, np.asarray(ch.skeleton.bind[names.index(n)][:3, 3], float)) for n in ("l_eye", "r_eye")])


def head_place(c, t: float = 0.0) -> np.ndarray:
    """Between the eyes of a character at ``t`` seconds, world metres."""
    ch, w = _world(c, t)
    names = list(ch.skeleton.joints)
    return w[[names.index("l_eye"), names.index("r_eye")], :3, 3].mean(0) + np.asarray(c.position, float)


def angles(d: np.ndarray) -> tuple[float, float]:
    """(degrees towards the person's left, degrees up) of a direction in the head's rest axes."""
    d = np.asarray(d, float)
    return float(np.degrees(np.arctan2(d[0], -d[1]))), float(np.degrees(np.arctan2(d[2], np.hypot(d[0], d[1]))))


def _smooth(x):
    """Minimum jerk from 0 to 1."""
    x = np.clip(x, 0.0, 1.0)
    return x**3 * (10 - 15 * x + 6 * x**2)


def _turns(ch, pose: dict, yaw: float, pitch: float) -> dict[str, np.ndarray]:
    """Euler degrees to add on neck and head so the head turns by ``yaw`` and ``pitch`` (its own rest axes, on top of
    ``pose``): a few Gauss-Newton steps, the least turn that does it, without tilting the head."""
    from scipy.spatial.transform import Rotation

    from splatchar.flesh.pose import world_from_spec

    def turned(x):
        p = {k: np.array(v, float) for k, v in pose.items()}
        for j, part in zip(HEAD, x.reshape(2, 3), strict=True):
            p[j] = p.get(j, np.zeros(3)) + part
        return _head(ch, world_from_spec(ch, p))[0]

    now = turned(np.zeros(6))
    want = Rotation.from_euler("Z", yaw, degrees=True) * Rotation.from_euler("X", -pitch, degrees=True)
    goal = now @ want.as_matrix()
    x = np.zeros(6)
    even = np.diag(1.0 / np.repeat(SHARE, 3))
    for _ in range(6):
        r = turned(x)
        err = np.degrees(Rotation.from_matrix(goal @ r.T).as_rotvec())
        if np.linalg.norm(err) < 1e-3:
            break
        J = np.stack([np.degrees(Rotation.from_matrix(turned(x + e) @ r.T).as_rotvec()) for e in np.eye(6)], 1)
        W = np.linalg.inv(even)
        x = x + W @ J.T @ np.linalg.solve(J @ W @ J.T + 1e-6 * np.eye(3), err)
    return dict(zip(HEAD, x.reshape(2, 3), strict=True))


def look(c, face, target: np.ndarray, start: float, turn: float, end: float, share: float, old: dict, blink: bool):
    """(channels of the layer, what happened). ``start``, ``turn`` and ``end`` in the character's frames."""
    import copy

    from splatchar.flesh.pose import world_from_spec

    from ..anim import keys as K
    from ..anim.curve import value_at
    from .perform import LOOK, _put, _whole, blink_keys

    from ..solvers.character import load_character, pose_at, root_at, root_matrix

    fps = float(c.fps)
    bare = copy.copy(c)
    object.__setattr__(bare, "layers", [x for x in c.layers if x["name"] != LOOK])
    place = np.asarray(c.position, float)
    ch = load_character(c)
    mid = 0.5 * (face.eyes[0][1] + face.eyes[1][1])

    def seen(f, extra):
        """(yaw, pitch) of the target from the eyes, in the head's axes, with ``extra`` turns on neck and head."""
        p = {k: np.array(v, float) for k, v in pose_at(bare, f / fps).items()}
        for j, v in extra.items():
            p[j] = p.get(j, np.zeros(3)) + v
        w = np.einsum("ab,jbc->jac", root_matrix(root_at(bare, f / fps)), world_from_spec(ch, p))
        r, m = _head(ch, w)
        eyes = m[:3, :3] @ mid + m[:3, 3]
        return angles(r.T @ (target - place - eyes)), p

    def was(f):
        return {j: np.array([float(value_at(old[f"{j}.{q}"], f)) if f"{j}.{q}" in old else 0.0 for q in ("rx", "ry", "rz")])
                for j in HEAD}  # fmt: skip

    before = was(start)
    late = start + HEAD_LATE * fps
    (yaw, pitch), pose = seen(late + turn, {})
    if abs(yaw) > 150:
        raise CantLook("the target is behind them; turn the body first")
    hy, hp = (float(np.clip(share * a, -m, m)) for a, m in zip((yaw, pitch), MOST_HEAD, strict=True))
    goal = _turns(ch, pose, hy, hp)
    frames = np.unique(np.r_[start, np.arange(np.ceil(start), np.floor(end) + 1), end])
    out: dict[str, list] = {f"{j}.{q}": [] for j in HEAD for q in ("rx", "ry", "rz")}
    eyes: dict[str, list] = {f"{CHANNEL}eyeLook{d}{side}": [] for d in TURN for side in ("Left", "Right")}
    first = {p: float(value_at(old[p], start)) if p in old else 0.0 for p in eyes}
    worst = 0.0
    for f in frames:
        k = float(_smooth((f - late) / turn))
        now = {j: (1 - k) * before[j] + k * goal[j] for j in HEAD}
        for j in HEAD:
            for q, v in zip(("rx", "ry", "rz"), now[j], strict=True):
                out[f"{j}.{q}"].append(K.make(float(f), round(float(v), 4), "linear"))
        (y, p), _ = seen(f, now)
        if f >= late + turn:
            worst = max(worst, abs(y) - EYES["side"], p - EYES["up"], -p - EYES["down"])
        y, p = float(np.clip(y, -EYES["side"], EYES["side"])), float(np.clip(p, -EYES["down"], EYES["up"]))
        got = float(_smooth((f - start) / (SACCADE * fps)))
        want = {"OutLeft": y / TURN["Out"], "InLeft": -y / TURN["In"], "OutRight": -y / TURN["Out"], "InRight": y / TURN["In"],
                "UpLeft": p / TURN["Up"], "UpRight": p / TURN["Up"], "DownLeft": -p / TURN["Down"], "DownRight": -p / TURN["Down"]}
        for d, v in want.items():
            n = f"{CHANNEL}eyeLook{d}"
            v = float(np.clip(v, 0.0, 1.0))
            eyes[n].append(K.make(float(f), round((1 - got) * first[n] + got * v, 4), "linear"))
    channels = dict(old)
    for n, ks in {**out, **eyes}.items():
        if n in old or any(abs(K.value(k)) > 1e-4 for k in ks):
            channels[n] = _put(old.get(n), ks, start, np.inf)  # the look before this one is over
    for side in ("Left", "Right"):
        n = f"{CHANNEL}eyeBlink{side}"
        if blink or n in old:
            channels[n] = _put(old.get(n), blink_keys(start, fps, 0.65) if blink else [], _whole(old.get(n), start, start)[0], np.inf)
    return channels, {"head_turn": [round(hy, 2), round(hp, 2)], "gaze": [round(yaw, 2), round(pitch, 2)],
                      "short_by": round(worst, 2)}  # fmt: skip


def posture(c, limbs: dict, frame: float) -> dict[str, list]:
    """Channels of a layer that lets the arms hang and the feet stand as they did on the person whose motion was
    captured: retargeting carries over how limbs move from the body's own rest pose, whose arms and legs are spread.
    ``limbs`` {"l_arm" | "r_arm" | "l_leg" | "r_leg": mean direction of the whole limb, person's own axes}."""
    from scipy.spatial.transform import Rotation
    from splatchar.flesh.pose import world_from_spec

    from ..anim import keys as K
    from ..solvers.character import load_character, pose_at

    ch = load_character(c)
    names = list(ch.skeleton.joints)
    base = {k: np.array(v, float) for k, v in pose_at(c, frame / float(c.fps)).items()}
    rest = np.asarray(ch.skeleton.bind)[:, :3, :3]

    def at(add):
        p = {**base}
        for j, v in add.items():
            p[j] = p.get(j, np.zeros(3)) + v
        return world_from_spec(ch, p)

    def turned(w, j):
        i = names.index(j)
        return Rotation.from_matrix(w[i, :3, :3] @ rest[i].T)

    add: dict[str, np.ndarray] = {}
    was = at({})
    for limb, want in limbs.items():
        s, kind = limb.split("_")
        top, end = (f"{s}_uparm", f"{s}_wrist") if kind == "arm" else (f"{s}_upleg", f"{s}_foot")
        a, b = names.index(top), names.index(end)
        want = np.asarray(want, float) / np.linalg.norm(want)
        if kind == "arm":  # clear of the hips, whatever their width
            want[0] += ARM_CLEAR if s == "l" else -ARM_CLEAR
            want /= np.linalg.norm(want)

        def solve(j, goal, w0=was):
            """Euler degrees to add on ``j`` for the world turn ``goal`` of it."""
            x = np.zeros(3)
            for _ in range(8):
                now = turned(at({**add, j: x}), j)
                err = (goal * now.inv()).as_rotvec(degrees=True)
                if np.linalg.norm(err) < 1e-3:
                    break
                J = np.stack([(turned(at({**add, j: x + e}), j) * now.inv()).as_rotvec(degrees=True) for e in np.eye(3)], 1)
                x = x + np.linalg.lstsq(J, err, rcond=1e-4)[0]
            add[j] = x

        d = was[b, :3, 3] - was[a, :3, 3]
        turn, _ = Rotation.align_vectors(want[None], (d / np.linalg.norm(d))[None])
        solve(top, turn * turned(was, top))
        if kind == "leg":  # the sole stays flat
            solve(end, turned(was, end))
        else:  # the hand hangs on from the forearm
            w = at(add)
            elbow, knuckle = names.index(f"{s}_lowarm"), names.index(f"{s}_middle1")
            fore, hand = w[b, :3, 3] - w[elbow, :3, 3], w[knuckle, :3, 3] - w[b, :3, 3]
            turn, _ = Rotation.align_vectors((fore / np.linalg.norm(fore))[None], (hand / np.linalg.norm(hand))[None])
            solve(end, turn * turned(w, end))
    now = at(add)
    feet = [names.index(f"{s}_foot") for s in "lr"]
    up = float(np.mean([was[i, 2, 3] - now[i, 2, 3] for i in feet]))
    out = {f"{j}.{q}": [K.make(0.0, round(float(v), 4), "linear")]
           for j, x in add.items() for q, v in zip(("rx", "ry", "rz"), x, strict=True)}  # fmt: skip
    if any(k.endswith("leg") for k in limbs):
        out["root.z"] = [K.make(0.0, round(up, 5), "linear")]
    return out
