# SPDX-License-Identifier: GPL-3.0-or-later
"""``anim_clean_up``, ``anim_smooth``, ``anim_decimate``, ``anim_fix_flips``, ``anim_bake_channels``: keys made easier to work on
(docs/plans/motion-cleanup.md M3). Mixed into the Engine; the Clean Up menu of the Dope Sheet and Curves calls the same ones.

Frames are the scene's. Every command is one undo step and works on the keys; modifiers stay on top of them."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np

from ..anim import clean as CL
from ..anim import curve as C
from ..anim import keys as K

CLEAN_COMMANDS = ("anim_clean_up", "anim_smooth", "anim_decimate", "anim_fix_flips", "anim_bake_channels")
SNAP = 1e-3
TURNS = ("rotate", "rotation")  # node parameters that hold turns about X, Y and Z in degrees


def _err(msg: str):
    from ..core.commands import CommandError

    return CommandError(msg)


def _num(name: str, v, lo: float, hi: float, whole: bool = False) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not lo <= v <= hi or (whole and int(v) != v):
        raise _err(f"{name}: a {'whole ' if whole else ''}number from {lo:g} to {hi:g}; got {v!r}")
    return v


class CleanCommands:
    if TYPE_CHECKING:
        scene: Any
        _undo: list
        actor: str

        def _find(self, name: str) -> Any: ...
        def _checkpoint(self, label: str) -> None: ...
        def _anim_owner(self, path: str) -> tuple[str, str, str, Any]: ...
        def _anim_store(self, owner: str | None = None) -> dict: ...
        def _channel_now(self, kind, target, obj, path) -> Any: ...
        def _fps_scale(self, kind, obj) -> float: ...
        def _as_curves(self, c) -> None: ...
        def _tools_on(self, name: str) -> Any: ...
        def _tools_done(self, c) -> None: ...
        def _merge_steps(self, last) -> int | None: ...
        _edit_character_keys: Any
        set_expression: Any
        def anim_edit_keys(self, edits: dict, blend: str | None = None) -> dict: ...
        def anim_set_channel(self, path: str, extrapolation: str | None = None, modifiers: list | None = None) -> dict: ...

    # -- helpers -----------------------------------------------------------------------------------------------------------
    def _clean_paths(self, channels) -> list[str]:
        """Channel paths, from paths and names of owners (every keyed channel of theirs)."""
        given = [channels] if isinstance(channels, str) else channels
        if not isinstance(given, (list, tuple)) or not given or not all(isinstance(p, str) for p in given):
            raise _err("channels: a channel path, the name of a character or node, or a list of them")
        out: list[str] = []
        for p in given:
            if "/" in p:
                out.append(p)
                continue
            mine = [k for k in self._anim_store(p)["channels"] if k.startswith(f"{p}/")]
            if not mine:
                raise _err(f"{p!r} has no keyed channels")
            out += mine
        return list(dict.fromkeys(out))

    def _clean_open(self, channels) -> list[dict]:
        """Each channel as {path, kind, obj, keys, s (its frames per scene frame), Y (keys, components), many}."""
        out = []
        for path in self._clean_paths(channels):
            kind, owner, target, obj = self._anim_owner(path)
            ch = self._channel_now(kind, target, obj, path)
            keys = C.channel_parts(ch)[0] if ch is not None else []
            if not keys:
                raise _err(f"{path} has no keys")
            Y = np.array([np.atleast_1d(np.asarray(K.value(k), float)) for k in keys])
            out.append({"path": path, "kind": kind, "owner": owner, "target": target, "obj": obj, "keys": keys, "ch": ch,
                        "s": self._fps_scale(kind, obj), "Y": Y, "many": isinstance(K.value(keys[0]), (list, tuple))})  # fmt: skip
        return out

    @staticmethod
    def _clean_span(x: dict, start, end) -> tuple[float, float]:
        """The first and last key of a channel, or the part asked for, in the channel's own frames."""
        for n, v in (("start", start), ("end", end)):
            if v is not None:
                _num(n, v, -1e6, 1e6)
        a, b = K.frame(x["keys"][0]), K.frame(x["keys"][-1])
        return max(a, start * x["s"]) if start is not None else a, min(b, end * x["s"]) if end is not None else b

    @staticmethod
    def _clean_reader(x: dict):
        def at(t):
            return np.array([np.atleast_1d(np.asarray(C.value_at(x["keys"], float(f)), float)) for f in np.ravel(t)])

        return at

    @staticmethod
    def _with_values(x: dict, rows, Y, down=()) -> list:
        """The channel's keys with new values on ``rows``; interpolation and handles stay, but turned over on the rows ``down``."""
        out = [K.copy(k) for k in x["keys"]]
        for n, (i, y) in enumerate(zip(rows, Y, strict=True)):
            f, _, it = K.parts(out[i])
            ex = K.extras(out[i])
            if n in down:
                for side in ("hl", "hr"):
                    if side in ex:
                        dx, dy = ex[side]
                        ex[side] = [dx, [dy[0], -dy[1], *dy[2:]] if isinstance(dy, (list, tuple)) else -dy]
            out[i] = K.make(f, [float(v) for v in y] if x["many"] else float(y[0]), it, **ex)
        return out

    def _clean_write(self, label: str, new: dict[str, list], rows: list[dict], blend: str | None = None) -> None:
        """Keys (in each channel's own frames) written as one undo step."""
        s = {x["path"]: x["s"] for x in rows}
        self._as_one_step(label, lambda: self.anim_edit_keys({p: K.scale_time(ks, 1.0 / s[p]) if s[p] != 1.0 else ks for p, ks in new.items()}, blend))

    def _as_one_step(self, label: str, do) -> Any:
        """Several edits as one undo step called ``label``."""
        last = self._undo[-1] if self._undo else None
        got = do()
        i = self._merge_steps(last)
        if i is not None:
            who = f"{self.actor}: " if self.actor else ""
            self._undo[i] = (who + label, self._undo[i][1])
        return got

    # -- commands ------------------------------------------------------------------------------------------------------------
    def anim_fix_flips(self, channels: str | list[str], start: float | None = None, end: float | None = None) -> dict[str, Any]:
        """Repair turns that jump between keys though the pose does not (Blender's Discontinuity filter): whole turns of 360 degrees,
        and the other way to write the same turn (x + 180, 180 - y, z + 180). The pose at every key stays exactly what it is; what
        plays between two keys no longer spins round. Keys after ``end`` are written to go on from there. ``channels``: a character or node, or channel paths; X, Y and Z that are keyed on
        the same frames are repaired together. Channels that are no angles are left alone. One undo step."""
        rows = self._clean_open(channels)
        new, fixed = {}, 0
        by: dict[str, dict[str, dict]] = {}
        for x in rows:
            head, _, axis = x["target"].rpartition(".")
            if x["kind"] == "rig_pose" and x["Y"].shape[1] == 3:
                by[x["path"]] = {"xyz": x}
            elif x["kind"] == "character" and axis in ("rx", "ry", "rz", "yaw") or x["kind"] == "node" and head in TURNS and axis in ("x", "y", "z"):
                by.setdefault(f"{x['owner']}/{head}" if axis != "yaw" else x["path"], {})[axis[-1]] = x
        for group in by.values():
            xs = list(group.values())
            inside = [[i for i, k in enumerate(x["keys"]) if self._within(x, K.frame(k), start, None)] for x in xs]
            many = [sum(self._within(x, K.frame(x["keys"][i]), start, end) for i in rows_) for x, rows_ in zip(xs, inside, strict=True)]
            if not all(many):
                continue
            down: set[int] = set()
            frames = [[K.frame(x["keys"][i]) for i in rows_] for x, rows_ in zip(xs, inside, strict=True)]
            if set(group) == {"x", "y", "z"} and frames[0] == frames[1] == frames[2]:
                xs, inside = [group[a] for a in "xyz"], [inside[0]] * 3
                E = np.hstack([x["Y"][inside[0]] for x in xs])
                fine = self._unflipped(E, many[0])
                down = set(np.flatnonzero(CL.mirrored(E, fine)).tolist())
                got = np.split(fine, 3, axis=1)
            elif "xyz" in group:
                E = xs[0]["Y"][inside[0]]
                got = [self._unflipped(E, many[0])]
                down = set(np.flatnonzero(CL.mirrored(E, got[0])).tolist())
            else:
                got = []
                for x, i, n in zip(xs, inside, many, strict=True):
                    y = x["Y"][i, 0]
                    fine = CL.unwrap(y[:n])
                    got.append(np.r_[fine, y[n:] + fine[-1] - y[n - 1]][:, None])
            changed = np.zeros(max(map(len, inside), default=0), bool)
            for x, i, y, n in zip(xs, inside, got, many, strict=True):
                off = np.abs(y - x["Y"][i]).max(1) > 1e-6 if len(i) else np.zeros(0, bool)
                if off.any():
                    new[x["path"]] = self._with_values(x, i, y, down if "xyz" in group or x is group.get("y") else ())
                    changed[:n] |= off[:n]
            fixed += int(changed.sum())
        if new:
            self._clean_write("fix flips", new, rows)
        return {"channels": len(new), "keys_fixed": fixed}

    @staticmethod
    def _unflipped(E, n: int) -> np.ndarray:
        """The first ``n`` turns repaired, and the rest going on from there as they did."""
        fine = CL.unflip(E[:n])
        return np.vstack([fine, CL.carried_on(E[n:], E[n - 1], fine[-1])]) if len(E) > n else fine

    @staticmethod
    def _within(x: dict, f: float, start, end) -> bool:
        return (start is None or f >= start * x["s"] - SNAP) and (end is None or f <= end * x["s"] + SNAP)

    def anim_smooth(self, channels: str | list[str], method: str = "gaussian", factor: float = 1.0, sigma: float = 2.0,
                    width: int = 6, cutoff: float = 3.0, order: int = 4, samples: int = 1, blend_in_out: float = 0.0,
                    start: float | None = None, end: float | None = None) -> dict[str, Any]:  # fmt: skip
        """Take the shake out of keys, as Blender's Graph Editor does: the same keys, evened out values. ``method`` "gaussian": each key
        becomes the mean of the curve around it (``sigma`` frames wide, looking ``width`` frames to either side); "butterworth": what
        shakes faster than ``cutoff`` times a second goes (``order`` steeper, ``samples`` a frame, ``blend_in_out`` frames over which it
        comes in at the ends). ``factor`` 0 to 1: how much of it. ``channels``: a character or node, or channel paths; ``start`` and
        ``end`` limit it to some keys. For a whole captured motion use anim_clean_up. One undo step."""
        _num("factor", factor, 0.0, 1.0), _num("sigma", sigma, 0.001, 128), _num("width", width, 1, 256, True)
        _num("cutoff", cutoff, 1e-3, 1e4), _num("order", order, 1, 16, True), _num("samples", samples, 1, 32, True), _num("blend_in_out", blend_in_out, 0, 1e5)
        if method not in ("gaussian", "butterworth"):
            raise _err("method: gaussian or butterworth")
        rows, new, most = self._clean_open(channels), {}, 0.0
        for x in rows:
            a, b = self._clean_span(x, start, end)
            i = [n for n, k in enumerate(x["keys"]) if a - SNAP <= K.frame(k) <= b + SNAP]
            if len(i) < 3:
                continue
            f, s = [K.frame(x["keys"][n]) for n in i], x["s"]
            at = self._clean_reader(x)
            try:
                if method == "gaussian":
                    y = CL.gaussian(at, f, (f[0], f[-1]), sigma * s, max(1, round(width * s)), factor)
                else:
                    y = CL.butterworth(at, f, (f[0], f[-1]), float(self.scene.settings.fps) * s, cutoff, int(order), int(samples), factor, blend_in_out * s)
            except CL.CleanError as e:
                raise _err(f"{x['path']}: {e}") from None
            if x["target"].startswith("muscle:"):
                y = np.clip(y, 0.0, 1.0)
            most = max(most, float(np.abs(y - x["Y"][i]).max()))
            new[x["path"]] = self._with_values(x, i, y)
        if not new:
            raise _err("nothing to smooth: a channel needs three keys or more in the range")
        self._clean_write("smooth keys", new, rows)
        return {"channels": len(new), "most_changed": round(most, 6)}

    def anim_decimate(self, channels: str | list[str], mode: str = "error", allowed: float = 0.5, ratio: float = 0.5, threshold: float = 0.001,
                      together: bool | None = None, start: float | None = None, end: float | None = None) -> dict[str, Any]:  # fmt: skip
        """Fewer keys, the same motion. ``mode`` "error": the fewest keys found whose curve stays within ``allowed`` of the old one on
        every frame and between them (in the channel's own units); "ratio": this share of the keys at most, as near as they get; "clean": only the keys
        that say what the keys around them say, within ``threshold`` (Blender's Clean Keyframes). The new keys are Bezier keys
        with aligned handles, and a character plays its curves as drawn from then on. ``together``: channels of one owner share the
        same key frames (left out: yes for a character, so its keys stay whole poses). With ``start`` or ``end`` the rest plays as before.
        One undo step."""
        if mode not in ("error", "ratio", "clean"):
            raise _err("mode: error, ratio or clean")
        _num("allowed", allowed, 1e-9, 1e9), _num("ratio", ratio, 0.001, 1.0), _num("threshold", threshold, 0.0, 1e9)
        rows, new = self._clean_open(channels), {}
        groups: dict[Any, list[dict]] = {}
        for x in rows:
            one = (x["kind"] == "character" and not x["target"].startswith("muscle:")) if together is None else bool(together)
            groups.setdefault(x["owner"] if one else x["path"], []).append(x)
        before = sum(len(x["keys"]) for x in rows)
        for xs in groups.values():
            spans = [self._clean_span(x, start, end) for x in xs]
            if mode == "clean":
                self._cleaned(xs, spans, threshold, new)
                continue
            xs = [x for x in xs if any(K.interp(k) != "constant" for k in x["keys"][:-1])]  # steps are no curve
            spans = [self._clean_span(x, start, end) for x in xs]
            a, b = min((p[0] for p in spans), default=0.0), max((p[1] for p in spans), default=0.0)
            if b - a < 2.0:
                continue
            had = sorted({round(K.frame(k), 6) for x in xs for k in x["keys"] if a - SNAP <= K.frame(k) <= b + SNAP})
            if len(had) < 3:
                continue
            a, b = had[0], had[-1]
            whole = sorted({*had, *np.arange(math.ceil(a), math.floor(b) + 1, dtype=float)})
            t = np.array(sorted({*whole, *(np.arange(math.ceil(4 * a), math.floor(4 * b) + 1) / 4.0)}))  # between the frames too
            t = t[np.r_[True, np.diff(t) > SNAP]]
            can = np.abs(t[:, None] - np.array(whole)[np.clip(np.searchsorted(whole, t)[:, None] + [[-1, 0]], 0, len(whole) - 1)]).min(1) <= SNAP
            Y = np.hstack([self._clean_reader(x)(t) for x in xs])
            try:
                if mode == "error":
                    fit = CL.fewer(t, Y, allowed, can=can)
                else:
                    fit = CL.fewer_by_count(t, Y, max(2, math.floor(ratio * len(had) + 1e-9)), np.maximum(np.ptp(Y, axis=0), 1e-6), can)
            except CL.CleanError as e:
                raise _err(f"{xs[0]['path']}: {e}") from None
            if len(fit.at) >= len(had):
                continue
            col, off = 0, np.abs(CL.curve_of(t, fit) - Y)
            for x in xs:
                n = x["Y"].shape[1]
                rough = [i for i in range(len(fit.at) - 1) if mode == "error" and off[fit.at[i] : fit.at[i + 1] + 1, col : col + n].max() > allowed]
                parts: list[Any] = [CL.keys_of(t, fit, col + c) for c in range(n)]
                col += n
                keys: Any = parts[0] if not x["many"] else [
                    K.make(p[0]["f"], [q["v"] for q in p], "bezier", hl=[p[0]["hl"][0], [q["hl"][1] for q in p]],
                           hr=[p[0]["hr"][0], [q["hr"][1] for q in p]], ht="aligned") for p in zip(*parts, strict=True)]  # fmt: skip
                for i in rough:  # a corner no smooth key can follow: this piece stays as it was
                    old = C.held_at(C.held_at(x["keys"], K.frame(keys[i])), K.frame(keys[i + 1]))
                    p, q = (next((k for k in old if abs(K.frame(k) - K.frame(keys[i + s])) <= SNAP), None) for s in (0, 1))
                    if p is None or q is None:
                        continue
                    ex = {**K.extras(keys[i]), **{s: v for s, v in K.extras(p).items() if s in ("hr", "e")}, "ht": "free"}
                    keys[i] = K.make(K.frame(keys[i]), K.value(keys[i]), K.interp(p), **ex)
                    ex = {**K.extras(keys[i + 1]), **{s: v for s, v in K.extras(q).items() if s == "hl"}, "ht": "free"}
                    keys[i + 1] = K.make(K.frame(keys[i + 1]), K.value(keys[i + 1]), K.interp(keys[i + 1]), **ex)
                if x["target"].startswith("muscle:"):
                    keys = [K.make(k["f"], min(max(k["v"], 0.0), 1.0), K.interp(k), **K.extras(k)) for k in keys]
                old = C.held_at(C.held_at(x["keys"], a), b)  # what comes before and after plays as it did
                rest = [k for k in old if K.frame(k) < a - SNAP or K.frame(k) > b + SNAP]
                first, last = (next((k for k in old if abs(K.frame(k) - f) <= SNAP), None) for f in (a, b))
                if first is not None and K.frame(old[0]) < a - SNAP and "hl" in (ex := K.extras(first)):
                    keys[0] = K.make(K.frame(keys[0]), K.value(keys[0]), K.interp(keys[0]), **{**K.extras(keys[0]), "hl": ex["hl"], "ht": "free"})
                if last is not None and K.frame(old[-1]) > b + SNAP:
                    ex = {**K.extras(keys[-1]), **{n: v for n, v in K.extras(last).items() if n in ("hr", "e")}, "ht": "free"}
                    keys[-1] = K.make(K.frame(keys[-1]), K.value(keys[-1]), K.interp(last), **ex)
                new[x["path"]] = sorted([*rest, *keys], key=K.frame)
        if new:
            self._clean_write("fewer keys", new, rows, "curves" if any(x["kind"] == "character" for x in rows) else None)
        after = sum(len(new.get(x["path"], x["keys"])) for x in rows)
        return {"channels": len(new), "keys_before": before, "keys": after}

    @staticmethod
    def _cleaned(xs: list[dict], spans, threshold: float, new: dict) -> None:
        """Blender's Clean Keyframes: on channels that are keyed on the same frames a key goes only if it says nothing in any."""
        same: dict[tuple, list] = {}
        for x, (a, b) in zip(xs, spans, strict=True):
            i = [n for n, k in enumerate(x["keys"]) if a - SNAP <= K.frame(k) <= b + SNAP]
            same.setdefault(tuple(K.frame(x["keys"][n]) for n in i), []).append((x, i))
        for frames, group in same.items():
            if len(frames) < 3:
                continue
            keep = CL.needless(frames, np.hstack([x["Y"][i] for x, i in group]), threshold)
            if keep.all():
                continue
            for x, i in group:
                gone = {n for n, stays in zip(i, keep, strict=True) if not stays}
                new[x["path"]] = [K.copy(k) for n, k in enumerate(x["keys"]) if n not in gone]

    def anim_bake_channels(self, channels: str | list[str], start: float | None = None, end: float | None = None, step: float = 1.0,
                           interpolation: str = "linear", bake_modifiers: bool = True, remove_outside: bool = False) -> dict[str, Any]:  # fmt: skip
        """Key what channels play, one key every ``step`` frames from ``start`` to ``end`` (left out: their first to last key). With
        ``bake_modifiers`` smoothing, lag, springs, cycles and the rest go into the keys and come off the channel; without it only the
        keys' own curve is sampled and they stay on. An expression goes into the keys with them. ``remove_outside``: keys before and after go. For a character's layers and live
        in-betweens use anim_bake. One undo step."""
        _num("step", step, 0.01, 1e5)
        if interpolation not in K.INTERPOLATIONS:
            raise _err(f"interpolation: one of {', '.join(K.INTERPOLATIONS)}")
        from ..core import nodegraph as G

        rows, new = self._clean_open(channels), {}
        g, fps, said = G.Graph(self.scene.graph or G.empty()), float(self.scene.settings.fps), []
        for x in rows:
            a, b = K.frame(x["keys"][0]) / x["s"], K.frame(x["keys"][-1]) / x["s"]
            for n, v in (("start", start), ("end", end)):
                if v is not None:
                    _num(n, v, -1e6, 1e6)
            a, b = a if start is None else start, b if end is None else end
            if b < a or (b - a) / step > K.MAX_KEYS:
                raise _err(f"{x['path']}: end comes after start, and at most {K.MAX_KEYS} keys")
            read = x["ch"] if bake_modifiers else x["keys"]
            f = np.arange(int(math.floor((b - a) / step + 1e-6)) + 1) * step + a
            keys = []
            if speaks := bake_modifiers and x["kind"] == "node" and bool((g.nodes[x["owner"]].get("expr") or {}).get(x["target"])):
                said.append(x)
            for q in f:
                v: Any = g.channel_value(x["owner"], x["target"], float(q), fps) if speaks else C.value_at(read, float(q) * x["s"])
                keys.append(K.make(float(q) * x["s"], [float(c) for c in v] if x["many"] else float(v), interpolation))
            rest = [] if remove_outside else [K.copy(k) for k in x["keys"] if K.frame(k) < a * x["s"] - SNAP or K.frame(k) > f[-1] * x["s"] + SNAP]
            new[x["path"]] = sorted([*rest, *keys], key=K.frame)

        def do():
            self._clean_write("bake", new, rows, "curves" if any(x["kind"] == "character" for x in rows) else None)
            for x in said:
                param, _, comp = x["target"].partition(".")
                self.set_expression(x["owner"], param, "", comp or None)
            if bake_modifiers:
                for x in rows:
                    if isinstance(x["ch"], dict) and (x["ch"].get("modifiers") or x["ch"].get("extrapolation", "hold") != "hold"):
                        self.anim_set_channel(x["path"], extrapolation="hold", modifiers=[])

        self._as_one_step("bake channels", do)
        return {"channels": len(new), "keys": sum(map(len, new.values()))}

    def anim_clean_up(self, name: str, shake: float = 1.0, sigma: float = 0.7, allowed: float = 2.0, allowed_move: float | None = None,
                      keys: int | None = None, feet: bool = True, start: float | None = None, end: float | None = None) -> dict[str, Any]:  # fmt: skip
        """Make a captured motion of character ``name`` clean and easy to change by hand, in one step: flips repaired, shake taken out,
        few keys, each a whole pose, and the feet standing still where they stand. ``shake``: how strongly to take out what each joint
        does by itself while the body moves as one (0 none, 1 usual; how much shake there is is worked out from the motion, so a
        calm one stays as it is). ``sigma``: frames of light smoothing after that (0 none; more is softer). ``allowed``: degrees any
        joint may stray through having fewer keys (0 keeps a key on every frame), ``allowed_move`` the same for the hips in metres (left
        out: 5 mm a degree). ``keys``: at most this many instead. Layers stay as they are on top; live in-betweens in the range become
        keys. The character plays its curves as drawn afterwards. Answers the numbers before and after. One undo step."""
        from ..character import clean_motion as CM
        from ..character import motion as M

        _num("shake", shake, 0.0, 5.0), _num("sigma", sigma, 0.0, 50.0), _num("allowed", allowed, 0.0, 90.0)
        if allowed_move is not None:
            _num("allowed_move", allowed_move, 0.0, 10.0)
        if keys is not None:
            _num("keys", keys, 2, K.MAX_KEYS, True)
        c, lim, s = self._tools_on(name)
        there = sorted(k.time * c.fps for k in c.keys)
        if len(there) < 3:
            raise _err(f"{name} has fewer than three keys: there is no motion to clean up")
        a = max(there[0], start * s) if start is not None else there[0]
        b = min(there[-1], end * s) if end is not None else there[-1]
        if b - a < 4.0:
            raise _err("the range needs at least 4 frames of motion")
        fr = np.arange(int(round((b - a))) + 1) * ((b - a) / round(b - a)) + a
        was = CM.taken(c, lim, fr)
        before = M.score(c, a, b, lim)
        m = CM.as_one(lim, was, 1.5 * shake) if shake > 0.0 else was
        if sigma > 0.0:
            m = CM.steady(m, float(c.fps), sigma=sigma * s)
        stands: list = []
        if feet:
            m, stands = CM.planted(c, lim, m)
        ends = (a > there[0] + SNAP, b < there[-1] - SNAP)
        if any(ends):
            m = CM.joined(lim, m, was, ends)
        size = max(float(allowed), 1e-4)
        move = 0.005 * size if allowed_move is None else max(float(allowed_move), 1e-6)
        fit: Any = CM.lighter(lim, m, stands, size, move, None if keys is None else int(keys))
        moves = bool(np.abs(m.root).max() > 1e-9) or any(k.root is not None for k in c.keys)
        new = CM.channels(fit, moves)

        def do():
            self._checkpoint("clean up")
            c.live = [x for x in c.live if x["end"] <= a + SNAP or x["start"] >= b - SNAP]
            self._as_curves(c)
            chans = dict(c.channels)
            for t in {*new, *(t for t in chans if not t.startswith("muscle:"))}:
                old = chans.get(t)
                rest = [k for k in (C.channel_parts(old)[0] if old is not None else []) if K.frame(k) < a - SNAP or K.frame(k) > b + SNAP]
                ks = sorted([*rest, *new.get(t, [])], key=K.frame)
                if ks:
                    chans[t] = dict(old, keys=ks) if isinstance(old, dict) else ks
                else:
                    chans.pop(t, None)
            self._edit_character_keys(c, chans, "curves", [])
            self._tools_done(c)

        self._as_one_step(f"clean up {name}", do)
        after = M.score(c, a, b, lim)
        pick = lambda q: {"foot_slide_mm": q["worst_slide_mm"], "jerk": q["jerk"], "limit_breaks": q["limit_breaks"]}  # noqa: E731
        return {"name": name, "keys_before": sum(a - SNAP <= f <= b + SNAP for f in there), "keys": len(fit.fit.at), "before": pick(before), "after": pick(after)}


__all__ = ["CLEAN_COMMANDS", "CleanCommands"]
