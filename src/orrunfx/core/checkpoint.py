# SPDX-License-Identifier: GPL-3.0-or-later
"""Solver checkpoints: save a running simulation's whole state and carry on from it later, bit for bit.

A checkpoint walks the simulation's objects (the scheduler, the coupler and every solver, and the Orrun FX
and Newton objects they hold) and keeps every Warp array, numpy array and plain number it finds, by its
attribute path ("solvers/rigid/state_0/body_q"). Restoring walks a freshly built simulation of the same scene
the same way and writes the saved values back: arrays are copied into the existing buffers (recorded frame
graphs and meshes keep pointing at them), numbers are set again. Solvers need no code for this; a solver
with state that lives outside those types (a solver process, a file) is not checkpointed and says so through
``supports``.

Checkpoints go into the crash-safe frame cache (core/framecache.py) next to the recorded frames, under names
``ckpt/<path>``; an array that did not change since the previous checkpoint is not written again, so the
model's constant arrays cost disk once.
"""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np
import warp as wp
from warp._src.codegen import StructInstance

PREFIX = "ckpt/"
MAX_DEPTH = 8
_SCALARS = (bool, int, float, str, type(None))
_WALK_MODULES = ("orrunfx.", "newton.", "splatchar.")
_SKIP_MODULES = ("orrunfx.scene",  # the scene is saved by itself; solvers only point at it
                 "orrunfx.simkit")  # Vulkan handles and recordings (state is copied out by before_checkpoint)


# never saved or restored: where the artist looked (core/activity.py freezes regions out of view). A resumed run
# starts with every region awake, like a fresh one, so it does not depend on the camera of the run that saved it.
SKIP_PATHS = ("scheduler/activity",)


class CheckpointError(RuntimeError):
    pass


def supports(sim) -> list[str]:
    """Solvers whose state a checkpoint cannot hold (they keep it outside this process)."""
    return [n for n, s in sim.solvers.items() if getattr(s, "checkpointable", True) is False]


def _walkable(v) -> bool:
    if isinstance(v, StructInstance):  # a Warp struct holds arrays a kernel reads: keep it pointing right
        return True
    mod = type(v).__module__ or ""
    return mod.startswith(_WALK_MODULES) and not mod.startswith(_SKIP_MODULES) and hasattr(v, "__dict__")


def _plain(v) -> bool:
    """A list or tuple of plain numbers is one value (its length can change between frames)."""
    return isinstance(v, (list, tuple)) and type(v) in (list, tuple) and all(isinstance(x, _SCALARS) for x in v)


def _items(v):
    if isinstance(v, dict):
        return [(str(k), x) for k, x in v.items() if isinstance(k, (str, int))]
    if isinstance(v, (list, tuple)):
        return [(str(i), x) for i, x in enumerate(v)]
    borrowed = getattr(type(v), "ckpt_borrowed", ())  # another solver, handed over again before every step: its own
    # path has to reach it, or its state would sit too deep to be walked
    return [(k, x) for k, x in vars(v).items() if not k.startswith("__") and k != "_ctype" and k not in borrowed]


def _walk(root, visit) -> None:
    """Calls visit(path, value) for every array or number under root, depth first in attribute order; each
    object is visited once (the first path that reaches it), so a fresh build of the same scene gives the same
    paths."""
    seen: set[int] = set()

    def rec(path: str, v, depth: int) -> None:
        if path.startswith(SKIP_PATHS):
            return
        if isinstance(v, (wp.array, np.ndarray, np.generic)) or isinstance(v, _SCALARS) or _plain(v):
            visit(path, v)
            return
        if depth >= MAX_DEPTH or id(v) in seen:
            return
        if isinstance(v, (dict, list, tuple)) or _walkable(v):
            seen.add(id(v))
            for k, x in _items(v):
                rec(f"{path}/{k}" if path else k, x, depth + 1)

    rec("", root, 0)


def _roots(sim) -> dict:
    return {"scheduler": sim.scheduler}


def snapshot(sim) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """(arrays, scalars) of the simulation's whole state, by path."""
    bad = supports(sim)
    if bad:
        raise CheckpointError(f"the {', '.join(bad)} solver keeps its state outside Orrun FX")
    arrays: dict[str, np.ndarray] = {}
    scalars: dict[str, Any] = {}

    def visit(path, v):
        if isinstance(v, wp.array):
            arrays[path] = v.numpy().copy() if v.size else np.zeros((0,), np.uint8)
        elif isinstance(v, (np.ndarray, np.generic)):
            if np.asarray(v).dtype != object:
                arrays[path] = np.array(v, copy=True)
        else:
            scalars[path] = v

    wp.synchronize_device(sim.device)
    _hook(_roots(sim), "before_checkpoint")
    _walk(_roots(sim), visit)
    return arrays, scalars


def restore(sim, arrays: dict[str, np.ndarray], scalars: dict[str, Any], keep=()) -> None:
    """Write a snapshot back into a simulation built from the same scene. Raises CheckpointError when the
    two do not match (a different scene, solver or version). ``keep``: paths that keep this build's values (state a
    solver made from an edited scene's keys when it was built: see ``build_digests``)."""
    keep = set(keep)
    arrays = {k: v for k, v in arrays.items() if not k.startswith(SKIP_PATHS)}
    scalars = {k: v for k, v in scalars.items() if not k.startswith(SKIP_PATHS)}
    found: set[str] = set(p for p in keep if p in arrays or p in scalars)
    sets: list[tuple[str, Any]] = []
    swaps: list[tuple[str, Any]] = []  # buffers that grew or shrank since the fresh build: new ones
    replaced: dict[int, Any] = {}

    def visit(path, v):
        if path in keep:
            return
        if id(v) in replaced:  # another path to a buffer already replaced
            swaps.append((path, replaced[id(v)]))
            found.add(path)
            return
        if isinstance(v, wp.array):
            a = arrays.get(path)
            if a is None:
                return
            if v.size == 0 and a.size == 0:
                found.add(path)
                return
            want = v.numpy().dtype
            if a.dtype != want and a.dtype.kind == "V" and a.dtype.itemsize == want.itemsize:
                a = a.view(want)  # an array of Warp structs, read back from a file as raw records
            if a.shape != v.numpy().shape:
                new = wp.array(a, dtype=v.dtype, device=v.device)
                replaced[id(v)] = new
                swaps.append((path, new))
            else:
                v.assign(a)
            found.add(path)
        elif isinstance(v, np.ndarray):
            a = arrays.get(path)
            if a is not None and v.dtype != object:
                if a.dtype != v.dtype and a.dtype.kind == "V" and a.dtype.itemsize == v.dtype.itemsize:
                    a = a.view(v.dtype)
                if a.shape != v.shape or a.dtype != v.dtype:
                    new = a.copy()
                    replaced[id(v)] = new
                    swaps.append((path, new))
                elif v.flags.writeable:
                    v[...] = a
                elif not np.array_equal(v, a, equal_nan=v.dtype.kind in "fc"):  # a constant: must already match
                    raise CheckpointError(f"{path}: a read-only array differs from the checkpoint")
                found.add(path)
        elif path in scalars or path in arrays:
            sets.append((path, v))

    _walk(_roots(sim), visit)
    found.update(path for path, _ in sets)
    missing = (set(arrays) | set(scalars)) - found
    if missing:
        raise CheckpointError(f"the simulation has no {sorted(missing)[0]} (and {len(missing) - 1} more)")
    try:
        for path, new in swaps:
            _set(sim, path, new)
        for path, old in sets:  # numbers (and numpy scalars) are replaced, not changed in place
            new = arrays[path][()] if isinstance(old, np.generic) and path in arrays else scalars.get(path, old)
            if isinstance(old, (list, tuple)) and isinstance(new, (list, tuple)):
                new = type(old)(new)
            if _equal(new, old):  # unchanged: leave it (settings objects may be frozen)
                continue
            if isinstance(old, (int, float)) and not isinstance(old, bool) and isinstance(new, (int, float)):
                new = type(old)(new)  # numpy float64 and friends come back from a file as plain numbers
            elif isinstance(old, str) and type(old) is not str and isinstance(new, str):
                new = type(old)(new)
            _set(sim, path, new)
    except (AttributeError, TypeError, ValueError, IndexError, KeyError) as e:  # frozen settings differ, ...
        raise CheckpointError(f"the checkpoint does not fit this simulation: {e}") from None
    sim.scheduler.graph = None  # record the frame graph again, from the restored buffers
    _after_restore(_roots(sim))
    wp.synchronize_device(sim.device)


def _equal(a, b) -> bool:
    if isinstance(a, bool) or isinstance(b, bool) or a is None or b is None:
        return a is b or (type(a) is type(b) and a == b)
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return a == b or (a != a and b != b)
    if isinstance(a, str) and isinstance(b, str):
        return str.__eq__(a, b) is True or a == b  # an enum of strings comes back from a file as its value
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_equal(x, y) for x, y in zip(a, b, strict=True))
    return type(a) is type(b) and a == b


def _set(sim, path: str, value) -> None:
    parts = path.split("/")
    chain = [_roots(sim)]
    for p in parts[:-1]:
        cur = chain[-1]
        chain.append(cur[_key(cur, p)] if isinstance(cur, (dict, list, tuple)) else getattr(cur, p))
    # rebuild tuples on the way back up (they cannot change in place)
    value_ = value
    for i in range(len(parts) - 1, -1, -1):
        cur, p = chain[i], parts[i]
        if isinstance(cur, tuple):
            lst = list(cur)
            lst[int(p)] = value_
            value_ = type(cur)(lst) if type(cur) is tuple else type(cur)(*lst)
            continue
        if isinstance(cur, (dict, list)):
            cur[_key(cur, p)] = value_
        else:
            setattr(cur, p, value_)
        return


def _key(container, p: str):
    if isinstance(container, (list, tuple)):
        return int(p)
    return p if p in container else int(p)


def _after_restore(root) -> None:
    """Refit every Warp mesh (its BVH follows the restored points) and call ``after_restore()`` on any object
    that has one (state derived from the arrays, such as a solver's kinematic-body cache)."""
    _hook(root, "after_restore")


def _hook(root, name: str) -> None:
    """Call ``name()`` on every object under root that has it: ``before_checkpoint`` lets state that lives on
    another GPU API (the Slang sims' buffers) copy itself into numpy arrays the walk keeps; ``after_restore``
    writes it back and rebuilds what derives from the arrays. Warp meshes are refitted after a restore."""
    seen: set[int] = set()

    def rec(v, depth):
        if isinstance(v, wp.Mesh):
            if name == "after_restore":
                v.refit()
            return
        hook = getattr(v, name, None) if _walkable(v) else None
        if callable(hook):
            hook()
        if depth >= MAX_DEPTH or id(v) in seen:
            return
        if isinstance(v, (dict, list, tuple)) or _walkable(v):
            seen.add(id(v))
            for _, x in _items(v):
                rec(x, depth + 1)

    rec(root, 0)


# -- in the frame cache ------------------------------------------------------------------------------------
def _digest(a: np.ndarray) -> bytes:
    return hashlib.blake2b(np.ascontiguousarray(a).view(np.uint8).data, digest_size=16).digest() + \
        repr((a.dtype.str, a.shape)).encode()


class CheckpointWriter:
    """Writes checkpoints into an open frame cache writer, each array only when it changed."""

    def __init__(self):
        self._last: dict[str, bytes] = {}

    def write(self, writer, frame: int, sim) -> int:
        """Adds the checkpoint to ``frame`` (the caller commits it); returns the bytes of array data written."""
        arrays, scalars = snapshot(sim)
        n = 0
        for path, a in arrays.items():
            d = _digest(a)
            if self._last.get(path) != d:
                writer.write_array(frame, PREFIX + path, a)
                self._last[path] = d
                n += a.nbytes
        writer.meta({"checkpoint": frame, "time": sim.time, "arrays": sorted(arrays),
                     "scalars": {k: _enc(v) for k, v in scalars.items()}})
        return n


def resume(sim, arrays: dict[str, np.ndarray], scalars: dict[str, Any], keep=()) -> None:
    """Carry a freshly built simulation on from a checkpoint. It cooks one frame first, so state that the
    solvers make on their first step exists to be overwritten (that frame's result is then replaced). ``keep``:
    paths that keep this build's values, or a function of the sim that gives them after that first frame (so
    tables a solver builds on its first step are seen too: ``build_digests`` of both builds at frame 1)."""
    if sim.frame == 0:
        sim.step(1)
    if callable(keep):
        keep = keep(sim)
    restore(sim, arrays, scalars, keep)


def build_digests(sim) -> dict[str, str]:
    """A digest of every array and number of a simulation after its first frame (both runs are compared there:
    solvers build some tables on their first step), by path. Stored with a frame cache, it tells a later build of an
    edited scene which of its arrays the edit changed: tables a solver made from keys (an animated box's path, a
    source's schedule) that a checkpoint of the old scene must not overwrite. An edit that changes frame 1 itself
    re-sims from frame 0, so the state both runs reached there is the same and only such tables differ."""
    out: dict[str, str] = {}

    def visit(path, v):
        if isinstance(v, wp.array):
            a = v.numpy() if v.size else np.zeros((0,), np.uint8)
        elif isinstance(v, (np.ndarray, np.generic)):
            a = np.asarray(v)
            if a.dtype == object:
                return
        else:
            out[path] = hashlib.blake2b(repr(_enc(v)).encode(), digest_size=8).hexdigest()
            return
        out[path] = hashlib.blake2b(_digest(np.ascontiguousarray(a)), digest_size=8).hexdigest()

    wp.synchronize_device(sim.device)
    _hook(_roots(sim), "before_checkpoint")
    _walk(_roots(sim), visit)
    return out


def edited_paths(old: dict[str, str] | None, new: dict[str, str]) -> set[str]:
    """Paths whose build digests differ between the scene a cache was made from (``old``) and this build."""
    if not old:
        return set()
    return {p for p, d in new.items() if p in old and old[p] != d}


def checkpoints(reader) -> list[int]:
    """Frames with a committed checkpoint, oldest first."""
    return sorted({m["checkpoint"] for m in reader.metas() if "checkpoint" in m and m["checkpoint"] in set(reader.frames())})


def load(reader, frame: int) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """The checkpoint at ``frame``: each array from the latest checkpoint frame at or before it."""
    meta = next((m for m in reversed(reader.metas()) if m.get("checkpoint") == frame), None)
    if meta is None:
        raise CheckpointError(f"no checkpoint at frame {frame}")
    frames = [f for f in reader.frames() if f <= frame]
    where: dict[str, int] = {}
    for f in frames:
        for name in reader.names(f):
            if name.startswith(PREFIX):
                where[name[len(PREFIX):]] = f
    arrays = {}
    for path in meta["arrays"]:
        if path not in where:
            raise CheckpointError(f"checkpoint {frame} lacks {path}")
        arrays[path] = reader.read_array(where[path], PREFIX + path)
    return arrays, {k: _dec(v) for k, v in meta["scalars"].items()}


def _enc(v):
    """JSON has no NaN or infinity: those floats are kept as {"f": "nan"}."""
    if isinstance(v, float) and not np.isfinite(v):
        return {"f": repr(float(v))}
    if isinstance(v, (list, tuple)):
        return [_enc(x) for x in v]
    if isinstance(v, (bool, int, float, str)) or v is None:
        return v
    return str(v)


def _dec(v):
    if isinstance(v, dict) and set(v) == {"f"}:
        return float(v["f"])
    if isinstance(v, list):
        return [_dec(x) for x in v]
    return v
