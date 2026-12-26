# SPDX-License-Identifier: GPL-3.0-or-later
"""Sound events from simulation contacts.

A :class:`ContactRecorder` attached to the rigid solver keeps one record per
touching contact per substep, read back from the solver's contact list, and
hands them out after each frame. :func:`events_from_records` turns the
records into :class:`SoundEvent` s:

* ``impact``  contact begins, or a sustained contact is hit again, with a
  closing speed above ``impact_speed``. Impulse is summed over ``merge_time``.
* ``slide``   sustained contact whose contact points slip faster than ``slide_speed``.
* ``roll``    sustained contact that moves but barely slips (rolling).

Every event names both objects and their materials, so the modal engine and
the foley tools read the same list. Event lists round-trip through JSON and
export to CSV and REAPER marker CSV.

Body impulses come from the change of momentum across the substep, minus
gravity and the applied (fluid) force, so they are the contact impulses the
solver actually applied. A body touching two things in
one substep gives each contact the projection of its one impulse on that
contact's normal.
"""

from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import numpy as np

KINDS = ("impact", "slide", "roll", "splash", "cloth")
STATIC = -1


@dataclass
class SoundEvent:
    time: float  # s, onset
    kind: str  # one of KINDS
    a: str  # object that rings (for slides and rolls, the moving one)
    b: str  # what it hit: another object, or "ground" / "tank"
    material_a: str
    material_b: str
    position: tuple[float, float, float]  # world, Z up, m
    normal: tuple[float, float, float]  # unit, world, pointing from b into a
    impulse: float  # N*s along the normal (total over the event for impacts)
    normal_speed: float  # m/s closing speed at onset
    tangential_speed: float  # m/s slip speed (mean over the event for slides)
    duration: float = 0.0  # s; 0 for impacts
    # where the contact is in each body's own frame, for exciting its modes (b's is empty when static)
    local_a: tuple[float, float, float] = (0.0, 0.0, 0.0)
    normal_local_a: tuple[float, float, float] = (0.0, 0.0, 1.0)
    local_b: tuple[float, float, float] | None = None
    normal_local_b: tuple[float, float, float] | None = None
    # slides and rolls: how the contact went, as (time s, speed m/s along the surface, normal force N) rows
    track: tuple[tuple[float, float, float], ...] | None = None

    @property
    def end(self) -> float:
        return self.time + self.duration

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "SoundEvent":
        names = {f.name for f in fields(cls)}
        unknown = set(d) - names
        if unknown:
            raise ValueError(f"unknown sound event fields: {sorted(unknown)}")
        e = cls(**{k: _tuplify(v) for k, v in d.items()})
        if e.kind not in KINDS:
            raise ValueError(f"unknown sound event kind {e.kind!r}; choose from {KINDS}")
        return e


def _tuplify(v):
    return tuple(_tuplify(x) for x in v) if isinstance(v, list | tuple) else v


@dataclass
class EventList:
    events: list[SoundEvent] = field(default_factory=list)
    fps: float = 24.0
    sample_rate: int = 48_000
    version: int = 1
    # per object: the (start, end) times in seconds during which it touched anything
    contacts: dict[str, list[tuple[float, float]]] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.events)

    def __iter__(self):
        return iter(self.events)

    def of_kind(self, kind: str) -> list[SoundEvent]:
        return [e for e in self.events if e.kind == kind]

    def to_json(self, path: str | Path | None = None) -> str:
        text = json.dumps({"version": self.version, "fps": self.fps, "sample_rate": self.sample_rate,
                           "contacts": self.contacts, "events": [e.to_dict() for e in self.events]}, indent=1)  # fmt: skip
        if path is not None:
            Path(path).write_text(text, encoding="utf-8")
        return text

    @classmethod
    def from_json(cls, text_or_path: str | Path) -> "EventList":
        p = Path(text_or_path) if not str(text_or_path).lstrip().startswith("{") else None
        data = json.loads(p.read_text(encoding="utf-8") if p else str(text_or_path))
        if data.get("version", 1) != 1:
            raise ValueError(f"unsupported sound event list version {data.get('version')}")
        return cls([SoundEvent.from_dict(e) for e in data.get("events", [])], data.get("fps", 24.0),
                   data.get("sample_rate", 48_000),
                   contacts={k: [tuple(i) for i in v] for k, v in data.get("contacts", {}).items()})  # fmt: skip

    def to_csv(self, path: str | Path) -> None:
        cols = ["time", "end", "kind", "a", "b", "material_a", "material_b", "x", "y", "z", "impulse",
                "normal_speed", "tangential_speed", "duration"]  # fmt: skip
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(cols)
            for e in self.events:
                w.writerow([f"{e.time:.6f}", f"{e.end:.6f}", e.kind, e.a, e.b, e.material_a, e.material_b,
                            *(f"{v:.5f}" for v in e.position), f"{e.impulse:.6g}", f"{e.normal_speed:.5f}",
                            f"{e.tangential_speed:.5f}", f"{e.duration:.6f}"])  # fmt: skip

    def to_reaper_markers(self, path: str | Path) -> None:
        """REAPER's region/marker manager CSV (Import from file): impacts as markers, slides and rolls as regions."""
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["#", "Name", "Start", "End", "Length"])
            for i, e in enumerate(self.events, 1):
                name = f"{e.kind} {e.a}/{e.b} {e.impulse:.3g}Ns"
                if e.duration > 0:
                    w.writerow([f"R{i}", name, f"{e.time:.6f}", f"{e.end:.6f}", f"{e.duration:.6f}"])
                else:
                    w.writerow([f"M{i}", name, f"{e.time:.6f}", "", ""])


# -- recording ---------------------------------------------------------------------

# name and width of a record's columns: 0 = one whole number a row
_FIELDS = (("step", 0), ("body", 0), ("other", 0), ("point", 3), ("normal", 3), ("impulse", 3), ("vrel", 3),
           ("vrel_after", 3), ("q", 7), ("q_other", 7), ("vcom", 3))


@dataclass
class Records:
    """Drained contact records as NumPy arrays, one row per touching contact side per substep."""

    dt: float
    step: np.ndarray
    body: np.ndarray
    other: np.ndarray
    point: np.ndarray
    normal: np.ndarray
    impulse: np.ndarray
    vrel: np.ndarray
    vrel_after: np.ndarray
    q: np.ndarray
    q_other: np.ndarray
    vcom: np.ndarray

    @classmethod
    def empty(cls, dt: float = 0.0) -> "Records":
        z = {n: np.zeros((0, w)) if w else np.zeros(0, np.int64) for n, w in _FIELDS}
        return cls(dt, **z)

    def __len__(self) -> int:
        return len(self.step)

    def concat(self, other: "Records") -> "Records":
        if len(self) == 0:
            return other
        if len(other) == 0:
            return self
        return Records(self.dt or other.dt, **{n: np.concatenate([getattr(self, n), getattr(other, n)]) for n, _ in _FIELDS})


def _spin(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    t = 2.0 * np.cross(q[:, :3], v)
    return v + q[:, 3:] * t + np.cross(q[:, :3], t)


class _HostRecords:
    """Contact records made on the host from the rigid solver's contact list, one substep at a time."""

    def __init__(self, solver, capacity: int, touch_tol: float):
        self.s, self.capacity, self.tol = solver, capacity, touch_tol
        self.g = np.asarray(solver.model.gravity.numpy(), float).reshape(-1, 3)[0]
        self.reset()

    def reset(self) -> None:
        self.steps = self.held = self.lost = 0
        self.rows: list[dict] = []
        self.dt = 0.0

    def step(self, advance, dt: float) -> None:
        s, core = self.s, self.s.core
        self.dt = dt
        n = core.nb
        if n:
            before = core.read("v")[: 6 * n].reshape(n, 6).astype(float)
        advance(dt)
        k = self.steps
        self.steps += 1
        if not n:
            return
        c = core.contacts()
        x, q = core.read("x").reshape(-1, 3).astype(float), core.read("q").reshape(-1, 4).astype(float)
        a, b = c["a"], c["geom_b"]
        pa, pb = x[a] + _spin(q[a], c["ra"]), x[b] + _spin(q[b], c["rb"])
        on = ((pa - pb) * c["normal"]).sum(1) <= self.tol
        if not on.any():
            return
        a, b, other, nrm = a[on], b[on], c["b"][on], c["normal"][on].astype(float)
        p = 0.5 * (pa[on] + pb[on])
        after = core.read("v")[: 6 * n].reshape(n, 6).astype(float)
        force = core.read("force")[: 6 * n].reshape(n, 6)[:, :3].astype(float)
        poses = s.body_transforms().astype(float)
        fixed = np.array([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]])
        two = other >= 0
        body, mate = np.concatenate([a, other[two]]), np.concatenate([other, a[two]])
        point, normal = np.concatenate([p, p[two]]), np.concatenate([nrm, -nrm[two]])

        def speed(v, i):
            u = v[i, :3] + np.cross(v[i, 3:], point - x[i])
            return np.where((i >= 0)[:, None], u, 0.0)

        push = (after[:, :3] - before[:, :3] - self.g * dt) * core.mass[:, None] - force * dt
        room = self.capacity - self.held
        self.lost += max(len(body) - room, 0)
        rows = {"step": np.full(len(body), k), "body": body, "other": mate, "point": point, "normal": normal,
                "impulse": push[body], "vrel": speed(before, body) - speed(before, mate),
                "vrel_after": speed(after, body) - speed(after, mate), "q": poses[body],
                "q_other": np.concatenate([poses, fixed])[mate], "vcom": after[body, :3]}  # fmt: skip
        self.held += min(len(body), max(room, 0))
        self.rows.append({name: v[: max(room, 0)] for name, v in rows.items()})

    def drain(self) -> tuple[Records, int]:
        lost, rows = self.lost, self.rows
        self.rows, self.held, self.lost = [], 0, 0
        if not rows:
            return Records.empty(self.dt), lost
        new = {name: np.concatenate([r[name] for r in rows]) for name, _ in _FIELDS}
        order = np.lexsort((new["other"], new["body"], new["step"]))
        return Records(self.dt, **{name: v[order] for name, v in new.items()}), lost


class ContactRecorder:
    """Records touching contacts of the rigid solver (solvers/rigid_slang.py) every substep.

    ``attach`` wraps the solver's ``step``; call ``drain`` after each frame.
    ``capacity`` bounds records held between drains; extra ones are counted in ``dropped``.
    """

    def __init__(self, solver, capacity: int = 1 << 16, touch_tol: float = 1e-3):
        self.solver = solver
        self.capacity = capacity
        self.touch_tol = touch_tol
        self.dropped = 0
        self.records = Records.empty()
        self._dt = None
        self._orig_step = None
        self._host: _HostRecords | None = None

    def attach(self) -> "ContactRecorder":
        s = self.solver
        if s.model is None:
            raise RuntimeError("build the solver before attaching a contact recorder")
        self._host = _HostRecords(s, self.capacity, self.touch_tol)
        self._orig_step, many = s.step, s.step_many
        self._advance = lambda dt: many(dt, 1)
        s.step, s.step_many = self._step, self._steps_one_by_one
        return self

    def detach(self) -> None:
        if self._orig_step is not None:
            self.solver.step = self._orig_step
            self._orig_step = None
            del self.solver.step_many  # the class's own again

    def _steps_one_by_one(self, dt: float, n: int) -> None:
        for _ in range(n):  # (the frame clock hands the solver many substeps at once)
            self._step(dt)

    def _step(self, dt: float) -> None:
        if self._dt is None:
            self._dt = float(dt)
        elif abs(self._dt - dt) > 1e-12:
            raise ValueError("the contact recorder needs a fixed substep")
        self._host.step(self._advance, float(dt))

    def drain(self) -> Records:
        """Move the records since the last drain into ``self.records``; returns the new ones."""
        new, lost = self._host.drain()
        self.dropped += lost
        self.records = self.records.concat(new)
        return new

    def reset(self) -> None:
        self.records = Records.empty(self._dt or 0.0)
        self.dropped = 0
        self._host.reset()


# -- records -> events ------------------------------------------------------------------


def _quat_rotate_inv(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate world vector v into the frame of Warp quaternion q (x, y, z, w)."""
    xyz, w = q[:3], q[3]
    t = 2.0 * np.cross(-xyz, v)
    return v + w * t + np.cross(-xyz, t)


def _to_local(xform: np.ndarray, p: np.ndarray) -> np.ndarray:
    return _quat_rotate_inv(xform[3:], p - xform[:3])


@dataclass
class EventSettings:
    impact_speed: float = 0.05  # m/s closing speed that counts as a hit
    min_impulse: float = 1e-5  # N*s; quieter hits are dropped
    merge_time: float = 0.004  # s; substeps of one hit (bounce settling) are summed
    slide_speed: float = 0.02  # m/s slip that counts as sliding
    roll_ratio: float = 0.2  # slip below this fraction of the contact's speed counts as rolling
    gap_time: float = 0.01  # s; a slide or roll survives contact breaks this short
    min_duration: float = 0.02  # s; shorter slides and rolls are dropped
    track_rate: float = 240.0  # Hz; how finely a slide's or roll's speed and force are kept


def _substeps(rec: Records) -> dict:
    """One row per (substep, body, other): mean point and normal, the body's normal impulse, speeds."""
    key = np.stack([rec.step, rec.body, rec.other], 1)
    uniq, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.ravel()
    g = len(uniq)
    cnt = np.bincount(inv, minlength=g).astype(np.float64)[:, None]

    def mean(a):
        out = np.zeros((g, a.shape[1]))
        np.add.at(out, inv, a)
        return out / cnt

    first = np.zeros(g, dtype=np.int64)
    first[inv[::-1]] = np.arange(len(inv))[::-1]
    n = mean(rec.normal)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    vrel, vafter = mean(rec.vrel), mean(rec.vrel_after)
    slip = vafter - (vafter * n).sum(1, keepdims=True) * n
    vcom = rec.vcom[first]
    move = vcom - (vcom * n).sum(1, keepdims=True) * n
    sb = uniq[:, :2]
    _, sb_inv = np.unique(sb, axis=0, return_inverse=True)
    partners = np.bincount(sb_inv.ravel())[sb_inv.ravel()]
    return {
        "step": uniq[:, 0], "body": uniq[:, 1], "other": uniq[:, 2], "point": mean(rec.point), "normal": n,
        "jn": np.maximum((rec.impulse[first] * n).sum(1), 0.0), "vn": -(vrel * n).sum(1),
        "slip": np.linalg.norm(slip, axis=1), "move": np.linalg.norm(move, axis=1), "partners": partners,
        "q": rec.q[first], "q_other": rec.q_other[first],
    }  # fmt: skip


def events_from_records(rec: Records, names: list[str], materials: dict[str, str], static_name: str = "ground",
                        static_material: str = "concrete", settings: EventSettings | None = None,
                        fps: float = 24.0) -> EventList:  # fmt: skip
    """Group records by substep and contact pair and classify them into sound events.

    A dynamic pair shows up from both bodies. Its impulse is read from the body
    with fewer other contacts in that substep (a box resting on the floor
    also feels the floor push back, so its own momentum change understates a hit
    from above); the event is reported from the lower-indexed body.
    """
    cfg = settings or EventSettings()
    dt = rec.dt
    if len(rec) == 0 or dt <= 0:
        return EventList([], fps)

    def name(i):
        return static_name if i < 0 else names[i]

    def mat(i):
        return static_material if i < 0 else materials.get(names[i], "")

    t = _substeps(rec)
    jn = t["jn"].copy()
    # dynamic pairs: take the impulse from the side with fewer partners (ties: the larger one)
    dyn = t["other"] >= 0
    if dyn.any():
        lookup = {(int(s), int(b), int(o)): i for i, (s, b, o) in enumerate(zip(t["step"], t["body"], t["other"]))}
        for i in np.nonzero(dyn & (t["body"] < t["other"]))[0]:
            j = lookup.get((int(t["step"][i]), int(t["other"][i]), int(t["body"][i])))
            if j is None:
                continue
            if t["partners"][j] < t["partners"][i] or (t["partners"][j] == t["partners"][i] and t["jn"][j] > jn[i]):
                jn[i] = t["jn"][j]
    keep = (t["other"] < 0) | (t["body"] < t["other"])
    pair = t["body"] * (len(names) + 2) + (t["other"] + 1)
    merge_steps = max(1, int(round(cfg.merge_time / dt)))
    gap_steps = max(1, int(round(cfg.gap_time / dt)))
    events: list[SoundEvent] = []
    for key in np.unique(pair[keep]):
        rows = np.nonzero(keep & (pair == key))[0]  # ascending substeps
        body, other = int(t["body"][rows[0]]), int(t["other"][rows[0]])
        hit = None
        run = None  # a slide or roll in progress
        prev = -(10**9)
        for i in rows:
            s = int(t["step"][i])
            if hit is not None and s - hit["s"] < merge_steps:
                hit["j"] += jn[i]
            else:
                if hit is not None:
                    events.append(_event("impact", hit["s"] * dt, body, other, t, hit["i"], hit["j"], 0.0, name, mat))
                    hit = None
                if t["vn"][i] > cfg.impact_speed:
                    hit = {"s": s, "i": i, "j": jn[i]}
            prev = s
            slip, move = t["slip"][i], t["move"][i]
            kind = None
            if slip > cfg.slide_speed:
                kind = "slide"
            elif move > cfg.slide_speed and slip < cfg.roll_ratio * move:
                kind = "roll"
            if kind is None:
                continue
            if run is not None and run["kind"] == kind and s - run["last"] <= gap_steps:
                run["last"] = s
                run["speeds"].append(slip if kind == "slide" else move)
                run["steps"].append(s)
                run["js"].append(jn[i])
                run["j"] += jn[i]
                continue
            if run is not None:
                _close_run(run, events, dt, cfg, body, other, t, name, mat)
            run = {"kind": kind, "first": s, "last": s, "i": i, "j": jn[i], "speeds": [slip if kind == "slide" else move],
                   "steps": [s], "js": [jn[i]]}
        del prev
        if hit is not None:
            events.append(_event("impact", hit["s"] * dt, body, other, t, hit["i"], hit["j"], 0.0, name, mat))
        if run is not None:
            _close_run(run, events, dt, cfg, body, other, t, name, mat)
    events = [e for e in events if e.kind != "impact" or e.impulse >= cfg.min_impulse]
    events.sort(key=lambda e: (e.time, e.a, e.b, e.kind))
    return EventList(events, fps, contacts=contact_intervals(rec, names, cfg.gap_time))


def contact_intervals(rec: Records, names: list[str], gap_time: float = 0.01) -> dict[str, list[tuple[float, float]]]:
    """For each body, the (start, end) times it was touching anything; breaks shorter than ``gap_time`` are bridged."""
    out: dict[str, list[tuple[float, float]]] = {}
    if len(rec) == 0 or rec.dt <= 0:
        return out
    gap = max(1, int(round(gap_time / rec.dt)))
    for b in np.unique(rec.body):
        steps = np.unique(rec.step[rec.body == b])
        cuts = np.nonzero(np.diff(steps) > gap)[0]
        starts = np.concatenate([[steps[0]], steps[cuts + 1]])
        ends = np.concatenate([steps[cuts], [steps[-1]]])
        out[names[int(b)]] = [(float(s0 * rec.dt), float((s1 + 1) * rec.dt)) for s0, s1 in zip(starts, ends)]
    return out


def _close_run(run, events, dt, cfg, body, other, t, name, mat):
    dur = (run["last"] - run["first"] + 1) * dt
    if dur < cfg.min_duration:
        return
    e = _event(run["kind"], run["first"] * dt, body, other, t, run["i"], run["j"], dur, name, mat)
    e.tangential_speed = float(np.mean(run["speeds"]))
    # the track: speed and normal force averaged over bins of 1/track_rate
    steps, speeds, js = np.array(run["steps"]), np.array(run["speeds"]), np.array(run["js"])
    per = max(1, int(round(1.0 / (cfg.track_rate * dt))))
    bins = (steps - run["first"]) // per
    track = []
    for b in np.unique(bins):
        m = bins == b
        t_mid = (run["first"] + (b + 0.5) * per) * dt
        track.append((float(min(t_mid, e.end)), float(speeds[m].mean()), float(js[m].sum() / (per * dt))))
    e.track = tuple(track)
    events.append(e)


def _event(kind, time, body, other, t, i, impulse, duration, name, mat) -> SoundEvent:
    p, n, q, qo = t["point"][i], t["normal"][i], t["q"][i], t["q_other"][i]
    lb = nb = None
    if other >= 0:
        lb = tuple(float(v) for v in _to_local(qo, p))
        nb = tuple(float(v) for v in _quat_rotate_inv(qo[3:], -n))
    return SoundEvent(
        float(time), kind, name(body), name(other), mat(body), mat(other), tuple(float(v) for v in p),
        tuple(float(v) for v in n), float(impulse), float(max(t["vn"][i], 0.0)), float(t["slip"][i]), float(duration),
        tuple(float(v) for v in _to_local(q, p)), tuple(float(v) for v in _quat_rotate_inv(q[3:], n)), lb, nb,
    )  # fmt: skip
