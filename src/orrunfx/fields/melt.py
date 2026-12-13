# SPDX-License-Identifier: GPL-3.0-or-later
"""Melting (FS2): heat takes material off a field part through a thin correction band, and the metal it takes
becomes liquid of the same mass.

The surface moves inward at the speed the heat it receives can melt it:

    v = q / (rho * (c * (T_melt - T_start) + L))        [m/s]

with q the heat flux on the surface [W/m^2], rho, c and L the part's density, specific heat and latent heat
(destruction/materials.py) and T_start its temperature before heating. This is the energy balance of a
melting front with the heat going into the metal that melts (no conduction into the rest of the part), which is
how a cutting torch or a thermal lance behaves once the front is moving. The change is stored in a
``splatchar.model.band.BandStore`` (8 x 8 x 8 vertex tiles near the surface only) and the field reads it
through a ``band`` recipe node, so the exact formula underneath stays as it was.

Every bit of volume the band takes away is counted (each band vertex owns one cell, the solid share of a
vertex is a linear ramp across one cell of distance) and leaves as liquid drops of the same mass, released where
it melted once a drop's worth has gathered. The drops carry position, mass and the melt's temperature, ready for
the fluid solver to pick up.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .model import FieldError, FieldModel

BAND_CELLS = 3.0  # the band reaches this many cells either side of the surface


@dataclass
class Torch:
    """A heat jet: ``power`` watts reach the surface (after the flame's efficiency) in a Gaussian spot of
    ``radius`` (one standard deviation) around the line from ``at`` along ``direction``. Nothing beyond 3
    radii, so the heated region is bounded."""

    at: tuple
    direction: tuple
    power: float
    radius: float

    def flux(self, p: np.ndarray) -> np.ndarray:
        o = np.asarray(self.at, np.float64)
        d = np.asarray(self.direction, np.float64)
        d = d / np.linalg.norm(d)
        w = np.asarray(p, np.float64) - o
        along = w @ d
        r2 = np.einsum("ij,ij->i", w, w) - along * along
        s2 = self.radius * self.radius
        # Gaussian spot cut at 3 radii, scaled so the full power still lands inside the cut
        q = self.power / (2.0 * np.pi * s2 * (1.0 - np.exp(-4.5))) * np.exp(-0.5 * r2 / s2)
        return np.where((r2 < 9.0 * s2) & (along > 0.0), q, 0.0)

    def support(self, lo: np.ndarray, hi: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
        """A box holding every point of [lo, hi] the torch heats (None: it misses the box)."""
        o = np.asarray(self.at, np.float64)
        d = np.asarray(self.direction, np.float64)
        d = d / np.linalg.norm(d)
        pad = 3.0 * self.radius
        lo2, hi2 = np.asarray(lo, np.float64) - pad, np.asarray(hi, np.float64) + pad
        t0, t1 = 0.0, np.inf  # clip the ray to the padded box
        for a in range(3):
            if abs(d[a]) < 1e-12:
                if not lo2[a] <= o[a] <= hi2[a]:
                    return None
                continue
            ta, tb = sorted(((lo2[a] - o[a]) / d[a], (hi2[a] - o[a]) / d[a]))
            t0, t1 = max(t0, ta), min(t1, tb)
        if t0 > t1:
            return None
        a, b = o + t0 * d, o + t1 * d
        return np.maximum(np.minimum(a, b) - pad, lo), np.minimum(np.maximum(a, b) + pad, hi)


@dataclass
class MeltResult:
    band: str  # the store's id in splatchar.model.band.STORES
    store: object
    drops: np.ndarray  # (N, 3) where each drop left the part
    masses: np.ndarray  # (N,) kg
    times: np.ndarray  # (N,) seconds after the start
    melted_mass: float  # kg of solid taken away (= masses.sum())
    steps: int
    stats: dict = field(default_factory=dict)


def front_speed(q: np.ndarray, material, start_temperature: float = 293.15) -> np.ndarray:
    """How fast a melting front moves [m/s] under heat flux q [W/m^2]."""
    m = material
    if m.melting_point <= 0.0 or m.latent_heat <= 0.0:
        raise FieldError(f"{m.name} does not melt (no melting point); it may burn or break instead")
    per_volume = m.density * (m.specific_heat * max(m.melting_point - start_temperature, 0.0) + m.latent_heat)
    return np.asarray(q, np.float64) / per_volume


def melt(f: FieldModel, torch: Torch, material, duration: float, cell: float = 0.002,
         start_temperature: float = 293.15, store=None, drop_mass: float | None = None) -> MeltResult:
    """Run ``torch`` on field ``f`` for ``duration`` seconds. Returns the band store (added to any ``store``
    given, e.g. an earlier melt's) and the liquid drops."""
    front_speed(np.zeros(1), material, start_temperature)  # refuses a material that does not melt
    return recede(f, torch, lambda q: front_speed(q, material, start_temperature), material.density, duration,
                  cell, store, drop_mass)


def recede(f: FieldModel, source, rate, density: float, duration: float, cell: float = 0.002, store=None,
           drop_mass: float | None = None) -> MeltResult:
    """Move the surface of ``f`` inward where ``source`` reaches it, for ``duration`` seconds: ``source`` has
    ``flux(p)`` (its intensity at points: heat flux, jet pressure), ``support(lo, hi)``, ``at`` and
    ``direction``; ``rate(intensity)`` gives the surface speed [m/s] along the normal for a face square to the
    source (each face gets its projected share). The material taken away (``density`` kg/m^3) leaves as drops
    or grains of the same mass."""
    from splatchar.model.band import SPAN, BandStore

    torch = source
    if duration < 0 or cell <= 0:
        raise FieldError("duration must be 0 or more and the cell positive")
    st = store.copy() if store is not None else BandStore(cell)
    if abs(st.cell - cell) > 1e-12:
        raise FieldError(f"this part's band uses {st.cell} m cells; melt with the same cell")
    lo, hi = f.bounds()
    box = torch.support(lo, hi)
    r = f.recipe()
    vmax = float(np.asarray(rate(torch.flux(np.asarray([torch.at], np.float64)
                                            + 1e-6 * np.asarray(torch.direction))))[0])  # spot centre
    drops, masses, times = [], [], []
    if box is None or duration == 0.0 or vmax <= 0.0:
        return MeltResult(st.register(), st, np.zeros((0, 3)), np.zeros(0), np.zeros(0), 0.0, 0)
    dt = min(0.25 * cell / vmax, duration)  # the front moves at most a quarter cell a step
    steps = int(np.ceil(duration / dt - 1e-9))
    dt = duration / steps
    span = SPAN * cell
    keys = st.tiles_near(box[0] - span, box[1] + span)  # one tile more: every heated vertex has all its copies
    # the front is at most this far under the first surface anywhere (the largest correction so far, plus what
    # this run can add): deeper vertices are left alone, so the band stays a band however deep the pit
    reach = max((float(t.max()) for t in st.tiles.values()), default=0.0) + vmax * duration + 2 * BAND_CELLS * cell
    verts, base, speed = {}, {}, {}
    o = np.asarray(torch.at, np.float64)
    axis = np.asarray(torch.direction, np.float64) / np.linalg.norm(torch.direction)
    near_axis = 3.0 * torch.radius + span * np.sqrt(3.0)
    for k in keys:
        c = (np.asarray(k) * SPAN + 0.5 * SPAN) * cell - o  # tile centre: skip tiles the spot can't reach
        if np.linalg.norm(c - (c @ axis) * axis) > near_axis:
            continue
        v = f.cached(("melt_verts", st.cell, k), lambda k=k: st.vertices(k).reshape(-1, 3))
        b = f.cached(("melt_base", st.cell, k), lambda k=k, v=v: _distance(r, v))
        if b.min() > BAND_CELLS * cell or b.max() < -reach:
            continue
        verts[k], base[k] = v, b
        speed[k] = np.asarray(rate(torch.flux(v)), np.float64) * (b > -reach)
    keys = list(verts)
    own = np.zeros((8, 8, 8), bool)
    own[:SPAN, :SPAN, :SPAN] = True  # each vertex is owned by one tile (the far border belongs to the next)
    own = own.reshape(-1)
    hot = [k for k in keys if speed[k].max() > 0.0]
    jet = np.asarray(torch.direction, np.float64) / np.linalg.norm(torch.direction)
    m_drop = drop_mass if drop_mass is not None else density * cell ** 3 * 8.0
    pend = {k: [0.0, np.zeros(3)] for k in hot}
    band = BAND_CELLS * cell
    total = 0.0
    for step in range(steps):
        for k in hot:
            t = st.tiles.get(k)
            corr = t.reshape(-1).astype(np.float64) if t is not None else np.zeros(512)
            d = base[k] + corr
            # every vertex inside or near the surface under the jet moves with the front (d_t = v): the whole
            # heated column carries the recession, so a deep pit keeps going (only tiles under the jet exist)
            live = (d < band) & (speed[k] > 0.0)
            if not live.any():
                continue
            # the jet heats a face by its projected area: q cos(angle between the face and the jet)
            gx, gy, gz = np.gradient(d.reshape(8, 8, 8), cell)
            g = np.stack([gx, gy, gz], -1).reshape(-1, 3)
            gn = np.linalg.norm(g, axis=1)
            facing = np.clip(-(g @ jet) / np.maximum(gn, 1e-12), 0.0, 1.0)
            # level set: d_t = V |grad d|, so the front moves at V even where the corrected d is not unit slope
            inc = np.where(live, speed[k] * facing * np.clip(gn, 0.2, 5.0) * dt, 0.0)
            d2 = d + inc
            solid0 = np.clip(0.5 - d / cell, 0.0, 1.0)
            solid1 = np.clip(0.5 - d2 / cell, 0.0, 1.0)
            lost = (solid0 - solid1) * own * cell ** 3  # m^3 each vertex's cell gave up
            st.tile(k)[...] = (corr + inc).reshape(8, 8, 8).astype(np.float32)
            dv = float(lost.sum())
            if dv <= 0.0:
                continue
            total += dv
            pm = pend[k]
            pm[0] += dv * density
            pm[1] = pm[1] + (lost[:, None] * verts[k]).sum(0) * density
            if pm[0] >= m_drop:
                drops.append(pm[1] / pm[0])
                masses.append(pm[0])
                times.append((step + 1) * dt)
                pend[k] = [0.0, np.zeros(3)]
        st.sync(sorted(hot, reverse=True))  # shared borders take their owner's values
    for k, pm in pend.items():  # what is left melts too: nothing is lost
        if pm[0] > 0.0:
            drops.append(pm[1] / pm[0])
            masses.append(pm[0])
            times.append(duration)
    st.tiles = {k: v for k, v in st.tiles.items() if np.any(v)}
    sid = st.register()
    masses_a = np.asarray(masses, np.float64)
    return MeltResult(sid, st, np.asarray(drops, np.float64).reshape(-1, 3), masses_a, np.asarray(times),
                      float(total * density), steps,
                      {"tiles": len(st.tiles), "band_bytes": st.nbytes(), "dt": dt, "front_speed": vmax})


def _distance(r, p: np.ndarray) -> np.ndarray:
    """The recipe's exact distance (chunks of 200 points skip value culling, which would give only a bound)."""
    return np.concatenate([r.distance(p[i:i + 200]) for i in range(0, len(p), 200)]) if len(p) else np.zeros(0)


def banded(f: FieldModel, band_id: str, reach: float, name: str = "melt") -> FieldModel:
    """The field with the band applied (a ``band`` recipe node on top)."""
    return FieldModel.build(name, {"kind": "band", "child": f.root, "band": band_id, "reach": float(reach)}, [f])


__all__ = ["BAND_CELLS", "MeltResult", "Torch", "banded", "front_speed", "melt"]


# -- a melt over a shot (the Field Melt node) -------------------------------------------------------------------
def parse_heat(text: str) -> list[Torch | dict]:
    """The Field Melt node's heat list (JSON): [{"kind": "torch", "at", "direction", "power", "radius", "start",
    "end"}, ...], times in seconds from the start of the shot."""
    import json

    try:
        rows = json.loads(text or "[]")
    except json.JSONDecodeError as e:
        raise FieldError(f"heat is not valid JSON: {e}") from None
    if not isinstance(rows, list):
        raise FieldError("heat must be a list of heat sources")
    out = []
    for i, h in enumerate(rows):
        if not isinstance(h, dict) or h.get("kind", "torch") != "torch":
            raise FieldError(f"heat source {i}: only torches for now ({{'kind': 'torch', ...}})")
        try:
            at, d = [float(v) for v in h["at"]], [float(v) for v in h["direction"]]
            power, radius = float(h["power"]), float(h["radius"])
            start, end = float(h.get("start", 0.0)), float(h.get("end", 1e9))
        except (KeyError, TypeError, ValueError):
            raise FieldError(f"heat source {i} needs at [x, y, z], direction, power (W), radius (m), "
                             "and may have start and end (s)") from None
        if len(at) != 3 or len(d) != 3 or not np.linalg.norm(d) > 0 or power < 0 or radius <= 0 or end < start:
            raise FieldError(f"heat source {i}: at and direction are 3 numbers (direction not zero), power >= 0, "
                             "radius > 0, end after start")
        out.append({"torch": Torch(at, d, power, radius), "start": start, "end": end})
    return out


_SEQ: dict = {}  # (field, heat, cell, material, start temperature, fps) -> [frame, store, drops, masses, times]


def melt_at(f: FieldModel, heat: list, material, frame: float, fps: float, cell: float,
            start_temperature: float = 293.15) -> tuple[object, np.ndarray, np.ndarray, np.ndarray]:
    """The band store and the drops so far at ``frame``: the heat is run one frame at a time and the latest
    frame is kept, so playing forward costs one frame's melt per frame."""
    key = (f.key(), repr([(h["torch"], h["start"], h["end"]) for h in heat]), cell, material.name,
           start_temperature, fps)
    want = int(np.floor(frame + 1e-9))
    s = _SEQ.get(key)
    if s is None or s[0] > want:
        from splatchar.model.band import BandStore

        s = [0, BandStore(cell), [], [], []]
    fr, store, drops, masses, times = s
    while fr < want:
        t0, t1 = fr / fps, (fr + 1) / fps
        for h in heat:
            a, b = max(t0, h["start"]), min(t1, h["end"])
            if b > a:
                r = melt(f, h["torch"], material, b - a, cell, start_temperature, store)
                store = r.store
                drops.extend(r.drops.tolist())
                masses.extend(r.masses.tolist())
                times.extend((a + r.times).tolist())
        fr += 1
    s = [fr, store, drops, masses, times]
    if len(_SEQ) >= 8:
        _SEQ.pop(next(iter(_SEQ)))
    _SEQ[key] = s
    return store, np.asarray(drops, np.float64).reshape(-1, 3), np.asarray(masses), np.asarray(times)


# -- erosion (water jets) ---------------------------------------------------------------------------------------
WATER = 1000.0  # kg/m^3


@dataclass
class WaterJet(Torch):
    """A water jet: ``speed`` m/s out of a nozzle at ``at`` along ``direction``, a spot of ``radius`` (one
    standard deviation). Its intensity on the surface is the stagnation pressure 0.5 rho v^2 across the spot.
    ``power`` is unused (kept so the jet shares Torch's spot and bounds)."""

    speed: float = 20.0

    def flux(self, p: np.ndarray) -> np.ndarray:
        o = np.asarray(self.at, np.float64)
        d = np.asarray(self.direction, np.float64)
        d = d / np.linalg.norm(d)
        w = np.asarray(p, np.float64) - o
        along = w @ d
        r2 = np.einsum("ij,ij->i", w, w) - along * along
        s2 = self.radius * self.radius
        q = 0.5 * WATER * self.speed ** 2 * np.exp(-0.5 * r2 / s2)
        return np.where((r2 < 9.0 * s2) & (along > 0.0), q, 0.0)


def wear_speed(pressure: np.ndarray, material) -> np.ndarray:
    """How fast a jet's pressure wears the surface [m/s]: erodibility x (pressure - critical pressure)."""
    if material.erodibility <= 0.0:
        raise FieldError(f"{material.name} does not wear under water (no erodibility); try sandstone, brick, "
                         "concrete or stone")
    return material.erodibility * np.maximum(np.asarray(pressure, np.float64) - material.critical_pressure, 0.0)


def erode(f: FieldModel, jet: WaterJet, material, duration: float, cell: float = 0.002, store=None,
          grain_mass: float | None = None) -> MeltResult:
    """Run a water jet on field ``f`` for ``duration`` seconds; the worn material leaves as sediment grains of
    the same mass (``drops`` in the result)."""
    wear_speed(np.zeros(1), material)
    return recede(f, jet, lambda p: wear_speed(p, material), material.density, duration, cell, store, grain_mass)


def parse_jets(text: str) -> list[dict]:
    """The Field Erode node's jets (JSON): [{"at", "direction", "speed", "radius", "start", "end", "at_end"},
    ...]: with ``at_end`` the nozzle moves in a straight line from at to at_end between start and end."""
    import json

    try:
        rows = json.loads(text or "[]")
    except json.JSONDecodeError as e:
        raise FieldError(f"jets is not valid JSON: {e}") from None
    if not isinstance(rows, list):
        raise FieldError("jets must be a list of water jets")
    out = []
    for i, h in enumerate(rows):
        try:
            at, d = [float(v) for v in h["at"]], [float(v) for v in h["direction"]]
            at_end = [float(v) for v in h.get("at_end", at)]
            speed, radius = float(h.get("speed", 20.0)), float(h["radius"])
            start, end = float(h.get("start", 0.0)), float(h.get("end", 1e9))
        except (KeyError, TypeError, ValueError, AttributeError):
            raise FieldError(f"jet {i} needs at [x, y, z], direction, radius (m), and may have speed (m/s), "
                             "start, end (s) and at_end") from None
        if len(at) != 3 or len(at_end) != 3 or len(d) != 3 or not np.linalg.norm(d) > 0 or speed < 0 \
                or radius <= 0 or end < start:
            raise FieldError(f"jet {i}: at, at_end and direction are 3 numbers (direction not zero), speed >= 0, "
                             "radius > 0, end after start")
        out.append({"at": at, "at_end": at_end, "direction": d, "speed": speed, "radius": radius, "start": start,
                    "end": end})
    return out


def erode_at(f: FieldModel, jets: list, material, frame: float, fps: float, cell: float):
    """The band and the grains so far at ``frame``: one frame at a time, each jet where its nozzle is at the
    middle of the frame (the latest frame is kept, like ``melt_at``)."""
    key = ("erode", f.key(), repr(jets), cell, material.name, fps)
    want = int(np.floor(frame + 1e-9))
    s = _SEQ.get(key)
    if s is None or s[0] > want:
        from splatchar.model.band import BandStore

        s = [0, BandStore(cell), [], [], []]
    fr, store, drops, masses, times = s
    while fr < want:
        t0, t1 = fr / fps, (fr + 1) / fps
        for j in jets:
            a, b = max(t0, j["start"]), min(t1, j["end"])
            if b <= a:
                continue
            span = max(min(j["end"], 1e8) - j["start"], 1e-9)
            u = min(max((0.5 * (a + b) - j["start"]) / span, 0.0), 1.0) if j["end"] < 1e8 else 0.0
            at = (1 - u) * np.asarray(j["at"]) + u * np.asarray(j["at_end"])
            r = erode(f, WaterJet(tuple(at), tuple(j["direction"]), 0.0, j["radius"], j["speed"]), material, b - a,
                      cell, store)
            store = r.store
            drops.extend(r.drops.tolist())
            masses.extend(r.masses.tolist())
            times.extend((a + r.times).tolist())
        fr += 1
    s = [fr, store, drops, masses, times]
    if len(_SEQ) >= 8:
        _SEQ.pop(next(iter(_SEQ)))
    _SEQ[key] = s
    return store, np.asarray(drops, np.float64).reshape(-1, 3), np.asarray(masses), np.asarray(times)
