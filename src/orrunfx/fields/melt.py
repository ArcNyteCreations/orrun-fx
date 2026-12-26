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
the liquid solver to pick up.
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
           drop_mass: float | None = None, pending: dict | None = None) -> MeltResult:
    """Move the surface of ``f`` inward where ``source`` reaches it, for ``duration`` seconds: ``source`` has
    ``flux(p)`` (its intensity at points: heat flux, jet pressure), ``support(lo, hi)``, ``at`` and
    ``direction``; ``rate(intensity)`` gives the surface speed [m/s] along the normal for a face square to the
    source (each face gets its projected share). The material taken away (``density`` kg/m^3) leaves as drops
    or grains of the same mass. With ``pending`` (tile -> [mass, mass moment], carried from the last call)
    material short of a whole drop waits there for the next call instead of leaving as a small drop."""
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
    aimed = getattr(torch, "direction", None) is not None  # a jet: heats a column along its axis
    if aimed:
        vmax = float(np.asarray(rate(torch.flux(np.asarray([torch.at], np.float64)
                                                + 1e-6 * np.asarray(torch.direction))))[0])  # spot centre
    else:  # heat all around (hot gas, an acid bath): each surface point gets what is next to it
        vmax = float(np.asarray(rate(np.asarray([torch.peak()], np.float64)))[0])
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
    if aimed:
        o = np.asarray(torch.at, np.float64)
        axis = np.asarray(torch.direction, np.float64) / np.linalg.norm(torch.direction)
        near_axis = 3.0 * torch.radius + span * np.sqrt(3.0)
    for k in keys:
        if aimed:
            c = (np.asarray(k) * SPAN + 0.5 * SPAN) * cell - o  # tile centre: skip tiles the spot can't reach
            if np.linalg.norm(c - (c @ axis) * axis) > near_axis:
                continue
        v = f.cached(("melt_verts", st.cell, k), lambda k=k: st.vertices(k).reshape(-1, 3))
        b = f.cached(("melt_base", st.cell, k), lambda k=k, v=v: _distance(r, v))
        if b.min() > BAND_CELLS * cell or b.max() < -reach:
            continue
        verts[k], base[k] = v, b
        if aimed:
            speed[k] = np.asarray(rate(torch.flux(v)), np.float64) * (b > -reach)
        else:  # worked out every step at the surface point over each vertex (below); here only "can it be hot"
            pad = (BAND_CELLS + 1.0) * cell
            speed[k] = np.full(len(v), float(torch.support(v.min(0) - pad, v.max(0) + pad) is not None))
    keys = list(verts)
    own = np.zeros((8, 8, 8), bool)
    own[:SPAN, :SPAN, :SPAN] = True  # each vertex is owned by one tile (the far border belongs to the next)
    own = own.reshape(-1)
    hot = [k for k in keys if speed[k].max() > 0.0]
    jet = np.asarray(torch.direction, np.float64) / np.linalg.norm(torch.direction) if aimed else None
    m_drop = drop_mass if drop_mass is not None else density * cell ** 3 * 8.0
    pend = pending if pending is not None else {}
    for k in hot:
        pend.setdefault(k, [0.0, np.zeros(3)])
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
            if aimed:
                facing = np.clip(-(g @ jet) / np.maximum(gn, 1e-12), 0.0, 1.0)
                spd = speed[k]
            else:
                # the heat (or acid) next to the surface over each vertex, one cell outside it: every vertex of a
                # column under a hot spot moves with its surface, as under a torch
                nrm = g / np.maximum(gn, 1e-12)[:, None]
                surf = verts[k] - nrm * (d - cell)[:, None]
                facing = 1.0
                spd = np.where(live, np.asarray(rate(torch.flux(surf)), np.float64), 0.0) * (base[k] > -reach)
            # level set: d_t = V |grad d|, so the front moves at V even where the corrected d is not unit slope
            inc = np.where(live, spd * facing * np.clip(gn, 0.2, 5.0) * dt, 0.0)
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
            if pm[0] >= m_drop and m_drop > 0:
                drops.append(pm[1] / pm[0])
                masses.append(pm[0])
                times.append((step + 1) * dt)
                pend[k] = [0.0, np.zeros(3)]
        st.sync(sorted(hot, reverse=True))  # shared borders take their owner's values
    for k, pm in ({} if pending is not None else pend).items():  # what is left melts too: nothing is lost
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


__all__ = ["BAND_CELLS", "AcidBath", "AcidSpray", "GasHeat", "MeltResult", "Torch", "banded", "dissolve", "front_speed",
           "melt"]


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
        if isinstance(h, dict) and h.get("kind") == "gas":
            out.append(_parse_gas(i, h))
            continue
        if not isinstance(h, dict) or h.get("kind", "torch") != "torch":
            raise FieldError(f"heat source {i}: kind is 'torch' or 'gas'")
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


def _heat_key(heat: list) -> str:
    """A digest of a heat list (a gas source's voxel arrays in full: repr would shorten them)."""
    import hashlib

    m = hashlib.sha1()
    for h in heat:
        t = h["torch"]
        if isinstance(t, GasHeat):
            m.update(repr((t.origin, t.dx, t.ambient)).encode())
            m.update(np.ascontiguousarray(t.ijk, np.int64).tobytes())
            m.update(np.ascontiguousarray(t.temperature, np.float64).tobytes())
        else:
            m.update(repr(t).encode())
        m.update(repr((h["start"], h["end"])).encode())
    return m.hexdigest()


def _parse_gas(i: int, h: dict) -> dict:
    try:
        ijk = np.asarray(h["ijk"], np.int64).reshape(-1, 3)
        t = np.asarray(h["temperature"], np.float64).reshape(-1)
        origin, dx = [float(v) for v in h["origin"]], float(h["dx"])
        start, end, ambient = float(h.get("start", 0.0)), float(h.get("end", 1e9)), float(h.get("ambient", 293.15))
    except (KeyError, TypeError, ValueError):
        raise FieldError(f"heat source {i} (gas) needs origin, dx, ijk (3 integers a voxel) and temperature (K "
                         "above ambient, one a voxel); field_heat_from_sim writes these") from None
    if len(ijk) != len(t) or len(origin) != 3 or not dx > 0 or end < start or not np.all(np.isfinite(t)):
        raise FieldError(f"heat source {i} (gas): one temperature per voxel, dx > 0, end after start")
    return {"torch": GasHeat(tuple(origin), dx, ijk, t, ambient), "start": start, "end": end}


_SEQ: dict = {}  # (field, heat, cell, material, start temperature, fps) -> [frame, store, drops, masses, times]


def melt_at(f: FieldModel, heat: list, material, frame: float, fps: float, cell: float,
            start_temperature: float = 293.15, tag: str = "",
            gather: bool = False) -> tuple[object, np.ndarray, np.ndarray, np.ndarray]:
    """The band store and the drops so far at ``frame``: the heat is run one frame at a time and the latest
    frame is kept, so playing forward costs one frame's melt per frame. Runs with another ``tag`` keep their
    own latest frame (the whole shot's liquid next to the frame on screen). ``gather``: part-drops wait for
    the next frame (whole drops for the liquid solver) instead of leaving at the end of every frame."""
    key = (tag, gather, f.key(), _heat_key(heat), cell, material.name, start_temperature, fps)
    want = int(np.floor(frame + 1e-9))
    s = _SEQ.get(key)
    if s is None or s[0] > want:
        from splatchar.model.band import BandStore

        s = [0, BandStore(cell), [], [], [], {}]
    fr, store, drops, masses, times, pending = s

    def rate(q):
        return front_speed(q, material, start_temperature)

    while fr < want:
        t0, t1 = fr / fps, (fr + 1) / fps
        for h in heat:
            a, b = max(t0, h["start"]), min(t1, h["end"])
            if b > a:
                front_speed(np.zeros(1), material, start_temperature)
                if isinstance(h["torch"], GasHeat):
                    h["torch"].wall = start_temperature  # the wall's own temperature sets what the gas gives it
                r = recede(f, h["torch"], rate, material.density, b - a, cell, store, None,
                           pending if gather else None)
                store = r.store
                drops.extend(r.drops.tolist())
                masses.extend(r.masses.tolist())
                times.extend((a + r.times).tolist())
        fr += 1
    s = [fr, store, drops, masses, times, pending]
    if len(_SEQ) >= 8:
        _SEQ.pop(next(iter(_SEQ)))
    _SEQ[key] = s
    return store, *_with_pending(drops, masses, times, pending, fr / fps)


def _with_pending(drops, masses, times, pending: dict, now: float):
    """The drops made so far plus what is still gathering (each tile's part-drop, so no mass is missing)."""
    part = [(pm[1] / pm[0], pm[0]) for pm in pending.values() if pm[0] > 0.0]
    d = np.asarray([*drops, *[p for p, _ in part]], np.float64).reshape(-1, 3)
    return d, np.asarray([*masses, *[m for _, m in part]]), np.asarray([*times, *[now] * len(part)])


# -- heat from the gas solver (fire, hot smoke) ------------------------------------------------------------------
SIGMA = 5.670374419e-8  # Stefan-Boltzmann [W/m^2 K^4]
# a flame a few tens of cm thick is optically thin; with the solver's hottest gas (~2,500 K) this gives about
# 0.27 MW/m^2, the heat flux of a jet fire engulfing a part, and a few kW/m^2 from warm smoke
FLAME_EMISSIVITY = 0.1
FIRE_H = 25.0  # W/m^2 K: convection from buoyant fire gases to a surface


@dataclass
class GasHeat:
    """The gas solver's temperature over some time, as a heat source: a surface point takes the hottest gas
    within one voxel of it (the gas right next to the wall) and receives convection plus the flame's radiation,

        q = h (T_gas - T_wall) + emissivity sigma (T_gas^4 - T_wall^4)     [W/m^2]

    with the wall at its start temperature (melting needs the front at the melting point, the rest of the part
    stays cooler; the energy balance in ``front_speed`` already pays to heat it). Voxels are given by integer
    coordinates ``ijk`` (N, 3) of the gas grid (``origin``, ``dx``) and their temperature above ``ambient`` [K]."""

    origin: tuple
    dx: float
    ijk: np.ndarray
    temperature: np.ndarray
    ambient: float = 293.15
    wall: float = 293.15
    h: float = FIRE_H
    emissivity: float = FLAME_EMISSIVITY
    direction = None  # heats from all sides

    def __post_init__(self):
        ijk = np.asarray(self.ijk, np.int64).reshape(-1, 3)
        t = np.asarray(self.temperature, np.float64).reshape(-1)
        self._lo = ijk.min(0) - 1 if len(ijk) else np.zeros(3, np.int64)
        self._dims = (ijk.max(0) + 2 - self._lo + 1) if len(ijk) else np.ones(3, np.int64)
        # every voxel hands its temperature to its 26 neighbours too, keeping the hottest: a wall point then
        # reads the gas next to it even when its own voxel is inside the part
        off = np.stack(np.meshgrid(*[np.arange(-1, 2)] * 3, indexing="ij"), -1).reshape(-1, 3)
        keys = self._key((ijk[None] + off[:, None]).reshape(-1, 3))
        vals = np.tile(t, len(off))
        order = np.lexsort((-vals, keys))
        keys, vals = keys[order], vals[order]
        first = np.r_[True, keys[1:] != keys[:-1]] if len(keys) else np.zeros(0, bool)
        self._keys, self._vals = keys[first], vals[first]
        hot = ijk[t > 0.0]
        o, dx = np.asarray(self.origin, np.float64), float(self.dx)
        self._box = (o + (hot.min(0) - 1) * dx, o + (hot.max(0) + 2) * dx) if len(hot) else None

    def _key(self, ijk):
        q = np.asarray(ijk, np.int64) - self._lo
        ok = np.all((q >= 0) & (q < self._dims), axis=1)
        k = (q[:, 0] * self._dims[1] + q[:, 1]) * self._dims[2] + q[:, 2]
        return np.where(ok, k, -1)

    def gas_temperature(self, p: np.ndarray) -> np.ndarray:
        """Hottest gas above ambient within one voxel of each point [K]."""
        ijk = np.floor((np.asarray(p, np.float64) - np.asarray(self.origin)) / self.dx).astype(np.int64)
        k = self._key(ijk.reshape(-1, 3))
        if not len(self._keys):
            return np.zeros(len(k))
        i = np.clip(np.searchsorted(self._keys, k), 0, len(self._keys) - 1)
        return np.where((k >= 0) & (self._keys[i] == k), self._vals[i], 0.0)

    def heat_flux(self, gas: np.ndarray) -> np.ndarray:
        tg = self.ambient + np.asarray(gas, np.float64)
        q = self.h * (tg - self.wall) + self.emissivity * SIGMA * (tg ** 4 - self.wall ** 4)
        return np.maximum(q, 0.0)

    def flux(self, p: np.ndarray) -> np.ndarray:
        return self.heat_flux(self.gas_temperature(p))

    def peak(self) -> float:
        return float(self.heat_flux(np.asarray([self._vals.max() if len(self._vals) else 0.0]))[0])

    def support(self, lo: np.ndarray, hi: np.ndarray):
        if self._box is None:
            return None
        a, b = np.maximum(self._box[0], lo), np.minimum(self._box[1], hi)
        return (a, b) if np.all(a <= b) else None


def gas_heat_entry(gas: GasHeat, start: float, end: float) -> dict:
    """A Field Melt heat list entry for a gas snapshot (compact: integer voxels, whole kelvin)."""
    ijk = np.asarray(gas.ijk, np.int64).reshape(-1, 3)
    return {"kind": "gas", "start": float(start), "end": float(end), "origin": [float(v) for v in gas.origin],
            "dx": float(gas.dx), "ambient": float(gas.ambient), "ijk": ijk.reshape(-1).tolist(),
            "temperature": np.round(np.asarray(gas.temperature, np.float64)).astype(int).tolist()}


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


# -- acid ---------------------------------------------------------------------------------------------------------
@dataclass
class AcidSpray(Torch):
    """Acid sprayed from ``at`` along ``direction`` in a spot of ``radius`` (one standard deviation):
    ``strength`` (0..1, 1 = strong acid) at the spot's centre, less outward. ``power`` is unused."""

    strength: float = 1.0

    def flux(self, p: np.ndarray) -> np.ndarray:
        o = np.asarray(self.at, np.float64)
        d = np.asarray(self.direction, np.float64)
        d = d / np.linalg.norm(d)
        w = np.asarray(p, np.float64) - o
        along = w @ d
        r2 = np.einsum("ij,ij->i", w, w) - along * along
        s2 = self.radius * self.radius
        return np.where((r2 < 9.0 * s2) & (along > 0.0), self.strength * np.exp(-0.5 * r2 / s2), 0.0)


@dataclass
class AcidBath:
    """A pool of acid: every surface below ``level`` (world z), inside the box ``lo``..``hi`` across, is
    dissolved at ``strength`` (0..1). The surface goes down evenly on every wetted side."""

    level: float
    strength: float = 1.0
    lo: tuple = (-1e9, -1e9, -1e9)
    hi: tuple = (1e9, 1e9, 1e9)
    direction = None  # wets from all sides

    def flux(self, p: np.ndarray) -> np.ndarray:
        p = np.asarray(p, np.float64).reshape(-1, 3)
        inside = np.all((p >= np.asarray(self.lo)) & (p <= np.asarray(self.hi)), axis=1) & (p[:, 2] < self.level)
        return np.where(inside, self.strength, 0.0)

    def peak(self) -> float:
        return float(self.strength)

    def support(self, lo: np.ndarray, hi: np.ndarray):
        a = np.maximum(np.asarray(lo, np.float64), self.lo)
        b = np.minimum(np.asarray(hi, np.float64), [*self.hi[:2], min(self.hi[2], self.level)])
        return (a, b) if np.all(a <= b) else None


def acid_speed(strength: np.ndarray, material) -> np.ndarray:
    """How fast acid of ``strength`` dissolves the surface [m/s]."""
    if material.acid_rate <= 0.0:
        raise FieldError(f"{material.name} resists acid here (no acid rate); try steel, aluminium, iron or "
                         "concrete")
    return material.acid_rate * np.asarray(strength, np.float64)


def dissolve(f: FieldModel, acid, material, duration: float, cell: float = 0.002, store=None) -> MeltResult:
    """Run acid (``AcidSpray`` or ``AcidBath``) on field ``f`` for ``duration`` seconds. The material goes into
    solution: ``melted_mass`` says how much, and no drops or grains are made."""
    acid_speed(np.zeros(1), material)
    r = recede(f, acid, lambda a: acid_speed(a, material), material.density, duration, cell, store,
               drop_mass=float("inf"))
    return MeltResult(r.band, r.store, np.zeros((0, 3)), np.zeros(0), np.zeros(0), r.melted_mass, r.steps, r.stats)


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
        kind = h.get("kind", "jet") if isinstance(h, dict) else None
        if kind == "acid_bath":
            try:
                level, strength = float(h["level"]), float(h.get("strength", 1.0))
                lo = [float(v) for v in h.get("lo", (-1e9, -1e9, -1e9))]
                hi = [float(v) for v in h.get("hi", (1e9, 1e9, 1e9))]
                start, end = float(h.get("start", 0.0)), float(h.get("end", 1e9))
            except (KeyError, TypeError, ValueError):
                raise FieldError(f"source {i} (acid_bath) needs level (z, m) and may have strength (0..1), lo, hi, "
                                 "start, end (s)") from None
            if not 0 < strength <= 1 or len(lo) != 3 or len(hi) != 3 or end < start:
                raise FieldError(f"source {i} (acid_bath): strength above 0 and at most 1, end after start")
            out.append({"kind": kind, "level": level, "strength": strength, "lo": lo, "hi": hi, "start": start,
                        "end": end})
            continue
        if kind not in ("jet", "acid"):
            raise FieldError(f"source {i}: kind is 'jet', 'acid' or 'acid_bath'")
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
        row = {"kind": kind, "at": at, "at_end": at_end, "direction": d, "speed": speed, "radius": radius,
               "start": start, "end": end}
        if kind == "acid":
            try:
                row["strength"] = float(h.get("strength", 1.0))
            except (TypeError, ValueError):
                row["strength"] = -1.0
            if not 0 < row["strength"] <= 1:
                raise FieldError(f"source {i} (acid): strength above 0 and at most 1")
        out.append(row)
    return out


def erode_at(f: FieldModel, jets: list, material, frame: float, fps: float, cell: float):
    """The band and the grains so far at ``frame``: one frame at a time, each jet where its nozzle is at the
    middle of the frame (the latest frame is kept, like ``melt_at``)."""
    key = ("erode", f.key(), repr(jets), cell, material.name, fps)
    want = int(np.floor(frame + 1e-9))
    s = _SEQ.get(key)
    if s is None or s[0] > want:
        from splatchar.model.band import BandStore

        s = [0, BandStore(cell), [], [], [], {}]
    fr, store, drops, masses, times, pending = s
    while fr < want:
        t0, t1 = fr / fps, (fr + 1) / fps
        for j in jets:
            a, b = max(t0, j["start"]), min(t1, j["end"])
            if b <= a:
                continue
            kind = j.get("kind", "jet")
            if kind == "acid_bath":
                r = dissolve(f, AcidBath(j["level"], j["strength"], tuple(j["lo"]), tuple(j["hi"])), material,
                             b - a, cell, store)
                store = r.store
                continue
            span = max(min(j["end"], 1e8) - j["start"], 1e-9)
            u = min(max((0.5 * (a + b) - j["start"]) / span, 0.0), 1.0) if j["end"] < 1e8 else 0.0
            at = (1 - u) * np.asarray(j["at"]) + u * np.asarray(j["at_end"])
            if kind == "acid":
                r = dissolve(f, AcidSpray(tuple(at), tuple(j["direction"]), 0.0, j["radius"], j["strength"]),
                             material, b - a, cell, store)
                store = r.store
                continue
            wear_speed(np.zeros(1), material)
            r = recede(f, WaterJet(tuple(at), tuple(j["direction"]), 0.0, j["radius"], j["speed"]),
                       lambda p: wear_speed(p, material), material.density, b - a, cell, store)
            store = r.store
            drops.extend(r.drops.tolist())
            masses.extend(r.masses.tolist())
            times.extend((a + r.times).tolist())
        fr += 1
    s = [fr, store, drops, masses, times, pending]
    if len(_SEQ) >= 8:
        _SEQ.pop(next(iter(_SEQ)))
    _SEQ[key] = s
    return store, *_with_pending(drops, masses, times, pending, fr / fps)
