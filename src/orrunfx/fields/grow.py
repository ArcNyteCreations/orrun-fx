# SPDX-License-Identifier: GPL-3.0-or-later
"""Growth (FS6): rust, ice, frost, moss and crystals grow out of a field part over time, stored in the thin band.

Each kind of growth is a layer of its own (a part tagged with the layer's material: rust, ice, frost, moss, salt,
quartz), so Field to Physical, the colliders and the look see it, and it adds its mass. The layers sit on top of
each other in the order they are listed (rust always lowest: it grows out of the steel). Every layer is one ``band`` recipe node over the part's exact formula:
its outer surface is the part's distance corrected per band vertex, in 8 x 8 x 8 tiles near the surface only.

The thickness at a band vertex is a closed formula of time, the conditions and the surface under it (its normal,
the material of the part there), so a frame never depends on the frames before it: jumping to a frame gives what
playing does, on every machine.

Rates (the sources are current standards; the rest are marked as guesses):

* **rust** grows only on iron and steel parts (materials with ``rust_rate``). Steel lost in ``t`` years follows
  ISO 9224:2012, loss = r_corr t^0.523, with the first-year rate r_corr from the ISO 9223:2012 corrosivity
  category of the air, times the material's ``rust_rate`` (1 = carbon steel) (C1 to CX; C3, a town, is 25 to 50 um a year). The steel recedes by the loss and the rust,
  RUST_EXPANSION times its volume (2 to 4 in the literature, 3 used), stands out of the old surface.
* **ice** grows where it is below freezing and wet: freezing spray or rain carried by the wind (water content w
  [kg/m^3], wind speed V). ISO 12494:2017's accretion model: the mass flux reaching a face is E w V cos(angle to
  the wind) (collision efficiency E, 1 for large parts), and no more of it freezes than the air can take the latent
  heat away, h (273.15 K - T_air) / L (wet growth, glaze). Faces turned from the wind get none. The convection
  coefficient h = 5.7 + 3.8 V W/(m^2 K) is the flat-plate wind rule (old, background only; a guess to tune).
* **frost** deposits from humid air on a part colder than the air's frost point: flux = h_m (rho_v,air -
  rho_v,sat-ice(T_surface)), h_m from h by the Chilton-Colburn analogy, saturation vapour over ice and water from
  Murphy and Koop (2005). Frost density FROST_DENSITY (50 to 400 kg/m^3 measured; 200 used, a guess).
* **moss** covers wood, stone, brick and concrete where it is damp (humidity 70% or more) and above freezing,
  thicker on faces turned up; MOSS_RATE a year up to MOSS_MAX (look calibration, a guess).
* **crystals** (salt cubes, quartz prisms) grow from seed points, each seed a cluster of crystals turned off the
  surface normal by up to ``spread`` degrees, their length growing at ``rate`` m/s (look calibration).

Any kind takes a ``rate`` [m/s] to set the speed by hand (ice and frost: thickness; crystals: length).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field

import numpy as np

from .melt import BAND_CELLS
from .model import FieldError, FieldModel

YEAR = 365.25 * 86400.0
KINDS = ("rust", "ice", "frost", "moss", "crystals")
LAYER_MATERIAL = {"rust": "rust", "ice": "ice", "frost": "frost", "moss": "moss"}  # crystals: their own

# ISO 9223:2012 first-year corrosion of carbon steel by corrosivity category [m/year] (middle of each band)
CORROSIVITY = {"C1": 0.7e-6, "C2": 13e-6, "C3": 37.5e-6, "C4": 65e-6, "C5": 140e-6, "CX": 450e-6}
RUST_EXPONENT = 0.523  # ISO 9224:2012 b for carbon steel
RUST_EXPANSION = 3.0  # rust volume per volume of steel it eats
FROST_DENSITY = 200.0
MOSS_RATE = 2e-3  # m/year (guess)
MOSS_MAX = 0.02  # m (guess)
MOSS_ON = ("timber", "oak", "pine", "stone", "sandstone", "brick", "concrete")
CRYSTALS = ("salt", "quartz")


# -- air ------------------------------------------------------------------------------------------------------
def vapour_pressure(T: float, over_ice: bool) -> float:
    """Saturation vapour pressure [Pa] at T [K] over ice or (supercooled) water (Murphy and Koop 2005)."""
    if over_ice:
        return math.exp(9.550426 - 5723.265 / T + 3.53068 * math.log(T) - 0.00728332 * T)
    return math.exp(54.842763 - 6763.22 / T - 4.210 * math.log(T) + 0.000367 * T
                    + math.tanh(0.0415 * (T - 218.8)) * (53.878 - 1331.22 / T - 9.44523 * math.log(T) + 0.014025 * T))


def vapour_density(T: float, over_ice: bool) -> float:
    return vapour_pressure(T, over_ice) / (461.5 * T)


def convection(wind_speed: float) -> float:
    """Heat transfer coefficient [W/(m^2 K)] in wind (flat-plate wind rule; a guess to tune)."""
    return 5.7 + 3.8 * wind_speed


@dataclass
class Climate:
    air_temperature: float = 283.15  # K
    humidity: float = 0.6  # relative, 0..1
    surface_temperature: float = 0.0  # K; 0 = the air's
    corrosivity: str = "C3"

    def surface(self) -> float:
        return self.surface_temperature or self.air_temperature


# -- one growth ------------------------------------------------------------------------------------------------
@dataclass
class Growth:
    kind: str
    start: float = 0.0
    end: float = math.inf
    rate: float | None = None  # m/s by hand
    time_scale: float = 1.0  # world seconds per second of the shot (a year a second: 3.15e7)
    wind: tuple = (0.0, 0.0, 0.0)  # m/s (ice: carries the spray; frost: speeds the air past the part)
    water: float = 0.0  # kg/m^3 of liquid water in the air (ice)
    corrosivity: str = ""  # rust: overrides the climate's
    material: str = "quartz"  # crystals
    seeds: list = field(default_factory=list)  # crystals: [[x, y, z], ...]
    count: int = 0  # crystals: seeds scattered on the surface
    seed: int = 0
    per_seed: int = 5
    spread: float = 30.0  # degrees
    aspect: float = 0.2  # crystal width / length
    name: str = ""

    def exposure(self, t: float) -> float:
        """World seconds of growth by shot time t."""
        return max(min(t, self.end) - self.start, 0.0) * self.time_scale


def parse_growth(text: str, seeds: np.ndarray | None = None) -> list[Growth]:
    """Growth entries from a node's JSON list (refuses unknown kinds and keys). ``seeds`` (points wired into the
    node) go to crystals that name no seeds or count of their own."""
    try:
        raw = json.loads(text or "[]")
    except json.JSONDecodeError as e:
        raise FieldError(f"growth is not valid JSON: {e}") from None
    if not isinstance(raw, list):
        raise FieldError("growth must be a JSON list")
    known = set(Growth.__dataclass_fields__)
    out = []
    for i, g in enumerate(raw):
        if not isinstance(g, dict) or g.get("kind") not in KINDS:
            raise FieldError(f"growth {i}: kind must be one of {', '.join(KINDS)}")
        bad = set(g) - known
        if bad:
            raise FieldError(f"growth {i}: unknown keys {sorted(bad)}")
        e = Growth(**g)
        e.end = math.inf if e.end is None else float(e.end)
        if e.end < e.start or e.time_scale <= 0 or (e.rate is not None and e.rate < 0):
            raise FieldError(f"growth {i}: needs end >= start, time_scale > 0 and rate >= 0")
        if e.kind == "crystals":
            if not e.seeds and e.count <= 0 and seeds is not None and len(seeds):
                e.seeds = np.asarray(seeds, np.float64).reshape(-1, 3).tolist()
            if e.material not in CRYSTALS:
                raise FieldError(f"growth {i}: crystals are {' or '.join(CRYSTALS)}")
            if not e.seeds and e.count <= 0:
                raise FieldError(f"growth {i}: crystals need seeds or a count")
        if e.kind == "rust" and (e.corrosivity or "C3") not in CORROSIVITY:
            raise FieldError(f"growth {i}: corrosivity is one of {', '.join(CORROSIVITY)}")
        if len(e.wind) != 3:
            raise FieldError(f"growth {i}: wind is [x, y, z] in m/s")
        e.name = e.name or f"{e.kind}{i}"
        if any(o.name == e.name for o in out):
            raise FieldError(f"growth {i}: two growths are called {e.name!r}")
        out.append(e)
    return out


def rust_loss(g: Growth, climate: Climate, t: float) -> float:
    """Steel lost [m] by shot time t (ISO 9224 power law)."""
    years = g.exposure(t) / YEAR
    if g.rate is not None:
        return g.rate * g.exposure(t)
    return CORROSIVITY[g.corrosivity or climate.corrosivity] * years ** RUST_EXPONENT if years > 0 else 0.0


def ice_rate(g: Growth, climate: Climate, facing: np.ndarray) -> np.ndarray:
    """Ice thickness rate [m/s] on faces whose cosine to the wind is ``facing``."""
    from ..destruction.materials import structural

    ice = structural("ice")
    wind = float(np.linalg.norm(g.wind))
    if g.rate is not None:
        return g.rate * (facing if wind > 0 else np.ones_like(facing))
    cold = 273.15 - climate.air_temperature
    if cold <= 0 or g.water <= 0 or wind <= 0:
        return np.zeros_like(facing)
    flux = g.water * wind * facing  # kg/(m^2 s) reaching the face (E = 1)
    frozen = np.minimum(flux, convection(wind) * cold / ice.latent_heat)
    return frozen / ice.density


def frost_rate(g: Growth, climate: Climate) -> float:
    if g.rate is not None:
        return g.rate
    Ts, Ta = climate.surface(), climate.air_temperature
    if Ts >= 273.15:
        return 0.0
    air = climate.humidity * vapour_density(Ta, Ta < 273.15)
    flux = convection(float(np.linalg.norm(g.wind))) / (1.2 * 1005.0 * 0.85 ** (2.0 / 3.0)) * (
        air - vapour_density(Ts, True))
    return max(flux, 0.0) / FROST_DENSITY


def moss_thickness(g: Growth, climate: Climate, t: float, up: np.ndarray) -> np.ndarray:
    if not (climate.humidity >= 0.7 and 273.15 < climate.air_temperature < 303.15) and g.rate is None:
        return np.zeros_like(up)
    r = (g.rate * YEAR) if g.rate is not None else MOSS_RATE
    h = MOSS_MAX * (1.0 - math.exp(-r * g.exposure(t) / YEAR / MOSS_MAX))
    return h * np.clip(0.5 + 0.5 * up, 0.0, 1.0)


# -- crystals --------------------------------------------------------------------------------------------------
@dataclass
class Crystal:
    base: np.ndarray  # where it stands (on the surface)
    axis: np.ndarray  # unit
    length: float
    width: float  # half width (cube: half edge; prism: hexagon inradius)
    cube: bool

    def distance(self, p: np.ndarray) -> np.ndarray:
        """Signed distance (exact inside, a lower bound outside near edges) to the crystal; its foot sinks one
        width into the part so it stands on curved surfaces too."""
        a = self.axis
        u = np.cross(a, [1.0, 0.0, 0.0] if abs(a[0]) < 0.9 else [0.0, 1.0, 0.0])
        u /= np.linalg.norm(u)
        v = np.cross(a, u)
        q = p - self.base
        x, y, z = q @ u, q @ v, q @ a
        w, L = self.width, self.length
        if self.cube:
            c = np.stack([np.abs(x), np.abs(y), np.abs(z - 0.5 * (L - w))], -1) - [w, w, 0.5 * (L + w)]
            out = np.linalg.norm(np.maximum(c, 0.0), axis=-1)
            return out + np.minimum(c.max(-1), 0.0)
        d = -(z + w)  # foot
        top = max(L - w * math.tan(math.radians(52.0)), 0.0)  # the pointed cap's faces lean 38 deg off the axis
        sa, ca = math.sin(math.radians(52.0)), math.cos(math.radians(52.0))
        for k in range(6):
            t = math.radians(60.0 * k)
            r = x * math.cos(t) + y * math.sin(t)
            d = np.maximum(d, r - w)
            d = np.maximum(d, (r - w) * sa + (z - top) * ca)  # through the side face's top edge, apex at L
        return d

    def bounds(self):
        r = math.sqrt(3.0) * self.width + 1e-9
        ends = np.stack([self.base - self.axis * self.width, self.base + self.axis * self.length])
        return ends.min(0) - r, ends.max(0) + r


def _project(f: FieldModel, p: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Points moved onto the surface (two Newton steps), their normals and remaining distance."""
    for _ in range(3):
        d = _exact(f, p)
        n = f.gradient(p)
        n /= np.maximum(np.linalg.norm(n, axis=1), 1e-12)[:, None]
        p = p - n * d[:, None]
    return p, n, _exact(f, p)


def crystals(f: FieldModel, g: Growth, t: float, cell: float) -> list[Crystal]:
    """The crystals of growth ``g`` at shot time ``t`` (the same seeds and shapes on every machine)."""
    rng = np.random.default_rng(g.seed)
    if g.seeds:
        seeds = np.asarray(g.seeds, np.float64).reshape(-1, 3)
    else:
        lo, hi = f.bounds()
        seeds = rng.uniform(lo, hi, size=(max(g.count, 1) * 8, 3))
    seeds, normals, d = _project(f, seeds)
    ok = np.abs(d) < 0.25 * cell
    seeds, normals = seeds[ok], normals[ok]
    if not g.seeds:
        seeds, normals = seeds[:g.count], normals[:g.count]
    rate = g.rate if g.rate is not None else 2e-4
    L0 = rate * g.exposure(t)
    out = []
    if L0 <= 0:
        return out
    for s, n in zip(seeds, normals, strict=True):
        for _ in range(max(g.per_seed, 1)):
            tilt = math.radians(g.spread) * math.sqrt(rng.uniform())
            spin = rng.uniform(0.0, 2.0 * math.pi)
            u = np.cross(n, [1.0, 0.0, 0.0] if abs(n[0]) < 0.9 else [0.0, 1.0, 0.0])
            u /= np.linalg.norm(u)
            v = np.cross(n, u)
            a = n * math.cos(tilt) + (u * math.cos(spin) + v * math.sin(spin)) * math.sin(tilt)
            size = rng.uniform(0.5, 1.0)
            off = (u * rng.normal() + v * rng.normal()) * 4.0 * cell  # fixed: a foot never walks as it grows
            L = L0 * size
            out.append(Crystal(s + off, a, L, max(0.5 * g.aspect * L, 0.5 * cell), g.material == "salt"))
    if out:  # every foot back on the surface
        feet = _project(f, np.asarray([c.base for c in out]))[0]
        for c, p in zip(out, feet, strict=True):
            c.base = p
    return out


# -- the layers ------------------------------------------------------------------------------------------------
def _exact(f: FieldModel, p: np.ndarray) -> np.ndarray:
    r = f.recipe()
    return np.concatenate([r.distance(p[i:i + 200]) for i in range(0, len(p), 200)]) if len(p) else np.zeros(0)


def _surface(f: FieldModel, st, key):
    """Per vertex of a tile: distance, unit normal, the material of the part under it (cached on the field)."""

    def make():
        v = st.vertices(key).reshape(-1, 3)
        d = _exact(f, v)
        n = f.gradient(v)
        n /= np.maximum(np.linalg.norm(n, axis=1), 1e-12)[:, None]
        q = v - n * d[:, None]
        _, owner = f.evaluate(q)
        parts = f.shape_parts()
        tags = f.tags
        mats = np.asarray([(tags[parts[o]]["material"] if 0 <= o < len(parts) and parts[o] else "") for o in owner])
        return v, d, n, mats

    return f.cached(("grow_surface", st.cell, key), make)


@dataclass
class GrowResult:
    field: FieldModel
    layers: list  # [{"name", "kind", "material", "band", "mass", "thickest"}]
    metal_lost: float  # kg of steel eaten by rust
    added_mass: float  # kg the part gained in all
    stats: dict


def grow(f: FieldModel, growths: list[Growth], climate: Climate, t: float, cell: float = 0.002,
         name: str = "grow") -> GrowResult:
    """``f`` with every growth as it stands at shot time ``t``."""
    from splatchar.model.band import SPAN, BandStore

    from ..destruction.materials import STRUCTURAL, structural

    if cell <= 0:
        raise FieldError("the band cell must be positive")
    growths = sorted(growths, key=lambda g: g.kind != "rust")  # rust grows out of the steel: always lowest
    band = BAND_CELLS * cell
    # the most any layer reaches, to find the tiles that matter
    rust_g = [g for g in growths if g.kind == "rust"]
    loss_max = sum(rust_loss(g, climate, t) for g in rust_g)
    out_max = 0.0
    for g in growths:
        if g.kind == "rust":
            out_max += (RUST_EXPANSION - 1.0) * rust_loss(g, climate, t)
        elif g.kind == "ice":
            out_max += float(ice_rate(g, climate, np.ones(1))[0]) * g.exposure(t)
        elif g.kind == "frost":
            out_max += frost_rate(g, climate) * g.exposure(t)
        elif g.kind == "moss":
            out_max += float(moss_thickness(g, climate, t, np.ones(1))[0])
    cryst = {g.name: crystals(f, g, t, cell) for g in growths if g.kind == "crystals"}
    probe = BandStore(cell)
    lo, hi = f.bounds()
    keys = set()
    if out_max > 0 or loss_max > 0:
        from .fuse import _surface_tiles

        keys |= set(_surface_tiles(f, probe, -band - loss_max, out_max + band))
    tip = 0.0
    for cs in cryst.values():
        for c in cs:
            a, b = c.bounds()
            keys |= set(probe.tiles_near(a - band - out_max, b + band + out_max))
            tip = max(tip, c.length)
    keys = sorted(keys)
    own = np.zeros((8, 8, 8), bool)
    own[:SPAN, :SPAN, :SPAN] = True
    own = own.reshape(-1)
    vol = cell ** 3

    def solid(d):
        return np.clip(0.5 - d / cell, 0.0, 1.0)

    rusting = {m: x.rust_rate for m, x in STRUCTURAL.items() if x.rust_rate > 0}
    base_st = BandStore(cell)
    stores = [BandStore(cell) for _ in growths]
    vols = [0.0] * len(growths)
    thick = [0.0] * len(growths)
    lost = 0.0
    for k in keys:
        v, d, n, mats = _surface(f, probe, k)
        steel = np.asarray([rusting.get(m, 0.0) for m in mats])  # rust speed against carbon steel
        loss = np.zeros(len(v))
        layers = []
        for g in growths:  # rust eats in first: every layer stands on the old surface
            if g.kind == "rust":
                loss += steel * rust_loss(g, climate, t)
        inner = d + loss  # the steel left
        prev = inner
        for i, g in enumerate(growths):
            if g.kind == "rust":  # the first from the eaten-back steel, each next one on the last
                h = steel * rust_loss(g, climate, t) * RUST_EXPANSION
                new = prev - h
            elif g.kind == "ice":
                w = np.asarray(g.wind, np.float64)
                facing = np.clip(-(n @ w) / max(np.linalg.norm(w), 1e-12), 0.0, 1.0) if np.any(w) else np.ones(len(v))
                h = ice_rate(g, climate, facing) * g.exposure(t)
                new = prev - h
            elif g.kind == "frost":
                h = np.full(len(v), frost_rate(g, climate) * g.exposure(t))
                new = prev - h
            elif g.kind == "moss":
                porous = np.isin(mats, MOSS_ON)
                h = moss_thickness(g, climate, t, n[:, 2]) * porous
                new = prev - h
            else:
                c = np.full(len(v), np.inf)
                for cr in cryst[g.name]:
                    c = np.minimum(c, cr.distance(v))
                new = np.minimum(prev, c)
                h = np.maximum(prev - new, 0.0)
            if g.kind != "crystals":  # crystals: their longest (below)
                thick[i] = max(thick[i], float(h.max(initial=0.0)))
            vols[i] += float(((solid(new) - solid(prev)) * own).sum() * vol)
            layers.append(new)
            prev = new
        if loss.any():
            dens = np.asarray([STRUCTURAL[m].density if m in rusting else 0.0 for m in mats])
            lost += float(((solid(d) - solid(inner)) * own * dens).sum() * vol)
        if loss.any():
            base_st.tile(k)[...] = loss.reshape(8, 8, 8).astype(np.float32)
        for i, new in enumerate(layers):
            corr = new - d
            if np.any(corr < -1e-9) and np.any(new < band):
                stores[i].tile(k)[...] = corr.reshape(8, 8, 8).astype(np.float32)
    for i, g in enumerate(growths):
        if g.kind == "crystals":
            thick[i] = max((c.length for c in cryst[g.name]), default=0.0)
    # the recipe: steel eaten back, then each layer's shell over the one under it
    parts, tags = {}, {}
    under = f.root
    if base_st.tiles:
        parts[f"{name}:steel"] = {"kind": "band", "child": f.root, "band": base_st.register(), "reach": 0.0}
        under = f"{name}:steel"
    pieces = [under]
    below = under  # what the next layer's shell is cut from
    centre = list(0.5 * (lo + hi))
    out_layers = []
    for i, g in enumerate(growths):
        st = stores[i]
        mat = g.material if g.kind == "crystals" else LAYER_MATERIAL[g.kind]
        mass = vols[i] * structural(mat).density
        info = {"name": f"{name}_{g.name}", "kind": g.kind, "material": mat, "band": None, "mass": mass,
                "thickest": thick[i], "tiles": len(st.tiles), "band_bytes": st.nbytes()}
        out_layers.append(info)
        if not st.tiles:
            continue
        sid = st.register()
        info["band"] = sid
        tag = f"{name}:{g.name}"
        reach = max(float(-t_.min()) for t_ in st.tiles.values())
        parts[f"{tag}:speck"] = {"kind": "sphere", "radius": 1e-6, "transform": {"translate": centre}}
        parts[f"{tag}:outer"] = {"kind": "band", "child": f.root, "band": sid, "reach": reach,
                                 "owner": f"{tag}:speck"}
        parts[tag] = {"kind": "subtract", "children": [f"{tag}:outer", below]}
        below = f"{tag}:outer"
        tags[f"{name}_{g.name}"] = {"material": mat, "form": "solid", "thickness": 0.0, "grain": [0.0, 0.0, 0.0],
                     "root": f"{tag}:speck"}
        pieces.append(tag)
    metal_lost = lost  # kg, each part at its own density
    added = sum(x["mass"] for x in out_layers) - metal_lost
    stats = {"tiles": len(keys), "band_bytes": base_st.nbytes() + sum(s.nbytes() for s in stores),
             "crystal_tip": tip, "stores": [base_st, *stores]}
    if len(pieces) == 1 and under == f.root:
        return GrowResult(f, out_layers, metal_lost, added, stats)
    out = FieldModel.build(name, {"kind": "union", "children": pieces}, [f], parts)
    allt = {**out.tags, **tags}
    return GrowResult(FieldModel(out.nodes, out.root, allt), out_layers, metal_lost, added, stats)


__all__ = ["CORROSIVITY", "KINDS", "Climate", "Crystal", "GrowResult", "Growth", "crystals", "frost_rate", "grow",
           "ice_rate", "parse_growth", "rust_loss", "vapour_pressure"]
