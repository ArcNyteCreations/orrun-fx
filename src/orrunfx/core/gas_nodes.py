# SPDX-License-Identifier: GPL-3.0-or-later
"""Gas microsolver nodes: smoke and heat built from parts inside a simulation zone (node networks N5).

The gas solver (``gas.solver.GasSolver``) is a fixed chain of steps: emit, advect, buoyancy, vorticity, walls,
pressure projection, dissipation. These nodes are those steps one by one, on the same Warp kernels, so a
network can reorder them, leave some out, run one twice, or put forces and particle operators between them
(a spell's smoke that a vortex spins and sparks ride on). Wired Emit, Advect, Buoyancy, Vorticity, Project,
Dissipate in a simulation zone gives what the gas solver gives for the same settings (tests check it).

**Where the gas lives.** On the geometry wire, so zones, Bake, Merge, the spreadsheet and the viewport take it
with no new wire type: each voxel of the gas's active tiles is a point in the point group ``gas``, at the voxel's
centre, with

* ``voxel`` (int, 3): the voxel's place in the grid,
* ``vel`` (float, 3): the flow through the voxel's low x, y and z faces (the solver's staggered velocity), m/s,
* ``pressure``: the last projection's pressure (the next one starts from it),
* one float per channel (``density``, ``temperature`` above the air, ``fuel``...).

Detail attributes say the grid: ``gas_origin`` (corner of voxel 0, m), ``gas_dx`` (voxel size, m), ``gas_size``
(voxels on each axis), ``gas_closed`` (closed sides as the grid's bits) and ``gas_channels`` (the channel names,
space separated). Other points in the same geometry (particles, meshes) are left alone by these nodes, and
particle nodes leave the gas alone.

Tiles of 8 x 8 x 8 voxels follow the gas as in the solver: Advect keeps the tiles that hold gas plus one tile
round them, Emit opens the tiles under its shape. Nothing here is a second gas solver: each node builds the
solver's grid from the points, runs its kernels, and writes the points back.
"""

from __future__ import annotations

import math

import numpy as np

from .geometry import Geometry, GeometryError
from .nodegraph import GraphError, Socket, node
from .params import ParamSpec

GAS = "gas"  # the point group of gas voxels
GEO_IN = Socket("geometry", "geometry")
GEO_OUT = Socket("geometry", "geometry")
MAX_GAS_VOXELS = 16_000_000  # active voxels one gas may hold (a node refuses more and says how to cut it)
MAX_DOMAIN_VOXELS = 10**12  # voxels across the whole domain box (sparse, so only the active ones cost memory)
CLOSED = {"open": 0, "floor": 16, "box": 63}  # gas.grid LO_Z, and every side
RESERVED = {"voxel", "vel", "pressure", "P"}
_NAME_OK = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_")


def gas_mask(g: Geometry) -> np.ndarray:
    """True for the points that are gas voxels."""
    m = g.groups["point"].get(GAS)
    if m is None:
        return np.zeros(g.count("point"), dtype=bool)
    return np.asarray(g._read_group("point", GAS), dtype=bool)


def has_gas(g: Geometry | None) -> bool:
    return g is not None and "gas_dx" in g.attribs["detail"]


def channel_names(text: str) -> list[str]:
    out = []
    for w in text.replace(",", " ").split():
        if not set(w) <= _NAME_OK or w[0].isdigit():
            raise GeometryError(f"gas channel {w!r} must be a plain name (letters, digits, _)")
        if w in RESERVED:
            raise GeometryError(f"{w!r} is kept for the gas itself; pick another channel name")
        if w not in out:
            out.append(w)
    return out


class Volume:
    """The grid a geometry's gas lives on (its detail attributes) and the moves between points and solver."""

    def __init__(self, origin, dx: float, size, closed: int, channels: list[str]):
        self.origin = np.asarray(origin, dtype=np.float64).reshape(3)
        self.dx = float(dx)
        self.size = np.asarray(size, dtype=np.int64).reshape(3)
        self.closed = int(closed)
        self.channels = list(channels)

    @classmethod
    def of(cls, g: Geometry | None, node_id: str) -> Volume:
        if not has_gas(g):
            raise GraphError(f"node {node_id!r}: no gas in the geometry wired in; start one with a Gas Volume node")
        assert g is not None
        d = g.detail
        return cls(
            d("gas_origin"),
            float(np.asarray(d("gas_dx")).reshape(-1)[0]),
            d("gas_size"),
            int(np.asarray(d("gas_closed")).reshape(-1)[0]),
            channel_names(str(_one(d("gas_channels")))),
        )

    def stamp(self, g: Geometry) -> None:
        g.set_detail("gas_origin", [float(x) for x in self.origin])
        g.set_detail("gas_dx", self.dx)
        g.set_attrib("detail", "gas_size", [[int(x) for x in self.size]], type="int")
        g.set_attrib("detail", "gas_closed", [self.closed], type="int")
        g.set_attrib("detail", "gas_channels", [" ".join(self.channels)], type="string")

    # -- points -> solver -> points ----------------------------------------------------------------------
    def solver(self, g: Geometry, **settings):
        """A ``GasSolver`` holding the gas points' values (tiles as the points have them)."""
        from ..gas.solver import Channel, GasSettings, GasSolver

        hi = self.origin + self.size * self.dx
        s = GasSettings(
            lo=tuple(self.origin), hi=tuple(hi), dx=self.dx, closed=self.closed, wind=(0.0, 0.0, 0.0), **settings
        )
        chans = [Channel(c, threshold=0.5 if c == "temperature" else 1.0e-3) for c in self.channels]
        sol = GasSolver(s, chans)
        m = gas_mask(g)
        if not m.any():
            return sol
        ijk = np.asarray(g.read("point", "voxel"), dtype=np.int64)[m] if g.has_attrib("point", "voxel") else None
        if ijk is None or ijk.ndim != 2 or ijk.shape[1] != 3:
            raise GeometryError("gas points need a 3-int 'voxel' attribute (made by the gas nodes)")
        tiles = np.unique(ijk // 8, axis=0).astype(np.int32)
        sol.grid.set_tiles(tiles)
        idx = sol.grid.voxel_index(ijk)
        ok = idx >= 0
        if not ok.all():
            raise GeometryError(f"{int((~ok).sum())} gas points sit outside the gas's domain")
        if g.has_attrib("point", "vel"):
            vel = np.asarray(g.read("point", "vel"), dtype=np.float64)[m]
            for a, name in enumerate(("u", "v", "w")):
                _put(sol.grid, name, idx, vel[:, a])
        if g.has_attrib("point", "pressure"):
            _put(sol.grid, "pressure", idx, np.asarray(g.read("point", "pressure"), dtype=np.float64)[m])
        for c in self.channels:
            if g.has_attrib("point", c):
                _put(sol.grid, c, idx, np.asarray(g.read("point", c), dtype=np.float64)[m])
        return sol

    def points(self, sol) -> Geometry:
        grid = sol.grid
        n = grid.voxels
        if n > MAX_GAS_VOXELS:
            raise GeometryError(
                f"the gas holds {n:,} active voxels; the most is {MAX_GAS_VOXELS:,}. Use a bigger "
                "voxel size, a smaller source, or Gas Dissipate so thin smoke goes away"
            )
        ijk = grid.voxel_coords().astype(np.int64)
        keep = np.all(ijk < self.size, axis=1)  # edge tiles reach past the domain: those voxels are not gas
        ijk = ijk[keep]
        out = Geometry.from_points(self.origin + (ijk + 0.5) * self.dx)
        out.set_attrib("point", "voxel", ijk, type="int")
        out.set_attrib(
            "point",
            "vel",
            np.stack([grid.values(x)[keep].astype(np.float64) for x in ("u", "v", "w")], 1)
            if len(ijk)
            else np.zeros((0, 3)),
        )
        out.set_attrib("point", "pressure", grid.values("pressure")[keep].astype(np.float64))
        for c in self.channels:
            out.set_attrib("point", c, grid.values(c)[keep].astype(np.float64))
        out.set_group("point", GAS, np.ones(len(ijk), dtype=bool))
        return out

    def write(self, g: Geometry, sol) -> Geometry:
        """``g`` with its gas points replaced by the solver's voxels (other points and prims untouched)."""
        return self.replace(g, self.points(sol))

    def replace(self, g: Geometry, gas: Geometry) -> Geometry:
        m = gas_mask(g)
        rest = g.delete("point", m) if m.any() else g.copy()
        if GAS in rest.groups["point"]:
            rest.remove_group("point", GAS)
        out = Geometry.merge([rest, gas]) if rest.count("point") or rest.count("prim") else gas.copy()
        if not rest.count("point") and not rest.count("prim"):
            for name in rest.attribs["detail"]:
                if name not in out.attribs["detail"]:
                    out.attribs["detail"][name] = rest.read("detail", name).copy()
        self.stamp(out)
        return out


def _one(v):
    a = np.asarray(v, dtype=object).reshape(-1)
    return a[0] if len(a) else ""


def _put(grid, name: str, idx: np.ndarray, values: np.ndarray) -> None:
    import warp as wp

    f = grid.fields[name]
    host = f.numpy().copy()
    host[idx] = values.astype(host.dtype)
    grid.fields[name] = wp.array(host, dtype=f.dtype, device=grid.device)


def _get(grid, name: str) -> np.ndarray:
    return grid.fields[name].numpy()


def _in(inputs, ctx) -> Geometry:
    g = inputs.get("geometry")
    if g is None:
        raise GraphError(f"node {ctx.node_id!r}: nothing is wired into 'geometry'")
    return g


def _step(ctx) -> float:
    return float(ctx.step)


# -- nodes ------------------------------------------------------------------------------------------------
def _place(label: str, help: str) -> ParamSpec:
    return ParamSpec(label, "m", soft_min=-5.0, soft_max=5.0, step=0.01, vector=True, help=help)


@node(
    "gas_volume",
    "Gas Volume",
    "gas",
    "geometry",
    inputs=[GEO_IN],
    outputs=[GEO_OUT],
    params={
        "center": _place("Center", help="Middle of the box the gas may fill"),
        "size": ParamSpec(
            "Size",
            "m",
            0.01,
            100000.0,
            0.1,
            20.0,
            0.1,
            2,
            vector=True,
            help="The box the gas may fill (only voxels holding gas cost memory)",
        ),
        "voxel": ParamSpec(
            "Voxel size",
            "m",
            0.001,
            10.0,
            0.01,
            0.5,
            0.005,
            3,
            help="Edge of one voxel: half the size is 8 times the voxels",
        ),
        "channels": ParamSpec(
            "Channels",
            text=True,
            max_len=256,
            help="What the gas carries, space separated: density, temperature (above the "
            "air, K), fuel or any name you read later",
        ),
        "walls": ParamSpec(
            "Walls",
            choices=tuple(CLOSED),
            help="open: gas leaves through every side; floor: the bottom is solid; box: all six sides are solid",
        ),
    },
    defaults={
        "center": (0.0, 0.0, 1.0),
        "size": (2.0, 2.0, 2.0),
        "voxel": 0.05,
        "channels": "density temperature",
        "walls": "floor",
    },
    summary="An empty gas box {size} at {voxel} voxels[, carrying {channels}]",
)
def _gas_volume(ctx, inputs, p):
    """Starts a gas: an empty box of voxels that Gas Emit fills and the other gas nodes move. Put it before a
    simulation zone (its start state); geometry wired in passes through beside the gas (gas it held goes)."""
    dx = float(p["voxel"])
    size = np.asarray(p["size"], dtype=np.float64)
    n = np.maximum(1, np.ceil(size / dx - 1e-6)).astype(np.int64)
    if float(np.prod(n.astype(np.float64))) > MAX_DOMAIN_VOXELS:
        raise GeometryError(
            f"a {n[0]} x {n[1]} x {n[2]} voxel box is past {MAX_DOMAIN_VOXELS:.0e} voxels; "
            "use a bigger voxel size or a smaller box"
        )
    names = channel_names(p["channels"])
    if not names:
        raise GeometryError("a gas needs at least one channel (density, temperature...)")
    origin = np.asarray(p["center"], dtype=np.float64) - n * dx / 2.0
    vol = Volume(origin, dx, n, CLOSED[p["walls"]], names)
    g = inputs.get("geometry") or Geometry()
    empty = Geometry.from_points(np.zeros((0, 3)))
    empty.set_attrib("point", "voxel", np.zeros((0, 3), dtype=np.int64), type="int")
    empty.set_attrib("point", "vel", np.zeros((0, 3)))
    empty.set_attrib("point", "pressure", np.zeros(0))
    for c in names:
        empty.set_attrib("point", c, np.zeros(0))
    empty.set_group("point", GAS, np.zeros(0, dtype=bool))
    return {"geometry": vol.replace(g, empty)}


@node(
    "gas_emit",
    "Gas Emit",
    "gas",
    "geometry",
    inputs=[GEO_IN],
    outputs=[GEO_OUT],
    params={
        "source": ParamSpec(
            "From",
            choices=("sphere", "box", "particles"),
            help="A sphere or box, or a ball round every particle (points not in the gas)",
        ),
        "center": _place("Center", help="Where the sphere or box sits"),
        "size": ParamSpec(
            "Size",
            "m",
            0.001,
            1000.0,
            0.01,
            4.0,
            0.01,
            3,
            vector=True,
            help="Sphere: x is its diameter; box: its size; particles: x is each ball's diameter",
        ),
        "density": ParamSpec("Density", "", 0.0, 1.0e6, 0.0, 10.0, 0.1, 3, help="Smoke put in"),
        "temperature": ParamSpec(
            "Heat", "K", -1.0e5, 1.0e5, 0.0, 2000.0, 10.0, 1, help="Temperature above the air put in: hot gas rises"
        ),
        "mode": ParamSpec(
            "Mode", choices=("max", "add"), help="max: raise the gas to these values; add: add them every second"
        ),
        "velocity": ParamSpec(
            "Push",
            "m/s",
            -1000.0,
            1000.0,
            -10.0,
            10.0,
            0.1,
            2,
            vector=True,
            help="Inside the shape the gas takes this velocity (zero: leave it)",
        ),
        "noise": ParamSpec(
            "Noise", "", 0.0, 1.0, 0.0, 1.0, 0.05, 2, help="Breaks the emission up with moving noise (0: even)"
        ),
        "noise_size": ParamSpec("Noise size", "m", 0.001, 100.0, 0.02, 2.0, 0.01, 3, help="Size of the blobs"),
        "seed": ParamSpec("Seed", "", 0, 1_000_000, 0, 100, 1, 0, integer=True, help="Another noise pattern"),
    },
    defaults={
        "source": "sphere",
        "center": (0.0, 0.0, 0.3),
        "size": (0.4, 0.4, 0.4),
        "density": 1.0,
        "temperature": 300.0,
        "mode": "max",
        "velocity": (0.0, 0.0, 0.0),
        "noise": 0.0,
        "noise_size": 0.25,
        "seed": 0,
    },
    time_dependent=True,
    summary="Puts smoke {density}[ and {temperature} of heat] into the gas from a {source}[ at {center:pos}]",
)
def _gas_emit(ctx, inputs, p):
    """Puts smoke, heat and a push into the gas from a sphere, a box or round every particle (the solver's
    emitter kernels, coverage smoothed over a voxel). Opens the tiles under the shape. In a simulation zone it
    emits every step; ``add`` mode scales by the step."""
    import warp as wp

    from ..gas.solver import Source
    from ..gas.sources import BOX, SPHERE, field_on, k_emit_scalar, k_emit_velocity

    g = _in(inputs, ctx)
    vol = Volume.of(g, ctx.node_id)
    sol = vol.solver(g)
    grid = sol.grid
    dt = _step(ctx)
    amounts = {"density": float(p["density"]), "temperature": float(p["temperature"])}
    amounts = {k: a for k, a in amounts.items() if k in vol.channels and a != 0.0}
    size = np.asarray(p["size"], dtype=np.float64)
    if p["source"] == "particles":
        pts = g.P[~gas_mask(g)] if g.count("point") else np.zeros((0, 3))
        push = [float(x) for x in p["velocity"]]
        _emit_points(vol, sol, np.asarray(pts, dtype=np.float64), float(size[0]) / 2.0, amounts, p["mode"], dt, push)
        return {"geometry": vol.write(g, sol)}
    shape = SPHERE if p["source"] == "sphere" else BOX
    half = (size[0] / 2.0,) * 3 if shape == SPHERE else tuple(size / 2.0)
    src = Source(shape=shape, transform=(*[float(x) for x in p["center"]], 0.0, 0.0, 0.0, 1.0), size=half)
    lo, hi = src.bounds()
    have = grid.active_tiles()
    new = grid.tiles_in_box(lo, hi, pad=1)
    grid.set_tiles(np.unique(np.concatenate([have, new]), axis=0).astype(np.int32) if len(have) else new)
    xf = wp.transform(wp.vec3(*src.transform[:3]), wp.quat(*src.transform[3:]))
    wsize = wp.vec3(*src.size)
    freq = 1.0 / max(float(p["noise_size"]), 1e-4)
    mode = 0 if p["mode"] == "max" else 1
    t = float(ctx.time)
    for name, amount in amounts.items():
        wp.launch(
            k_emit_scalar,
            grid.threads,
            [grid.view, grid[name], shape, xf, wsize, amount, mode, dt, float(p["noise"]), freq, int(p["seed"]), t, field_on(src, sol.device)],
            device=sol.device,
        )
    if any(p["velocity"]):
        wp.launch(
            k_emit_velocity,
            grid.threads,
            [
                grid.view,
                grid["u"],
                grid["v"],
                grid["w"],
                shape,
                xf,
                wsize,
                wp.vec3(*[float(x) for x in p["velocity"]]),
                wp.vec3(0.0),
                0.0,
                0.0,
                field_on(src, sol.device),
            ],
            device=sol.device,
        )
    return {"geometry": vol.write(g, sol)}


def _emit_points(
    vol: Volume, sol, pts: np.ndarray, radius: float, amounts: dict, mode: str, dt: float, push=None
) -> None:
    """A ball of ``radius`` round every point, coverage smoothed over one voxel like the shape emitter."""
    grid = sol.grid
    if not len(pts) or not (amounts or (push is not None and any(push))):
        return
    r_vox = radius / vol.dx
    reach = int(math.ceil(r_vox + 0.5))
    if reach > 6:
        raise GeometryError(
            f"a {2 * radius:g} m ball is {2 * reach} voxels across; particles emit balls up to 12 "
            "voxels (use a smaller size or bigger voxels)"
        )
    if len(pts) * (2 * reach + 1) ** 3 > 50_000_000:
        raise GeometryError(
            f"{len(pts):,} particles with {2 * radius:g} m balls is too much at once; emit from "
            "fewer particles or smaller balls"
        )
    centre = (pts - vol.origin) / vol.dx - 0.5  # in voxel units, voxel centres on whole numbers
    base = np.floor(centre).astype(np.int64)
    r = np.arange(-reach + 1, reach + 1)
    off = np.stack(np.meshgrid(r, r, r, indexing="ij"), -1).reshape(-1, 3)
    ijk = (base[:, None, :] + off[None]).reshape(-1, 3)
    dist = np.linalg.norm(ijk - np.repeat(centre, len(off), axis=0), axis=1)
    cov = np.clip(0.5 - (dist - r_vox), 0.0, 1.0)
    inside = (cov > 0) & np.all((ijk >= 0) & (ijk < vol.size), axis=1)
    ijk, cov = ijk[inside], cov[inside]
    if not len(ijk):
        return
    have = grid.active_tiles()
    tiles = np.unique(ijk // 8, axis=0)
    grid.set_tiles(
        np.unique(np.concatenate([have, tiles]), axis=0).astype(np.int32) if len(have) else tiles.astype(np.int32)
    )
    idx = grid.voxel_index(ijk)
    for name, amount in amounts.items():
        f = _get(grid, name).astype(np.float64)
        if mode == "max":
            got = np.full(len(f), -np.inf)
            np.maximum.at(got, idx, amount * cov)
            hit = np.isfinite(got)
            f[hit] = np.maximum(f[hit], got[hit])  # only under the balls, as the shape emitter does
        else:
            np.add.at(f, idx, amount * cov * dt)
        _put(grid, name, np.arange(len(f)), f)
    if push is not None and any(push):
        c = np.zeros(grid.fields["u"].shape[0])
        np.maximum.at(c, idx, cov)
        for a, name in enumerate(("u", "v", "w")):
            f = _get(grid, name).astype(np.float64)
            f += (push[a] - f) * c
            _put(grid, name, np.arange(len(f)), f)


@node(
    "gas_advect",
    "Gas Advect",
    "gas",
    "geometry",
    inputs=[GEO_IN],
    outputs=[GEO_OUT],
    params={
        "sharp": ParamSpec(
            "Sharp", toggle=True, help="Second-order (MacCormack) carrying: keeps detail; off is softer and cheaper"
        ),
        "keep_mass": ParamSpec(
            "Keep mass",
            toggle=True,
            help="Carry the channels so what leaves one voxel enters the next (no smoke "
            "lost or made); off carries them sharper but mass drifts",
        ),
    },
    defaults={"sharp": True, "keep_mass": True},
    time_dependent=True,
    summary="Moves the gas along its own flow for one step[, keeping mass{?keep_mass}]",
)
def _gas_advect(ctx, inputs, p):
    """Carries the velocity and every channel along the flow for one step (the solver's advect), after moving
    the active tiles to where the gas is (tiles holding gas plus one round them)."""
    g = _in(inputs, ctx)
    vol = Volume.of(g, ctx.node_id)
    sol = vol.solver(
        g, maccormack=bool(p["sharp"]), scalar_advection="conservative" if p["keep_mass"] else "maccormack"
    )
    sol.update_tiles()
    if sol.grid.threads:
        sol._advect(_step(ctx))
    return {"geometry": vol.write(g, sol)}


@node(
    "gas_buoyancy",
    "Gas Buoyancy",
    "gas",
    "geometry",
    inputs=[GEO_IN],
    outputs=[GEO_OUT],
    params={
        "lift": ParamSpec(
            "Lift",
            "×",
            0.0,
            100.0,
            0.0,
            4.0,
            0.05,
            2,
            help="How strongly heat rises (1 = physical: ideal gas against the air)",
        ),
        "weight": ParamSpec(
            "Smoke weight",
            "",
            -100.0,
            100.0,
            -1.0,
            1.0,
            0.01,
            3,
            help="How strongly density sinks (0: smoke weighs nothing)",
        ),
        "ambient": ParamSpec(
            "Air temperature", "K", 1.0, 5000.0, 200.0, 400.0, 1.0, 1, help="Temperature of the air round the gas"
        ),
        "gravity": ParamSpec(
            "Gravity", "m/s²", -100.0, 100.0, -20.0, 20.0, 0.1, 2, vector=True, help="Down for buoyancy"
        ),
    },
    defaults={"lift": 1.0, "weight": 0.0, "ambient": 293.15, "gravity": (0.0, 0.0, -9.81)},
    time_dependent=True,
    summary="Hot gas rises[ ×{lift}{?lift!=1}][, smoke sinks by {weight}]",
)
def _gas_buoyancy(ctx, inputs, p):
    """Hot gas rises and heavy smoke sinks: the solver's buoyancy (exact ideal-gas lift, not Boussinesq)."""
    import warp as wp

    from ..gas import ops

    g = _in(inputs, ctx)
    vol = Volume.of(g, ctx.node_id)
    sol = vol.solver(g)
    grid = sol.grid
    if grid.threads:
        temp = grid["temperature"] if "temperature" in vol.channels else grid["tmp_a"]
        dens = grid["density"] if "density" in vol.channels else grid["tmp_b"]
        if "temperature" not in vol.channels:
            temp.zero_()
        if "density" not in vol.channels:
            dens.zero_()
        wp.launch(
            ops.k_buoyancy,
            grid.threads,
            [
                grid.view,
                temp,
                dens,
                grid["u"],
                grid["v"],
                grid["w"],
                wp.vec3(*[float(x) for x in p["gravity"]]),
                max(float(p["ambient"]), 1.0),
                float(p["lift"]),
                float(p["weight"]),
                _step(ctx),
            ],
            device=sol.device,
        )
    return {"geometry": vol.write(g, sol)}


@node(
    "gas_vorticity",
    "Gas Vorticity",
    "gas",
    "geometry",
    inputs=[GEO_IN],
    outputs=[GEO_OUT],
    params={
        "strength": ParamSpec(
            "Strength",
            "",
            0.0,
            100.0,
            0.0,
            2.0,
            0.01,
            3,
            help="How much of the small swirls the grid smooths away is put back",
        ),
        "everywhere": ParamSpec(
            "In clear air too", toggle=True, help="Off: only where there is smoke or heat, so clear air stays calm"
        ),
    },
    defaults={"strength": 0.3, "everywhere": False},
    time_dependent=True,
    summary="Puts back small swirls, strength {strength}",
)
def _gas_vorticity(ctx, inputs, p):
    """Vorticity confinement (Fedkiw, Stam and Jensen 2001): adds back the swirls numerical smoothing eats."""
    import warp as wp

    from ..gas import ops

    g = _in(inputs, ctx)
    vol = Volume.of(g, ctx.node_id)
    sol = vol.solver(g)
    grid = sol.grid
    if grid.threads and float(p["strength"]) > 0.0:
        if p["everywhere"]:
            grid["conf_mask"].fill_(1.0)
        else:
            sol._confinement_mask()
        wp.launch(
            ops.k_curl,
            grid.threads,
            [grid.view, grid["u"], grid["v"], grid["w"], grid["cx"], grid["cy"], grid["cz"], grid["cmag"]],
            device=sol.device,
        )
        wp.launch(
            ops.k_confine,
            grid.threads,
            [
                grid.view,
                grid["cx"],
                grid["cy"],
                grid["cz"],
                grid["cmag"],
                grid["conf_mask"],
                grid["u"],
                grid["v"],
                grid["w"],
                float(p["strength"]),
                _step(ctx),
            ],
            device=sol.device,
        )
    return {"geometry": vol.write(g, sol)}


@node(
    "gas_diffuse",
    "Gas Diffuse",
    "gas",
    "geometry",
    inputs=[GEO_IN],
    outputs=[GEO_OUT],
    params={
        "channels": ParamSpec(
            "Channels",
            text=True,
            max_len=256,
            help="Which to spread out, space separated; vel spreads the flow (viscosity)",
        ),
        "rate": ParamSpec(
            "Rate",
            "m²/s",
            0.0,
            100.0,
            0.0,
            0.1,
            0.001,
            4,
            help="How fast it spreads: in t seconds over about √(rate × t) metres",
        ),
    },
    defaults={"channels": "density", "rate": 0.01},
    time_dependent=True,
    summary="Spreads {channels} out at {rate}",
)
def _gas_diffuse(ctx, inputs, p):
    """Spreads channels (or, for ``vel``, the flow: viscosity) to the neighbouring voxels. Explicit steps, as
    many a step as it needs to stay stable; nothing flows out of the active tiles or through walls (zero-flux
    edges), so the total is kept."""
    import warp as wp

    from ..gas import ops

    g = _in(inputs, ctx)
    vol = Volume.of(g, ctx.node_id)
    words = p["channels"].replace(",", " ").split()
    names = []
    for w in words:
        if w == "vel":
            names += ["u", "v", "w"]
        elif w in vol.channels:
            names.append(w)
        else:
            raise GeometryError(f"the gas has no channel {w!r}; it has {', '.join(vol.channels + ['vel'])}")
    sol = vol.solver(g)
    grid = sol.grid
    a_total = float(p["rate"]) * _step(ctx) / (vol.dx * vol.dx)
    if grid.threads and a_total > 0.0 and names:
        sub = max(1, math.ceil(a_total / (1.0 / 6.0)))
        if sub > 1000:
            raise GeometryError(
                f"rate {p['rate']} m²/s needs {sub} passes a step at {vol.dx} m voxels; lower it or use bigger voxels"
            )
        a = a_total / sub
        k = ops.k_diffuse
        tmp = grid["tmp_c"]
        for name in names:
            for _ in range(sub):
                wp.launch(k, grid.threads, [grid.view, grid[name], tmp, a], device=sol.device)
                wp.copy(grid[name], tmp)
    return {"geometry": vol.write(g, sol)}


@node(
    "gas_project",
    "Gas Project",
    "gas",
    "geometry",
    inputs=[GEO_IN],
    outputs=[GEO_OUT],
    params={
        "tolerance": ParamSpec(
            "Tolerance",
            "",
            1.0e-8,
            0.1,
            1.0e-6,
            1.0e-2,
            1.0e-5,
            6,
            help="How exactly the flow is made incompressible (relative)",
        ),
        "iterations": ParamSpec(
            "Most passes",
            "",
            1,
            10000,
            10,
            500,
            1,
            0,
            integer=True,
            help="The pressure solve stops here even if not that exact",
        ),
    },
    defaults={"tolerance": 1.0e-4, "iterations": 200},
    time_dependent=True,
    summary="Makes the flow incompressible (swirls instead of squeezing)",
)
def _gas_project(ctx, inputs, p):
    """The pressure projection: solves for the pressure that removes the flow's divergence (multigrid
    preconditioned CG, the solver's own), so gas swirls round instead of squeezing, and walls stop flow."""
    import warp as wp

    from ..gas import ops

    g = _in(inputs, ctx)
    vol = Volume.of(g, ctx.node_id)
    sol = vol.solver(g, pressure_tolerance=float(p["tolerance"]), pressure_iterations=int(p["iterations"]))
    grid = sol.grid
    if grid.threads:
        d, n = sol.device, grid.threads
        sol._walls()
        grid["expansion"].zero_()
        wp.launch(
            ops.k_divergence,
            n,
            [grid.view, grid["kind"], grid["u"], grid["v"], grid["w"], grid["expansion"], 0, grid["rhs"]],
            device=d,
        )
        sol.pressure.solve(grid["kind"], grid["rhs"], grid["pressure"])
        wp.launch(
            ops.k_subtract_gradient,
            n,
            [grid.view, grid["kind"], grid["pressure"], grid["u"], grid["v"], grid["w"]],
            device=d,
        )
        wp.launch(
            ops.k_enforce_solid,
            n,
            [grid.view, grid["kind"], grid["su"], grid["sv"], grid["sw"], grid["u"], grid["v"], grid["w"]],
            device=d,
        )
    return {"geometry": vol.write(g, sol)}


@node(
    "gas_dissipate",
    "Gas Dissipate",
    "gas",
    "geometry",
    inputs=[GEO_IN],
    outputs=[GEO_OUT],
    params={
        "channels": ParamSpec("Channels", text=True, max_len=256, help="Which fade, space separated"),
        "rate": ParamSpec(
            "Rate", "1/s", 0.0, 1000.0, 0.0, 5.0, 0.01, 3, help="How fast they fade: 1 loses about 63 % a second"
        ),
    },
    defaults={"channels": "density", "rate": 0.5},
    time_dependent=True,
    summary="Fades {channels} at {rate}",
)
def _gas_dissipate(ctx, inputs, p):
    """Fades channels toward zero (exponentially, the solver's decay), so thin smoke goes and tiles free up."""
    import warp as wp

    from ..gas import ops

    g = _in(inputs, ctx)
    vol = Volume.of(g, ctx.node_id)
    names = [w for w in p["channels"].replace(",", " ").split()]
    for w in names:
        if w not in vol.channels:
            raise GeometryError(f"the gas has no channel {w!r}; it has {', '.join(vol.channels)}")
    sol = vol.solver(g)
    grid = sol.grid
    if grid.threads and float(p["rate"]) > 0.0:
        factor = math.exp(-float(p["rate"]) * _step(ctx))
        for w in names:
            wp.launch(ops.k_dissipate, grid.threads, [grid.view, grid[w], factor], device=sol.device)
    return {"geometry": vol.write(g, sol)}


# -- reading the gas at points (particles that follow the smoke, forces on the faces) ----------------------------
class Sampler:
    """Looks gas values up by voxel without a dense array (the gas is sparse: two plumes 150 m apart cost
    what the plumes cost, not the box round them)."""

    def __init__(self, g: Geometry):
        self.vol = Volume.of(g, "gas")
        m = gas_mask(g)
        ijk = np.asarray(g.read("point", "voxel"), dtype=np.int64)[m] if m.any() else np.zeros((0, 3), np.int64)
        self.vel = np.asarray(g.read("point", "vel"), dtype=np.float64)[m] if m.any() else np.zeros((0, 3))
        keys = self._key(ijk)
        self.order = np.argsort(keys, kind="stable")
        self.keys = keys[self.order]

    def _key(self, ijk: np.ndarray) -> np.ndarray:
        n = self.vol.size
        return (ijk[:, 0] * n[1] + ijk[:, 1]) * n[2] + ijk[:, 2]

    def find(self, ijk: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Row of each voxel in the gas's values, and whether it is a gas voxel at all."""
        ijk = np.asarray(ijk, dtype=np.int64).reshape(-1, 3)
        inside = np.all((ijk >= 0) & (ijk < self.vol.size), axis=1)
        if not len(self.keys):
            return np.zeros(len(ijk), dtype=np.int64), np.zeros(len(ijk), dtype=bool)
        k = self._key(np.where(inside[:, None], ijk, 0))
        pos = np.minimum(np.searchsorted(self.keys, k), len(self.keys) - 1)
        ok = inside & (self.keys[pos] == k)
        return self.order[pos], ok

    def inside(self, P: np.ndarray) -> np.ndarray:
        """True where a position is in a gas voxel."""
        _row, ok = self.find(np.floor((np.asarray(P, dtype=np.float64) - self.vol.origin) / self.vol.dx))
        return ok

    def velocity(self, P: np.ndarray) -> np.ndarray:
        """The flow (m/s) at positions ``(n, 3)``: each component trilinear from its staggered faces; faces
        outside the gas read as zero."""
        P = np.asarray(P, dtype=np.float64)
        out = np.zeros((len(P), 3))
        for a in range(3):
            off = np.full(3, 0.5)
            off[a] = 0.0  # a face component sits on its voxel's low face
            x = (P - self.vol.origin) / self.vol.dx - off
            i0 = np.floor(x).astype(np.int64)
            t = x - i0
            for c in range(8):
                o = np.array([(c >> 2) & 1, (c >> 1) & 1, c & 1])
                row, ok = self.find(i0 + o)
                w = np.prod(np.where(o, t, 1.0 - t), axis=1)
                out[ok, a] += w[ok] * self.vel[row[ok], a]
        return out


def velocity_at(g: Geometry, P: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The gas's flow at positions ``P`` (n, 3) and whether each is inside the gas. Host side."""
    P = np.asarray(P, dtype=np.float64)
    if not has_gas(g):
        return np.zeros((len(P), 3)), np.zeros(len(P), dtype=bool)
    s = Sampler(g)
    return s.velocity(P), s.inside(P)
