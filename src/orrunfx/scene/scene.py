# SPDX-License-Identifier: GPL-3.0-or-later
"""Shared scene description.

The scene is the single source of truth that every solver adapter builds from.
It holds plain Python data (no GPU arrays): settings, static colliders and
simulated objects, each tagged with the solver that owns it. Solver adapters
turn their objects into Warp arrays when the simulation is built.

Phase 1 stores scenes as JSON; USD comes later.

Cloth objects (phase 2): garments are sewn from flat ``Panel`` outlines;
``Strap`` is a strip of stiff sheet (leather, webbing); ``Hardware`` is a
rigid piece (buckle, ring, plate) that rides on cloth; ``Attachment`` pins a
part of a garment or strap to hardware, a collider or the world.
``AnimatedBox`` is a keyframed collider (a stand-in for a character or prop
until animated meshes and mocap come in).
"""

from __future__ import annotations

import json
import math
import os
import tempfile
import time
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

Vec3 = tuple[float, float, float]
Vec2 = tuple[float, float]


NO_BED = 10_000.0  # m: how far down the ground is under a sea so deep that waves do not feel its bed


@dataclass
class Settings:
    fps: float = 24.0
    gravity: Vec3 = (0.0, 0.0, -9.81)  # Z up, metres
    seed: int = 0
    device: str | None = None  # None = best available ("cuda:0" on RTX, else "cpu")
    # cloth solver: "zozo" (ZOZO contact solver, the hero backend), "vbd" (Newton VBD, fast, two-way with
    # rigid bodies) or "auto" (ZOZO when it is installed and the scene suits it, else VBD)
    cloth_backend: str = "auto"
    # cloth solver per contact group (cloth/groups.py): a pin on an item or this scene-wide setting forces a tier,
    # "auto" picks per group. False in files saved before format 18: the scene-wide setting alone decides, as saved.
    cloth_groups: bool = True
    # the unified Slang cloth solver (solvers/cloth_unified.py) takes the groups "auto" gives the Fast tier (VBD).
    # False in files saved before format 20: those groups stay on VBD, as saved.
    cloth_unified: bool = True
    # with it: also groups where a free piece of hardware hangs on the cloth (a buckle at a strap's end). False in
    # files saved before format 29: those stay on VBD, as saved.
    cloth_unified_hung: bool = True
    # sand, snow, mud, jelly, water, smoke and fire act on each other wherever they meet (docs/COUPLING_SIMS.md).
    # False in files saved before format 24: there they pass through each other, as saved.
    sims_together: bool = True
    # the sea's full water places itself round what is in it (flip/patches.py), and water takes the faster pressure solve.
    # False in files saved before format 32: there the Water's box is the piece of sea simulated, as saved.
    open_water: bool = True
    # sand cannot creep out at a tank's corners, and an empty cell inside wet sand is not taken for air (it kicked the
    # bed). False in files saved before format 34: there the sand lies as it was saved.
    tight_beds: bool = True
    # repeatable: bit-identical re-runs (for caches, renders and tests); fast: up to several times quicker
    # on the GPU while working. See core/determinism.py.
    repeatable: bool = False
    # sleep: still parts stop costing time (rigid islands, cloth, hair, sheets) and wake on contact or force
    # (docs/SPARSE_SOLVERS.md). Off in files saved before format 2, so old shots replay as they were.
    sleep: bool = True
    # rigid bodies: the least steps a frame (more are taken where a shot needs them) and rounds a step; 0: chosen for it
    rigid_substeps: int = 0
    rigid_iterations: int = 0


@dataclass
class RenderSettings:
    """Final renders (Render Image / Render Animation, MCP ``render_final``; docs/RENDERING.md): resolution, samples
    a pixel, Open Image Denoise, RGB or spectral, bounces, the output path (``#`` = frame number, Blender style; an
    ``.exr`` gets the multilayer passes and a ``.png`` the display picture beside it) and the camera (None: the
    viewport's view in the app, a framing view headless), motion blur and the OCIO view and display (format 14),
    adaptive sampling, a time limit and clamping (format 16), glare (format 27). Never part of the simulation (format 12)."""

    width: int = 1920
    height: int = 1080
    spp: int = 256
    denoise: bool = True
    spectral: bool = False
    max_bounces: int = 8
    seed: int = 0
    output: str = "renders/shot_####.exr"
    active_camera: str = ""  # format 33: the Camera node in use (docs/CAMERAS.md); "" = the camera below
    camera: dict | None = None  # {"eye": [x, y, z], "target": [x, y, z], "fov": vertical degrees}
    # format 14: motion blur (open time in frames, centred on the frame) and colour management (OCIO view, display)
    motion_blur: bool = False
    shutter: float = 0.5
    view: str = "AgX"
    display: str = "sRGB"
    # format 16 (Cycles' Sampling and Light Paths > Clamping): adaptive sampling (a pixel stops once its noise is under
    # noise_threshold, 0 = off; after min_samples, 0 = automatic), a time limit in seconds (0 = none) and clamping
    # (the most light one sample adds at its first hit / after it, 0 = no cap)
    noise_threshold: float = 0.0
    min_samples: int = 0
    time_limit: float = 0.0
    clamp_direct: float = 0.0
    clamp_indirect: float = 0.0
    # format 27 (orrunrender.glare): the share of the light a lens spreads round bright things (0 = off), the radius
    # that holds half of it as a share of the picture's longer side, the points of the star (0 = none) and its turn
    glare: float = 0.0
    glare_size: float = 0.03
    glare_streaks: int = 0
    glare_angle: float = 0.0
    # format 33 (docs/CAMERAS.md): everything else about the frame, film, light paths, colour and files that differs from
    # its default (core/render_options.py OPTIONS)
    options: dict[str, Any] = field(default_factory=dict)
    viewing: dict[str, Any] = field(default_factory=dict)  # what the view through a camera shows (core/view_options.py)


@dataclass
class Tank:
    """Axis-aligned open-top container: floor plus four walls.

    Every solver treats it as a static collider.
    """

    lo: Vec3 = (0.0, 0.0, 0.0)
    hi: Vec3 = (1.0, 1.0, 1.0)


@dataclass
class RigidBox:
    name: str
    position: Vec3
    half_extents: Vec3
    density: float = 1000.0  # kg/m^3
    velocity: Vec3 = (0.0, 0.0, 0.0)
    solver: str = "rigid"
    sound_material: str = "auto"  # acoustic material for the sound engine; auto = nearest by density
    weld: str = ""  # name of another rigid box this one is welded to (they move as one solid)
    rotation: Vec3 = (0.0, 0.0, 0.0)  # XYZ Euler, degrees, when the shot starts
    # how it moves and meets others (Slang rigid solver; docs/DESTRUCTION.md, "Next to Blender")
    friction: float = 0.5
    bounce: float = 0.0  # share of the speed it comes back with; of two, the bouncier decides
    spin: Vec3 = (0.0, 0.0, 0.0)  # deg/s at the start, about its middle
    move_damping: float = 0.0  # share of its speed it loses each second
    turn_damping: float = 0.0  # share of its spin it loses each second
    asleep: bool = False  # at rest, whatever holds it up, until something touches it

    def start_turn(self) -> tuple[float, float, float, float]:
        """Its turn when the shot starts, as a quaternion (x, y, z, w)."""
        x, y, z = (math.radians(a) / 2.0 for a in self.rotation)
        cx, sx, cy, sy, cz, sz = math.cos(x), math.sin(x), math.cos(y), math.sin(y), math.cos(z), math.sin(z)
        return (sx * cy * cz - cx * sy * sz, cx * sy * cz + sx * cy * sz, cx * cy * sz - sx * sy * cz,
                cx * cy * cz + sx * sy * sz)

    def start_pose(self) -> tuple[float, ...]:
        """Where it is when the shot starts: position, then quaternion (x, y, z, w)."""
        return (*self.position, *self.start_turn())


@dataclass
class Breakable:
    """A solid that breaks into pieces (destruction; see docs/DESTRUCTION.md).

    ``shape`` "box" is a box of ``half_extents``; "mesh" is a modeled solid: ``source`` (OBJ, USD or
    glTF/GLB; ``prim`` picks a mesh in a USD file) or inline ``points`` and ``triangles``, a closed
    surface in its own coordinates (``scale`` turns file units into metres). ``position`` and
    ``rotation`` (XYZ Euler, degrees) place it.

    It is broken before the shot starts into about ``pieces`` pieces in the pattern of ``style`` ("auto"
    takes the material's: concrete chunks, glass shards, wood splinters, stone slabs), crowded round
    ``impact`` (a world point) if given. ``detail`` roughens the broken faces (share of a piece's size).
    Neighbouring pieces are glued (``glue``) with the material's strength times ``strength``; the glue
    breaks where the forces in the shot exceed it. ``anchored`` glues the pieces resting on the ground
    or the tank floor to it. ``inside`` (JSON, in metres in its own turned frame) is a pattern inside the solid that its
    broken faces show: wood rings round a pith or stone layers (fields/inside.py, FS5); wood rings also guide
    where it cracks.
    """

    name: str
    position: Vec3 = (0.0, 0.0, 0.0)
    half_extents: Vec3 = (0.5, 0.5, 0.5)
    rotation: Vec3 = (0.0, 0.0, 0.0)
    material: str = "concrete"
    shape: str = "box"
    source: str = ""
    prim: str = ""
    points: tuple[Vec3, ...] = ()
    triangles: tuple[tuple[int, int, int], ...] = ()
    scale: float = 1.0
    density: float | None = None  # overrides the material's [kg/m^3]
    velocity: Vec3 = (0.0, 0.0, 0.0)
    pieces: int = 40
    style: str = "auto"
    seed: int = 0
    impact: Vec3 | None = None
    impact_focus: float = 1.0
    grain: Vec3 | None = None  # wood: along the grain; stone: across the bedding
    detail: float = 0.05
    strength: float = 1.0
    debris: float = 1.0  # small chunks thrown out at each break (x the usual amount)
    dust: float = 1.0  # dust puffed out at each break (x the material's usual amount)
    glue: bool = True
    anchored: bool = True
    solver: str = "rigid"
    sound_material: str = "auto"
    inside: str = ""  # rings or layers (JSON): {"kind", "origin", "axis", "spacing"}
    # film-quality breaking (docs/DESTRUCTION.md), all off by default so older files break as they did
    shards: float = 0.0  # shards per square metre of crack; above 0 they replace the chunks of ``debris``
    dust_cloud: float = 0.0  # dust each crack gives to the air as smoke does (x the material's own amount)
    breaks: int = 0  # how many times a piece may break again where it is hit hard enough
    max_pieces: int = 0  # room for the pieces that makes; 0: four times ``pieces``
    bend: float = 0.0  # how far the glue gives before it breaks, as a share of a piece's size (0: it snaps)
    rebar: float = 0.0  # m between steel bars inside, both ways across the thickness; 0: none
    rebar_size: float = 0.012  # m, their diameter
    active_from: int = 0  # frame from which it moves; held still before
    spots: str = ""  # weak and strong places (JSON): [{"at": [x, y, z], "radius", "strength", "pieces"}], world, metres
    cracks: str = ""  # drawn cracks (JSON, destruction/cracks.py): lines in its own coordinates that the pieces' borders follow
    fissure: str = ""  # a crack that runs along a path (JSON, destruction/fissure.py); it then decides the pieces
    # how it moves and meets others (Slang rigid solver; docs/DESTRUCTION.md, "Next to Blender")
    friction: float = -1.0  # below 0: the material's own
    bounce: float = 0.0  # share of the speed it comes back with; of two, the bouncier decides
    spin: Vec3 = (0.0, 0.0, 0.0)  # deg/s at the start, about its middle
    move_damping: float = 0.0  # share of its speed it loses each second
    turn_damping: float = 0.0  # share of its spin it loses each second
    asleep: bool = False  # at rest, whatever holds it up, until something touches it


@dataclass
class FluidBlock:
    """Axis-aligned block of fluid filled with particles at the given spacing."""

    name: str
    lo: Vec3
    hi: Vec3
    spacing: float = 0.04
    density: float = 1000.0
    viscosity: float = 0.01
    velocity: Vec3 = (0.0, 0.0, 0.0)  # initial velocity of every particle (fluid in a moving vessel)
    solver: str = "fluid"
    # liquid that enters later (melted metal from a Field Melt node): rows (time s, x, y, z, mass kg); each row
    # becomes as many particles as its mass makes, from that time on (a block smaller than a particle + rows =
    # an emitter only). Added with a default (no rows), so older files load unchanged.
    emit: tuple = ()
    # hot liquid that cools and hardens (FS3, solvers/sph_fluid.py): a structural material that melts ("none" = the
    # liquid never freezes) and its start temperature [K] (0 = no heat); heat leaves through the free surface to
    # air at ambient [K] by convection [W/(m^2 K)] and radiation (emissivity), and by contact [W/(m^2 K)] into
    # the tank walls and floor (at ambient). Added with defaults (no heat), so older files load unchanged.
    material: str = "none"
    temperature: float = 0.0
    ambient: float = 293.15
    convection: float = 10.0
    emissivity: float = 0.3
    contact: float = 2000.0


@dataclass
class Panel:
    """A flat pattern piece. Outline points are (u, v) in metres, in order around the piece.

    Edge i runs from outline[i] to outline[i + 1] (the last edge closes the loop).
    Placement: (u, v) maps to local (x, y), then ``rotation`` (XYZ Euler,
    degrees) and ``position`` place it; ``wrap_radius`` > 0 rolls it around a
    body-sized cylinder first; with ``cone_apex`` (the v of the apex on the
    centre line u = 0) it rolls the panel onto a cone instead, as for a
    flared skirt or a cape (``wrap_radius`` is then the radius at v = 0).
    ``rings`` (each: v, centre x, centre y, half width, half depth, angle from, angle to) lays each
    row around the body's parts instead, as for trousers (see ``pattern.arrange``).
    ``spine`` (each: v, x, y, z) rolls the panel around a bent tube of ``wrap_radius`` whose centre line
    goes through those points, as for a sleeve on an arm bent at the elbow (``pattern.spine_points``).
    ``path`` (world x, y points) lays every row along that line by arc length from the outline's
    leftmost u instead, keeping the height ``place`` gives: a belt that winds round and overlaps itself.
    ``holes`` (each: u, v, size) punches square holes through the panel, as a belt's for a buckle's prong.
    ``curves`` (each: edge, c1 u, c1 v, c2 u, c2 v) bends outline edges into cubic Béziers between their
    corners, with those two control points: a scooped neckline, an armhole, a curved hem.
    ``darts`` (each: edge, at, width, depth) cut a wedge into a straight edge, ``width`` across where it
    meets the edge (its middle at share ``at`` along it) and ``depth`` in to its tip; sewing closes it, so the
    flat panel takes a curve (a waist or bust dart). The edge keeps its number, as one edge across the dart.
    ``inner_darts`` (each: u, v, width, length) cut a diamond out of the panel's inside, centred at (u, v),
    ``width`` across and ``length`` along v, and sew its sides shut: a fitted waist with no seam there.
    ``folds`` (each: u0, v0, u1, v1, angle) are straight internal lines the mesh follows, with the panel
    resting folded along them by ``angle`` degrees (the part left of the line, looking from (u0, v0) to
    (u1, v1), turns towards the panel's local +z): a turned-back cuff, a lapel, a pressed crease (ZOZO).
    ``layer`` overrides its garment's layer for this panel alone, as for a patch pocket over a front.
    """

    name: str
    outline: list[Vec2]
    position: Vec3 = (0.0, 0.0, 0.0)
    rotation: Vec3 = (0.0, 0.0, 0.0)
    wrap_radius: float = 0.0
    material: str = "cotton"
    stiffness: float = 1.0  # how many times its fabric's own stiffness against bending
    cone_apex: float | None = None
    rings: list[tuple[float, ...]] | None = None
    spine: list[tuple[float, float, float, float]] | None = None
    path: list[tuple[float, float]] | None = None
    holes: list[tuple[float, float, float]] | None = None  # (u, v, size): square holes, e.g. for a prong
    curves: list[tuple[float, float, float, float, float]] | None = None  # (edge, c1u, c1v, c2u, c2v): Bézier edges
    folds: list[tuple[float, ...]] | None = None  # (u0, v0, u1, v1, degrees[, degrees at the end]): fold lines
    darts: list[tuple[float, float, float, float]] | None = None  # (edge, at, width, depth): sewn-shut wedges
    layer: int | None = None  # None: the garment's layer
    inner_darts: list[tuple[float, float, float, float]] | None = None  # (u, v, width, length): sewn-shut diamonds
    # 2D pattern window only (the cloth never sees these): where the panel's (0, 0) sits in the window
    # (None: in a row with the others, see cloth.edit.layouts), notches (edge, share) to line seams up by,
    # and the panel this one mirrors (kept in step by pattern edits)
    layout: tuple[float, float] | None = None
    notches: list[tuple[float, float]] | None = None
    mirror: str = ""
    # grading (sizes): per size, each outline point's offset [du, dv] from the base size; the outline above is
    # always the garment's active size (see Garment.sizes), so the cloth never needs to know about sizes
    grade: dict[str, list[tuple[float, float]]] | None = None


@dataclass
class Seam:
    """Sews edge ``a_edge`` of panel ``a`` to edge ``b_edge`` of panel ``b``.

    ``reverse`` (the usual case for two panels facing each other) joins the
    start of edge a to the end of edge b. The edges may differ in length: points pair at the same
    share of each edge, so the longer one gathers into the shorter (a ruffle, a gathered skirt).
    """

    a: str
    a_edge: int
    b: str
    b_edge: int
    reverse: bool = True
    stiffness: float = 2.0e3  # N/m per seam point while sewing
    # how the seam is stitched, seen and rendered: None = a plain seam; else {"style": a preset of
    # orrunfx.cloth.stitching.STITCH_STYLES (thread, twine, leather_cord, wire, ...), plus overrides:
    # color [r, g, b], diameter, spacing, pattern, inset, gap (m), emission}
    stitch: dict | None = None
    # ripped stretches: (start, end) shares 0..1 of the seam's length along edge a from its start corner,
    # left unsewn (an unpicked part of the seam); None = sewn all along
    open: list[tuple[float, float]] | None = None


@dataclass
class Fastener:
    """A rivet, grommet, stud or spike on a garment panel, at pattern point (``u``, ``v``) of ``panel``.

    ``style`` picks a preset of ``orrunfx.cloth.stitching.FASTENER_STYLES`` (its metal, colour, size and
    shape); ``diameter`` (m) and ``color`` override it. A grommet punches its own hole through the panel,
    for a cord to lace through. ``to`` (panel, u, v) rivets a second layer there: the two points are
    joined like a tack."""

    name: str
    kind: str = "rivet"  # rivet | grommet | stud | spike
    panel: str = ""
    u: float = 0.0
    v: float = 0.0
    style: str = ""  # "" = the kind's default style
    diameter: float = 0.0  # 0 = the style's
    color: tuple[float, float, float] | None = None
    to: tuple[str, float, float] | None = None


@dataclass
class Fray:
    """Loose threads hanging off part of a panel edge: what is left where a stitched seam was ripped.
    Edge ``edge`` of ``panel`` frays from share ``start`` to ``end`` of its length; ``stitch`` is the
    ripped seam's stitch (its style, colour and spacing), None for plain thread; threads hang ``length``
    m past the edge. Drawn and rendered only (the cloth itself is unchanged)."""

    panel: str
    edge: int
    start: float = 0.0
    end: float = 1.0
    stitch: dict | None = None
    length: float = 0.006


@dataclass
class Tack:
    """Stitches one point of a garment to another, as Marvelous Designer's tack: a cuff turned back, a
    cape's corner caught up, a drape held in a fold. ``a`` and ``b`` are "panel:edge:k" (point k along
    an outline edge from its start corner; negative k counts back from its end corner). Sewing pulls
    the two together and they stay joined."""

    a: str
    b: str
    stiffness: float = 2.0e3  # N/m while sewing (VBD); ZOZO closes it like a seam


@dataclass
class Garment:
    name: str
    panels: list[Panel] = field(default_factory=list)
    seams: list[Seam] = field(default_factory=list)
    resolution: float = 0.02  # target triangle edge length [m]
    sew_time: float = 0.5  # seconds at the start with frictionless contact so seams can close
    solver: str = "cloth"
    pin: str = ""  # cloth solver for this item's whole contact group: vbd, zozo or nedo ("": auto, cloth/groups.py)
    group: str = ""  # contact group name: items sharing one always share a solver ("": found from where they sit)
    # rest size factors reached by the end of sewing (Marvelous Designer's shrinkage): weft across
    # the pattern (u), warp along it (v). A belt cut loose enough to start clear of the layers
    # under it shrinks across to cinch them.
    shrink_weft: float = 1.0
    shrink_warp: float = 1.0
    tacks: list[Tack] = field(default_factory=list)
    # inflation pressure [Pa] pushing every face outward (away from the garment's middle): a closed
    # garment puffs up like a pillow or a puffer jacket's baffles (ZOZO only)
    pressure: float = 0.0
    # layer order (Marvelous Designer's layers): 0 next to the body, higher numbers outside. A garment
    # starts clear of every lower layer under it (pushed out where its placement cut into one), and the
    # solver keeps the layers in order from there
    layer: int = 0
    # cloth thickness the contact keeps around this garment [m] (ZOZO's contact offset): stacked layers
    # sit this far apart, as thick wool over a shirt does. 0: the solver's thin default
    contact_offset: float = 0.0
    fasteners: list[Fastener] = field(default_factory=list)  # rivets, grommets, studs, spikes
    frays: list[Fray] = field(default_factory=list)  # loose threads where seams were ripped (drawn only)
    # grading: the garment's sizes, base first ([] = ungraded), and the one its panels are cut in now
    sizes: list[str] = field(default_factory=list)
    size: str = ""
    # rips and cuts (docs/CLOTH.md "Tearing and cutting", the Unified solver): times the stretch its fabric breaks at (1: as the
    # real cloth, lower rips sooner, 0: never), and the names of boxes whose long edge cuts it, comma separated
    tear: float = 0.0
    cut_by: str = ""
    # how a final render draws it (cloth/finish.py, format 53; older files keep the plain sheet): Blender's Solidify
    # (thickness [m], 0 = the fabric's own; offset -1 in to 1 out; rim = rolled hems) and Subdivision Surface, and the
    # stitches' thread
    solidify: bool = True
    solid_thickness: float = 0.0
    solid_offset: float = 0.0
    solid_rim: bool = True
    subdivisions: int = 2
    render_stitches: bool = True
    # drawn on the finished cloth: quilting {"spacing" [m], "pattern": channels}, and strips bound round edges
    # [{"panel", "edge", "width" [m], "material"}]
    quilt: dict | None = None
    bindings: list[dict] = field(default_factory=list)
    # what closes it (cloth/closures.py): [{"name", "kind": buttons ("fasteners": names) or zipper ("a", "a_edge", "b", "b_edge"),
    # "opens", "closes": [from, to] seconds or None, "first": the end that opens first}]
    closures: list[dict] = field(default_factory=list)
    # how wide a strip along its closures is stiffened from inside, as tailors do with interfacing [m] (0 = none)
    interfacing: float = 0.0
    # the rings of a mail garment (cloth/mail.py): {"inner", "wire"} [m]; None = the ordinary ring
    rings: dict | None = None


@dataclass
class Strap:
    """A strip of sheet material from ``start`` to ``end``; ``across`` sets which way its width faces.

    ``path`` adds points the strap is laid through on its way from ``start`` to ``end`` (a polyline), so
    one can start threaded through a buckle and folded back. It rests flat and straight whatever its path.
    ``holes`` punches square holes on its centre line, for a buckle's prong.
    """

    name: str
    start: Vec3
    end: Vec3
    width: float = 0.025
    material: str = "leather"
    across: Vec3 | None = None  # default: horizontal, perpendicular to the strap
    resolution: float = 0.01
    solver: str = "cloth"
    pin: str = ""  # cloth solver for this item's whole contact group: vbd, zozo or nedo ("": auto, cloth/groups.py)
    group: str = ""  # contact group name: items sharing one always share a solver ("": found from where they sit)
    path: tuple[Vec3, ...] = ()
    holes: tuple[tuple[float, float], ...] = ()  # (distance from start, size): square holes on the centre line
    tear: float = 0.0  # as a garment's
    cut_by: str = ""


@dataclass
class Hardware:
    """A rigid piece riding on cloth (buckle, ring, clasp, plate).

    ``shape`` "box" is a solid box. "frame" is a buckle frame a strap can pass through: a rectangular
    ring in the local xy plane, ``bar`` wide, with its opening along local z (``slots`` 2 adds a centre
    bar along x, as on a slide; ``prong`` adds a buckle's tongue across a one-slot frame, through a hole
    in the strap). ``fixed`` holds the piece where it is (riveted to something solid); with ``keys`` a
    fixed piece is moved through them instead (a prong lifted out of the hole releases a latch).

    ``shape`` "mesh" is a modeled piece (a ring, a D-ring, a clasp, a plate): ``source`` is an OBJ, USD or glTF/GLB
    file (``prim`` picks a mesh in a USD file; empty takes the first), or ``points`` and ``triangles`` give
    it inline. Its coordinates are the piece's own, placed by ``position`` and ``rotation``; ``scale``
    turns file units into metres (USD files are read in metres already). The surface must be closed, so
    the piece has a volume and a mass; ``half_extents`` is not used.
    """

    name: str
    position: Vec3
    half_extents: Vec3 = (0.0, 0.0, 0.0)
    rotation: Vec3 = (0.0, 0.0, 0.0)  # XYZ Euler, degrees
    material: str = "steel"
    density: float | None = None  # overrides the material's density [kg/m^3]
    velocity: Vec3 = (0.0, 0.0, 0.0)
    solver: str = "cloth"
    pin: str = ""  # cloth solver for this item's whole contact group: vbd, zozo or nedo ("": auto, cloth/groups.py)
    group: str = ""  # contact group name: items sharing one always share a solver ("": found from where they sit)
    shape: str = "box"
    bar: float = 0.004  # frame: width of its bars [m]
    slots: int = 1  # frame: 1 (a loop) or 2 (a slide with a centre bar)
    fixed: bool = False
    prong: float = 0.0  # frame only: width of a tongue across the slot, through a hole in the strap
    keys: list[Keyframe] = field(default_factory=list)  # fixed only: where it is moved to, and when
    source: str = ""  # mesh: an OBJ, USD or glTF/GLB file
    prim: str = ""  # mesh: the mesh prim in a USD file (default: the first)
    points: tuple[Vec3, ...] = ()  # mesh: inline vertices, in the piece's own coordinates
    triangles: tuple[tuple[int, int, int], ...] = ()  # mesh: inline triangles
    scale: float = 1.0  # mesh: file units to metres
    # How it renders (inline mesh pieces, e.g. from field_to_hardware). The solver reads points/triangles only:
    # with render_points/render_triangles set, those are a light collision copy and render_* the fine mesh,
    # in the same frame and origin. looks are look/ LIBRARY names; face_look gives each render triangle (or
    # each triangle, without render_*) its index into looks. Empty face_look: one look for all; empty looks:
    # the material's own look.
    looks: tuple[str, ...] = ()
    face_look: tuple[int, ...] = ()
    render_points: tuple[Vec3, ...] = ()
    render_triangles: tuple[tuple[int, int, int], ...] = ()


@dataclass
class Attachment:
    """Pins part of a garment or strap to something.

    ``where``: for a strap "start" or "end"; for a garment "panel:edge"
    (an outline edge, e.g. "front:2") or "panel:edge:k" for one point, "panel@u,v" for the point of the
    panel nearest (u, v) in pattern metres (e.g. "front@0.12,0.30"), or "panel:@s" for the line
    across the panel at share s (0 to 1) of the way along its u (a belt held where it passes a buckle).
    ``release``: the time [s] the pin lets go (None: never). ``path``: [(t, x, y, z), ...] world
    positions the pinned point (the middle of the pinned points) is drawn to (a drag): free before the
    first key, linear between keys, held at the last until ``release``. Target "world" only.
    ``target``: "world" (fixed in space), a Hardware name, or a collider
    object such as an AnimatedBox or RigidBox (the body drives the cloth).
    ``stiffness`` in N/m; ``None`` is a hard pin.
    ``length`` (straps only): also pin everything within this distance of the
    end, like a riveted or stitched patch. 0 pins only the end row, which acts
    as a hinge (a strap looped over a buckle bar).
    """

    object: str
    where: str
    target: str = "world"
    stiffness: float | None = None
    length: float = 0.0
    # collider targets: while sewing, pull the pinned points in towards the target's vertical axis
    # to this fraction of their starting distance (a gathered waistband or a drawstring)
    gather: float = 1.0
    # collider targets, one point only: slide the pinned point to this position in the target's own frame
    # while sewing (a waistband drawn onto the body, each point to its own place)
    slide_to: Vec3 | None = None
    release: float | None = None
    path: list[tuple[float, float, float, float]] | None = None


@dataclass
class Keyframe:
    time: float  # seconds
    position: Vec3
    rotation: Vec3 = (0.0, 0.0, 0.0)  # XYZ Euler, degrees


@dataclass
class AnimatedBox:
    """A box that follows keyframes (linear in position, slerp in rotation) and pushes other objects."""

    name: str
    half_extents: Vec3
    keys: list[Keyframe] = field(default_factory=list)
    solver: str = "anim"


@dataclass
class MeshCollider:
    """A triangle-mesh body the cloth collides with: a character's collision proxy, a prop, a set piece.

    From a USD file (``source``): an InsideOut character package or a shot that animates one. ``prim``
    picks the mesh; empty takes the one marked ``insideout:collider``. A skinned mesh is posed with
    UsdSkel at each time code, so the body deforms through the shot; ``start`` is the time code at
    t = 0 (default: the stage's start). Without a source, ``points`` and ``triangles`` give a still mesh.
    ``position`` moves the whole body. ``hold`` keeps the body at its first pose for that many seconds
    before the shot plays (dressing sews the outfit on in that time). Solved by the cloth solver itself
    (no coupling rule needed).
    """

    name: str
    source: str = ""
    prim: str = ""
    start: float | None = None
    position: Vec3 = (0.0, 0.0, 0.0)
    points: tuple[Vec3, ...] = ()
    triangles: tuple[tuple[int, int, int], ...] = ()
    friction: float = 0.5
    solver: str = "cloth"
    hold: float = 0.0


@dataclass
class FieldCollider:
    """A field part that liquid, smoke and cloth collide with directly, with no mesh in between
    (docs/FIELD_MODELING.md, FS4). ``node`` names the graph node whose field it is; ``part`` picks one Field
    Material part of it (empty: the whole field). The field is read at every frame, so damage and melting
    change the collider while the shot plays. ``cell`` is the sampling cell [m] (0: longest side / 256),
    ``thickness`` a contact skin round the part [m]. ``position`` and ``rotation`` (XYZ Euler, degrees) place
    the field's own frame; ``keys`` animate it instead. ``temperature`` [K] makes it a mould that takes heat from
    liquid touching it (0: no heat exchange). One way: nothing pushes the part."""

    name: str
    node: str
    part: str = ""
    cell: float = 0.0
    thickness: float = 0.002
    friction: float = 0.5
    temperature: float = 0.0
    position: Vec3 = (0.0, 0.0, 0.0)
    rotation: Vec3 = (0.0, 0.0, 0.0)
    keys: list[Keyframe] = field(default_factory=list)
    solver: str = "field"
    solid: bool = False  # rigid bodies stop at it too, where it is at the first frame (an object's Collides switch)


@dataclass
class Snap:
    """A snap, clasp or press stud: two points that join and hold, and can let go again.

    One half sits at ``a_where`` on cloth object ``a`` (a garment point "panel:edge:k", or a strap's
    "start" / "end"), the other at ``b_where`` on ``b``: another point of cloth, or a hardware piece
    (``b_where`` empty: the point of it nearest the first half). With ``engage_time`` the snap shuts at
    that time [s]; without, it shuts by itself the first time its halves come within ``distance`` of
    each other. The halves are then drawn together at a steady pace and held with ``stiffness`` [N/m].
    ``release_time`` opens it again. Solved on the ZOZO backend.
    """

    name: str
    a: str
    a_where: str
    b: str
    b_where: str = ""
    engage_time: float | None = None
    distance: float = 0.01
    release_time: float | None = None
    stiffness: float = 2000.0
    solver: str = "cloth"


@dataclass
class PoseKey:
    """A character pose at ``time`` [s]: ``{joint: [x, y, z] degrees}``, joint-local XYZ Euler on top of
    the rest (A) pose. Joints left out stay at rest. Between keys the angles blend smoothly.

    ``root`` (scene format 5 on; None: the key does not move the body) is where the whole skeleton is at that
    time, ``[x, y, z, yaw]``: metres and a turn about Z in degrees, on top of the character's ``position`` (an
    imported walk travels and turns). Between keys that have one it goes in a straight line."""

    time: float
    pose: dict[str, tuple[float, float, float]] = field(default_factory=dict)
    root: tuple[float, float, float, float] | None = None


@dataclass
class HairObject:
    """Simulated hair, fur, feathers or quills in the shot, on the shared clock with the other solvers (H7b,
    docs/HAIR.md), so it feels a gas solver's moving air (couple the gas solver into the hair solver with a
    "field" wire). Made by the graph's Hair Object node from a groom: the fibres and the body they keep out of
    are cooked data that live only in memory, under the key ``groom``, and are cooked again when a scene opens,
    so a scene file holds only these settings.

    ``air`` 1 is real air drag from each fibre's own thickness and density (thin hair follows a gust, a quill
    barely moves); ``wind`` is still air's uniform velocity on top of any gas. ``hold`` 0..1 keeps the groom,
    ``stiffness`` scales Young's modulus, ``substeps`` per frame. ``hair_friction``/``hair_volume``/
    ``hair_squash`` are hair touching hair (H7a). ``represents``: real hairs per guide (H7c-2).
    ``fur``: film-density fibres made from the simulated guides every frame (H8), shown in the viewport.
    ``cloth_rests_on_hair``: under a two-way (lagged) VBD cloth, the cloth also collides with the hair's volume
    (a shell round the outermost fibres, remade at every handover), so a hood rests on the hair instead of
    draping between guides onto the skin (#365). Hair Object version 2 turns it on; version 1 and hair saved
    before it keep it off.
    """

    name: str
    hold: float = 1.0
    stiffness: float = 1.0
    damping: float = 1.0
    air: float = 1.0
    wind: Vec3 = (0.0, 0.0, 0.0)
    substeps: int = 8
    hair_friction: float = 0.0
    hair_volume: float = 0.0
    hair_squash: float = 0.25
    represents: float = 1.0  # real hairs per simulated guide: scales what the hair pushes on other solvers
    dry_time: float = 1200.0  # s for wet hair to dry in air (H7d, fluid -> hair "field")
    fur: int = 0  # render fibres made from the guides each frame for the viewport and renders (H8); 0 = guides only
    cloth_rests_on_hair: bool = False  # two-way VBD cloth collides with the hair's volume (Hair Object v2 sets it)
    groom: str = ""  # key of the cooked groom (fibres + body) in memory (hair/cooked.py); a regroom changes it
    solver: str = "hair"


@dataclass
class Character:
    """An anatomical character (packages/splatchar): bones, muscles, fat and sliding skin, simulated by the
    character solver as it moves through ``keys``.

    ``package`` is the character package's root USD layer (made by the char_* commands, e.g.
    char_create_mhr_character). ``keys`` animate the skeleton (none: it stands in its rest pose); the
    skin and fat follow with slide, sag and jiggle. ``tier`` "hero" runs the full field and skin sim,
    "background" fewer substeps, "crowd" the skinned field without dynamics, "far" plain skinning. ``flesh`` overrides single solver settings (see
    char_flesh_settings). ``position`` moves the whole character. ``output`` picks the final look,
    the posed mesh or the posed surfels; both stay available. One way: other objects do not push it.
    ``blend`` is how poses go between keys: "limits" (format 3 on: every key is a whole pose, a joint a key
    leaves out is at rest; in the joints' degrees of freedom, kept inside the body's limits), "channels"
    (format 4 on: each joint goes between the keys that name it, so one limb's keys can be retimed on their
    own; a "limits" character turns into one losslessly, every key naming every joint, the first time a
    limb's keys are edited alone), or "euler" (each Euler angle on its own, scenes before format 3; an
    in-between can leave the limits).
    ``muscles`` are hand-keyed muscle channels: ``{muscle: [[time s, activation 0..1, interpolation], ...]}``
    (core/animation.py keys, in seconds). ``activation`` is where the muscles' effort comes from: "keys"
    (only the keyed channels, the rest relaxed) or "motion" (anatomical rig A3 works it out from the motion,
    the keyed channels hold their values and the rest make up the difference).
    """

    name: str
    package: str
    keys: list[PoseKey] = field(default_factory=list)
    tier: str = "hero"
    flesh: dict[str, Any] = field(default_factory=dict)
    position: Vec3 = (0.0, 0.0, 0.0)
    output: str = "mesh"  # the final look: "mesh" (Cycles, Substance, cloth) or "surfels" (splat renderer)
    # in-betweens: "limits" (whole poses: a joint a key leaves out is at rest), "channels" (per joint, format 4: a
    # character turns to it, losslessly, the first time one limb's keys are edited on their own) or "euler"
    blend: str = "limits"
    muscles: dict[str, list[list]] = field(default_factory=dict)  # hand-keyed activation channels (seconds)
    activation: str = "keys"  # "keys" (only the keyed channels) or "motion" (A3 from the motion, keys kept)
    solver: str = "character"
    # format 21 (docs/plans/rig-foundation.md D9): the animation itself, as store channels in frames at ``fps``:
    # ``<joint>.rx|ry|rz``, ``root.x|y|z|yaw``, ``muscle:<name>`` (anim/character.py). ``keys`` and ``muscles`` are its
    # view in seconds; setting either side updates the other (handles and easing on channels survive key edits).
    channels: dict[str, Any] = field(default_factory=dict)
    # format 28 (docs/plans/animation-tools.md), all in frames at ``fps`` and applied on top of ``channels``:
    # ``layers`` [{name, mode, weight, mute, channels}] as the store's, channel names without the character's;
    # ``contacts`` [{joint, start, end, state "hold" | "free"}] what the animator says is planted or not;
    # ``live`` [{start, end}] spans whose in-betweens are worked out from the keys (feet held, inside the limits)
    layers: list[dict] = field(default_factory=list)
    contacts: list[dict] = field(default_factory=list)
    live: list[dict] = field(default_factory=list)
    # format 37 (docs/plans/talking-character.md): lines the character says, [{name, sound (a WAV), start (frame at
    # ``fps``), volume, text}]; the face that goes with one is the layer of the same name
    speech: list[dict] = field(default_factory=list)
    # and the hair on a person's head, as numbers (character.hairdo.settings_of); {}: none
    hairstyle: dict[str, Any] = field(default_factory=dict)
    # format 40 (docs/plans/outfits-hair-ages.md): the ready outfit worn, as choices (character.wardrobe.settings_of); {}: none
    outfit: dict[str, Any] = field(default_factory=dict)
    # format 51 (docs/plans/plate-armor.md): the plate armor worn over it, as choices (character.armor.settings_of); {}: none
    armor: dict[str, Any] = field(default_factory=dict)
    # format 53 (docs/plans/sewn-costumes.md): how far [m] the arms are held clear of the body (character/clothed_arms.py); 0: as animated
    arm_room: float = 0.0
    fps: float = 24.0

    def __post_init__(self) -> None:
        from ..anim import character as AC

        if self.channels and not (self.keys or self.muscles):
            self._view_from_channels()
        elif self.keys or self.muscles:
            if not (self.channels and AC.same_view(self.keys, self.muscles, self.channels, self.fps)):
                self._channels_from_view()

    def __setattr__(self, name: str, value: Any) -> None:
        if "fps" not in self.__dict__:  # __init__ is still setting the fields (fps is the last one)
            object.__setattr__(self, name, value)
            return
        if name == "fps":  # frames rescale on an fps change, keys keep their seconds (Blender's rule)
            from ..anim import store as AS

            old = float(self.fps)
            object.__setattr__(self, name, float(value))
            if old != float(value) and self.channels:
                st = AS.rescale_fps({"channels": {f"c/{p}": c for p, c in self.channels.items()}}, old, float(value))
                object.__setattr__(self, "channels", {p[2:]: c for p, c in st["channels"].items()})
            if old != float(value):
                from ..anim import layers as AL

                f = float(value) / old
                object.__setattr__(self, "layers", AL.rescale(self.layers, f))
                object.__setattr__(self, "speech", [dict(x, start=x["start"] * f) for x in self.speech])
                for n in ("contacts", "live"):
                    object.__setattr__(self, n, [dict(x, start=x["start"] * f, end=x["end"] * f)
                                                 for x in getattr(self, n)])  # fmt: skip
            return
        was = [k.time * self.fps for k in self.keys] if (self.live or self.contacts) and name in ("keys", "channels") else None
        object.__setattr__(self, name, value)
        if name in ("keys", "muscles"):
            self._channels_from_view()
        elif name == "channels":
            self._view_from_channels()
        if was is not None:  # live in-betweens stay between the keys they were made for
            from ..anim import layers as AL

            now = sorted(k.time * self.fps for k in self.keys)
            object.__setattr__(self, "live", AL.follow(self.live, sorted(was), now))
            object.__setattr__(self, "contacts", AL.follow_contacts(self.contacts, sorted(was), now))

    def _channels_from_view(self) -> None:
        from ..anim import character as AC

        object.__setattr__(self, "channels", AC.keys_to_channels(self.keys, self.muscles, self.fps, self.channels))

    def _view_from_channels(self) -> None:
        from ..anim import character as AC

        keys, muscles = AC.channels_to_keys(self.channels, self.fps)
        new = [PoseKey(k["time"], {j: tuple(v) for j, v in k["pose"].items()}, tuple(k["root"]) if "root" in k else None)
               for k in keys]  # fmt: skip
        # a key with no joints and no root (a rest pose under whole-pose blending) has no channel: it stays
        times = [k.time for k in new]
        for k in self.keys or []:
            if not k.pose and getattr(k, "root", None) is None and all(abs(k.time - t) > 1e-9 for t in times):
                new.append(k)
        object.__setattr__(self, "keys", sorted(new, key=lambda k: k.time))
        object.__setattr__(self, "muscles", muscles)


POSE_BLENDS = ("channels", "limits", "euler", "curves")  # curves (format 21): each channel on its own curve
ACTIVATION_SOURCES = ("keys", "motion")

CLOTH_KINDS = ("garments", "straps", "hardware", "animated_boxes", "mesh_colliders", "snaps")


GAS_DRAWN = ("flame_brightness", "smoke_color", "smoke_opacity", "smoke_scatter", "flame_tint")


@dataclass
class GasDomain:
    """The air the gas solver simulates smoke, heat and fire in. It has no box: it grows 8^3-voxel tiles wherever
    smoke, heat or fuel goes, so only busy parts cost memory (docs/plans/sims-cache-boxless.md).

    ``lo`` and ``hi`` place the voxel grid and the walls: ``closed`` lists the sides that are solid walls there
    ("-z" is the ground); open sides have no end, smoke spreads past them as far as it goes. ``voxel_size`` sets
    the detail. ``pad`` tiles of still air stay awake round the gas (2 keeps the edge of the awake air from pulling
    on a plume; 1 bends it by ~3 %), and ``max_tiles`` caps the awake tiles (~40 KB each): past it the smoke stops
    spreading, with a warning. Temperatures are kelvin above ``ambient`` air: hot gas rises by the ideal
    gas law (its exact density deficit), times ``buoyancy``. ``vorticity`` adds back small swirls, ``dissipation`` [1/s]
    thins smoke, ``cooling`` [1/s] brings heat back to ambient. ``wind`` blows through the domain [m/s].
    """

    name: str
    lo: Vec3 = (-1.0, -1.0, 0.0)
    hi: Vec3 = (1.0, 1.0, 3.0)
    voxel_size: float = 0.05
    closed: tuple[str, ...] = ("-z",)
    ambient: float = 293.15  # K
    buoyancy: float = 1.0
    smoke_weight: float = 0.0  # how strongly soot sinks [m/s^2 per unit density]
    vorticity: float = 0.3
    dissipation: float = 0.0
    cooling: float = 0.6
    wind: Vec3 = (0.0, 0.0, 0.0)
    pad: int = 2
    max_tiles: int = 100_000
    cfl: float = 1.0  # most voxels gas may travel per step; the solver adds steps to keep it
    max_steps: int = 8  # most gas steps per frame
    # combustion (used when a source emits fuel): fuel burns above ``ignition`` K over ambient at up to
    # ``burn_rate`` per second, heating by ``heat`` K per unit fuel, leaving ``soot`` and visible flame
    # that lasts ``flame_lifetime`` s, and swelling by ``expansion`` (fireballs billow, blasts push)
    ignition: float = 350.0
    burn_rate: float = 8.0
    heat: float = 1600.0
    max_temperature: float = 2200.0
    soot: float = 0.4
    flame_lifetime: float = 0.12
    expansion: float = 1.2
    # moving curl noise where it is hot: flicker and break-up finer than the voxels [m/s^2], swirl size [m]
    turbulence: float = 0.0
    turbulence_size: float = 0.25
    drag: float = 1.0  # how hard the gas pushes bodies coupled two-way to it (1 = real air drag)
    # how smoke, heat and fuel are carried: "conservative" keeps their mass exactly (finite volume);
    # "maccormack" is the backtrace scenes before format 6 used (it loses mass where gas speeds up or piles up)
    advection: str = "conservative"
    # light of a free colour (docs/EFFECTS.md): {strength, source, colour, colour2}; empty = only the fire's own
    glow: dict = field(default_factory=dict)
    # subgrid turbulence: "deardorff" mixes heat and smoke into the air the way real turbulent plumes do (eddy
    # viscosity as FDS, NIST SP 1018; Gas Domain version 3's default); "none" = the grid's own mixing only (older
    # scenes: hot columns rise without spreading)
    subgrid: str = "none"
    # how the smoke is drawn: "soot" (dark, albedo 0.5: the look before Gas Domain version 3) or "smoke" (wood
    # smoke and steam, albedo ~0.9; version 3's default). orrunrender.volume.GAS_LOOKS
    look: str = "soot"
    # how brightly flames glow, times the look's own. A flame's glow adds up through its depth, so one a centimetre
    # thick is far dimmer than a bonfire at the same heat; real small flames are not (docs/PYRO.md "Small flames")
    flame_brightness: float = 1.0
    # how fuel burns: "simple" (anywhere hot enough, for as long as there is fuel: fires before Gas Domain version 4)
    # or "oxygen" (only where it meets air, until the air is used up: thin sheets round a dark core, soot that glows by
    # its real temperature and burns off at the edge; docs/PYRO.md "Burning with oxygen")
    combustion: str = "simple"
    # the voxels the air and its pressure are solved on: "full" (``voxel_size``) or "fast" (twice that, with smoke,
    # heat and fire still on ``voxel_size`` and small swirls put back; docs/PYRO.md "Fine fire over coarser air")
    air: str = "full"
    # how the air's own motion is carried: "maccormack" (one back-trace a step: swirls and vortex rings fade within
    # a few voxels' travel) or "flow_map" (Leapfrog Flow Maps, Sun et al. 2025: swirls keep their strength, rings
    # travel; experimental, not a node parameter yet: docs/PYRO.md)
    velocity_advection: str = "maccormack"
    # time: the gas lives this many times faster than the shot (0.5 = slow motion); steps never fewer than min_steps
    time_scale: float = 1.0
    min_steps: int = 1
    gravity_scale: float = 1.0  # times the scene's gravity, for this gas alone
    flame_vorticity: float = 0.0  # ``vorticity`` more, only where it is hot enough to burn
    # look only: they never change the sim. Colours multiply the look's own (white = as it was)
    smoke_color: Vec3 = (1.0, 1.0, 1.0)
    smoke_opacity: float = 1.0
    smoke_scatter: float = 0.3  # where light goes on in smoke: 0 every way, towards 1 straight on, below 0 back
    flame_tint: Vec3 = (1.0, 1.0, 1.0)
    solver: str = "gas"

    def drawn(self) -> dict:
        """The settings that only say how the gas is drawn, for the viewport, renders, caches and exports."""
        return {"look": self.look, **{k: (float(v) if isinstance(v, (int, float)) else [float(c) for c in v])
                                      for k, v in ((k, getattr(self, k)) for k in GAS_DRAWN)}}

    @property
    def fire(self) -> str:
        """What the flame channel holds, for whoever draws it: "soot" (ppm, glows by Planck's law) or "flame"."""
        return "soot" if self.combustion == "oxygen" else "flame"


@dataclass
class GasSource:
    """Emits smoke, heat, fuel and push into a gas domain from a sphere or box.

    ``size`` is the radius (sphere: first value) or half extents (box). ``mode`` "max" keeps the
    source topped up to its values (a steady fire), "add" adds that much per second, "remove" takes smoke,
    heat, fuel and flame away inside the shape (a drain, a hood). ``noise`` (0..1)
    breaks the emission up with moving Perlin noise so it does not look like a stamped shape.
    ``start``/``end`` are frames (``end`` < 0: forever). ``velocity`` pushes the gas [m/s].
    ``attach_to`` names a rigid or animated box the source rides on (burning wreckage): ``center`` is then
    an offset in the box's own frame, and the source moves, turns and pushes gas with it. It can also name a breakable: then every
    piece of it that flies faster than ``trail_least`` gives off the gas along its way, as far across as ``trail_size`` and the piece allow.

    ``shape`` can also be a "cylinder" (along Z), the field model of the graph node ``model`` stretched to the box ``size``, or
    "map": where the My Map node ``model`` is painted, inside that box. ``rotation`` (XYZ Euler, degrees) turns it, ``grow`` [m] makes it
    bigger all round, and with a ``skin`` [m] only a layer that thick under its surface emits (of a map: along its rim).
    ``speed`` blows along the shape's own Z, fanned out ``spread`` degrees to each side. ``substeps`` places more of a moving
    source between two steps, so a fast one leaves no gaps. ``trails`` lumps are thrown out at ``start``, round that same Z within
    ``trail_spread`` degrees, up to ``trail_speed`` fast, and draw smoke behind them for ``trail_time`` seconds.
    """

    name: str
    center: Vec3 = (0.0, 0.0, 0.3)
    size: Vec3 = (0.2, 0.2, 0.2)
    shape: str = "sphere"
    density: float = 1.0
    temperature: float = 300.0  # K above ambient
    fuel: float = 0.0
    velocity: Vec3 = (0.0, 0.0, 0.0)
    mode: str = "max"
    noise: float = 0.0
    noise_size: float = 0.25  # metres per noise feature
    start: int = 0
    end: int = -1
    attach_to: str = ""
    # heat poured in evenly over the shape [kW] (a fire's or heater's heat release rate), on top of ``temperature``
    heat_release: float = 0.0
    fire_power: float = 0.0  # kW: gives off the fuel for a fire this strong (a candle 0.07, a campfire 50 to 100)
    # horizontal swirl at the source, as a fraction of its speed (push, else sqrt(g D*) of its heat release):
    # breaks the column into a turbulent plume (0.1-0.2 is typical of real fires)
    inflow_turbulence: float = 0.0
    push_out: float = 0.0  # m/s straight out of the shape's surface, on top of ``velocity``
    ride_push: float = 1.0  # share of the body's own motion it hands the gas (``attach_to``)
    model: str = ""
    rotation: Vec3 = (0.0, 0.0, 0.0)
    grow: float = 0.0
    skin: float = 0.0
    speed: float = 0.0
    spread: float = 0.0
    substeps: int = 0
    trails: int = 0
    trail_speed: float = 12.0
    trail_spread: float = 70.0
    trail_size: float = 0.12
    trail_time: float = 1.2
    trail_least: float = 1.0
    solver: str = "gas"


MPM_MATERIALS = ("sand", "powder_snow", "packed_snow", "mud", "jelly", "snow")  # snow: the first (2013) snow
MPM_SHAPES = ("box", "sphere")


@dataclass
class MpmDomain:
    """Where the MPM solver (sand, snow, mud) works (docs/MPM.md). It has no box: the grid grows 4^3-cell blocks
    wherever the material goes, so only the cells material is in cost memory. ``lo`` and ``hi`` say where the
    grid's blocks are counted from (and where the ground may be); they are not walls. ``cell`` is the grid's cell
    [m]; bodies get 2 x 2 x 2 particles a cell. ``ground`` puts the ground (z = 0) under the material when there is
    no tank, with ``friction``. Particles that fall below ``kill_below`` [m] leave the grid; ``max_blocks`` caps the
    grid (~3 KB a block): past it the frame stops with an error that names it."""

    name: str
    lo: Vec3 = (-1.0, -1.0, 0.0)
    hi: Vec3 = (1.0, 1.0, 2.0)
    cell: float = 0.02
    ground: bool = True
    friction: float = 0.5
    kill_below: float = -10.0
    max_blocks: int = 1_000_000
    solver: str = "mpm"


@dataclass
class MpmBody:
    """A body of sand, snow (powder_snow, packed_snow; "snow" is the first, Stomakhin 2013), mud or jelly (MPM
    Lite, docs/MPM.md) filling a box, the ball or the cylinder (along Z) inside it, or the field model of the graph node
    ``model``, stretched to the box; ``rotation`` (XYZ Euler, degrees) turns it about the box's middle. The
    material's preset gives every value; one set here (not 0) overrides it: ``density`` [kg/m^3],
    ``stiffness`` (Young's modulus) [Pa], ``poisson``, ``friction_angle`` (sand) [degrees], ``yield_stress``
    (mud: shear yield stress) [Pa], ``viscosity`` (mud past yield) [Pa s^n], ``flow_index`` (mud: 1 Bingham,
    < 1 thins as it flows), ``hardening`` (snow: how fast it hardens as it packs). ``seed`` jitters the
    particles' places so the grains do not line up.

    ``flow`` "inflow" pours it out of the shape in place of filling it (mpm/pour.py), from ``start`` [s] for ``lasts`` seconds:
    ``litres`` a second (0: as much as the shape's opening carries at its speed), at ``velocity`` (the world's axes) plus ``speed``
    along the shape's own Z plus ``push_out`` away from its surface plus ``inherit`` times the shape's own motion, spread over a
    cone of ``spread`` degrees, each particle up to ``uneven`` of its speed faster or slower. With no speed at all it falls out.
    ``anim`` holds the pour's keyframes."""

    name: str
    material: str = "sand"
    shape: str = "box"
    lo: Vec3 = (-0.2, -0.2, 0.0)
    hi: Vec3 = (0.2, 0.2, 0.4)
    velocity: Vec3 = (0.0, 0.0, 0.0)
    density: float = 0.0
    stiffness: float = 0.0
    poisson: float = 0.0
    friction_angle: float = 0.0
    yield_stress: float = 0.0
    viscosity: float = 0.0
    flow_index: float = 0.0
    hardening: float = 0.0
    seed: int = 0
    solver: str = "mpm"
    model: str = ""
    rotation: Vec3 = (0.0, 0.0, 0.0)
    flow: str = "body"
    on: bool = True
    start: float = 0.0
    lasts: float = 5.0
    litres: float = 0.0
    speed: float = 0.0
    push_out: float = 0.0
    inherit: float = 1.0
    spread: float = 0.0
    uneven: float = 0.0
    anim: dict = field(default_factory=dict)


LIQUID_SHAPES = ("box", "sphere", "cylinder", "model")
RIVER_FLOWS = ("spring", "drain", "rain", "lake")
TAP_FLOWS = ("inflow", "outflow")
FLOWS = ("body", *RIVER_FLOWS, *TAP_FLOWS)  # what a water is: a body, part of a river, or full water coming in or going out


@dataclass
class LiquidBody:
    """A body of water (FLIP liquid, docs/LIQUID.md) filling a box or the ball inside it. There is no domain box:
    the liquid's grid follows the water wherever it goes, and floors, tanks and walls are colliders (the tank, rigid
    boxes, field models, characters; ``ground`` adds the ground plane at z = 0 when there is no tank). ``cell`` is
    the grid's cell [m] (8 particles a cell; one solver takes its bodies' finest). ``flip`` is the share of FLIP
    in the PIC/FLIP blend (1 lively and splashy, 0 calm and smooth). Water that falls below ``kill_height`` [m]
    stops for good. ``seed`` jitters the particles' places. ``viscosity`` [Pa s] thickens it (honey about 10; 0 as
    thin as the grid allows), ``tension`` [N/m] pulls its surface tight (water 0.072; it only shows on drops and
    ripples a few cells across), and ``contact_angle`` [degrees] is how it then meets walls: under 90 it wets them,
    over 90 it beads. ``foam`` scales how much foam, bubbles and fine spray the water makes where it breaks (0 none,
    1 a rough sea's share), which then last about ``foam_life`` seconds. ``ocean_wind`` [m/s] over 0 makes it a
    wind-blown sea (flip/ocean.py): the box's top is still water's level, and full water places itself round the things
    in it (flip/patches.py), ``ocean_reach`` [m] round each (0: by its size). In files saved before format 32
    (``settings.open_water`` off) the box is the piece simulated. The wind blew over ``ocean_fetch`` [km] towards ``ocean_direction`` [degrees from +x],
    the sea is ``ocean_depth`` [m] deep (0: deeper than its waves reach), and ``ocean_extent`` [m] of it is drawn round
    the box, with ``whitecaps`` (1: as much of it as such a wind covers). The waves' shape: ``ocean_height`` scales them,
    ``ocean_chop`` sharpens their crests (1 as at sea, 0 round), waves under ``ocean_shortest`` [m] are left out (0: only
    those the cells can't hold), ``ocean_alignment`` keeps them to the wind's direction (1 as at sea, 0 every way alike),
    ``ocean_against`` is the share kept of those running into the wind, and ``ocean_peak`` how much of the sea is waves of
    one length (3.3 growing, 1 a sea the wind has long blown over).

    Foam starts where the water moves faster than ``foam_speed`` [m/s]; its bubbles rise at ``foam_rise`` [m/s]; there are
    at most ``foam_most`` specks, and ``foam_spray`` and ``foam_bubbles`` off leave those kinds out of the picture. Water
    crosses at most ``step_cells`` cells a step, in at most ``most_steps`` steps a frame (0: as many as that takes). The
    drawn surface lies ``surface_radius`` particle spacings out, is smoothed by ``surface_smooth`` (0 to 1) and has
    ``surface_detail`` times the usual four cells to a cell of water.

    ``flow`` other than "body" makes it part of a river or flood (flip/flood.py), water that runs over the ground and
    is only simulated in full where it falls, breaks or meets something: a "spring" gives ``flow_rate`` [m3/s] over the
    disc the box is wide, a "drain" takes it, "rain" falls over the box at ``flow_rate`` [mm/h], and a "lake" fills the
    hollow it stands in to the box's top (only the box, where the ground holds no lake). ``roughness`` is the ground's (Manning's n: 0.015 concrete, 0.03 a clean
    channel, 0.05 a rocky brook), ``map_cell`` [m] the height map's cell (0: four times ``cell``).

    An "inflow" (a tap, a hose) brings full water in through its shape and an "outflow" (a drain, a pump) takes it out
    (flip/taps.py), while ``on``. The shape is a box, a ball, a cylinder along the box's Z or the field model of the graph
    node ``model``, stretched to the box; ``rotation`` (XYZ Euler, degrees) turns it about the box's middle, ``grow`` [m]
    makes it bigger all round, and with ``skin`` only a layer a cell thick inside its surface counts. ``attach_to`` names a
    rigid or animated box it rides on: box and rotation are then in that box's own frame. ``litres`` a second come in or go
    out; at 0 an inflow gives what its speed carries through the shape (at rest: it keeps the shape full) and an outflow
    takes all that enters it. Water comes in at ``velocity`` (the world's axes) plus ``speed`` along the shape's own Z plus
    ``push_out`` away from its surface plus ``inherit`` times the shape's own motion, spread over a cone of ``spread``
    degrees. ``least_steps`` is the fewest steps a frame. ``anim`` holds an inflow's or outflow's keyframes."""

    name: str
    shape: str = "box"
    lo: Vec3 = (-0.2, -0.2, 0.0)
    hi: Vec3 = (0.2, 0.2, 0.4)
    velocity: Vec3 = (0.0, 0.0, 0.0)
    cell: float = 0.02
    density: float = 1000.0
    flip: float = 0.9
    ground: bool = True
    kill_height: float = -100.0
    seed: int = 0
    solver: str = "liquid"
    viscosity: float = 0.0
    tension: float = 0.0
    contact_angle: float = 90.0
    foam: float = 0.0
    foam_life: float = 3.0
    ocean_wind: float = 0.0
    ocean_fetch: float = 50.0
    ocean_direction: float = 0.0
    ocean_depth: float = 0.0
    ocean_extent: float = 50.0
    ocean_reach: float = 0.0
    whitecaps: float = 1.0
    ocean_height: float = 1.0
    ocean_chop: float = 1.0
    ocean_shortest: float = 0.0
    ocean_alignment: float = 1.0
    ocean_against: float = 1.0
    ocean_peak: float = 3.3
    foam_speed: float = 0.6
    foam_rise: float = 0.25
    foam_most: int = 200_000
    foam_spray: bool = True
    foam_bubbles: bool = True
    step_cells: float = 1.0
    most_steps: int = 500
    surface_radius: float = 1.2
    surface_smooth: float = 0.9
    surface_detail: float = 1.0
    flow: str = "body"
    flow_rate: float = 1.0
    roughness: float = 0.035
    map_cell: float = 0.0
    on: bool = True
    model: str = ""
    rotation: Vec3 = (0.0, 0.0, 0.0)
    attach_to: str = ""
    litres: float = 0.0
    speed: float = 0.0
    push_out: float = 0.0
    inherit: float = 1.0
    spread: float = 0.0
    grow: float = 0.0
    skin: bool = False
    least_steps: int = 0
    anim: dict = field(default_factory=dict)


WEATHER_FALL = ("none", "rain", "snow", "clouds")


@dataclass
class Weather:
    """The shot's weather (docs/WEATHER.md): clouds simulated in moist air, rain or snow falling round the camera, and
    what both do to the ground. Distances are metres, times weather time (``time_scale`` seconds of it a second).

    *Air* (``clouds``): the box ``lo``..``hi`` of sky in ``cell`` voxels, open at its sides, starting from the still
    sky ``sky`` (fair, storm, rain, snow, clear), ``warmer`` degrees off its usual temperature with ``humidity`` times
    its vapour. The ground gives it ``ground_heat`` and ``ground_moisture`` [W/m^2] in patches; ``lift`` [m/s] is a
    front pushing the layer up; ``trigger_warm`` [K] a warm lump of air to start a storm. ``head_start`` minutes pass
    before frame 0. ``land`` lets ``surface`` shape the wind.

    *Fall*: ``rain`` or ``snow`` at ``fall_rate`` mm of water an hour, or whatever the simulated ``clouds`` drop.

    *Ground* (``ground``): a patch ``ground_size`` metres wide round ``ground_center`` gets wet and snowed on, in
    columns ``ground_cell`` wide. ``surface`` names the graph node of the field model (a terrain tile, a street) the
    weather lies on, seen from above; empty: the scene's field colliders, else flat ground with shallow ``hollows``.

    *The whole sky* (``cover``): ready-made moving clouds (weather.cover.COVERS) to the horizon, which open round the
    simulated ones; amount, thickness and height are times the cover's own. ``lightning``: flashes a minute."""

    name: str
    clouds: bool = True
    sky: str = "fair"
    lo: Vec3 = (-3200.0, -3200.0, 0.0)
    hi: Vec3 = (3200.0, 3200.0, 4800.0)
    cell: float = 100.0
    warmer: float = 0.0
    humidity: float = 1.0
    wind: float = 4.0
    wind_direction: float = 0.0
    wind_shear: float = 2.0
    altitude: float = 0.0
    ground_heat: float = 150.0
    ground_moisture: float = 300.0
    patch_size: float = 1500.0
    patchiness: float = 0.8
    lift: float = 0.0
    trigger_warm: float = 0.0
    trigger_radius: float = 2000.0
    trigger_height: float = 1500.0
    trigger_count: int = 1
    head_start: float = 30.0
    time_scale: float = 1.0
    land: bool = False
    fall: str = "none"
    fall_rate: float = 5.0
    ground: bool = True
    surface: str = ""
    ground_center: Vec3 = (0.0, 0.0, 0.0)
    ground_size: float = 20.0
    ground_cell: float = 0.1
    hollows: float = 0.01
    start_wet: float = 0.0
    start_snow: float = 0.0
    droplet_size: float = 10.0
    detail: float = 0.6
    darkness: float = 0.0
    streaks: float = 1.5
    cover: str = "none"
    cover_amount: float = 1.0
    cover_thickness: float = 1.0
    cover_height: float = 1.0
    cover_gap: float = 1.0
    eye_adjusts: bool = True
    lightning: float = 0.0
    lightning_power: float = 1.0
    max_tiles: int = 60_000
    cfl: float = 1.0
    max_steps: int = 40
    seed: int = 0
    solver: str = "weather"


@dataclass
class ForceObject:
    """Wind, a vortex, a magnet, a push, a spring..., placed in the scene and felt by every simulation near it (docs/FORCES.md).

    ``position`` and ``rotation`` (XYZ Euler, degrees) place it; it points along its own +Z: where wind blows to, the
    vortex's upward axis, the magnet's north pole. ``attach_to`` names a rigid or animated box it rides on: both are then
    in the box's own frame.

    *Wind* blows at ``speed`` [m/s]: ``shape`` "everywhere"; "beam", a fan of ``radius`` widening by ``spread`` degrees
    that dies out at ``reach``; or "ball" of ``radius``. *Vortex*: swirl of ``speed`` at ``radius`` (less inside and
    outside; negative turns clockwise seen from its tip), ``inflow`` towards the axis, ``lift`` along it, up to
    ``height`` (0: no end) and out to ``reach`` (0: no end). ``gusts`` is the share of the speed that comes and goes, in
    swirls of ``gust_size`` metres. ``grip`` is how hard the air takes hold (1: real drag); ``stir`` [1/s] carries water
    and sand along bodily, as no real air could (a whirlpool).

    *Magnet*: a bar of ``radius`` and ``height`` magnetised to ``strength`` tesla (a neodymium magnet: 1.2). It pulls
    iron and steel bodies, and what ``pulls`` names (comma separated) as if made of iron; ``boost`` multiplies the pull,
    ``repel`` turns it round.

    *Push*: an acceleration of ``push`` [m/s^2] away from what it ``acts_from``: a point, its axis (line), the plane square
    to it, or along the axis everywhere (direction); below 0 it draws in. *Turbulence*: air of swirls alone, ``speed`` their
    root mean square. *Drag*: slows by ``damping`` [1/s] and ``drag`` [1/m, times the speed]; a push, spring or magnet can
    have both as well. *Spring*: ``stiffness`` [1/s^2] back to ``rest`` metres from what it acts from. *Bend*: turns the path
    of what moves round its axis at ``bend`` radians a second, as a magnetic field turns charges.

    Every force can fall off: over a ``zone`` "sphere" (with distance), "tube" (along the axis, and ``across_*`` from it) or
    "cone" (along the axis, and with the angle to it in degrees). Up to ``near`` it is whole, then it goes down as
    1 / (1 + metres past near) ^ ``falloff``, and it ends at ``far`` (0: nowhere); ``side`` keeps it to one side of its foot.

    ``weights`` says how strongly it acts on objects by name ("flag 0.5, crate 0, * 2"; ``*`` is all others; below 0 turns it
    round); ``moves`` and ``turns`` whether solid bodies are pushed along and spun.

    The switches say which simulations feel it. ``anim`` holds keyframes of its numbers by channel (the node's own),
    played while the simulation runs."""

    name: str
    type: str = "wind"
    on: bool = True
    position: Vec3 = (0.0, 0.0, 0.0)
    rotation: Vec3 = (0.0, 0.0, 0.0)
    attach_to: str = ""
    shape: str = "everywhere"
    speed: float = 5.0
    radius: float = 0.5
    reach: float = 0.0
    spread: float = 7.0
    height: float = 0.0
    inflow: float = 0.0
    lift: float = 0.0
    gusts: float = 0.0
    gust_size: float = 1.0
    grip: float = 1.0
    stir: float = 0.0
    strength: float = 1.2
    boost: float = 1.0
    repel: bool = False
    pulls: str = ""
    push: float = 10.0
    acts_from: str = "point"
    stiffness: float = 20.0
    rest: float = 0.0
    damping: float = 0.0
    drag: float = 0.0
    bend: float = 5.0
    zone: str = "sphere"
    side: str = "both"
    falloff: float = 0.0
    near: float = 0.0
    far: float = 0.0
    across_falloff: float = 0.0
    across_near: float = 0.0
    across_far: float = 0.0
    churn: float = 0.0
    world_gusts: bool = False
    slip: float = 0.0
    weights: str = ""
    moves: bool = True
    turns: bool = True
    seed: int = 0
    solids: bool = True
    cloth: bool = True
    hair: bool = True
    sand: bool = True
    water: bool = True
    smoke: bool = True
    particles: bool = True
    anim: dict = field(default_factory=dict)
    solver: str = "force"


@dataclass
class MetalSheet:
    """A thin metal plate that dents, folds and tears out of its welds (hull plating; docs/DESTRUCTION.md, D4).

    A flat ``size`` (width, height) plate in its own x-y plane, placed by ``position`` and ``rotation``
    (degrees, XYZ). ``welded`` says which of its edges are welded into a frame: "all", "none", or any of
    "left", "right", "top", "bottom" (its -x, +x, +y and -y edges), comma separated; a welded edge is clamped
    (it holds rotation too) and lets go at ``weld_strength`` N per metre of seam (0 never)."""

    name: str
    position: Vec3 = (0.0, 0.0, 1.0)
    size: tuple[float, float] = (1.0, 1.0)
    rotation: Vec3 = (0.0, 0.0, 0.0)
    thickness: float = 0.002  # m
    material: str = "sheet_steel"  # sheet_steel, aluminium, titanium
    resolution: float = 0.05  # m, triangle size
    welded: str = "all"
    weld_strength: float = 0.0  # N/m
    velocity: Vec3 = (0.0, 0.0, 0.0)
    solver: str = "metal"
    sound_material: str = "auto"
    # shape "mesh": a modeled mid-surface (``points`` and ``triangles`` in its own coordinates, any shape, not
    # only flat; Field to Physical makes these from thin metal parts), with ``weld_points`` the vertex ids held
    # in place (``welded`` and ``size`` are for plates only)
    shape: str = "plate"
    points: tuple[Vec3, ...] = ()
    triangles: tuple[tuple[int, int, int], ...] = ()
    weld_points: tuple[int, ...] = ()
    # tearing (destruction/tear.py): times the material's stretch at which the sheet itself rips; 0: it only dents.
    # Triangles split down to tear_size where it is about to (m; 0: a quarter of the resolution)
    tear: float = 0.0
    tear_size: float = 0.0


@dataclass
class Joint:
    """How two parts are held together, and how hard they are to pull apart (docs/DESTRUCTION.md, D2).

    ``a`` and ``b`` name rigid boxes or breakables ("world" holds a part in place). A breakable is joined
    through the pieces nearest the joint; "wall/12" names one piece. ``kind``: weld (a seam that tears at
    ``force_per_metre``), bolt, nail (``fasteners`` points that pop one by one at ``break_force`` each), glue
    (bonded faces, ``break_force`` in all), fixed, hinge (turns about ``axis``), ball, slider (moves along
    ``axis``), piston (a slider that may also turn), spring (``stiffness`` N/m, ``damping`` N s/m). ``point`` is where it sits (world); unset, where the parts meet.
    Strength 0 never breaks.

    With ``limited``, a hinge turns only from ``lower`` to ``upper`` degrees and a slider or piston goes that many metres,
    as ``a`` moves seen from ``b`` (0 where it starts). A motor (``motor_force`` above 0: N, or N m for a hinge) drives it at
    ``motor_speed`` (m/s or deg/s) no harder than that; at speed 0 it is a brake."""

    name: str
    a: str
    b: str = "world"
    kind: str = "weld"
    point: Vec3 | None = None
    axis: Vec3 = (0.0, 0.0, 1.0)
    break_force: float = 0.0  # N (per fastener for bolts and nails)
    break_torque: float = 0.0  # N m
    force_per_metre: float = 0.0  # N/m of weld seam
    fasteners: int = 0  # bolts or nails; 0 = from spacing, else 4
    spacing: float = 0.0  # m between fasteners or weld bonds; 0 = automatic
    stiffness: float = 0.0  # N/m (springs; 0 = rigid for the others)
    enabled: bool = True  # off: as if it were not there
    pass_through: bool = False  # the parts it joins go through each other while it holds
    limited: bool = False
    lower: float = 0.0  # deg or m
    upper: float = 0.0
    motor_speed: float = 0.0  # deg/s or m/s
    motor_force: float = 0.0  # N m or N; 0: no motor
    damping: float = 0.0  # N s/m, springs


@dataclass
class Scene:
    settings: Settings = field(default_factory=Settings)
    tank: Tank | None = None
    rigid_boxes: list[RigidBox] = field(default_factory=list)
    breakables: list[Breakable] = field(default_factory=list)
    metal_sheets: list[MetalSheet] = field(default_factory=list)
    fluids: list[FluidBlock] = field(default_factory=list)
    garments: list[Garment] = field(default_factory=list)
    straps: list[Strap] = field(default_factory=list)
    hardware: list[Hardware] = field(default_factory=list)
    animated_boxes: list[AnimatedBox] = field(default_factory=list)
    mesh_colliders: list[MeshCollider] = field(default_factory=list)
    field_colliders: list[FieldCollider] = field(default_factory=list)
    snaps: list[Snap] = field(default_factory=list)
    gas_domains: list[GasDomain] = field(default_factory=list)
    gas_sources: list[GasSource] = field(default_factory=list)
    mpm_domains: list[MpmDomain] = field(default_factory=list)
    mpm_bodies: list[MpmBody] = field(default_factory=list)
    liquid_bodies: list[LiquidBody] = field(default_factory=list)
    weathers: list[Weather] = field(default_factory=list)
    forces: list[ForceObject] = field(default_factory=list)  # wind, vortex, magnet (docs/FORCES.md)
    characters: list[Character] = field(default_factory=list)
    hair: list[HairObject] = field(default_factory=list)
    attachments: list[Attachment] = field(default_factory=list)
    joints: list[Joint] = field(default_factory=list)
    # Coupling rules: {"source": solver, "target": solver, "mode": "one_way" | "lagged" | "strong"}
    coupling: list[dict[str, str]] = field(default_factory=list)
    # Which sims act on each other (docs/COUPLING_SIMS.md): {"off": [pair], "handovers": fewest a frame, 0 automatic}.
    # None: every pair, automatic. A Sim Scene node writes it.
    sim_scene: dict | None = None
    # Timeline markers for shot notes: {"frame": int, "name": str, "note": str}, sorted by frame
    markers: list[dict[str, Any]] = field(default_factory=list)
    # Sounds on the timeline (format 41, audio/strips.py): {"id", "file", "start", ...}
    sounds: list[dict[str, Any]] = field(default_factory=list)
    # Saved views (core/view_commands.py): {"name", "target" [m], "distance" [m], "yaw", "pitch", "fov" (radians)}
    views: list[dict[str, Any]] = field(default_factory=list)
    # Node editor layout: node id -> [x, y]. View-only; it never changes the simulation.
    node_layout: dict[str, list[float]] = field(default_factory=dict)
    # Brick objects (docs/BRICK_EDITS.md): {"name", "store": "sha256:<hex>"}; the stores are saved next to the
    # scene file by content hash (unified/genstore.py), never inline.
    bricks: list[dict[str, str]] = field(default_factory=list)
    # Final render settings (format 12)
    render: RenderSettings = field(default_factory=RenderSettings)
    # Lighting (format 19, docs/plans/lighting.md): an orrunfx.look.Look as a dict (lights, world, backdrop, floor,
    # exposure, the preset it came from) in world metres. None: the viewport studio (look.studio_look), as before.
    lighting: dict | None = None
    # Matched points between two body files (format 22, docs/plans/match-points.md): {"name", "list", "a", "b",
    # "points"}. The files are named by path and content hash, never copied in.
    matches: list[dict] = field(default_factory=list)
    # Composition arcs (format 13, docs/COMPOSITION.md): {"sublayers": [path], "references": [{name, asset, payload,
    # loaded, translate, scale}], "flat": true}, paths absolute while the app holds the scene. The objects, graph
    # and bricks above are the composed (flat) result; saving writes only this scene's own opinions.
    compose: dict | None = None
    # The procedural node graph this scene is cooked from (see core/nodegraph.py), as plain data.
    # When present it is the source of truth: tank, objects and coupling above are its cooked result.
    graph: dict[str, Any] | None = None
    # The scene's own animation store (format 21, docs/plans/rig-foundation.md): animation layers over any owner's
    # channels and channels of owners that keep none themselves, frames at settings.fps. None: nothing (older files).
    # Every owner's channels are read together through orrunfx.scene.anim_store.scene_store.
    anim: dict[str, Any] | None = None
    # Sewn outfits worn by people (format 53, cloth/worn.py): who wears which pieces, the spec they were cut from, and
    # the draped shapes a shot starts with.
    outfits: list[dict] = field(default_factory=list)
    # The user's own body guides (format 53, cloth/arrange.py): {"name", "character", "start", "end" (joints), "radius",
    # "depth", "points"}, a cylinder between two joints that panels are put on, beside the ones every body has.
    body_guides: list[dict] = field(default_factory=list)

    # -- object access ----------------------------------------------------
    def _lists(self) -> dict[type, list]:
        return {
            RigidBox: self.rigid_boxes,
            Breakable: self.breakables,
            MetalSheet: self.metal_sheets,
            FluidBlock: self.fluids,
            Garment: self.garments,
            Strap: self.straps,
            Hardware: self.hardware,
            AnimatedBox: self.animated_boxes,
            MeshCollider: self.mesh_colliders,
            FieldCollider: self.field_colliders,
            Snap: self.snaps,
            GasDomain: self.gas_domains,
            GasSource: self.gas_sources,
            MpmDomain: self.mpm_domains,
            MpmBody: self.mpm_bodies,
            LiquidBody: self.liquid_bodies,
            Weather: self.weathers,
            ForceObject: self.forces,
            Character: self.characters,
            HairObject: self.hair,
        }

    def objects(self) -> list:
        return [o for lst in self._lists().values() for o in lst]

    def object_names(self) -> list[str]:
        return [o.name for o in self.objects()]

    def find(self, name: str):
        for obj in self.objects():
            if obj.name == name:
                return obj
        raise KeyError(f"no object named {name!r}")

    def add(self, obj) -> None:
        if obj.name in self.object_names():
            raise ValueError(f"object {obj.name!r} already exists")
        try:
            self._lists()[type(obj)].append(obj)
        except KeyError:
            raise TypeError(type(obj)) from None

    def remove(self, name: str) -> None:
        obj = self.find(name)
        self._lists()[type(obj)].remove(obj)
        self.attachments = [a for a in self.attachments if name not in (a.object, a.target)]
        self.snaps = [sn for sn in self.snaps if name not in (sn.a, sn.b)]  # a snap goes with either half
        self.joints = [j for j in self.joints if name not in (j.a.split("/")[0], j.b.split("/")[0])]
        self.body_guides = [x for x in self.body_guides if x.get("character") != name]
        if self.outfits:
            from ..cloth.worn import tidy

            tidy(self)

    def colliders(self) -> list:
        """Objects other solvers see as colliders, in a fixed order: rigid boxes, then animated boxes."""
        return [*self.rigid_boxes, *self.animated_boxes]

    def ground_height(self) -> float:
        """Where the ground lies when there is no tank [m]: 0, but in open sea its bed (far down when that is deep)."""
        if self.settings.open_water:
            river = [b.ground for b in self.liquid_bodies if b.flow in RIVER_FLOWS]
            if river and not any(river):  # (one part with ground holds the river, as it does its water)
                return -NO_BED
            for b in self.liquid_bodies:
                if b.ocean_wind > 0:
                    return float(b.hi[2]) - (float(b.ocean_depth) if b.ocean_depth > 0 else NO_BED)
        return 0.0

    # -- serialization ----------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        # Never changes self (the UI thread may be drawing it). The graph is plain JSON data: the C
        # encoder copies a 10k-node graph many times faster than walking it in Python.
        return {f.name: (json.loads(json.dumps(self.graph)) if self.graph is not None else None)
                if f.name == "graph" else _plain(getattr(self, f.name)) for f in fields(self)}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Scene:
        def t(v):
            return tuple(v) if isinstance(v, list) else v

        def fix(d):
            return {k: t(v) for k, v in d.items()}

        return cls(
            settings=Settings(**fix(data.get("settings", {}))),
            tank=Tank(**fix(data["tank"])) if data.get("tank") else None,
            rigid_boxes=[RigidBox(**fix(b)) for b in data.get("rigid_boxes", [])],
            breakables=[breakable_from_dict(b) for b in data.get("breakables", [])],
            metal_sheets=[MetalSheet(**{k: _tup(v) for k, v in x.items()}) for x in data.get("metal_sheets", [])],
            fluids=[FluidBlock(**fix(f)) for f in data.get("fluids", [])],
            garments=[garment_from_dict(g) for g in data.get("garments", [])],
            straps=[
                Strap(**{**fix(x), **{k: tuple(tuple(q) for q in x.get(k, ())) for k in ("path", "holes")}})  # ty: ignore[invalid-argument-type]
                for x in data.get("straps", [])
            ],
            hardware=[hardware_from_dict(x) for x in data.get("hardware", [])],
            animated_boxes=[animated_box_from_dict(x) for x in data.get("animated_boxes", [])],
            mesh_colliders=[mesh_collider_from_dict(x) for x in data.get("mesh_colliders", [])],
            field_colliders=[field_collider_from_dict(x) for x in data.get("field_colliders", [])],
            snaps=[Snap(**x) for x in data.get("snaps", [])],
            joints=[joint_from_dict(x) for x in data.get("joints", [])],
            gas_domains=[GasDomain(**fix(x)) for x in data.get("gas_domains", [])],
            gas_sources=[GasSource(**fix(x)) for x in data.get("gas_sources", [])],
            mpm_domains=[MpmDomain(**fix(x)) for x in data.get("mpm_domains", [])],
            mpm_bodies=[MpmBody(**fix(x)) for x in data.get("mpm_bodies", [])],
            liquid_bodies=[LiquidBody(**fix(x)) for x in data.get("liquid_bodies", [])],
            weathers=[Weather(**fix(x)) for x in data.get("weathers", [])],
            forces=[ForceObject(**fix(x)) for x in data.get("forces", [])],
            characters=[character_from_dict(x) for x in data.get("characters", [])],
            hair=[HairObject(**fix(x)) for x in data.get("hair", [])],
            attachments=[attachment_from_dict(x) for x in data.get("attachments", [])],
            coupling=list(data.get("coupling", [])),
            sim_scene=dict(data["sim_scene"]) if data.get("sim_scene") else None,
            markers=[dict(m) for m in data.get("markers", [])],
            sounds=[dict(x) for x in data.get("sounds") or []],
            views=[dict(v) if isinstance(v, dict) else v for v in data.get("views", [])],
            node_layout={k: list(v) for k, v in data.get("node_layout", {}).items()},
            bricks=[dict(b) if isinstance(b, dict) else b for b in data.get("bricks", [])],
            render=render_settings_from_dict(data.get("render") or {}),
            matches=json.loads(json.dumps(data["matches"])) if data.get("matches") else [],
            lighting=json.loads(json.dumps(data["lighting"])) if data.get("lighting") else None,
            compose=json.loads(json.dumps(data["compose"])) if data.get("compose") else None,
            graph=json.loads(json.dumps(data["graph"])) if data.get("graph") else None,
            anim=_anim_store(data.get("anim")),
            outfits=json.loads(json.dumps(data["outfits"])) if data.get("outfits") else [],
            body_guides=[dict(x) for x in data.get("body_guides", [])],
        )

    def save(self, path: str | Path) -> None:
        """Write the scene as JSON, atomically: a crash or kill mid-save leaves the previous file intact.
        The file starts with its format version (scene/fileformat.py), so later builds can migrate it."""
        from .. import __version__
        from . import fileformat

        data = self.to_dict()
        from ..anim import character as AC

        for c in data.get("characters", []):  # format 21: channels (frames) are the animation; keys are their view
            # (kept in the file only when the channels can't say them all, e.g. a rest key with no joints)
            if c.get("channels") and AC.same_view(c.get("keys"), c.get("muscles"), c["channels"], c.get("fps", 24.0)):
                c.pop("keys", None)
                c.pop("muscles", None)
        text = json.dumps({"format": fileformat.header(__version__), **data}, indent=2,
                          ensure_ascii=False, allow_nan=False)
        atomic_write_text(Path(path), text)

    @classmethod
    def load(cls, path: str | Path) -> Scene:
        from . import fileformat

        data, _ = fileformat.migrate(json.loads(Path(path).read_text(encoding="utf-8")))
        return cls.from_dict(data)


def _anim_store(d) -> dict | None:
    if not d:
        return None
    from ..anim.store import check

    return check(json.loads(json.dumps(d)))


_FIELDS: dict[type, tuple[str, ...]] = {}


def render_settings_from_dict(d: dict) -> RenderSettings:
    d = dict(d)
    cam = d.get("camera")
    if isinstance(cam, dict):
        d["camera"] = {k: (list(v) if isinstance(v, (list, tuple)) else v) for k, v in cam.items()}
    return RenderSettings(**d)


def _plain(v):
    """dataclasses.asdict, several times faster: tuples of numbers are immutable and shared, not copied."""
    t = type(v)
    if t in (int, float, str, bool, type(None)):
        return v
    if t is tuple:
        for x in v:
            if type(x) not in (int, float):
                return tuple(_plain(x) for x in v)
        return v
    if t is list:
        return [_plain(x) for x in v]
    if t is dict:
        return {k: _plain(x) for k, x in v.items()}
    names = _FIELDS.get(t)
    if names is None:
        if not is_dataclass(v):
            return v
        names = _FIELDS[t] = tuple(f.name for f in fields(v))
    return {n: _plain(getattr(v, n)) for n in names}


def retry_sharing(fn, *args, attempts: int = 40, wait: float = 0.025):
    """Call ``fn``, retrying for about a second on PermissionError.

    On Windows a file that another process (a virus scanner, the search indexer, a reader or a
    process that is just exiting) still has open cannot be opened, replaced or deleted for a moment.
    Elsewhere PermissionError is real, so it is raised at once."""
    for i in range(attempts):
        try:
            return fn(*args)
        except PermissionError:
            if os.name != "nt" or i == attempts - 1:
                raise
            time.sleep(wait)


def atomic_savez(path, arrays: dict, compressed: bool = False, private: bool = False) -> Path:
    """``np.savez`` (or ``savez_compressed``) that never leaves a half-written file: written next to ``path``,
    flushed to disk, then renamed over it (review 2026-12-13, PRI-8). Like numpy, adds ``.npz`` when missing.
    ``arrays`` maps names to arrays, as numpy's keywords (a dict, so no array name can collide with an option).
    A file object is written to directly. ``private``: as in :func:`atomic_write_text`."""
    import numpy as np

    save = np.savez_compressed if compressed else np.savez
    if not isinstance(path, str | os.PathLike):
        save(path, **arrays)
        return path
    p = Path(path)
    if p.suffix != ".npz":
        p = p.with_name(p.name + ".npz")
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{p.name}.", suffix=".tmp", dir=p.parent)
    try:
        with os.fdopen(fd, "wb") as f:
            save(f, **arrays)
            f.flush()
            os.fsync(f.fileno())
        _publish(tmp, p, private)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    return p


def _umask() -> int:
    if not hasattr(os, "umask"):
        return 0o022
    um = os.umask(0o022)
    os.umask(um)
    return um


_UMASK = _umask()  # read once at import: os.umask can only be read by setting it, which races other threads


def _publish(tmp: str, path: Path, private: bool) -> None:
    """Give the finished temporary file the mode a plain ``open(path, "w")`` would (mkstemp makes it user-only),
    unless ``private``, then rename it over ``path``."""
    if not private:
        os.chmod(tmp, 0o666 & ~_UMASK)
    retry_sharing(os.replace, tmp, path)


def atomic_write_text(path: Path, text: str, private: bool = False) -> None:
    """Write to a temporary file next to ``path``, flush it to disk, then rename it over ``path``.
    ``private`` keeps the file readable by its owner only (settings that hold tokens); otherwise it gets the
    usual mode for a new file, so exports and saved scenes stay readable by other tools and users."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        _publish(tmp, path, private)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _tup(v):
    return tuple(v) if isinstance(v, list) else v


def seam_from_dict(d: dict) -> Seam:
    s = Seam(**d)
    if s.open is not None:
        s.open = [tuple(float(x) for x in r) for r in s.open]
    return s


def attachment_from_dict(d: dict) -> Attachment:
    a = Attachment(**{k: _tup(v) for k, v in d.items() if k != "path"})
    if d.get("path") is not None:
        a.path = [tuple(float(c) for c in key) for key in d["path"]]
    return a


def panel_from_dict(d: dict) -> Panel:
    d = dict(d)
    d["outline"] = [tuple(p) for p in d["outline"]]
    lists = ("outline", "rings", "spine", "path", "holes", "curves", "folds", "darts", "inner_darts", "notches")
    for k in lists[1:]:
        if d.get(k) is not None:
            d[k] = [tuple(r) for r in d[k]]
    if d.get("grade") is not None:
        d["grade"] = {k: [tuple(q) for q in v] for k, v in d["grade"].items()}
    return Panel(**{k: (v if k in lists or k == "grade" else _tup(v)) for k, v in d.items()})


def fastener_from_dict(d: dict) -> Fastener:
    d = dict(d)
    for k in ("color", "to"):
        if d.get(k) is not None:
            d[k] = tuple(d[k])
    return Fastener(**d)


def garment_from_dict(d: dict) -> Garment:
    d = dict(d)
    d["panels"] = [p if isinstance(p, Panel) else panel_from_dict(p) for p in d.get("panels", [])]
    d["seams"] = [s if isinstance(s, Seam) else seam_from_dict(s) for s in d.get("seams", [])]
    d["tacks"] = [t if isinstance(t, Tack) else Tack(**t) for t in d.get("tacks", [])]
    d["fasteners"] = [f if isinstance(f, Fastener) else fastener_from_dict(f) for f in d.get("fasteners", [])]
    d["frays"] = [f if isinstance(f, Fray) else Fray(**f) for f in d.get("frays", [])]
    return Garment(**d)


def animated_box_from_dict(d: dict) -> AnimatedBox:
    d = {k: _tup(v) for k, v in d.items()}
    d["keys"] = [k if isinstance(k, Keyframe) else Keyframe(**{a: _tup(b) for a, b in k.items()}) for k in d.get("keys", [])]
    return AnimatedBox(**d)


def field_collider_from_dict(d: dict) -> FieldCollider:
    d = {k: _tup(v) for k, v in d.items()}
    d["keys"] = [k if isinstance(k, Keyframe) else Keyframe(**{a: _tup(b) for a, b in k.items()}) for k in d.get("keys", [])]
    return FieldCollider(**d)


def hardware_from_dict(d: dict) -> Hardware:
    d = {k: _tup(v) for k, v in d.items()}
    if "points" in d:
        d["points"] = tuple(tuple(float(c) for c in p) for p in d["points"])
    if "triangles" in d:
        d["triangles"] = tuple(tuple(int(i) for i in t) for t in d["triangles"])
    d["keys"] = [k if isinstance(k, Keyframe) else Keyframe(**{a: _tup(b) for a, b in k.items()}) for k in d.get("keys", [])]
    return Hardware(**d)


def breakable_from_dict(d: dict[str, Any]) -> Breakable:
    d = {k: _tup(v) for k, v in d.items()}
    d["points"] = tuple(tuple(float(c) for c in p) for p in d.get("points", ()))
    d["triangles"] = tuple(tuple(int(i) for i in t) for t in d.get("triangles", ()))
    return Breakable(**d)


def joint_from_dict(d: dict[str, Any]) -> Joint:
    return Joint(**{k: _tup(v) for k, v in d.items()})


def mesh_collider_from_dict(d: dict[str, Any]) -> MeshCollider:
    d = dict(d)
    d["points"] = tuple(tuple(float(c) for c in p) for p in d.get("points", ()))
    d["triangles"] = tuple(tuple(int(i) for i in t) for t in d.get("triangles", ()))
    if "position" in d:
        d["position"] = tuple(d["position"])
    return MeshCollider(**d)


def character_from_dict(d: dict[str, Any]) -> Character:
    d = dict(d)
    if "position" in d:
        d["position"] = tuple(d["position"])
    keys = []
    for k in d.get("keys", []):
        if not isinstance(k, PoseKey):
            k = dict(k)
            k["pose"] = {j: tuple(v) for j, v in dict(k.get("pose", {})).items()}
            if k.get("root") is not None:
                root = tuple(float(x) for x in k["root"])
                if len(root) != 4:
                    raise ValueError(f"a key's root is [x, y, z, yaw degrees], got {k['root']!r}")
                k["root"] = root
            k = PoseKey(**k)
        keys.append(k)
    d["keys"] = keys
    d["flesh"] = dict(d.get("flesh", {}))
    if d.get("blend", "limits") not in POSE_BLENDS:
        raise ValueError(f"character blend must be one of {POSE_BLENDS}, got {d['blend']!r}")
    if d.get("activation", "keys") not in ACTIVATION_SOURCES:
        raise ValueError(f"character activation must be one of {ACTIVATION_SOURCES}, got {d['activation']!r}")
    if "muscles" in d:
        from ..core.animation import check_keys

        d["muscles"] = {str(m): check_keys(k) for m, k in dict(d["muscles"]).items()}
    if "channels" in d:
        from ..anim.curve import check_channel

        d["channels"] = {str(p): check_channel(c) for p, c in dict(d["channels"]).items()}
    from ..anim import layers as AL

    d["layers"] = AL.check(d.get("layers") or [])
    d["contacts"] = AL.check_spans(d.get("contacts") or [], contact=True)
    d["live"] = AL.check_spans(d.get("live") or [])
    if "fps" in d:
        d["fps"] = float(d["fps"])
        if not (0 < d["fps"] < 1e6):
            raise ValueError(f"character fps must be > 0, got {d['fps']!r}")
    return Character(**d)
