# SPDX-License-Identifier: GPL-3.0-or-later
"""Final renders with Orrastra Render: a scene as the viewport shows it, read into an ``orrunrender`` Scene.

:class:`Shot` is one frame of what there is to render, as plain data (no Qt): the Orrastra scene, a ``Snapshot`` of
the frame (``core/snapshot.py``: rigid transforms, cloth, characters, sheets, fluid points, MPM surfaces, hair), the
Look, the camera, what is hidden, the displayed fields and geometry, and the frame's baked smoke (a VDB). The Vulkan
viewport makes one from what it shows (Rendered and Render Image); ``shot_from_engine`` makes one headless from the
engine's own state (MCP ``render_final``, render pods).

:func:`build_scene` turns a Shot into an orrunrender Scene, each thing as what it is:

- fields (field nodes' brick stores, textured imports with their tiles) traced straight from their bricks;
- rigid boxes, broken pieces, metal sheets, cloth and character skin meshes (sim output) as triangle meshes, in the
  Look's physical materials (cloth fabrics, metals, concrete/glass/wood, skin with subsurface);
- liquid as its particles' surface (Zhu and Bridson, ``mpm/surface.py``) in water;
- sand, snow and mud as their surfaces' brick stores in their material's colour and roughness;
- smoke and fire as a volume (the baked VDB's density, temperature and flame, the Cycles pyro look);
- hair as strands (Huang near-field fibres), when the film renderer takes them;
- the Look's lamps and world (constant or the ground/horizon/zenith gradient) and its floor.

:func:`render_shot` renders a Shot in film mode to a multilayer EXR with Blender's pass names (the Combined image,
Depth, Normal, Albedo, light passes and Cryptomatte, ``orrunrender.slang.aov``) and a display PNG beside it.
"""

from __future__ import annotations

import copy
import math
import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np

FLOOR_REACH = 50.0  # the floor's half size, metres past the scene's middle (it reads as endless)
FLASH_CLAMP = 8.0  # times white: the most one path brings by a detour while lightning is alight
SKY_REACH = 400_000.0  # and under clouds, which go on to the horizon
BOX_MATERIAL = "plastic"
TANK_MATERIAL = "glass"
CHARACTER_MATERIAL = "skin"
WATER = "water"
DEEP_WATER = "deep_water"
NAME_LIMIT = 63  # Cryptomatte object names


@dataclass
class FieldItem:
    """A field to render: its brick store (``unified.bricks.BrickStore``), or ``parts`` (the textured imports it is
    drawn from: [(store, 4x4 local-to-world)]); ``colour`` sRGB for an untextured store, or a physical material."""

    name: str
    store: Any = None
    parts: list | None = None
    colour: tuple = (0.62, 0.60, 0.58)
    material: str | None = None
    roughness: float | None = None
    look: str = ""  # a look made of nodes (core/looks.py dump)
    land: bool = False  # terrain: the ground is there already
    matrix: Any = None  # (4, 4) where the store stands, for a field that moves as a whole (core/move_nodes.py)
    near: tuple | None = None  # its matrices a frame before and a frame after, for motion blur
    owner: str = ""  # of one part of an assembly: the node it belongs to, whose look it takes


@dataclass
class MeshItem:
    """Displayed geometry that is a triangle mesh (a mesh node's output): points (V, 3), triangles (T, 3)."""

    name: str
    points: np.ndarray
    triangles: np.ndarray
    material: str = "plastic"
    colour: tuple | None = None  # linear RGB in place of the material's base colour
    look: str = ""  # a look made of nodes (core/looks.py dump) and the attributes it reads, a row a point
    attrs: dict = field(default_factory=dict)
    values: dict = field(default_factory=dict)  # other values in place of the material's
    copies: np.ndarray | None = None  # drawn once for each of these (k, 3, 4) matrices
    copy_attrs: dict = field(default_factory=dict)  # attributes with a row a copy
    speed: np.ndarray | None = None  # m/s of each point (instances.VELOCITY), for motion blur
    copy_speed: np.ndarray | None = None  # and of each copy


@dataclass
class ShotCamera:
    """The camera: eye, target, up and the VERTICAL field of view (radians), as the viewport's orbit camera, and the settings
    of its lens that differ from a plain one's (camera/optics.py)."""

    eye: tuple
    target: tuple
    up: tuple = (0.0, 0.0, 1.0)
    fov: float = math.radians(40.0)
    lens: dict = field(default_factory=dict)
    size: tuple | None = None  # the camera's own picture size


@dataclass
class Shot:
    scene: Any
    snap: Any = None
    look: Any = None
    camera: ShotCamera | None = None
    cameras: dict = field(default_factory=dict)  # frame -> ShotCamera beside this one (motion blur of a moving camera)
    hidden: frozenset = frozenset()
    fields: list[FieldItem] = field(default_factory=list)
    meshes: list[MeshItem] = field(default_factory=list)
    gas_vdb: str | None = None  # the frame's baked smoke and fire
    gas_grids: dict | None = None  # or the same grids in memory (read_vdb's layout)
    # or the solver's gas as it is now (solvers.gas.GasDomainSolver.volume, also Snapshot.gas_volume)
    gas_volume: dict | None = None
    cloud_volume: dict | None = None  # simulated clouds, in the same layout (Snapshot.cloud_volume)
    falling: bool = True  # draw the rain and snow in the air
    ground: float | None = 0.0  # the floor's height (None: no floor even when the Look has one)
    frame: int = 0
    strands: list = field(default_factory=list)  # orrunrender Strands of displayed hair (a groom node)
    # what is displayed or wired into an Effect Output: [(name, core.geometry.Geometry)]. Drawn from here are its points,
    # curves, energy surfaces, black hole, portals and gas (render/effects.py); its surfaces are in ``meshes``
    effects: list = field(default_factory=list)
    flowing: bool = False  # what is made anew every frame carries its speed (motion blur)
    held: list = field(default_factory=list)  # geometries with copies as their nodes gave them, to know them again
    looks: dict = field(default_factory=dict)  # material name -> the look made of nodes that takes its place (Material Output)
    view: bool = False  # for the viewport's Rendered mode: what is hidden there is left out, not what renders hide
    tank: bool = True  # draw the tank's glass (the viewport's Show Tank)
    notes: list = field(default_factory=list)  # what could not be read, for the artist (build_scene hands them on)


# -- camera ---------------------------------------------------------------------------------------------------------
def render_camera(cam: ShotCamera, width: int, height: int, options: dict | None = None):
    """The renderer's camera (horizontal fov) for a shot's camera (vertical fov). ``width`` and ``height`` are the whole
    picture's; with a render region in ``options`` the camera is the region's part of it."""
    from orrunrender.scene import Camera

    from ..camera import optics
    from ..core import render_options as RO

    g = RO.full(options)
    aspect = width * g["pixel_aspect"] / max(1, height)
    hfov = 2.0 * math.atan(math.tan(0.5 * cam.fov) * aspect)
    out = Camera(position=tuple(map(float, cam.eye)), target=tuple(map(float, cam.target)),
                 up=tuple(map(float, cam.up)), fov_deg=math.degrees(hfov), width=int(width), height=int(height))
    lens = cam.lens or {}
    part = RO.region(type("R", (), {"options": g}), width, height)
    frame: dict[str, Any] = {"pixel_aspect": g["pixel_aspect"]} if g["pixel_aspect"] != 1.0 else {}
    if part is not None:
        frame["region"] = (part[0], part[1], int(width), int(height))
        out.width, out.height = part[2], part[3]
    if g["filter"] != "box" or g["filter_width"] != RO.DEFAULTS["filter_width"]:
        frame["filter"], frame["filter_width"] = g["filter"], g["filter_width"] if g["filter"] != "box" else 1.0
    if not lens.get("own_shutter"):
        if g["shutter_curve"]:
            frame["shutter_curve"] = optics.points(g["shutter_curve"])
        if g["rolling"] != "off":
            frame.update(rolling=g["rolling"], rolling_share=g["rolling_share"])
    if lens or frame:
        film = optics.film(lens, frame)
        out.film = None if film.plain() else film
    if lens.get("fstop", 0.0) > 0.0:
        out.fstop, out.focus_distance = float(lens["fstop"]), float(lens.get("focus", 0.0))
        out.lens_mm = optics.focal_of(lens, aspect)
    return out


def shutter_for(settings, cam: ShotCamera | None) -> tuple[float, float]:
    """(open time in frames, where it sits: -1 ends at the frame, 0 around it, 1 starts at it) for a camera."""
    from ..core import render_options as RO

    if not settings.motion_blur:
        return 0.0, 0.0
    lens, g = (cam.lens if cam is not None else {}) or {}, RO.full(settings.options)
    own = bool(lens.get("own_shutter"))
    at = lens.get("shutter_at", "centre") if own else g["shutter_at"]
    open_ = float(lens.get("shutter_angle", 180.0)) / 360.0 if own else float(settings.shutter)
    return open_ * g["time_old"] / g["time_new"], {"start": 1.0, "centre": 0.0, "end": -1.0}[at]


def eye_cameras(cam, lens: dict) -> dict:
    """{"left": Camera, "right": Camera} for a 3D pair round the renderer's camera ``cam``."""
    from ..camera.optics import PLAIN
    from orrunrender.lens import CameraFilm

    g = {**PLAIN, **lens}
    pos, right, _up, fwd = cam.basis()
    half, meet = 0.0005 * g["eye_distance"], g["converge"]
    out = {}
    for side, sign in (("left", -1.0), ("right", 1.0)):
        h = half * (sign + {"left": 1.0, "right": -1.0}.get(g["pivot"], 0.0))
        film = copy.copy(cam.film) if cam.film is not None else CameraFilm()
        eye = pos + h * right
        ahead = eye + fwd * max(float(np.linalg.norm(np.asarray(cam.target) - pos)), 1e-6)
        if g["spherical"] and film.kind not in ("perspective", "orthographic"):
            film.eye_offset, film.convergence = h, 0.0 if g["stereo"] == "parallel" else meet
            film.pole_merge = (g["pole_from"], g["pole_to"]) if g["pole_merge"] else None
            eye, ahead = pos, np.asarray(cam.target, float)
        elif g["stereo"] == "toe_in":
            ahead = pos + fwd * meet
        elif g["stereo"] == "off_axis":
            wide = 2.0 * meet * math.tan(math.radians(0.5 * cam.fov_deg)) if film.kind != "orthographic" else film.ortho_scale
            film.shift = (film.shift[0] - h / wide, film.shift[1])
        out[side] = replace(cam, position=tuple(map(float, eye)), target=tuple(map(float, ahead)), film=None if film.plain() else film,
                            focus_distance=cam.focus_distance or float(np.dot(np.asarray(cam.target) - pos, fwd)))
    return out


def frame_camera(lo, hi, aspect: float = 16 / 9, fov: float = math.radians(35.0)) -> ShotCamera:
    """A three-quarter view that frames the box lo..hi (headless renders without a camera)."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    c = 0.5 * (lo + hi)
    r = max(float(np.linalg.norm(hi - lo)) * 0.5, 0.05)
    vfov = fov if aspect >= 1 else 2 * math.atan(math.tan(fov / 2) / aspect)
    dist = r / math.sin(0.5 * min(vfov, 2 * math.atan(math.tan(vfov / 2) * aspect))) * 1.05
    d = np.array([0.62, -0.72, 0.42])
    d /= np.linalg.norm(d)
    return ShotCamera(tuple(c + d * dist), tuple(c), (0.0, 0.0, 1.0), vfov)


# -- bricks ---------------------------------------------------------------------------------------------------------
def tile_channels(store) -> dict:
    """The store's tile channels as the renderer's ``field_tiles.TileChannel`` (same codec, size and encoding)."""
    from orrunrender import field_tiles as FT

    return {k: FT.TileChannel(k, ch.codec, int(ch.r), ch.encoding, tuple(ch.default), width=int(ch.width),
                              scale=ch.scale, offset=ch.offset)
            for k, ch in store.tile_channels.items()}


def store_ground(store, bs):
    """The store's ground surface (its ``ground`` palette and the voxel channel of the same name) for the renderer's
    copy ``bs`` of it, or None."""
    from ..fields.ground import CHANNEL
    from ..look.ground import Ground, corner_weights

    pal = getattr(store, "ground", None)
    if pal is None or not store.levels or CHANNEL not in store.levels[0].voxels:
        return None
    lv = bs.levels[0]
    shift = np.rint((bs.origin - np.asarray(store.origin, np.float64)) / (8 * bs.cell)).astype(np.int64)
    rows = store.levels[0].find(lv.coord + shift)  # the renderer's own order of the same bricks
    q = np.asarray(store.levels[0].voxels[CHANNEL]).reshape(-1, 4, 4, 4, 8)[rows]
    return Ground(pal.layers, corner_weights(q, lv.coord.astype(np.int64), lv.find), pal.cell)


def brickset_from_store(store, tiles: bool = True):
    """A U1 BrickStore (``orrunfx.unified.bricks``) as the renderer's ``orrunrender.field.BrickSet``: the same
    arrays (levels' coords, distances, sharp-edge records and, with ``tiles``, level 0's surface tiles), no
    copies. The renderer shades from level 0's tiles only (coarse levels' hits read level 0's)."""
    from orrunrender import field as F

    # U1 grids keep headroom below the object (top0 bricks at the top level, ~1000 level-0 bricks): moved to start
    # at 0, as the renderer packs brick coords in 10 bits a side. The shift is whole top-level bricks, so every
    # level's parent relation (level l + 1 brick i over 2i, 2i + 1) holds.
    top_l = len(store.levels) - 1
    t0 = np.asarray(store.top0 if getattr(store, "dense_top", False) else (0, 0, 0), np.int64)
    levels = []
    for i, lv in enumerate(store.levels):
        if lv.sdf is None:
            continue
        kw: dict = {}
        if i == 0:
            ec, ep = getattr(lv, "edge_cell", None), getattr(lv, "edge_planes", None)
            if ec is not None and len(ec):
                kw = {"edge_cell": np.asarray(ec), "edge_planes": np.asarray(ep)}
            if tiles and store.tile_channels and lv.ntiles:
                kw.update(facing=lv.facing, tile_first=lv.tile_first,
                          tiles={k: lv.tiles[k] for k in store.tile_channels if k in lv.tiles})
        coord = np.asarray(lv.coord, np.int64) - t0 * (1 << (top_l - i))
        levels.append(F.BrickLevel(coord=coord.astype(np.int32), sdf=lv.sdf, **kw))
    origin = np.asarray(store.origin, np.float64) + t0 * (1 << top_l) * 8 * float(store.cell)
    top = ((0, 0, 0), tuple(int(v) for v in store.top)) if getattr(store, "dense_top", False) and any(store.top) \
        else None
    chans = tile_channels(store) if tiles and levels and levels[0].facing is not None else {}
    bs = F.BrickSet(cell=float(store.cell), origin=origin, levels=levels, band=float(store.band), top_box=top,
                    channels=chans)
    bs.ground = store_ground(store, bs) if tiles else None
    bs.source_folder = getattr(store, "folder", None)  # the neural bake (NtcBaker) bakes from this saved folder
    return bs


# -- the scene ------------------------------------------------------------------------------------------------------
class _Builder:
    def __init__(self, shot: Shot, width: int, height: int):
        from orrunrender.scene import Scene

        self.shot = shot
        self.sc = Scene()
        self.notes: list[str] = list(shot.notes)
        self.look_fog = False  # the Look brought fog of its own
        self.mats: dict[tuple, int] = {}
        self.shared: dict[tuple, int] = {}  # what a look needs to know -> the material that has it already
        self.asked = 0
        self.pieces = 0
        self.looks: dict[int, tuple] = {}  # material -> (its look, attribute sizes, on a field, the object's values)
        self.cards: set[int] = set()  # materials of see-through cards, whose holes only the look knows (look_scene.finish)
        self.owners: dict[int, str] = {}  # material with a look -> the object that has it (drawn lines go round each object)
        self.line_groups: dict = {}  # what drawn lines count as one thing -> its number
        self.sets: dict[tuple[int, bool], Any] = {}  # (id(store), tiles) -> BrickSet
        self.worn: list = []  # the skin stores characters wear, kept while this builds
        self.width, self.height = int(width), int(height)
        self.aspect = self.width / max(self.height, 1)
        self.lo = np.full(3, np.inf)
        self.hi = np.full(3, -np.inf)

    # materials
    def material(self, name: str, colour=None, roughness=None, opacity: float = 1.0, **extra) -> int:
        """The Look's physical material ``name`` (scene override, library, else neutral), its base colour (linear)
        and roughness replaced when given. Made once per (name, colour, roughness)."""
        from orrunrender.look import material_from_look

        key = (name, None if colour is None else tuple(np.round(colour, 5)),
               None if roughness is None else round(float(roughness), 5), float(opacity), tuple(sorted(extra.items())))
        if key in self.mats:
            return self.mats[key]
        look = self.shot.look
        m = look.material(name) if look is not None else None
        d = _as_dict(m) if m is not None else {}
        if colour is not None:
            d["base_color"] = tuple(map(float, colour))
        if roughness is not None:
            d["roughness"] = float(roughness)
        mat = material_from_look({**d, **extra, "name": name}, getattr(look, "working_space", "Rec709"))
        if opacity < 1.0:
            mat = replace(mat, opacity=float(opacity))
        self.sc.materials.append(mat)
        self.mats[key] = len(self.sc.materials) - 1
        return self.mats[key]

    def object_material(self, name: str, own: str = "plastic", colour=None, roughness=None) -> int | None:
        """The material of an object that was given a look (core/scene_objects.py), else None. ``own``: what it is made of
        where the look names no material, with its own ``colour`` (linear) and ``roughness``."""
        from ..core import scene_objects as SO

        lk = SO.look(getattr(self.shot.scene, "graph", None), name)
        if not lk:
            return None
        if "material" in lk:
            colour = roughness = None  # another material brings its own
        return self.material(lk.get("material", own), colour=_linear(lk["colour"]) if lk.get("colour") is not None else colour,
                             roughness=lk.get("roughness", roughness), **({"metallic": lk["metallic"]} if "metallic" in lk else {}))

    def look(self, text: str, name: str, lo, hi, sizes: dict | None = None, field: bool = False, matrix=None, like: int | None = None) -> int:
        """A material with a look made of nodes for the object ``name`` between ``lo`` and ``hi``; ``like``: the material it
        takes over from."""
        from dataclasses import replace

        from ..core import looks as L
        from .look_scene import object_values

        # things with the same look share its material, unless the look asks something that differs between them: every
        # material is compiled, and a forest has hundreds of shapes and a dozen looks
        given = object_values(name, np.asarray(lo, float), np.asarray(hi, float), self.asked, matrix, (0, 0, 0))
        self.asked += 1
        asks = {k: np.asarray(v).tolist() for k, v in given.items() if f'"{k}"' in text and k not in (sizes or {})}
        base = None if like is None else self.sc.materials[like]
        drawn = L.load(text)[0].lines  # drawn lines go round each object, so those keep a material each
        key = (name.split(".")[0] if drawn else "", text, repr(sorted((sizes or {}).items())), field, repr(asks), None if base is None else repr(base))
        if like is not None and key in self.shared:
            return self.shared[key]
        if like is None:
            i = self.sc.add_material(name=name)
        else:
            self.sc.materials.append(replace(self.sc.materials[like]))
            i = len(self.sc.materials) - 1
        colour = self.sc.materials[i].albedo if like is not None else (1.0, 1.0, 1.0)
        self.looks[i] = (text, dict(sizes or {}), field, object_values(name, np.asarray(lo, float), np.asarray(hi, float), self.asked - 1, matrix, colour))
        self.shared[key] = i
        return i

    def solids(self, n: int) -> int:
        """The first of ``n`` numbers for solid pieces that nothing else in the scene has (Mesh.parts)."""
        self.pieces += int(n)
        return self.pieces - int(n)

    def named(self, mat: int) -> str:
        """The look made of nodes that goes by this material's name, or ""."""
        return self.shot.looks.get(self.sc.materials[mat].name, "") if self.shot.looks else ""

    def _grow(self, pts) -> None:
        p = np.asarray(pts, np.float64).reshape(-1, 3)
        if len(p):
            self.lo = np.minimum(self.lo, p.min(0))
            self.hi = np.maximum(self.hi, p.max(0))

    def mesh(self, name: str, pts, tris, mat: int, look: str = "", attrs: dict | None = None, normals=None, copies=None, copy_attrs: dict | None = None,
             speed=None, copy_speed=None, parts=None) -> None:
        """``copies``: (k, 3, 4) matrices, the mesh drawn once for each while its triangles are kept once. ``parts``: which solid piece
        each point belongs to (:meth:`solids`)."""
        tris = np.asarray(tris, np.int64).reshape(-1, 3)
        if not len(tris) or copies is not None and not len(copies):
            return
        pts = np.asarray(pts, np.float64).reshape(-1, 3)
        seen = np.zeros(len(pts), bool)
        seen[tris] = True
        used = pts[seen]
        local = used
        if copies is not None:
            copies = np.asarray(copies, np.float64)
            lo, hi = used.min(0), used.max(0)
            # the box round each copy's box: where its middle goes, and its half sides through the matrix without its signs
            turn, mid = copies[:, :, :3], copies[:, :, :3] @ (0.5 * (lo + hi)) + copies[:, :, 3]
            half = np.abs(turn) @ (0.5 * (hi - lo))
            used = np.stack([(mid - half).min(0), (mid + half).max(0)])
        text = look or (self.named(mat) if mat not in self.looks else "")
        if text:
            attrs = attrs or {}
            if copies is None and self.fill(text, name, pts, tris):
                self._grow(used)
                return
            sizes = {k: 1 if np.ndim(v) == 1 else np.shape(v)[1] for k, v in {**attrs, **(copy_attrs or {})}.items()}
            mat = self.look(text, name, local.min(0), local.max(0), sizes, like=mat)
        me = self.sc.add_mesh(name[:NAME_LIMIT], pts, tris, mat, normals, copies, copy_attrs)
        me.attrs, me.parts = attrs or None, parts
        step = 0.0 if speed is None and copy_speed is None else 1.0 / max(float(self.shot.scene.settings.fps), 1e-6)
        if speed is not None:
            d = np.asarray(speed, np.float64).reshape(-1, 3) * step
            me.vertices_prev, me.vertices_next = pts - d, pts + d
        if copies is not None and copy_speed is not None:
            me.copy_move = np.asarray(copy_speed, np.float64).reshape(-1, 3) * step
        self._grow(used)

    def fill(self, text: str, name: str, pts, tris) -> bool:
        """Puts what a look's Filling node says inside a closed shape. True if the look is nothing else, so no surface shows."""
        from ..core import looks
        from .look_scene import fill_shape

        s, _more = looks.load(text)
        if s.volume is None:
            return False
        vol = fill_shape(text, name, pts, tris)
        if vol is None:
            self.notes.append(f"{name}: a filling needs a closed shape, and this one has open edges; it was left out")
        elif self.room():
            self.sc.add_volume(vol)
        return not s.lobes and s.emit is None and s.through is None and s.hole is None and not s.outs

    def room(self) -> bool:
        """Whether the scene can hold one more volume; if not, a note says that one is missing."""
        from orrunrender.scene import MAX_VOLUMES

        if len(self.sc.volumes) < MAX_VOLUMES:
            return True
        self.notes.append(f"at most {MAX_VOLUMES} volumes a scene: one was left out")
        return False

    def volume(self, vol: dict, grids: dict | None = None, look: str | None = None, ambient: float | None = None, nodes: str = "") -> None:
        """Gas (``solvers.gas.GasDomainSolver.volume``'s layout) as one more volume of the scene. ``nodes``: a look
        made of nodes whose filling it takes."""
        from orrunrender.volume import Grid, pyro_volume

        if not self.room():
            return
        grids = volume_grids(vol) if grids is None else grids
        v = pyro_volume(grids, float(vol.get("ambient", 293.15) if ambient is None else ambient), look=look or vol.get("look", "soot"),
                        fire=str(vol.get("fire", "flame")), drawn=vol)
        if grids.get("velocity") is not None and self.shot.flowing:
            v.velocity, v.velocity_scale = Grid.of(grids["velocity"]), _frame_way(self.shot.scene)
        g = vol.get("glow") or {}
        if float(g.get("strength", 0.0)) > 0.0:
            v.glow, v.glow_from = float(g["strength"]), str(g.get("source", "density"))
            v.glow_color, v.glow_color2 = tuple(g.get("colour", v.glow_color)), tuple(g.get("colour2", v.glow_color2))
            if vol.get("glow_grid") is not None:
                v.glow_grid = Grid(np.asarray(vol["tiles"], np.int64), np.asarray(vol["glow_grid"], np.float32),
                                   float(vol["voxel_size"]), tuple(vol["translation"]))
            if {"temperature": v.temperature_grid, "flame": v.flame, "glow": v.glow_grid}.get(v.glow_from, True) is None:
                self.notes.append(f"the gas has no {v.glow_from} to glow by: it glows by its smoke")
                v.glow_from = "density"
        if nodes:
            from .look_scene import fill, object_values

            t = np.asarray(v.density.tiles, float) * 8.0 * v.density.voxel_size + np.asarray(v.density.translation)
            lo, hi = (t.min(0), t.max(0) + 8.0 * v.density.voxel_size) if len(t) else (np.zeros(3), np.ones(3))
            extra = {k: vol[s] for k, s in (("glow", "glow_grid"), ("Cd", "colour_grid")) if vol.get(s) is not None}
            fill(v, nodes, v.temperature, extra, object_values("gas", lo, hi, 0))
        self.sc.add_volume(v)

    def field(self, name: str, store, mat: int, matrix=None, tiles: bool = False, look: str = "") -> None:
        key = (id(store), tiles)
        if key not in self.sets:
            self.sets[key] = brickset_from_store(store, tiles=tiles)
        bs = self.sets[key]
        inst = self.sc.add_field(name[:NAME_LIMIT], bs, material=mat, matrix=matrix)
        lv0 = bs.levels[0]
        side = bs.cell * 8
        lo = bs.origin + lv0.coord.min(0) * side
        hi = bs.origin + (lv0.coord.max(0) + 1) * side
        corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
        corners = corners @ inst.matrix[:, :3].T + inst.matrix[:, 3]
        self._grow(corners)
        text = look or self.named(mat)
        if text:
            inst.material = self.look(text, name, corners.min(0), corners.max(0), field=True, matrix=inst.matrix, like=mat)
            if '"volume":null' not in text:
                self.notes.append(f"{name}: a filling needs a mesh; put Field to Mesh before the Material Output")


def _as_dict(m) -> dict:
    from dataclasses import asdict, is_dataclass

    return dict(asdict(m)) if is_dataclass(m) else dict(m)


def _quat_matrix(q) -> np.ndarray:
    x, y, z, w = (float(v) for v in q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


_CUBE_V = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], np.float64)
_CUBE_T = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6],
                    [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]], np.int64)


def _tank(b: _Builder) -> None:
    """The tank (an open-top box every solver collides with) as thin glass panes, as the viewport outlines it."""
    t = getattr(b.shot.scene, "tank", None)
    if t is None or not b.shot.tank:
        return
    (x0, y0, z0), (x1, y1, z1) = (tuple(map(float, t.lo)), tuple(map(float, t.hi)))
    v = np.array([[x, y, z] for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)], np.float64)
    tris = np.array([[0, 4, 6], [0, 6, 2],  # floor (z0)
                     [0, 1, 5], [0, 5, 4], [2, 6, 7], [2, 7, 3],  # y0 and y1 walls
                     [0, 2, 3], [0, 3, 1], [4, 5, 7], [4, 7, 6]], np.int64)  # x0 and x1 walls
    b.mesh("tank", v, tris, b.material(TANK_MATERIAL, thin_walled=True))


def _first(mat: int | None, other) -> int:
    return other() if mat is None else mat


def _boxes(b: _Builder) -> None:
    sc, snap = b.shot.scene, b.shot.snap
    bodies = getattr(snap, "bodies", None)
    for i, box in enumerate(getattr(sc, "rigid_boxes", ())):
        if box.name in b.shot.hidden:
            continue
        xf = bodies[i] if bodies is not None and i < len(bodies) else np.array(box.start_pose())
        m = _quat_matrix(xf[3:]) * np.asarray(box.half_extents, float)
        b.mesh(box.name, _CUBE_V @ m.T + np.asarray(xf[:3], float), _CUBE_T, _first(b.object_material(box.name), lambda: b.material(BOX_MATERIAL)))


def _pieces(b: _Builder) -> None:
    sc, snap = b.shot.scene, b.shot.snap
    brk = [x for x in getattr(sc, "breakables", ()) if x.solver == "rigid"]
    if not brk:
        return
    from ..destruction import cuts
    from . import broken

    bodies = getattr(snap, "bodies", None)
    try:
        tree = cuts.tree_of(sc)
    except (ValueError, KeyError) as e:
        b.notes.append(f"broken things not drawn: pieces not made ({e})")
        return
    now = cuts.from_array(snap.cuts) if getattr(snap, "cuts", None) is not None else []
    for br, (_, whole, *_), mine in zip(brk, tree.solids, tree.alive(now), strict=True):  # (the tree may be from before an edit)
        if br.name not in b.shot.hidden:
            verts, tris, parts, own, base = [], [], [], [], 0
            solid = b.solids(len(mine))
            for k, (fr, p) in mine.items():
                r = broken.pieces(br, fr, whole)[p.index]
                xf = bodies[k] if bodies is not None and k < len(bodies) else np.array([*p.centre, 0, 0, 0, 1.0])
                v = r.vertices @ _quat_matrix(xf[3:]).T + np.asarray(xf[:3], float)
                verts.append(v)
                tris.append(r.faces + base)
                parts.append(r.part)
                own.append(np.full(len(v), solid + len(own)))
                base += len(v)
            if verts:
                broken.add(b, br, np.concatenate(verts), np.concatenate(tris), np.concatenate(parts), np.concatenate(own))
    broken.bars(b)
    broken.chunks(b, brk)
    cloud = broken.dust(b, brk)
    if cloud is not None:
        from orrunrender.volume import Grid, pyro_volume

        b.sc.add_volume(pyro_volume({"density": Grid(*cloud)}, 0.0, look="dust"))


def _sheets(b: _Builder) -> None:
    sheets = getattr(b.shot.snap, "sheets", None) or {}
    mats = {s.name: s.material for s in getattr(b.shot.scene, "metal_sheets", ())}
    vels = getattr(b.shot.snap, "sheet_v", None) or {}
    for name, (pts, tris) in sheets.items():
        if name in b.shot.hidden:
            continue
        mat = _first(b.object_material(name, mats.get(name, "sheet_steel")), lambda name=name: b.material(mats.get(name, "sheet_steel")))
        if name in vels:  # it can tear: drawn with its thickness, or a rip would have paper edges
            from .broken import torn_sheet

            torn_sheet(b, name, pts, tris, vels[name], mat)
        else:
            b.mesh(name, pts, tris, mat)


def _cloth(b: _Builder) -> None:
    from ..cloth.finish import slab
    from ..cloth.materials import sheet

    cloth = getattr(b.shot.snap, "cloth", None) or {}
    for name, c in cloth.items():
        if name in b.shot.hidden or c.get("of") in b.shot.hidden:
            continue
        tris = np.asarray(c["triangles"], np.int64)
        g = next((g for g in b.shot.scene.garments if g.name == name), None) if c.get("kind") == "garment" else None
        is_mail = g is not None and any(sheet(p.material).lock for p in g.panels)
        if g is not None and (g.solidify or g.subdivisions or g.render_stitches or is_mail or g.quilt or g.bindings or g.closures) and _finished_cloth(b, name, g, c):
            continue
        for panel, fabric, ids in c["panels"]:
            ids = np.asarray(ids, np.int64)
            if len(ids):
                own = (c.get("colours") or {}).get(panel)  # a ready outfit's, as picked (sRGB)
                own = None if own is None else _linear(own)
                rough = (c.get("rough") or {}).get(panel)
                mat = b.object_material(name, fabric or "cotton", colour=own, roughness=rough)
                label = f"{name}.{panel}" if panel else name
                pts, faces = c["points"], tris[ids]
                if c.get("kind") == "strap":
                    pts, faces = slab(pts, faces, sheet(fabric or "leather").thickness)
                if mat is None and c.get("finish") and str(fabric).startswith("armor_"):  # plate: its marks are a look's
                    from ..character import armor_look

                    b.mesh(label, c["points"], tris[ids], b.sc.add_material(name=label), look=armor_look.text(c["finish"]),
                           attrs=armor_look.attrs(c["rest"], c["normals"], own, float(rough or 0.0)), normals=c["normals"])
                    continue
                b.mesh(label, pts, faces, b.material(fabric or "cotton", colour=own, roughness=rough) if mat is None else mat,
                       attrs=None if c.get("normals") is None else {"N": np.asarray(c["normals"], np.float32)}, normals=c.get("normals"))
        for j, (fpts, ftris, frgb) in enumerate(c.get("fasteners", ())):  # buttons, zips: their own linear colour
            b.mesh(f"{name}.fastener{j}", fpts, ftris, b.material("plastic", colour=frgb))


def _woven(b: _Builder, label: str, pts, tris, uv, mat: int) -> None:
    """Cloth with its threads (cloth/fabric_look.py), in the colour and roughness of its material ``mat``; plain where that isn't woven or has
    a look of its own."""
    from ..cloth import fabric_look

    m = b.sc.materials[mat]
    if m.name not in fabric_look.WOVEN or mat in b.looks or b.named(mat) or m.bsdf is None:
        b.mesh(label, pts, tris, mat)
        return
    p, n = creased(pts, tris)
    b.mesh(label, p, np.arange(len(p)).reshape(-1, 3), b.sc.add_material(name=label), look=fabric_look.text(m.name),
           attrs=fabric_look.attrs(np.asarray(uv)[np.asarray(tris).ravel()], n, m.albedo, float(m.bsdf.roughness)), normals=n)


def _untorn(g, c: dict) -> np.ndarray | None:
    """A garment's own points. One that can tear brings as many again, kept for rips (ClothScene ``spare``); None once it has ripped."""
    x = np.asarray(c["points"], float)
    if g.tear <= 0:
        return x
    n = len(x) // 2
    return None if np.asarray(c["triangles"]).max(initial=0) >= n else x[:n]


def _finished_cloth(b: _Builder, name: str, g, c: dict) -> bool:
    """A garment smoothed, with its thickness, stitches and fasteners (cloth/finish.py)."""
    from ..cloth.finish import finished

    try:
        worn = next((r["pieces"] for r in getattr(b.shot.scene, "outfits", None) or [] if name in r["pieces"]), ())
        cloth = b.shot.snap.cloth
        over = [(q, x) for q in b.shot.scene.garments if q.name in worn and q.layer > g.layer and q.name in cloth and q.name not in b.shot.hidden
                if (x := _untorn(q, cloth[q.name])) is not None]
        x = _untorn(g, c)
        if x is None:
            return False  # ripped: its pattern no longer tells which points meet
        d = finished(g, x, over)
    except (ValueError, IndexError) as e:  # a frame made from another cut of the pattern
        b.notes.append(f"{name}: drawn as a plain sheet ({e})")
        return False
    for i, p in enumerate(g.panels):
        ids = np.flatnonzero(d.panel == i)
        if len(ids):
            own = b.object_material(name, p.material or "cotton")
            _woven(b, f"{name}.{p.name}", d.points, d.triangles[ids], d.uv, b.material(p.material or "cotton") if own is None else own)
    for j, (pts, tris, rgb) in enumerate(d.threads):
        b.mesh(f"{name}.thread{j}", pts, tris, b.material("cotton", colour=rgb))
    for j, (pts, tris, rgb, look) in enumerate(d.fasteners):
        b.mesh(f"{name}.fastener{j}", pts, tris, b.material(look) if look in ("brass", "steel", "copper") else b.material("plastic", colour=rgb))
    for nm, pts, tris, material in d.trims:
        b.mesh(f"{name}.{nm}", pts, tris, b.material(material))
    for nm, pts, tris, metal, at in d.rings:
        own = b.object_material(name, metal)
        b.mesh(f"{name}.{nm}", pts, tris, b.material(metal) if own is None else own, copies=at)
    return True


def _characters(b: _Builder) -> None:
    """Each character as its posed skin mesh in skin (biophysical subsurface). A character carrying brick stores
    (``entry["bricks"]``: rest stores and the shell that poses them) is drawn from them instead."""
    chars = getattr(b.shot.snap, "characters", None) or {}
    for name, c in chars.items():
        if name in b.shot.hidden:
            continue
        bricks = c.get("bricks")
        if bricks is not None:
            _character_bricks(b, name, bricks)
            continue
        if c.get("hair") is not None:
            from orrunrender.strands import Strands

            b.sc.add_strands(Strands(*c["hair"].curves(), basis="linear", name=name))
        if c.get("outfit_error"):
            b.notes.append(f"{name}: drawn without the outfit ({c['outfit_error']})")
        if c.get("armor_error"):
            b.notes.append(f"{name}: drawn without the armor ({c['armor_error']})")
        if c.get("hide_error"):
            b.notes.append(f"{name}: drawn without its stones ({c['hide_error']})")
        m, hide = c.get("mesh"), c.get("hide")
        if m and len(m["triangles"]):
            if hide is not None and hide.stones is not None:
                _stones(b, name, hide, m["points"], c.get("hidden"))
            if c.get("look") is not None and _character_look(b, name, c["look"], m["points"], c.get("hidden"), hide, c.get("face"), c.get("wrinkles")):
                continue
            if c.get("look_error"):
                b.notes.append(f"{name}: drawn without its own look ({c['look_error']})")
            if hide is not None and hide.marbled:  # a body without a skin of its own: the marble on its mesh
                mat = b.sc.add_material(name=f"{name}.marble")
                b.mesh(name, m["points"], m["triangles"], mat, look=hide.look_text(), attrs=hide.look_attrs(m["points"], m["triangles"]))
                _embers(b, name, hide, m["points"])
                continue
            b.mesh(name, m["points"], m["triangles"], b.material(CHARACTER_MATERIAL))
            if hide is not None:
                _embers(b, name, hide, m["points"])


def _embers(b: _Builder, name: str, hide, points, own=None) -> None:
    """Eyes that glow (``character.embers``), just over the eyeballs a body has, or its look draws (``own``: ``Worn.embers``)."""
    made = hide.embers(points, own)
    if hide.marble["ember"] > 0 and not made:
        b.notes.append(f"{name}: no glowing eyes, no eyeballs were found on this body")
    for j, (p, t, attrs) in enumerate(made):
        b.mesh(f"{name}.ember{j}", p, t, b.sc.add_material(name=f"{name}.ember"), look=hide.ember_look(), attrs=attrs)


def _stones(b: _Builder, name: str, hide, points, hidden=None) -> None:
    """A character's stones (``character.hide_make.Worn``): one resting field model, each stone of it carried as one piece."""
    from orrunrender.principled import Principled
    from orrunrender.shell import ShellMap

    store = hide.stones.field()
    shell = hide.stones.posed_shell(points, ShellMap, hide.stones.bare(hidden))
    if not len(shell.tets):
        return
    b.worn.append(store)
    if store.drawn is None:
        store.drawn = brickset_from_store(store, tiles=True)
    m = hide.stones.material()
    mat = b.sc.add_material(albedo=(0.5, 0.5, 0.5), name=f"{name}.stones", subsurface=m["subsurface"], subsurface_radius=m["radius"],
                            bsdf=Principled(**m["bsdf"]))
    b.sc.add_field(f"{name}.stones"[:NAME_LIMIT], store.drawn, material=mat, shell=shell)
    b._grow(shell.posed_shell)


def _character_bricks(b: _Builder, name: str, bricks: dict) -> None:
    """FR9: rest-pose stores posed by a shell map (``bricks["parts"]``: [(store, rest matrix)], ``bricks["shell"]``:
    an ``orrunrender.shell.ShellMap`` already posed to this frame, ``bricks["skin"]``: SkinParams or None)."""
    from orrunrender.skin import PRESETS

    skin = bricks.get("skin") or next(iter(PRESETS.values()))
    mat = b.sc.add_material(albedo=(0.8, 0.6, 0.5), skin=skin, name=f"{name}.skin")
    for j, (store, m) in enumerate(bricks["parts"]):
        key = (id(store), True)
        if key not in b.sets:
            b.sets[key] = brickset_from_store(store, tiles=True)
        b.sc.add_field(f"{name}.{j}"[:NAME_LIMIT], b.sets[key], material=mat, matrix=m, shell=bricks["shell"])
    b._grow(bricks["shell"].posed_shell)


def is_scan_skin(store) -> bool:
    """A store with fitted skin tiles (``character.scan_skin``)."""
    ch = getattr(store, "tile_channels", None) or {}
    return "skin_epi" in ch and "skin_derm" in ch


EYE = ("eye", "iris", "sclera")


def _eyes(b: _Builder, name: str, ball, cap, places) -> None:
    """Eyeballs with their irises (``ball``, the two stores of ``skin_eyes.ball``) and a clear cornea over each (``cap``), at
    ``places`` (3x4 to world)."""
    from orrunrender.principled import Principled

    wet = Principled(roughness=0.35, ior=1.376, coat_weight=0.6, coat_roughness=0.06, coat_ior=1.336)
    parts = []
    for st, what, bsdf in zip(ball, ("eye", "iris"), (wet, Principled(specular_ior_level=0.0)), strict=True):
        b.worn.append(st)
        if (id(st), True) not in b.sets:
            b.sets[(id(st), True)] = brickset_from_store(st, tiles=True)
        parts.append((what, b.sets[(id(st), True)], b.sc.add_material(albedo=(0.7, 0.65, 0.6), name=f"{name}.{what}", bsdf=bsdf)))
    clear = b.sc.add_material(albedo=(1.0, 1.0, 1.0), name=f"{name}.cornea", bsdf=Principled(
        roughness=0.0, ior=1.376, transmission_weight=1.0, thin_walled=True))
    P, T, N = cap
    for j, m in enumerate(places):
        for what, bricks, mat in parts:
            b.sc.add_field(f"{name}.{what}{j}"[:NAME_LIMIT], bricks, material=mat, matrix=m)
        b.mesh(f"{name}.cornea{j}", P @ m[:, :3].T + m[:, 3], T, clear, normals=N @ m[:, :3].T)


def _worn_skin(b: _Builder, name: str, look, points, hidden=None, hide=None) -> bool:
    """A creator character in its skin (``character.skin_look.SkinLook``): the baked rest store posed by a shell."""
    from orrunrender.principled import Principled
    from orrunrender.shell import ShellMap
    from orrunrender.skin import SkinParams

    try:
        store, shell = look.posed(points, ShellMap, hidden)
    except (OSError, ValueError, KeyError) as e:
        b.notes.append(f"{name}: drawn without its skin ({e})")
        return False
    b.worn.append(store)  # sets go by the store's id, which a store let go of would give away
    m = look.material()
    if hide is not None and hide.marbled:
        store = hide.painted(store, f"{look.package}:{look._key()}:{look.on.seed}:{look.on.detail_mm}")
        b.worn.append(store)
        m["skin"] = {**m["skin"], **hide.walk(), "pigment": 0.0, "exact": True}
    mat = b.sc.add_material(albedo=(1.0, 1.0, 1.0), subsurface=1.0, skin=SkinParams(**m["skin"]), name=f"{name}.skin",
                            bsdf=Principled(**m["bsdf"]))
    key = (id(store), True)
    if key not in b.sets:
        b.sets[key] = brickset_from_store(store, tiles=True)
    b.sc.add_field(f"{name}.skin"[:NAME_LIMIT], b.sets[key], material=mat, shell=shell)
    b._grow(shell.posed_shell)
    ball, places = look.eyes()
    if places:
        from ..character.skin_eyes import cornea

        from ..character.stores import EYE_R

        cap = cornea()
        _eyes(b, name, ball, cap, places)
        if hide is not None:
            _embers(b, name, hide, points, (cap[0], places, EYE_R))
    return True


def _character_look(b: _Builder, name: str, look, points, hidden=None, hide=None, face=None, wrinkles=None) -> bool:
    """An imported body in its file's own look (``character.body_look.BodyLook``): each part's rest store posed by a
    shell over the posed skin, creased by the ``face`` shapes and its ``wrinkles`` settings. False (and a note) when the look can't be read: the plain body is drawn."""
    from orrunrender.principled import Principled
    from orrunrender.shell import ShellMap
    from orrunrender.skin import SkinParams

    from ..character.skin_look import SkinLook

    if isinstance(look, SkinLook):
        return _worn_skin(b, name, look, points, hidden, hide)
    try:
        parts = look.posed_parts(points, ShellMap, hidden, face, wrinkles)
    except (OSError, ValueError, KeyError) as e:
        b.notes.append(f"{name}: drawn without its textures ({e})")
        return False
    has = lambda word, *kinds: any(word in p.lower() and k in kinds for p, k, *_ in parts)  # noqa: E731
    cornea, brows = has("cornea", "clear"), has("brow", "sheet")
    own = look.eyes(points)
    if own is not None:
        _eyes(b, name, *own[:3])
    for j, (part, kind, store, shell) in enumerate(parts):
        if kind in ("sheet", "clear"):
            _sheet(b, f"{name}.{part}", kind, store, *shell)
            continue
        if own is not None and part == "eyes":
            continue
        if kind == "cloth":
            pts, normals = creased(*shell)
            b.mesh(f"{name}.{part}", pts, np.arange(len(pts)).reshape(-1, 3), b.material("cotton", colour=store), normals=normals)
            continue
        if kind == "skin":  # a weak coat: a body lit by one hard lamp looked like plastic under the scans' stronger one
            exact, walk, bare = part in look.exact, {}, store
            if hide is not None and hide.marbled:
                store = hide.painted(store, f"{look.folder}:{part}", exact)
                b.worn.append(store)
                exact, walk = True, hide.walk()
            mat = b.sc.add_material(albedo=(0.8, 0.6, 0.5), subsurface=1.0, skin=SkinParams(exact=exact, **walk), name=f"{name}.{part}",
                                    bsdf=Principled(roughness=0.55, ior=1.44, coat_weight=0.0 if part in look.bare_shine else 0.05, coat_roughness=0.5,
                                                    coat_ior=1.44))
        else:  # an eye is wet; without a cornea in the file it gets the shine itself, behind one it lies in fluid and has none
            wet = {}
            if any(e in part.lower() for e in EYE):
                wet = {"specular_ior_level": 0.0} if cornea else {"coat_weight": 1.0, "coat_roughness": 0.03, "coat_ior": 1.376}
            mat = b.sc.add_material(albedo=(0.5, 0.5, 0.5), name=f"{name}.{part}", bsdf=Principled(**wet))
        key = (id(store), True)
        if key not in b.sets:  # a look's stores never change: its bricks' edges are worked out once, not for every picture
            if store.drawn is None:
                store.drawn = brickset_from_store(store, tiles=True)
            b.sets[key] = store.drawn
        b.sc.add_field(f"{name}.{j}.{part}"[:NAME_LIMIT], b.sets[key], material=mat, shell=shell)
        if kind == "skin":
            _scan_hair(b, bare, np.eye(4), shell, brows=not brows)
        b._grow(shell.posed_shell)
    if hide is not None:
        _embers(b, name, hide, points, own and (own[1][0], own[2], own[3]))
    return True


def _sheet(b: _Builder, name: str, kind: str, says: dict, pts, tris, normals, uv) -> None:
    """A see-through part of an imported body: a clear film (cornea, tears), or a card with a picture of colour and opacity
    (lashes, brows), or a shade that only takes light away (round the eyes). The moving view, which reads no pictures, has the cards
    cut out by theirs (``cards.cut_out``) and leaves the shade out."""
    from orrunrender.principled import Principled

    if kind == "clear":
        mat = b.sc.add_material(albedo=(1.0, 1.0, 1.0), name=name, bsdf=Principled(
            roughness=0.0, ior=1.376 if "cornea" in name.lower() else 1.336, transmission_weight=1.0, thin_walled=True))
        b.mesh(name, pts, tris, mat, normals=normals)
        return
    from ..core import looks as L
    from ..core import pictures
    from ..core import values as V

    try:
        src = pictures.source("image", str(says["picture"]), "colour")
    except pictures.PictureError as e:
        b.notes.append(f"{name}: not drawn ({e})")
        return
    at = V.image(src, V.attr("uv", 2), 0 if says["repeats"] else 1)
    if says.get("shade"):
        text = L.dump(L.Shader([], through=V.to(at, 3)))
        b.mesh(name, pts, tris, b.sc.add_material(name=name), look=text, attrs={"uv": uv}, normals=normals)
        b.cards.add(b.sc.meshes[-1].material)
        b.sc.meshes[-1].moving = []
        return
    cover = at[3]
    lobe = L.Lobe(V.to(cover, 3), {"base": V.to(at, 3), "roughness": V.const(max(says["roughness"], 0.05)), "ior": V.const(1.5),
                                     "spec_level": V.const(0.5 * says.get("shine", 1.0))})
    text = L.dump(L.Shader([lobe], through=V.to(1.0 - cover, 3)))
    b.mesh(name, pts, tris, b.sc.add_material(name=name), look=text, attrs={"uv": uv}, normals=normals)
    b.cards.add(b.sc.meshes[-1].material)
    if b.shot.view:
        from .cards import cut_out

        b.sc.meshes[-1].moving = cut_out(pts, tris, uv, src, 0 if says["repeats"] else 1)


def creased(points, tris, degrees: float = 60.0) -> tuple[np.ndarray, np.ndarray]:
    """(points, normals) a triangle corner: smooth across the sheet, sharp where it folds more than ``degrees``."""
    import scipy.sparse as sp

    p, t = np.asarray(points, np.float64), np.asarray(tris, np.int64)
    flat = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
    unit = flat / np.maximum(np.linalg.norm(flat, axis=1, keepdims=True), 1e-30)
    n = 3 * len(t)
    at = sp.csr_matrix((np.ones(n), (np.arange(n), t.ravel())), (n, len(p)))
    near = (at @ at.T).tocoo()  # corners at one point
    same = np.einsum("ij,ij->i", unit[near.row // 3], unit[near.col // 3]) >= np.cos(np.radians(degrees))
    i, j = near.row[same], near.col[same] // 3
    out = np.stack([np.bincount(i, flat[j, k], n) for k in range(3)], 1)
    size = np.linalg.norm(out, axis=1, keepdims=True)
    return p[t].reshape(-1, 3), np.where(size > 1e-30, out / np.maximum(size, 1e-30), unit.repeat(3, 0))


ROOT_DEPTH = 2e-3  # metres a hair may stand off the mesh it grew on (its store follows the mesh within a cell)


def _posed_strands(strands, shell) -> None:
    """Hair grown on the rest body moved with the skin: each strand rides the shell tet its root sits in, whole, so a
    hair longer than the shell is thick stays straight. A hair with no skin under it is dropped (the bake closes over
    open eyes and mouths, which the shell leaves out)."""
    first = np.cumsum(strands.counts) - strands.counts
    A, at, det = shell.maps()
    if shell.sheet:  # its tets only stand on the sheet: the one over the triangle nearest to the root, a hair's depth away
        root = strands.points[first]
        tri, w = shell.closest_on_rest(root)
        on = np.full(len(shell.tris), -1)
        on[shell.tets_triangles()] = np.arange(len(shell.tets))
        far = np.linalg.norm(np.einsum("nk,nkd->nd", w, shell.rest[shell.tris[tri]]) - root, axis=1) > ROOT_DEPTH
        tet = np.where(far | (on[tri] < 0) | (det[on[tri]] <= 0), -1, on[tri])
    else:
        tet, _b = shell.locate(strands.points[first], shell.rest_shell)
    keep = tet >= 0
    of = np.repeat(keep, strands.counts)
    k = np.repeat(tet, strands.counts)[of]
    strands.points = np.linalg.solve(A[k], (strands.points[of] - at[k])[..., None])[..., 0]
    strands.widths, strands.counts, strands.hair = strands.widths[of], strands.counts[keep], strands.hair[keep]


def scan_skin_material(sc, name: str = "scan skin") -> int:
    """The material of a scanned skin: the layered skin walk reading the store's skin tiles (melanin, blood,
    thickness), a coat for the oily sheen and the tiles' roughness (the head check's, judged on three scans). The
    walk runs only with a subsurface weight: at 0 the tiles would be skipped for a flat albedo."""
    from orrunrender.principled import Principled
    from orrunrender.skin import SkinParams

    return sc.add_material(albedo=(0.8, 0.6, 0.5), subsurface=1.0, skin=SkinParams(), name=name,
                           bsdf=Principled(roughness=0.45, ior=1.44, coat_weight=0.25, coat_roughness=0.3,
                                           coat_ior=1.44))


def _scan_hair(b: _Builder, st, matrix, shell=None, brows: bool = True) -> None:
    """The hair a scan's skin fit found (stubble; brows on a face), grown as strands on the store and, with ``shell``,
    carried to its pose."""
    from orrunrender.strands import Strands, vellus

    from ..character.scan_skin import hair_plan

    hc = getattr(st, "hair_cov", None)
    info = getattr(st, "scan_info", None) or {}
    if hc is None or not len(hc[0]):
        return
    plan = hair_plan(hc, info.get("eye_c"), brows=brows and bool(info.get("face")))
    key = (id(st), True)
    if key not in b.sets:
        b.sets[key] = brickset_from_store(st, tiles=True)
    parts = []
    for h in plan:
        parts.append(vellus(b.sets[key], 0, seed=h["seed"], matrix=matrix, length=h["length"],
                            radius_root=h["radius_root"], radius_tip=h["radius_tip"], lift_deg=h["lift_deg"],
                            flow=h["flow"], melanin=0.85, redness=0.25, roughness=0.3,
                            points=5 if h["name"] == "stubble" else 7, roots=h["roots"]))
    if parts:
        strands = Strands.concat(parts)
        if shell is not None:
            _posed_strands(strands, shell)
        if not len(strands.counts):
            return
        b.sc.add_strands(strands)
        b.notes.append(f"scanned skin: {len(strands.counts):,} hairs grown where the scan has hair")


def _fields(b: _Builder) -> None:
    from orrunrender.principled import Principled

    for f in b.shot.fields:
        if f.parts is not None:
            mat = b.sc.add_material(albedo=_linear(f.colour), name=f"{f.name}.tiles", bsdf=Principled())
            skin = None
            for j, (st, m) in enumerate(f.parts):
                if is_scan_skin(st):  # a scanned skin (Scan Skin Import): the biophysical skin walk, plus its hair
                    skin = skin if skin is not None else scan_skin_material(b.sc, f"{f.name}.skin")
                    b.field(f"{f.name}.{j}", st, skin, matrix=m, tiles=True)
                    _scan_hair(b, st, m)
                else:
                    b.field(f"{f.name}.{j}", st, mat, matrix=m, tiles=True, look=f.look)
            continue
        own, colour = f.material or "clay", None if f.material else _linear(f.colour)
        # a look put on the node of an assembly is every part's
        mat = b.object_material(f.owner or f.name, own, colour, f.roughness)
        if mat is None:
            mat = b.material(own, colour=colour, roughness=f.roughness)
        b.field(f.name, f.store, mat, matrix=f.matrix, look=f.look)


def _geometry(b: _Builder) -> None:
    for m in b.shot.meshes:
        mat = b.object_material(m.name) if m.material == "plastic" and m.colour is None and not m.look else None
        b.mesh(m.name, m.points, m.triangles, _first(mat, lambda m=m: b.material(m.material, colour=m.colour, **m.values)), m.look, m.attrs, copies=m.copies, copy_attrs=m.copy_attrs,
               speed=m.speed, copy_speed=m.copy_speed)
    if b.shot.strands:
        b.sc.strands.extend(b.shot.strands)


def _effects(b: _Builder) -> None:
    from .effects import add_effects

    for name, geo in b.shot.effects:
        try:
            add_effects(b, name, geo)
        except ValueError as e:
            b.notes.append(f"{name}: not drawn ({e})")


def _linear(srgb) -> tuple:
    return tuple(float(c) ** 2.2 for c in srgb)


def _mpm(b: _Builder) -> None:
    from ..solvers.weather import owner

    snap = b.shot.snap
    surf = getattr(snap, "mpm_surfaces", None) or {}
    looks = getattr(snap, "mpm", None) or {}
    for name, store in surf.items():
        if name in b.shot.hidden or store is None or owner(name) in b.shot.hidden:
            continue
        rec = looks.get(name)
        rgb, rough = ((0.7, 0.6, 0.45), 0.5) if rec is None or len(rec) < 5 else (tuple(rec[2]), float(rec[4]))
        b.field(name, store, b.material("stone", colour=rgb, roughness=rough))
    for name, (pos, shade, radius) in (getattr(snap, "mpm_grains", None) or {}).items():
        if name in b.shot.hidden or owner(name) in b.shot.hidden or not len(pos):
            continue
        rec = looks.get(name)  # each grain between the material's two colours, as the viewport draws them
        one, two = ((0.7, 0.6, 0.45), (0.5, 0.4, 0.3)) if rec is None or len(rec) < 5 else (rec[2], rec[3])
        s = np.asarray(shade, np.float32).reshape(-1, 1)
        b.sc.add_points(pos, float(radius), colour=np.asarray(one, np.float32) * (1.0 - s) + np.asarray(two, np.float32) * s,
                        velocity=_grain_way(b, name, pos), name=f"{name}.grains")
        b._grow(pos)


def _flow(c: dict):
    from orrunrender.flow import Flow

    return Flow(float(c["cell"]), np.asarray(c["cells"], np.int32), np.asarray(c["velocity"], np.float32))


def _frame_way(scene) -> float:
    """What a speed (m/s) of gas, water or sand is worth in the picture's blur: metres a frame."""
    from ..core import render_options as RO

    options = getattr(getattr(scene, "render", None), "options", None)
    return float(RO.full(options)["blur_flow"]) / float(scene.settings.fps)


def _flowing(shot: Shot, name: str) -> bool:
    """Whether a thing made anew every frame gets motion blur from its own speed."""
    from .object_settings import owner, props, still

    return shot.flowing and owner(name, props(shot.scene)) not in still(shot.scene)


def add_flows(scene, shot: Shot) -> None:
    """Motion blur of water, spray, foam, sand and snow: a lattice round each surface that goes with it (orrunrender.flow)."""
    from orrunrender.flow import FlowShell
    from orrunrender.motion import shutter_of

    flows = getattr(shot.snap, "flows", None) or {}
    for f in scene.fields:
        if f.name in flows and f.shell is None and _flowing(shot, f.name):
            f.shell = FlowShell.build(f.bricks, _flow(flows[f.name]), _frame_way(shot.scene), shutter_of(scene), f.name)


def _grain_way(b: _Builder, name: str, pos) -> np.ndarray | tuple[float, float, float]:
    """How far each grain goes in a frame, from its body's flow (nothing without motion blur)."""
    flow = (getattr(b.shot.snap, "flows", None) or {}).get(name) if _flowing(b.shot, name) else None
    if flow is None:
        return (0.0, 0.0, 0.0)
    v, known = _flow(flow).at(pos)
    return np.where(known[:, None], v, 0.0) * _frame_way(b.shot.scene)


def _liquid(b: _Builder) -> None:
    snap = b.shot.snap
    from ..core.character_view import vertex_normals
    from ..solvers.liquid import CAPS, FOAM, FOAM_COLOUR, RIVER, SEA, body_of
    from ..solvers.weather import owner

    seas = getattr(snap, "seas", None) or {}
    for name, store in (getattr(snap, "liquid_surfaces", None) or {}).items():  # FLIP water: refracts, absorbs
        if owner(body_of(name)) not in b.shot.hidden and store is not None:  # (a body's spray and foam go with it)
            white = name.endswith(FOAM)
            look = DEEP_WATER if name + SEA in seas or name + RIVER in seas else WATER  # (seen through, a tank in the sea is a block of glass)
            b.field(name, store, b.material("stone", colour=FOAM_COLOUR, roughness=0.9) if white else b.material(look))
    for name, (pts, tris) in seas.items():
        if body_of(name) not in b.shot.hidden:
            white = name.endswith(CAPS)
            b.mesh(name, pts, tris, b.material("stone", colour=FOAM_COLOUR, roughness=0.9) if white else b.material(DEEP_WATER),
                   normals=vertex_normals(pts, tris))


def volume_grids(vol: dict) -> dict:
    """The solver's gas volume (solvers.gas.GasDomainSolver.volume) as orrunrender.volume grids."""
    from orrunrender.volume import Grid

    out = {}
    for name in ("density", "temperature", "flame"):
        if vol.get(name) is not None:
            blocks = np.asarray(vol[name], np.float32).reshape(-1, 8, 8, 8)
            out[name] = Grid(np.asarray(vol["tiles"], np.int64), blocks, float(vol["voxel_size"]),
                             tuple(vol["translation"]), vol.get("copies"))
    if vol.get("velocity") is not None:  # (a value every other voxel; orrunrender.volume)
        out["velocity"] = Grid(np.asarray(vol["tiles"], np.int64), np.asarray(vol["velocity"], np.float32).reshape(-1, 4, 4, 4, 3),
                               float(vol["voxel_size"]), tuple(vol["translation"]))
    return out


def _gas(b: _Builder) -> None:
    grids = b.shot.gas_grids
    vol = b.shot.gas_volume
    look = "soot"
    if grids is None and vol is not None:
        grids = volume_grids(vol)
        look = str(vol.get("look", look))
    if grids is None and b.shot.gas_vdb:
        from ..gas.vdb import read_vdb

        grids = read_vdb(b.shot.gas_vdb)
    sc = b.shot.scene
    domains = [d for d in getattr(sc, "gas_domains", ()) if d.name not in b.shot.hidden]
    if grids and not domains:  # the dust of things that break has air of its own
        from ..gas.dust import domain

        own = domain(sc) if not getattr(sc, "gas_domains", ()) else None
        domains = [own] if own is not None and own.name not in b.shot.hidden else []
    if not grids or not domains:
        if domains and getattr(b.shot.snap, "gas_points", None) is not None and len(b.shot.snap.gas_points):
            b.notes.append("smoke and fire: bake the scene to render them (finals read the baked grids)")
        return
    if "density" not in grids:
        return
    meta = grids["density"].get("metadata", {}) if isinstance(grids["density"], dict) else {}
    ambient = float(meta.get("orrunfx_ambient", vol.get("ambient", domains[0].ambient) if vol else domains[0].ambient))
    look = getattr(domains[0], "look", look) or look
    g = {k: v for k, v in grids.items() if k in ("density", "temperature", "flame", "velocity")}
    glows = [d.glow for d in domains if float((getattr(d, "glow", None) or {}).get("strength", 0.0)) > 0.0]
    if glows and any(getattr(d, "glow", None) != glows[0] for d in domains):
        b.notes.append("smoke and fire: the gas domains share one glow, the first one's")
    fire = str(meta.get("orrunfx_fire", vol.get("fire", domains[0].fire) if vol else domains[0].fire))
    nodes = next((b.shot.looks[n] for n in (*(d.name for d in domains), "gas") if n in b.shot.looks), "")
    if not all(_flowing(b.shot, d.name) for d in domains):
        g.pop("velocity", None)
    b.volume({**domains[0].drawn(), "glow": glows[0] if glows else None, "fire": fire}, g, look, ambient, nodes)
    for d in domains:
        b._grow([d.lo, d.hi])


DROP_SHUTTER = 1.0 / 250.0  # [s] snowflakes smear over this when motion blur is off
RAIN_STREAK = 1.0 / 100.0  # [s] a raindrop is drawn as the streak it falls in this time (or the shot's shutter)
HAZE_REACH = 600.0  # [m] the falling drops' haze is drawn this far round the camera
FLAKE = (0.93, 0.94, 0.96)


def _camera_of(b: _Builder) -> ShotCamera:
    if b.shot.camera is not None:
        return b.shot.camera
    lo, hi = (b.lo, b.hi) if np.isfinite(b.lo).all() else (np.full(3, -1.0), np.full(3, 1.0))
    return frame_camera(lo, hi, b.aspect)


def _floor_reach(b: _Builder) -> float:
    return SKY_REACH if b.shot.cloud_volume is not None else FLOOR_REACH


def _round_a_square(x0, y0, x1, y1, r: float, z: float):
    """(vertices, triangles) of level ground at least ``r`` wide on every side of a square, which itself stays open. It is
    laid in rings of squares half as wide as what they go round: on one triangle from here to the horizon a hit is known only to
    centimetres, and the ground would shade itself."""
    v: list = []
    done = 0.0
    while done < r:
        w = 0.5 * max(x1 - x0, y1 - y0)
        x, y = ([lo - w, *np.linspace(lo, hi, 3), hi + w] for lo, hi in ((x0, x1), (y0, y1)))
        for i in range(4):
            for j in range(4):
                if i in (0, 3) or j in (0, 3):
                    v += [[x[i], y[j], z], [x[i + 1], y[j], z], [x[i + 1], y[j + 1], z], [x[i], y[j + 1], z]]
        x0, y0, x1, y1, done = x[0], y[0], x[-1], y[-1], done + w
    return np.array(v), np.concatenate([np.array([[0, 1, 2], [0, 2, 3]]) + 4 * k for k in range(len(v) // 4)])


def _weather(b: _Builder) -> None:
    """Weather (docs/WEATHER.md): clouds as the scene's volume (else the haze of the falling drops), the drops and
    flakes round the camera as shapes that carry their speed for motion blur, wet surfaces, and the snow that goes on
    past the simulated patch of a flat floor."""
    w = getattr(b.shot.snap, "weather", None)
    if w is None or w["name"] in b.shot.hidden:
        return
    from orrunrender.scene import WetMap
    from orrunrender.volume import pyro_volume

    from ..weather import falling as FL
    from ..weather.ground import wet_outside

    if "wet" in w and float(w["wet"].max()) > 0.0:
        b.sc.wet = WetMap(w["height"], w["wet"], tuple(w["lo_xy"]), w["cell"], wet_outside(w), w["time"], w["rain"])
    if w.get("snow_out", 0.0) > 0.0 and b.shot.ground is not None:
        c1, _, rough, _ = w["snow_look"]
        n = w["height"].shape[0] * w["cell"]
        (x0, y0), r, z = w["lo_xy"], _floor_reach(b), float(w["height"][0, 0]) + 0.98 * w["snow_out"]
        k = 2.0 * w["cell"]  # tucked in under the rim of the simulated snow: no crack between them
        x1, y1, x0, y0 = x0 + n - k, y0 + n - k, x0 + k, y0 + k
        v, t = _round_a_square(x0, y0, x1, y1, r, z)
        b.sc.add_mesh(f"{w['name']}.snow beyond"[:NAME_LIMIT], v, t,
                      b.material("stone", colour=tuple(c1), roughness=float(rough)))  # (not part of the framing)
    if b.shot.cloud_volume is not None:
        clouds = b.room() and pyro_volume(volume_grids(b.shot.cloud_volume), 293.15, look="cloud")
        if clouds:
            clouds.color = (1.0 - float(b.shot.cloud_volume.get("dark", 0.0)),) * 3
            b.sc.add_volume(clouds)
    _lightning(b, w)
    if not b.shot.falling or w["rain"] + w["snow"] <= 0.0:
        return
    cam = _camera_of(b)
    eye = np.asarray(cam.eye, float)
    if b.shot.cloud_volume is None and not b.look_fog and b.room():
        from orrunrender.fog import KOSCHMIEDER, fog_volume

        thick = FL.haze(w)
        far = np.full(3, min(HAZE_REACH, 6.0 / thick))
        fog = fog_volume(eye - far, eye + far, KOSCHMIEDER / thick, color=(1.0, 1.0, 1.0), anisotropy=0.6)
        fog.look = "haze"
        b.sc.add_volume(fog)
    fps = float(getattr(getattr(b.shot.scene, "settings", None), "fps", 24.0))
    for d in FL.in_sight(w, eye, np.asarray(cam.target, float) - eye, FL.view_cone(cam.fov, b.aspect),
                         bold=w.get("streaks", 1.0)):
        rain = d.kind == "rain"
        pts, tris, vel = FL.mesh(d, w["seed"], max(RAIN_STREAK, b.sc.shutter / fps) if rain else 0.0)
        if not len(tris):
            continue
        mat = b.material(WATER) if rain else b.material("stone", colour=FLAKE, roughness=0.9)
        # (the frame in its name: its motion is its own, never paired with another frame's drops)
        m = b.sc.add_mesh(f"{w['name']}.{d.kind} {b.shot.frame}"[:NAME_LIMIT], pts, tris, mat)
        m.vertices_prev, m.vertices_next = pts - vel / fps, pts + vel / fps
        if b.sc.shutter <= 0.0 and not rain:  # motion blur is off: only the drops smear, a frozen drop is a speck nobody sees
            b.sc.shutter = DROP_SHUTTER * fps


def _lightning(b: _Builder, w: dict) -> None:
    """The flashes alight in this frame: the channel under the cloud as a glowing tube, and lamps along the part of it
    inside the cloud, which light the cloud from within."""
    from orrunrender.scene import Lamp

    from ..weather import lightning as LG

    fps = float(getattr(getattr(b.shot.scene, "settings", None), "fps", 24.0))
    eye = np.asarray(_camera_of(b).eye, float)
    for k, (f, bright) in enumerate(LG.now(w, 0.5 / fps)):
        q = w["lightning"]
        power = LG.POWER * q["power"] * bright
        inside = LG.glow_points(f, q["base"], q["ground"])
        cloudy = b.shot.cloud_volume is not None
        if cloudy:
            share = LG.WATTS_IN_CLOUD if f.ground else 1.0
            for j, p in enumerate(inside):
                b.sc.lamps.append(Lamp("point", power * share / len(inside), LG.COLOUR, tuple(map(float, p)), radius=25.0,
                                       name=f"{w['name']}.flash {k} {j}"))
        if not f.ground:
            continue
        # what the clouds hide is left out: black tubes in a glowing cloud leave dark lines
        top = LG.seen_up_to(f, b.shot.cloud_volume, eye) if cloudy else math.inf
        parts = [(LG.under(p, top), s, taper) for p, s, taper in [(f.path, 1.0, 0.0), *((p, s, 0.8) for p, s in f.branches)]]
        parts = [q for q in parts if len(q[0]) > 1]
        wide = max(LG.CHANNEL, LG.GLARE * float(np.linalg.norm(f.path - eye, axis=1).min()))
        tubes = [LG.tube(p, wide * (1.0 if s == 1.0 else 0.6), taper) for p, s, taper in parts]
        # one radiance for the channel, less for the branches
        length = float(np.linalg.norm(np.diff(f.path, axis=0), axis=1).sum())
        area = 2.0 * math.pi * wide * length
        radiance = power * (1.0 - LG.WATTS_IN_CLOUD) / (math.pi * area)
        for j, ((v, t), (_, s, _)) in enumerate(zip(tubes, parts, strict=True)):
            m = b.material("stone", colour=(0.0, 0.0, 0.0), roughness=1.0, emission_color=LG.COLOUR,
                           emission_strength=round(radiance * s, 3))
            b.sc.add_mesh(f"{w['name']}.bolt {b.shot.frame} {k} {j}"[:NAME_LIMIT], v, t, m)


def _floor(b: _Builder) -> None:
    look = b.shot.look
    fl = getattr(look, "floor", None) if look is not None else None
    if fl is None or b.shot.ground is None or getattr(look, "backdrop", None) is not None:
        return  # (a studio sweep has its own floor)
    if any(f.land for f in b.shot.fields):
        return  # (terrain: a floor at zero would cut through its hills and cover its valleys)
    from ..core import render_options as RO

    if not RO.of(getattr(b.shot.scene, "render", None))["floor"]:
        return
    nodes = ((getattr(b.shot.scene, "graph", None) or {}).get("nodes") or {}).values()
    if any(n["type"] == "village_build" and n["params"].get("ground") == "whole" for n in nodes):
        return  # (a village on ground of its own: a floor at zero would cut through it)
    from ..solvers.liquid import SEA, body_of

    if any(n.endswith(SEA) and body_of(n) not in b.shot.hidden for n in (getattr(b.shot.snap, "seas", None) or {})):
        return  # (open sea: a floor at its still level would cut through the waves)
    from orrunrender.look import material_from_look

    b.sc.materials.append(material_from_look({**_as_dict(fl), "name": "floor"},
                                             getattr(look, "working_space", "Rec709")))
    c = 0.5 * (b.lo + b.hi) if np.isfinite(b.lo).all() else np.zeros(3)
    z, r = float(b.shot.ground), FLOOR_REACH
    v = np.array([[c[0] - r, c[1] - r, z], [c[0] + r, c[1] - r, z], [c[0] + r, c[1] + r, z], [c[0] - r, c[1] + r, z]])
    corners, f = v[[0, 2], :2], np.array([[0, 1, 2], [0, 2, 3]])
    from ..destruction.build import pit_of

    pit = pit_of(b.shot.scene) if getattr(b.shot.scene, "breakables", None) else None
    if pit is not None:  # ground of the scene's own lies there: the floor goes round it
        xy, f = pit.rim(c, r)
        v = np.column_stack([xy, np.full(len(xy), z)])
    b.sc.add_mesh("floor", v, f, len(b.sc.materials) - 1)
    if _floor_reach(b) > r:
        b.sc.add_mesh("floor beyond", *_round_a_square(*corners[0], *corners[1], _floor_reach(b), z), len(b.sc.materials) - 1)
    # it is laid round what there is to see, so a frame on it may lie elsewhere: that is no motion of its own
    own = b.sc.own_motion = getattr(b.sc, "own_motion", {})
    for k, m in enumerate(b.sc.meshes):
        if m.name in ("floor", "floor beyond"):
            own[k] = {"prev": None, "next": None}


def _look(b: _Builder) -> None:
    from orrunrender.look import apply_look

    look = b.shot.look
    if look is None:
        return
    before = len(b.sc.volumes)
    if hasattr(look, "to_dict") and hasattr(look, "backdrop"):  # an orrunfx Look: sky bake, HDRI path, one sun
        from ..look.lighting import render_dict

        look_d, more = render_dict(look)
        if look_d["night"]:  # the stars turn and twinkle with the shot
            fps = float(getattr(getattr(b.shot.scene, "settings", None), "fps", 24.0))
            look_d["night"]["time"] = b.shot.frame / max(fps, 1e-6)
        b.notes += more
        _, notes = apply_look(b.sc, look_d, names=[])
    else:
        _, notes = apply_look(b.sc, look, names=[])
    b.look_fog = len(b.sc.volumes) > before
    b.notes += [n for n in notes if "exposure" not in n]


def build_scene(shot: Shot, width: int, height: int):
    """The orrunrender Scene of ``shot`` at ``width`` x ``height`` pixels. Returns (scene, notes): notes say what was
    left out or approximated, in words for the artist."""
    from . import object_settings

    if out := object_settings.gone(shot.scene, shot.view):
        shot = replace(shot, hidden=frozenset(shot.hidden) | out, strands=[s for s in shot.strands if s.name not in out])
    b = _Builder(shot, width, height)
    b.sc.materials = []
    for step in (_look, _fields, _geometry, _tank, _boxes, _pieces, _sheets, _cloth, _characters, _mpm, _liquid, _effects,
                 _weather, _gas):
        step(b)
    _floor(b)
    if not b.sc.materials:
        b.sc.add_material()
    cam = _camera_of(b)
    b.sc.camera = render_camera(cam, width, height, getattr(getattr(shot.scene, "render", None), "options", None))
    if cam.lens and cam.lens.get("stereo", "off") != "off":
        b.sc.stereo = dict(cam.lens)
    b.sc.unit_scale = 1.0
    object_settings.apply(b)
    if b.looks:
        from .look_scene import finish

        finish(b)
    return b.sc, b.notes


# -- motion blur ------------------------------------------------------------------------------------------------------
def _pair(cur: list, other: list, key) -> dict[int, Any]:
    """Index in ``cur`` -> the item of ``other`` with the same name and shape, in order (names can repeat)."""
    by: dict[tuple, list] = {}
    for x in other:
        by.setdefault(key(x), []).append(x)
    out = {}
    for i, x in enumerate(cur):
        q = by.get(key(x))
        if q:
            out[i] = q.pop(0)
    return out


TURNED_COPIES = 3_000_000  # triangles: copies that turn between frames are laid out up to here, for each point to go its own way


def _copies_moved(scene, prev, nxt, sharp) -> None:
    """Copies that stand somewhere else in the frames beside this one. Where they only go, each says how far; where they turn or
    grow, they are laid out so that every corner blurs its own way (many of them: by how far their middles go)."""
    sides = [(k, None if o is None else _pair(scene.meshes, [m for m in o.meshes], _copied)) for k, o in (("prev", prev), ("next", nxt))]
    for i, m in enumerate(scene.meshes):
        if m.copies is None or sharp(m.name) or m.copy_move is not None or m.vertices_prev is not None or m.vertices_next is not None:
            continue
        there = {k: by[i] for k, by in sides if by is not None and i in by and np.array_equal(by[i].triangles, m.triangles)}
        now = np.asarray(m.copies, np.float64)
        moved = {k: np.asarray(o.copies, np.float64) for k, o in there.items() if not np.array_equal(o.copies, m.copies)}
        if not moved:
            continue
        turned = max(float(np.abs(M[:, :, :3] - now[:, :, :3]).max()) for M in moved.values()) > 1e-6
        if (turned or any(not np.array_equal(o.vertices, m.vertices) for o in there.values())) and len(m.triangles) * len(now) <= TURNED_COPIES:
            one = m.real()
            for k, o in there.items():
                setattr(one, f"vertices_{k}", np.asarray(o.real().vertices, np.float64))
            scene.meshes[i] = one
            continue
        mid = 0.5 * (np.min(m.vertices, 0) + np.max(m.vertices, 0))
        at = lambda M: np.einsum("kij,j->ki", M[:, :, :3], mid) + M[:, :, 3]  # noqa: E731, B023
        steps = [(at(M) - at(now)) * (1.0 if k == "next" else -1.0) for k, M in moved.items()]
        m.copy_move = np.sum(steps, 0) / len(there)


def _copied(m):
    return m.name, len(m.vertices), len(m.triangles), 0 if m.copies is None else len(m.copies)


def add_motion(scene, prev, nxt, shutter: float, sharp=None) -> list[str]:
    """Motion blur (orrunrender.motion): ``scene`` (this frame's render scene) gets ``shutter`` and where each thing is
    in ``prev`` / ``nxt`` (the previous / next frame's render scenes, or None): meshes with the same name and
    triangles, field instances by name, posed bodies' sheets, hair by name and curve counts, and the camera.
    A thing whose triangles change between frames can't be followed and stays sharp, unless it carries its own speed (water,
    foam, sand and snow: ``add_flows``; gas: its velocity grid). So do those whose name ``sharp`` says yes to. Returns notes."""
    scene.shutter = float(shutter)
    notes: list[str] = []
    own = getattr(scene, "own_motion", {})  # meshes that know their motion (shards): id is their place in the scene
    sharp = sharp or (lambda name: False)
    _copies_moved(scene, prev, nxt, sharp)
    for side, other in (("prev", prev), ("next", nxt)):
        for i, ends in own.items():
            setattr(scene.meshes[i], f"vertices_{side}", ends[side])
        if other is None:
            continue
        setattr(scene, f"camera_{side}", other.camera)
        mp = _pair(scene.meshes, other.meshes, _copied)
        for i, m in enumerate(scene.meshes):
            o = mp.get(i) if i not in own else None
            if o is not None and not sharp(m.name) and m.copy_move is None and getattr(m, f"vertices_{side}") is None and np.array_equal(o.triangles, m.triangles):
                setattr(m, f"vertices_{side}", np.asarray(o.vertices, np.float64))
        fp = _pair(scene.fields, other.fields, lambda f: f.name)
        for i, f in enumerate(scene.fields):
            o = fp.get(i)
            if o is None or sharp(f.name):
                continue
            if getattr(f, "shell", None) is not None and getattr(o, "shell", None) is not None:
                if o.shell.posed is not None and f.shell.posed is not None and len(o.shell.posed) == len(f.shell.posed):
                    setattr(f.shell, side, np.asarray(o.shell.posed, np.float64))
            elif getattr(f, "shell", None) is None:
                setattr(f, f"matrix_{side}", np.asarray(o.matrix, np.float64))
        sp = _pair(scene.strands, other.strands, lambda st: (st.name, len(st.points), tuple(st.counts)))
        for i, st in enumerate(scene.strands):
            o = sp.get(i)
            if o is not None and not sharp(st.name):
                setattr(st, f"points_{side}", np.asarray(o.points, np.float64))
    stays = [m.name for m in scene.meshes if m.vertices_prev is None and m.vertices_next is None and m.name != "floor"
             and not sharp(m.name) and m.copy_move is None
             and any(o is not None and m.name in {x.name for x in o.meshes} for o in (prev, nxt))]
    if stays:
        notes.append("motion blur: " + ", ".join(sorted(set(stays))[:4]) + " changed shape between frames, drawn sharp")
    return notes


def _broken_as(scene, snap, now):
    """``snap`` with the pieces of the frame drawn (``now``), so what breaks again in between still has its motion."""
    a, b = getattr(snap, "cuts", None), getattr(now, "cuts", None)
    if snap is None or getattr(snap, "bodies", None) is None or (a is None and b is None):
        return snap
    from copy import copy

    from ..destruction import cuts

    had, cut = ([] if c is None else cuts.from_array(c) for c in (a, b))
    out = copy(snap)
    out.cuts = b
    if len(cut) > len(had):
        out.bodies = cuts.tree_of(scene).poses(snap.bodies, had, cut)
    elif len(had) > len(cut):  # a piece that is whole now is in parts a frame on: it goes where they go
        out.bodies = cuts.tree_of(scene).wholes(snap.bodies, had, cut)
    return out


def build_motion_scene(shot: Shot, width: int, height: int, shutter: float, prev_snap=None, next_snap=None, position: float = 0.0):
    """``build_scene`` with motion blur: the previous and next frame's snapshots (None: that side holds still) give
    each thing's motion over a shutter of ``shutter`` frames, centred on the frame (``position`` 1: it opens there, -1:
    it closes there). Returns (scene, notes)."""
    shot = replace(shot, flowing=shutter > 0.0)
    scene, notes = build_scene(shot, width, height)
    scene.shutter_position = float(position)
    if shutter > 0.0 and (getattr(shot.snap, "flows", None) or any(v.velocity is not None for v in scene.volumes)):
        scene.shutter = float(shutter)
        add_flows(scene, shot)
    if shutter > 0.0 and (scene.glows or any(m.vertices_prev is not None or m.copy_move is not None for m in scene.meshes)):
        # (particles, curves and geometry with a "velocity" carry their own speed)
        scene.shutter = float(shutter)
    carried = any(f.near is not None for f in shot.fields)  # what Move carries moves without a simulation too
    if shutter <= 0.0 or (prev_snap is None and next_snap is None and not carried):
        return scene, notes
    sides = []
    for snap, df in ((prev_snap, -1), (next_snap, 1)):
        if snap is None and carried:
            snap = shot.snap
        elif snap is None:
            sides.append(None)
            continue
        if not carried and snap is shot.snap and (cam := shot.cameras.get(shot.frame + df, shot.camera)) is not None:
            # nothing is simulated and Move carries nothing: all that can move is the camera, so nothing is built again for this side
            options = getattr(getattr(shot.scene, "render", None), "options", None)
            sides.append(type(scene)(camera=render_camera(cam, width, height, options)))
            continue
        other = replace(shot, snap=_broken_as(shot.scene, snap, shot.snap) if snap is not None else None,
                                    fields=[replace(f, matrix=f.near[(df + 1) // 2]) if f.near is not None else f for f in shot.fields], frame=shot.frame + df, gas_vdb=None, gas_grids=None,
                                    gas_volume=None, cloud_volume=None, falling=False, effects=[], flowing=False,
                                    camera=shot.cameras.get(shot.frame + df, shot.camera))
        sides.append(build_scene(other, width, height)[0])
    from .object_settings import owner, props, still

    quiet, known = still(shot.scene), props(shot.scene)
    return scene, notes + add_motion(scene, sides[0], sides[1], shutter, (lambda name: owner(name, known) in quiet) if quiet else None)


def has_content(scene) -> bool:
    return bool(scene.fields or scene.meshes or scene.volumes or scene.strands or scene.glows or scene.energy
                or scene.portals or scene.hole or scene.stars or scene.night)


# -- rendering ------------------------------------------------------------------------------------------------------
@dataclass
class Settings:
    """Render settings (``scene.render``, format 12; 14 adds motion blur and colour): resolution, samples, denoise,
    colour mode, bounces, seed, motion blur (shutter in frames, centred), OCIO view and display; format 16 adds
    adaptive sampling (noise threshold, min samples), a time limit and clamping."""

    width: int = 1920
    height: int = 1080
    spp: int = 256
    denoise: bool = True
    spectral: bool = False  # hero-wavelength spectral (the skin reference) instead of RGB
    max_bounces: int = 8
    seed: int = 0
    motion_blur: bool = False
    shutter: float = 0.5  # open time as a fraction of a frame, centred on it (Blender's default)
    view: str = "AgX"  # orrunrender.ocio.VIEWS
    display: str = "sRGB"  # orrunrender.ocio.DISPLAYS
    # format 16 (Cycles' Sampling and Light Paths > Clamping): adaptive sampling stops a pixel once its noise is under
    # noise_threshold (0 = off; Cycles' default 0.01) after min_samples (0 = automatic); time_limit (seconds, 0 = none)
    # ends the render early; clamping caps one sample's light at its first hit / after it (0 = no cap)
    noise_threshold: float = 0.0
    min_samples: int = 0
    time_limit: float = 0.0
    clamp_direct: float = 0.0
    clamp_indirect: float = 0.0
    # format 27: glare on the finished picture (orrunrender.glare)
    glare: float = 0.0
    glare_size: float = 0.03
    glare_streaks: int = 0
    glare_angle: float = 0.0
    options: dict = field(default_factory=dict)  # format 33: core/render_options.py

    @staticmethod
    def of(d) -> Settings:
        if isinstance(d, Settings):
            return d
        d = dict(d or {})
        known = {k: d[k] for k in Settings.__dataclass_fields__ if k in d}
        return Settings(**known)


def glare_of(settings):
    """The settings' orrunrender Glare, or None when it is off."""
    if float(getattr(settings, "glare", 0.0) or 0.0) <= 0.0:
        return None
    from orrunrender.glare import Glare

    return Glare(strength=float(settings.glare), size=float(settings.glare_size), streaks=int(settings.glare_streaks),
                 angle=float(settings.glare_angle))


class Kept:
    """The renderer of one picture, kept for the next: where only the camera moved in between, everything on the graphics
    card (shapes, copies, the trees rays walk, the program) is used again. Once a picture needed a renderer of its own, none
    are kept any more, so a simulation's frames don't hold memory the simulation wants."""

    def __init__(self):
        self.r, self._how, self.used, self._alike = None, None, 0, True

    def renderer(self, scene, passes: bool, spectral: bool, make):
        how = (bool(passes), bool(spectral))
        if self.r is not None and self._how == how and self.r.look_from(scene):
            self.used += 1
            return self.r
        self._alike = self.r is None and self._alike
        self.close()
        self.r, self._how = make(), how
        return self.r

    def done(self) -> None:
        """This picture is finished: keep its renderer only while pictures are alike."""
        if not self._alike:
            self.close()

    def close(self) -> None:
        r, self.r = self.r, None
        if r is not None:
            r.close()
            r.__dict__.clear()  # on a shared device: what it had on the card goes now, not when Python gets to it


_CARD: list | None = None  # inside one_card(): [the graphics device], or [] before the first picture


@contextmanager
def one_card():
    """The pictures rendered inside share one graphics device, so the programs the first one compiled serve the rest."""
    global _CARD
    if _CARD is not None:
        yield
        return
    _CARD = []
    try:
        yield
    finally:
        drop_card()
        _CARD = None


def drop_card() -> None:
    """Close the shared device: the next picture makes a new one (after a failure this one may be lost)."""
    while _CARD:
        _CARD.pop().close()


def _card():
    if _CARD is None:
        return None
    if not _CARD:
        from orrunrender.slang.renderer import make_device

        _CARD.append(make_device("vulkan"))
    return _CARD[0]


KEEP_FROM = 10.0  # seconds: a tile or an eye that took less is drawn again rather than kept


def render_scene(scene, settings: Settings, exr: str | Path | None = None, png: str | Path | None = None,
                 exposure: float = 0.0, view: str | None = None, device=None, progress=None, cancelled=None,
                 display: str | None = None, info: dict | None = None, whole: tuple[int, int] | None = None, kept: Kept | None = None,
                 part_stays: bool = False) -> dict:
    """Render ``scene`` in film mode, once: the multilayer EXR (Blender pass names: Combined, light passes and light
    groups, Depth, Normal, Albedo, Cryptomatte; with glare a Glare pass, what it changed) to ``exr`` and the display picture (the Look's OCIO view, display and
    exposure: orrunrender.ocio) to ``png``. With ``settings.denoise`` and Open Image Denoise installed, Combined and the picture are denoised (as
    Blender's) and the EXR keeps the raw one as "Noisy Image". ``progress(done, spp)`` is called between chunks;
    ``cancelled()`` True stops the render (raises ``Cancelled``). ``info``: what the files and burned-in text say (scene,
    frame, time, camera, lens ...). ``whole``: the whole picture's size when ``scene`` renders a region of it that isn't
    cropped. ``kept``: the renderer of the picture before, used again where only the camera moved. A picture too large for the
    card is drawn in tiles, and one that was stopped goes on from what was kept of it (render/tiles.py; ``part_stays``: that is
    not cleared yet). A scene with a 3D pair renders both eyes. Returns {exr, png, seconds, spp, denoised, notes}."""
    import time

    from ..core import render_options as RO

    from orrunrender.slang import FilmRenderer

    from . import tiles as T

    g = RO.full(settings.options)
    lens3d = getattr(scene, "stereo", None)
    if lens3d and lens3d.get("stereo", "off") != "off" and not getattr(scene, "_one_eye", False):
        return _render_pair(scene, settings, lens3d, exr, png, exposure, view, device, progress, cancelled, display, info, whole, kept)
    notes: list[str] = []
    t0 = time.perf_counter()
    apply_options(scene, g)
    view = settings.view if view is None else view  # the scene's colour management (format 14)
    display = settings.display if display is None else display
    scene.max_bounces = int(settings.max_bounces)
    from orrunrender.volume import CLOUD_BOUNCES, WHITE_LOOKS

    if any(getattr(v, "look", "") in WHITE_LOOKS for v in scene.volumes):
        scene.max_bounces = max(scene.max_bounces, CLOUD_BOUNCES)
    spectral = bool(settings.spectral)
    layers_wanted = exr is not None and not spectral
    if exr is not None and spectral:
        notes.append("spectral: the EXR holds the Combined image only (passes are RGB)")
    one = kept is None
    kept = Kept() if kept is None else kept
    width, height = int(scene.camera.width), int(scene.camera.height)
    tw, th, tiles = T.split(width, height, int(g["tile_size"]), layers_wanted, len({la.lightgroup for la in scene.lamps}))
    clamp = max(float(settings.clamp_indirect), 0.0)
    if clamp == 0.0 and any(".flash " in lamp.name for lamp in scene.lamps):
        # lightning caught in the odd raindrop is thousands of times white: a few such paths never average out
        clamp = FLASH_CLAMP * 2.0 ** -float(exposure)
    out: dict = {"spp": int(settings.spp)}
    progress_kept = None
    if g["resume"] and (first := exr or png) is not None:
        from .. import __version__

        progress_kept = T.Progress(T.folder_for(first), lambda: T.content_key(
            __version__, scene, T.files_of(scene), layers_wanted, spectral, clamp, (tw, th), whole, settings.clamp_direct, settings.seed, settings.noise_threshold, settings.min_samples,
            g["glass_samples"], int(settings.spp) if g["glass_samples"] else 0))  # the glass goes on from there
    spp, times = int(settings.spp), []
    total = max(spp, int(g["glass_samples"]))  # what a progress bar counts to: the glass pixels go on past spp

    def sample(r, i: int) -> None:
        """All the samples of tile ``i``, on top of what is kept of it."""
        r.adaptive_threshold = max(float(settings.noise_threshold), 0.0)
        r.adaptive_min_samples = max(int(settings.min_samples), 0)
        r.clamp_direct, r.clamp_indirect = max(float(settings.clamp_direct), 0.0), clamp
        done, before = 0, 0.0
        had = progress_kept.load(i) if progress_kept is not None else None
        if had is not None and int(had[0]["count"][0]) <= spp and r.resume(had[0]):
            done, before = r.samples, had[1]
            notes.append(f"went on from {done} of {spp} samples" + (f" (tile {i + 1} of {len(tiles)})" if len(tiles) > 1 else ""))
        if r.glass_done:  # it stopped in the glass: the frame's own samples are over, converged early or not
            done = spp
        late = False
        t_render = time.perf_counter()
        spent = lambda: before + time.perf_counter() - t_render  # noqa: E731

        def keep() -> None:
            if progress_kept is not None and done > 0:
                progress_kept.save(i, r.state(), spent())

        most = max(settings.time_limit - sum(times), 0.0) / (len(tiles) - i)  # the time limit is the whole picture's
        while done < spp:
            if cancelled is not None and cancelled():
                keep()
                raise Cancelled(f"stopped after {done} of {spp} samples")
            if settings.time_limit > 0.0 and done > 0 and spent() >= most:
                notes.append(f"time limit: stopped at {done} of {spp} samples")
                out["spp"] = min(out["spp"], done)
                late = True
                break
            n = min(8, spp - done)
            r.render(n, seed=int(settings.seed), _image=False)
            done += n
            if progress is not None:
                progress((i * total + done) // len(tiles), total)
            if r.adaptive_threshold > 0.0 and getattr(r, "adaptive_samples", n) == 0:  # every pixel converged
                notes.append(f"adaptive sampling: every pixel under the noise threshold by {done - n} samples")
                break
            if progress_kept is not None and done < spp and progress_kept.due():
                keep()
        # Glass Samples: the pixels that show glass go on, from where the frame stopped
        more = int(g["glass_samples"]) - spp
        step = 8 if more <= 64 else 32  # few pixels, so a longer step: by the count alone, so a resume steps the same
        while more > r.glass_done and not late:
            if cancelled is not None and cancelled():
                keep()
                raise Cancelled(f"stopped {r.glass_done} of {more} samples into the glass")
            if settings.time_limit > 0.0 and spent() >= most:
                notes.append(f"time limit: the glass stopped {r.glass_done} of {more} extra samples in")
                break
            if not r.render_glass(min(step, more - r.glass_done), seed=int(settings.seed), first=spp):
                if progress is not None:  # no glass here: this tile is finished
                    progress((i + 1) * total // len(tiles), total)
                break
            if progress is not None:
                progress((i * total + spp + r.glass_done) // len(tiles), total)
            if progress_kept is not None and r.glass_done < more and progress_kept.due():
                keep()
        if r.glass_done:
            notes.append(f"glass samples: the glass went on to {spp + r.glass_done} samples" + (f" (tile {i + 1} of {len(tiles)})" if len(tiles) > 1 else ""))
        if (part_stays or i + 1 < len(tiles)) and spent() > KEEP_FROM:  # this one is done, the picture is not
            keep()
        times.append(spent())

    see, quality = {"color and normals": "both", "colour": "albedo", "nothing": "none"}[g["denoise_guides"]], g["denoise_quality"]

    def renderer(sc, tile: bool):
        r = kept.renderer(sc, layers_wanted, spectral, lambda: FilmRenderer(sc, "vulkan", device=device or _card(), passes=layers_wanted, spectral=spectral, guides=True))
        r.tile = tile
        return r

    try:
        denoised, layers = False, None
        if len(tiles) == 1:
            r = renderer(scene, False)
            sample(r, 0)
            raw = r.image("srgb").astype(np.float64)
            img = raw
            cover = r.alpha() if r.has_alpha else None
            if settings.denoise:
                try:
                    img = r.denoised("srgb", quality=quality, see=see, prefilter=g["denoise_prefilter"]).astype(np.float64)
                    denoised = True
                except Exception as e:  # noqa: BLE001 - no denoiser installed: the raw render
                    notes.append(f"not denoised: {e}")
        else:
            raw = cover = albedo = normal = None
            for i, (x, y) in enumerate(tiles):
                r = renderer(T.part_of(scene, x, y, tw, th), True)
                sample(r, i)
                mine = r.image("srgb").astype(np.float64)
                raw = T.put(raw, mine, x, y, width, height)
                if r.has_alpha:
                    cover = T.put(cover, r.alpha(), x, y, width, height)
                if settings.denoise and see != "none":
                    a_, n_ = r.denoise_guides()
                    albedo, normal = T.put(albedo, a_, x, y, width, height), T.put(normal, n_, x, y, width, height)
                if layers_wanted:
                    from orrunrender.slang.aov import layers_of

                    got = layers_of(r, spp, int(settings.seed), combined=mine, transparent=g["transparent"])
                    if layers is None:
                        layers = replace(got, width=width, height=height, passes={}, crypto={})
                    for k, (a_, how) in got.passes.items():
                        layers.passes[k] = (T.put(layers.passes[k][0] if k in layers.passes else None, a_, x, y, width, height), how)
                    for k, (a_, names) in got.crypto.items():
                        layers.crypto[k] = (T.put(layers.crypto[k][0] if k in layers.crypto else None, a_, x, y, width, height), names)
            assert raw is not None  # (there is always at least one tile)
            img = raw
            if settings.denoise:
                try:
                    from orrunrender import oidn

                    img = oidn.denoise(raw.astype(np.float32), albedo, normal if see == "both" else None, hdr=True, quality=quality,
                                       prefilter=g["denoise_prefilter"]).astype(np.float64)
                    denoised = True
                except Exception as e:  # noqa: BLE001 - no denoiser installed: the raw render
                    notes.append(f"not denoised: {e}")
        bare = raw
        clean = img
        lens = glare_of(settings)
        if lens is not None:
            from orrunrender import glare as lens_glare

            img = lens_glare.apply(img, lens).astype(np.float64)
        if g["film_exposure"] != 1.0:
            raw, img, clean = (x * g["film_exposure"] for x in (raw, img, clean))
        texts = {k: str(v) for k, v in (info or {}).items() if v not in (None, "")} if g["metadata"] else {}
        texts.update({"samples": str(out["spp"]), "seconds": f"{time.perf_counter() - t0:.1f}"} if texts else {})
        if texts and g["note"]:
            texts["note"] = g["note"]
        part: tuple | None = scene.camera.film.region if whole and scene.camera.film is not None and scene.camera.film.region else None

        def placed(a):  # a region, in its place in the whole picture
            if part is None or not whole:
                return a
            out_ = np.zeros((whole[1], whole[0], *a.shape[2:]), a.dtype)
            out_[part[1]:part[1] + a.shape[0], part[0]:part[0] + a.shape[1]] = a
            return out_

        if part is not None:
            cover = np.ones(img.shape[:2], np.float32) if cover is None else cover
        if exr is not None:
            from orrunrender.aov import Layers

            from .picture import write_exr

            if layers_wanted:
                if layers is None:
                    from orrunrender.slang.aov import layers_of

                    layers = layers_of(r, spp, int(settings.seed), combined=img, transparent=g["transparent"])
                else:  # put together from tiles, whose Combined is the raw one
                    rgba = layers.passes["Combined"][0].astype(np.float64)
                    rgba[..., :3] += img - bare
                    layers.passes["Combined"] = (rgba.astype(np.float32), "RGBA")
                if g["film_exposure"] != 1.0:
                    for k in [k for k, (_a, how) in layers.passes.items() if how == "RGB" and k not in UNLIT]:
                        layers.passes[k] = (layers.passes[k][0] * np.float32(g["film_exposure"]), "RGB")
            else:
                layers = Layers(r.width, r.height, "srgb")
                layers.passes["Combined"] = (np.concatenate([img, np.ones_like(img[..., :1])], -1)
                                             .astype(np.float32), "RGBA")
            if cover is not None:
                rgba = layers.passes["Combined"][0].copy()
                rgba[..., 3] = cover
                layers.passes["Combined"] = (rgba, "RGBA")
            if lens is not None:  # what glare changed: Combined less this pass is the picture without it
                layers.passes["Glare"] = ((img - clean).astype(np.float32), "RGB")
            from .look_scene import HOLE

            more = extra_passes(scene, spp, int(settings.seed), device)
            if HOLE in more:  # Holdout: the picture's alpha is 0 there
                rgba = layers.passes["Combined"][0].copy()
                rgba[..., 3] *= 1.0 - np.clip(more.pop(HOLE).mean(-1), 0.0, 1.0)
                layers.passes["Combined"] = (rgba, "RGBA")
            for name, extra_img in more.items():
                layers.passes[name] = (extra_img.astype(np.float32), "RGB")
            if denoised:
                layers.passes["Noisy Image"] = (raw.astype(np.float32), "RGB")
            if part is not None:
                layers.passes = {k: (placed(a), how) for k, (a, how) in layers.passes.items()}
                layers.crypto = {k: (placed(a), names) for k, (a, names) in layers.crypto.items()}
            Path(exr).parent.mkdir(parents=True, exist_ok=True)
            write_exr(exr, layers, g, texts)
            out["exr"] = str(exr)
            depth = layers.passes.get("Depth")
            if depth is not None and (seen := depth[0][depth[0] > 0.0]).size:
                out["near"] = float(np.quantile(seen, 0.002))
        shown = placed(np.asarray(img))
        cover = None if cover is None else placed(cover)
        if png is not None:
            write_picture(png, shown, settings, exposure, view, display, cover, {**(info or {}), "samples": out["spp"], "seconds": f"{time.perf_counter() - t0:.1f}"},
                          texts)
            out["png"] = str(png)
        out["image"] = shown
        out["alpha"] = cover
        if progress_kept is not None and not part_stays:
            progress_kept.clear()
    except BaseException:
        kept.close()
        raise
    finally:
        kept.close() if one else kept.done()
    out.update(seconds=round(time.perf_counter() - t0, 2), denoised=denoised, notes=notes)
    return out


UNLIT = ("Normal", "Albedo", "Denoising Albedo", "Denoising Normal", "Diffuse Color", "Glossy Color", "Transmission Color", "Position", "Vector", "UV")


def apply_options(scene, g: dict) -> None:
    """The render options the renderer itself reads, onto its scene (``g``: every option, core/render_options.full)."""
    from orrunrender.scene import Controls

    def most(name):
        return None if g[name] < 0 else int(g[name])

    c = Controls(transparent=g["transparent"], transparent_glass=g["transparent_glass"], glass_roughness=g["glass_roughness"],
                 diffuse=most("bounces_diffuse"), glossy=most("bounces_glossy"), transmission=most("bounces_glass"), volume=most("bounces_volume"),
                 transparency=most("bounces_clear"), min_bounces=int(g["min_bounces"]), reflective_caustics=g["reflective_caustics"],
                 refractive_caustics=g["refractive_caustics"], filter_glossy=float(g["filter_glossy"]), light_threshold=float(g["light_threshold"]),
                 ao_bounces=int(g["ao_bounces"]), ao_distance=float(g["ao_distance"]), ao_factor=float(g["ao_factor"]))  # fmt: skip
    if c != Controls():
        scene.controls = c


def write_picture(path, img, settings: Settings, exposure: float, view: str, display: str, alpha=None, info=None, texts=None) -> None:
    """Scene light as the display picture in the format of ``path``'s ending, text burned in."""
    from . import picture as P
    from ..core import render_options as RO

    g = RO.full(settings.options)
    if Path(path).suffix.lower() == ".png" and not RO.slim(g) and alpha is None and not texts:
        return _write_png(path, img, exposure, view, display)
    if alpha is not None and Path(path).suffix.lower() in P.WITH_ALPHA:
        img = P.own_colour(img, alpha)
    a = P.to_display(img, view, exposure, display, g)
    if g["burn_in"]:
        a = P.burn(a, P.burn_line(g, info or {}), g["burn_size"])
        alpha = burned_cover(alpha, a, g)
    return P.write(path, a, g, alpha if g["transparent"] or alpha is not None else None, texts)


def burned_cover(alpha, picture, g: dict):
    """``alpha`` with the burned-in text in it: that shows on an empty sky too."""
    if alpha is None:
        return None
    n = len(picture)
    return np.maximum(alpha, (picture.max(-1) > 0.9) * (np.arange(n)[:, None] > n * (1.0 - 0.03 * g["burn_size"])))


def _render_pair(scene, settings, lens: dict, exr, png, exposure, view, device, progress, cancelled, display, info, whole, kept=None) -> dict:
    """Both eyes of a 3D pair: separate files with _L and _R before the ending, or one display picture made of both."""
    from ..camera import optics
    from ..core import render_options as RO
    from . import picture as P

    g = RO.full(settings.options)
    how = g["stereo_files"]
    eyes = eye_cameras(scene.camera, lens)
    beside = {s: eye_cameras(c, lens) if (c := getattr(scene, f"camera_{s}", None)) is not None else None for s in ("prev", "next")}
    got: dict[str, dict] = {}
    spp = int(settings.spp)
    mine = kept is None
    kept = Kept() if kept is None else kept
    for k, side in enumerate(("left", "right")):
        sc = copy.copy(scene)
        sc.camera, sc._one_eye = eyes[side], True
        for s, pair in beside.items():
            if pair is not None:
                setattr(sc, f"camera_{s}", pair[side])
        tag = "_L" if side == "left" else "_R"
        step = None if progress is None else (lambda d, n, k=k: progress((k * n + d) // 2, n))
        got[side] = render_scene(sc, settings, _tagged(exr, tag), _tagged(png, tag) if how == "separate files" else None, exposure, view, device, step,
                                 cancelled, display, {**(info or {}), "eye": side}, whole, kept, part_stays=side == "left")
    if mine:
        kept.close()
    one, two = got["left"], got["right"]
    if left := one.get("exr") or one.get("png"):
        from . import tiles as T

        T.Progress(T.folder_for(left), str).clear()
    out = {**one, "spp": spp, "seconds": round(one["seconds"] + two["seconds"], 2), "notes": list(dict.fromkeys([*one["notes"], *two["notes"]])),
           "right": {k: two[k] for k in ("exr", "png") if k in two}, "eyes": (one["image"], two["image"])}
    out["notes"] += optics.strain(lens, math.tan(math.radians(0.5 * scene.camera.fov_deg)), one.get("near"))
    if png is not None and how != "separate files":
        view = settings.view if view is None else view
        display = settings.display if display is None else display
        covers = [a for s in ("left", "right") if (a := got[s].get("alpha")) is not None]
        cover = None
        if covers and Path(png).suffix.lower() in P.WITH_ALPHA:
            cover = P.pair(*(np.repeat(c[..., None], 3, -1) for c in covers), how).max(-1)  # (coloured glasses mix both eyes in one pixel)
            for s, c in zip(("left", "right"), covers, strict=True):
                got[s]["image"] = P.own_colour(got[s]["image"], c)
        both = P.pair(*(P.to_display(got[s]["image"], view, exposure, display, g) for s in ("left", "right")), how)
        if g["burn_in"]:
            both = P.burn(both, P.burn_line(g, {**(info or {}), "samples": out["spp"]}), g["burn_size"])
            cover = burned_cover(cover, both, g)
        P.write(png, both, g, cover, {k: str(v) for k, v in (info or {}).items()} if g["metadata"] else None)
        out["png"] = str(png)
    return out


def _tagged(path, tag: str):
    return None if path is None else str(Path(path).with_name(Path(path).stem + tag + Path(path).suffix))


def extra_passes(scene, spp: int, seed: int = 0, device=None) -> dict[str, np.ndarray]:
    """The AOV Output nodes' pictures: the scene once more with those values as its only light, seen straight on."""
    from orrunrender.scene import Material
    from orrunrender.slang import FilmRenderer

    from .look_scene import HOLE

    out = {}
    dark = Material(name="dark", albedo=(0.0, 0.0, 0.0))
    for name, mats in sorted(getattr(scene, "look_passes", {}).items()):
        img: Any = 0.0
        for k, sign in enumerate((1.0,) if name == HOLE else (1.0, -1.0)):
            sc = copy.copy(scene)
            sc.materials = [replace(dark, name=m.name, graph=mats[i][k]) if i in mats else replace(dark, name=m.name, opacity=m.opacity)
                            for i, m in enumerate(scene.materials)]
            sc.lamps, sc.volumes, sc.glows, sc.energy, sc.portals, sc.hole, sc.stars, sc.night = [], [], [], [], [], None, None, None
            sc.environment, sc.env_map, sc.sky, sc.wet, sc.max_bounces = (0.0, 0.0, 0.0), None, None, None, -1  # (nothing past the first hit)
            r = FilmRenderer(sc, "vulkan", device=device)
            try:
                r.render(min(spp, 64), seed=seed, _image=False)
                img = img + sign * r.image("srgb").astype(np.float64)
            finally:
                r.close()
        out[name] = img
    return out


class Cancelled(RuntimeError):
    pass


def _write_png(path, img, exposure: float, view: str, display: str = "sRGB") -> None:
    from orrunrender.display import to_display8
    from orrunrender.metrics import write_png  # no Pillow: the installed app doesn't ship it

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    img8 = np.ascontiguousarray(to_display8(np.asarray(img, np.float64), view, float(exposure), display)[..., :3])
    write_png(str(path), img8)


VIDEOS = (".mp4", ".mov", ".mkv", ".webm")


def video_path(pattern: str, base=None) -> str | None:
    """Where a video output goes (None when the output is pictures): the pattern without its # places."""
    p = Path(pattern).expanduser()
    if p.suffix.lower() not in VIDEOS:
        return None
    p = p.with_name((p.stem.replace("#", "").rstrip("_-. ") or "video") + p.suffix)
    return str(p if p.is_absolute() else Path(base if base else Path.home()) / p)


def join_video(path, pngs: list[str], fps: float, options: dict | None = None, texts: dict | None = None, lines=()) -> str:
    """The rendered frames ``pngs`` as one video; the frames go once the video is written. A 3D pair kept in separate files
    makes two, name_L and name_R; the left one is returned. ``lines``: what characters say in it (audio.voice.onto_video.lines_of)."""
    from . import picture as P

    if pngs and not Path(pngs[0]).exists() and Path(_tagged(pngs[0], "_L")).exists():
        return [join_video(_tagged(path, tag), [_tagged(p, tag) for p in pngs], fps, options, texts, lines) for tag in ("_L", "_R")][0]

    def on_black(a):  # a video has no see-through part
        return a[..., :3] if a.shape[-1] < 4 else a[..., :3] * a[..., 3:]

    voices = None
    if lines:
        from ..audio.voice.onto_video import mix

        options = dict(options or {})
        voices = Path(path).with_name(Path(path).stem + "_voices.wav")
        try:
            options["video_sound"] = str(mix(lines, len(pngs) / fps, voices, options.get("video_sound", "")))
        except (OSError, ValueError) as e:
            raise P.PictureError(f"the video's sound can't be put together: {e}") from None
    try:
        P.write_video(path, (on_black(P.read_png(p)) for p in pngs), fps, options, texts)
    finally:
        if voices is not None:
            voices.unlink(missing_ok=True)
    for p in pngs:
        Path(p).unlink(missing_ok=True)
    for d in {Path(p).parent for p in pngs}:
        if d.name.endswith("_frames") and not any(d.iterdir()):
            d.rmdir()
    return str(path)


def output_paths(pattern: str, frame: int, many: bool = False, base=None) -> tuple[str | None, str]:
    """(exr or None, png) for one frame of the render output ``pattern``: ``#`` is the frame number (``many``:
    a pattern without ``#`` gets ``_####``, so frames never overwrite each other); a relative pattern is inside
    ``base`` (the renders folder; default the home folder, as the app's while its preference is empty)."""
    film = Path(pattern).suffix.lower() in VIDEOS
    p = Path(pattern.replace("#", "") if film else frame_path(pattern, frame) if "#" in pattern or many else pattern).expanduser()
    if film:
        p = p.with_name((p.stem.rstrip("_-. ") or "video") + p.suffix)
    if not p.is_absolute():
        p = Path(base if base else Path.home()) / p
    if p.suffix.lower() == ".exr":
        return str(p), str(p.with_suffix(".png"))
    if p.suffix.lower() in VIDEOS:  # its frames, put together at the end (join_video)
        return None, str(p.with_name(p.stem + "_frames") / f"{frame:06d}.png")
    return None, str(p)


def frame_files(exr, png, lens: dict | None, options: dict) -> list[str]:
    """The files that make up one finished frame: the layered EXR, or the picture when there is none; one for each eye of a 3D pair
    that is kept as two."""
    one = exr or png
    pair = (lens or {}).get("stereo", "off") != "off" and (exr is not None or options.get("stereo_files", "separate files") == "separate files")
    return [str(_tagged(one, "_L")), str(_tagged(one, "_R"))] if pair else [str(one)]


def frame_path(pattern: str, frame: int) -> str:
    """``renders/shot_####.exr`` -> ``renders/shot_0012.exr`` (Blender's # padding; no # adds _####)."""
    p = str(pattern)
    if "#" not in p:
        stem, dot, ext = p.rpartition(".")
        p = f"{stem}_####.{ext}" if dot else f"{p}_####"
    n = p.count("#")
    i = p.index("#")
    return p[:i] + f"{frame:0{n}d}" + p[i + n:]


def with_settings(shot: Shot, **kw) -> Shot:
    return replace(shot, **kw)


# -- hair -----------------------------------------------------------------------------------------------------------
def strands_from_segments(segs, width: float = 7.0e-5, name: str = "hair"):
    """Fibres drawn as line segments (pairs of points, the viewport's hair) back as curves: consecutive segments
    that share an end are one fibre. ``width``: fibre diameter (m)."""
    from orrunrender.strands import Strands

    p = np.asarray(segs, np.float64).reshape(-1, 2, 3)
    if not len(p):
        return None
    joined = np.r_[False, np.all(np.abs(p[1:, 0] - p[:-1, 1]) < 1e-9, axis=1)]
    starts = np.flatnonzero(~joined)
    ends = np.r_[starts[1:], len(p)]
    pts, counts = [], []
    for a, e in zip(starts, ends, strict=True):
        pts.append(np.concatenate([p[a:e, 0], p[e - 1:e, 1]]))
        counts.append(e - a + 1)
    pts = np.concatenate(pts)
    return Strands(pts, np.asarray(counts), np.full(len(pts), float(width)), basis="linear", name=name)


def own_pigment(strands, geo) -> None:
    """Gives fibres the pigment and shine a Hair Color node set (fibres without one keep the renderer's own hair)."""
    from ..character.skin_nodes import HAIR_ATTRS

    if geo is None or not all(geo.has_attrib("prim", k) for k in HAIR_ATTRS):
        return
    of = np.stack([np.asarray(geo.read("prim", k), float).reshape(-1) for k in HAIR_ATTRS], 1)
    if len(of) == len(strands.counts):
        strands.hair = of


# -- headless: the engine's own state ---------------------------------------------------------------------------------
def shot_from_engine(engine, camera: ShotCamera | None = None, look=None, field_cells: int = 256,
                     frame: int | None = None) -> Shot:
    """What the engine holds now (built and stepped, or the start state), as a Shot: every particle of the fluid,
    the gas solver's full grids, the display node's field (its full bake) or mesh. ``look``: the scene's lighting by
    default (its viewport studio when it has none; docs/plans/lighting.md). ``frame``: the time of the node geometry when
    it isn't the simulation's (nothing is simulated)."""
    from ..core.lighting_commands import scene_look
    from ..weather.cover import adapted
    from ..core.snapshot import snapshot

    from ..core.attach import carry_look

    sim = engine.sim
    snap = snapshot(engine, full=True)
    now = int(getattr(sim, "frame", 0) or 0) if frame is None else int(frame)
    look = carry_look(look if look is not None else scene_look(engine.scene), engine.scene, now, engine.motion)
    shot = Shot(scene=engine.scene, snap=snap, look=adapted(look, snap), camera=camera, frame=now)
    gas = sim.solvers.get("gas") if sim is not None else None
    if gas is not None and getattr(gas, "gas", None) is not None:
        shot.gas_volume = gas.volume()
    shot.cloud_volume = snap.cloud_volume
    try:
        disp = engine.node_status(shot.frame).get("display")
    except Exception:  # noqa: BLE001 - no graph: nothing displayed
        disp = None
    if disp and any(e["from"] == disp and e["in"] == "curve" and engine.scene.graph["nodes"][e["to"]]["type"] == "fissure"
                    for e in engine.scene.graph["links"]):
        disp = None  # the line a crack follows is a guide to edit, not a thing in the picture
    for name, (segs, _rgb) in (getattr(snap, "hair", None) or {}).items():  # simulated hair
        if name in (snap.characters or {}):  # a character's own: _characters draws all of it
            continue
        st = strands_from_segments(segs, name=name)
        if st is not None:
            shot.strands.append(st)
    from ..core import scene_objects as SO

    shot_outputs(shot, engine)
    if disp and SO.display_shown(engine.scene.graph, "render"):
        object_items(shot, disp, engine, field_cells)
    for k in SO.shown(engine.scene.graph or {"nodes": {}}, "render"):
        object_items(shot, k, engine, field_cells)
    return shot


def object_items(shot: Shot, node: str, engine, field_cells: int = 256) -> None:
    """What one node of the scene makes, into ``shot``: its field's full bake, or its geometry."""
    try:
        items = field_items(engine, node, shot.frame, field_cells)
        if items is not None:
            shot.fields.extend(items)
        else:
            displayed_items(shot, node, engine)
    except Exception as e:  # noqa: BLE001 - one broken object: the rest still renders, and the notes say which
        shot.notes.append(f"{node}: missing from the picture ({e})")


def night_picture(night: dict, sun_taken: bool, width: int = 4096) -> tuple[list[dict], np.ndarray]:
    """What a renderer without our night sky needs of it: (the moons' light as lamps of a look, the sky as an equirect
    picture (h, w, 3) in linear light, rows from the top)."""
    from orrunrender import night as N

    n = N.plain(night)
    return N.lamps(n, sun_taken), N.picture(n, width)


def field_items(engine, node: str, frame: float, field_cells: int = 256) -> list[FieldItem] | None:
    """The field that ``node`` makes at ``frame`` (its full bake); None when it makes none."""
    from ..core.field_nodes import view_bricks
    from ..core.import_nodes import store_instances, textured_parts
    from ..core.move_nodes import unmoved
    from ..paint.export import whole_picture

    try:
        f = engine.field(node, frame=frame, graph=whole_picture(engine.scene.graph))  # paint_show is for looking
    except Exception:  # noqa: BLE001 - not a field node
        return None
    if f is None:
        return None
    parts = textured_parts(f, ground=True)  # imports and painted fields: their own tiles, as the app's Render Image
    if parts is not None:  # an assembly (a multi-mesh glTF) has no bricks of its own: draw its parts
        return [FieldItem(node, parts=[x for st, m in parts for x in store_instances(st, m)],
                          land=any(getattr(st, "terrain_tile", None) is not None for st, _m in parts))]
    f, matrix = unmoved(f)  # what Move carries is baked once and placed, not baked again at every frame
    near = field_near(engine, node, frame) if matrix is not None else None
    solids = assembly_items(f, node, matrix, near=near)
    if solids is not None:
        return solids
    return [FieldItem(node, store=view_bricks(f, field_cells, True), matrix=matrix, near=near)]


def assembly_items(f, node: str, matrix=None, colour=None, near: tuple | None = None) -> list[FieldItem] | None:
    """The parts of a Field Parts assembly, each its own bricks in its own material; None for any other field. ``colour``:
    of a shape beside the parts. ``matrix`` and ``near``: where Move has them, and a frame before and after."""
    from ..assembly.view import items

    got = items(f, node)
    if got is None:
        return None
    more = {} if colour is None else {"colour": colour}

    def put(by, M):
        return M if by is None else np.asarray(by, float) @ M

    return [FieldItem(name, store=store, matrix=put(matrix, M), material=look, near=None if near is None else tuple(put(m, M) for m in near),
                      owner=node, **more) for name, store, M, look in got]


def field_near(engine, node: str, frame: float) -> tuple | None:
    """Where Move has the node's field a frame before and a frame after ``frame``."""
    from ..core.move_nodes import unmoved

    try:
        a, b = (unmoved(engine.field(node, frame=float(frame) + d))[1] for d in (-1.0, 1.0))
    except Exception:  # noqa: BLE001 - it doesn't cook there: drawn sharp
        return None
    return None if a is None or b is None else (a, b)


def _by_material(name: str, P: np.ndarray, tris: np.ndarray, geo, prim: np.ndarray) -> list[MeshItem]:
    """The faces as one mesh for each material: the scene's physical ones (``material``), a file's as the file says it
    looks, and plastic for the rest."""
    from ..core.file_nodes import face_materials

    fast = np.asarray(geo.read("point", "velocity"), float) if geo.has_attrib("point", "velocity") and len(P) == geo.count("point") else None
    if not any(geo.has_attrib("prim", k) for k in ("material", "file_material")):
        return [MeshItem(name, P, tris, material="plastic", speed=fast)]
    which, found = face_materials(geo)
    of_tri, out = which[prim], []
    for k in np.unique(of_tri):
        t = tris[of_tri == k]
        what, m = found[k] if k >= 0 else ("", None)
        if m is None:
            out.append(MeshItem(f"{name}.{what}" if what else name, P, t, material=what or "plastic", speed=fast))
        else:  # on a neutral surface, not on the scene's material that happens to have the same name
            values = {"metallic": m.metallic, "roughness": m.roughness, "opacity": m.opacity}
            if any(m.emission):
                values |= {"emission_color": tuple(m.emission), "emission_strength": 1.0}
            out.append(MeshItem(f"{name}.{what}", P, t, material="plastic", colour=m.colour, values=values, speed=fast))
    return out


LIGHT_FROM = 100_000  # triangles in all: below this, copies are simply laid out
ALONE_FROM = 5_000  # triangles: a thing larger than this that stands in one place only is placed too, not glued to the others
LAID_LIGHTS = 1_000_000  # things that give light are laid out up to here, because only then does the renderer aim at them


def _all_used(at, n: int) -> bool:
    seen = np.zeros(n, bool)
    seen[at] = True
    return bool(seen.all())


def _stays_one(shot: Shot, thing, k: int) -> bool:
    """Whether the renderer draws this thing at its ``k`` places from one mesh. Hair, points, curves and filled shapes are laid out."""
    from ..core import looks as L
    from ..core.effects import effect_prims
    from ..core.look_nodes import looks_on

    faces = thing.count("prim")
    if not faces or not thing.prim_closed.all() or effect_prims(thing).any():
        return False
    tris = int(np.maximum(np.diff(thing.prim_start) - 2, 0).sum()) * k
    if tris < (LIGHT_FROM if k > 1 else ALONE_FROM) or not _all_used(thing.vertex_point, thing.count("point")):
        return False
    texts = list(looks_on(thing).values())
    if thing.has_attrib("prim", "material"):
        texts += [shot.looks[k] for k in {str(x) for x in np.unique(thing.read("prim", "material").astype(str))} & set(shot.looks)]
    shaders = [L.load(t)[0] for t in texts]
    if any(s.volume is not None for s in shaders):
        return False
    return tris > LAID_LIGHTS or not any(s.emit is not None for s in shaders)


def _copies(shot: Shot, name: str, m) -> list:
    """A thing that is drawn many times, as meshes with copies."""
    alone = Shot(shot.scene)
    geometry_items(alone, name, m.geo)
    for item in alone.meshes:
        item.copies = m.M
        item.copy_speed = m.attrs.get("velocity")
        if item.look:
            from ..core import looks as L
            from .look_scene import wanted

            need = wanted(L.load(item.look)[0]) - set(item.attrs)
            item.copy_attrs = {k: np.asarray(v, float) for k, v in m.attrs.items() if k in need}
            if "Cd" in item.copy_attrs:
                item.copy_attrs["Cd"] = np.clip(item.copy_attrs["Cd"], 0.0, None) ** 2.2
    return alone.meshes


def geometry_items(shot: Shot, name: str, geo) -> None:
    """A node's geometry into ``shot``: its surfaces by material, its hair, and its particles, curves and effects."""
    from ..core.effects import fibre_segments, surface_triangles
    from ..core.instances import light

    if geo is None or not geo.count("point"):
        return
    if geo.refs:
        shot.held.append(geo)
    geo, many = light(geo, lambda thing, k: _stays_one(shot, thing, k))
    if many:
        with ThreadPoolExecutor(min(8, os.cpu_count() or 1)) as pool:
            for got in pool.map(lambda a: _copies(shot, f"{name}.{a[0] + 1}", a[1]), enumerate(many)):
                shot.meshes += got
    if geo is None or not geo.count("point"):
        return
    if geo.count("prim") and geo.has_attrib("prim", "kind") and not geo.prim_closed.any():
        st = strands_from_segments(fibre_segments(geo, geo.count("point"))[0], name=name)
        if st is not None:
            own_pigment(st, geo)
            shot.strands.append(st)
    elif geo.count("prim"):
        if geo.has_attrib("prim", "look"):
            from .look_scene import meshes

            shot.meshes += meshes(name, geo)
            shot.effects.append((name, geo))
            return
        tris, prim = surface_triangles(geo)
        if len(tris):
            shot.meshes.extend(_by_material(name, np.asarray(geo.P, float), tris, geo, prim))
    shot.effects.append((name, geo))


def named_looks(engine, shot: Shot) -> dict[str, str]:
    """{material name: look} of the scene's Material Output nodes that have a name."""
    from ..core.look_nodes import looks_on
    from ..core.scene_view import final

    out = {}
    for k, n in ((engine.scene.graph or {}).get("nodes") or {}).items():
        name = str((n.get("params") or {}).get("name", "")).strip() if n.get("type") == "look_output" else ""
        if not name or n.get("flags", {}).get("bypass"):
            continue
        try:
            import json

            with final():
                geo = engine.geometry(k, frame=shot.frame)
            for text in looks_on(geo).values():
                if json.loads(text).get("name") == name:
                    out[name] = text
        except Exception as e:  # noqa: BLE001 - a broken look: the material shows without it
            shot.notes.append(f"{k}: this look is missing from the picture ({e})")
    return out


def shot_outputs(shot: Shot, engine) -> None:
    """What the scene's Effect Output nodes carry at the shot's frame, into ``shot``."""
    from ..core.scene_view import final

    shot.looks |= named_looks(engine, shot)
    for k in engine.effect_outputs():
        try:
            with final():
                geo = engine.geometry(k, frame=shot.frame)
            geometry_items(shot, k, geo)
        except Exception as e:  # noqa: BLE001 - a broken effect: the rest still renders
            shot.notes.append(f"{k}: this effect is missing from the picture ({e})")


def displayed_items(shot: Shot, node: str, engine) -> None:
    """The displayed node's geometry into ``shot`` (after :func:`shot_outputs`), unless an effect already draws it."""
    from ..core.effects import carried
    from ..core.scene_view import final

    if any(k == node for k, _g in shot.effects):
        return
    bad = engine.node_status(shot.frame)["nodes"].get(node, {})
    if bad.get("error") or bad.get("upstream_error"):
        shot.notes.append(f"{node}: missing from the picture ({bad.get('error') or bad['upstream_error']})")
        return
    with final():
        geo = engine.geometry(node, frame=shot.frame)
    if geo is not None and not carried(geo, [g for _k, g in shot.effects] + shot.held):
        geometry_items(shot, node, geo)


# -- the render worker process ----------------------------------------------------------------------------------------
def worker_env() -> dict[str, str]:
    """The environment a final render's child process starts with (it shares the compiled GPU programs)."""
    from orrunrender.slang.renderer import worker_env as env

    return env()


def write_job(path, scene, settings: Settings, exr=None, png=None, exposure: float = 0.0, view: str | None = None,
              display: str | None = None, **more) -> Path:
    """A render job for :func:`worker_main` (the app's ``--render`` process): the scene and where it goes."""
    import pickle

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as fh:
        pickle.dump({"scene": scene, "settings": settings, "exr": None if exr is None else str(exr),
                     "png": None if png is None else str(png), "exposure": float(exposure), "view": view,
                     "display": display, **more}, fh, protocol=pickle.HIGHEST_PROTOCOL)
    return path


STOP_FILE = "stop"  # beside the job files: the worker keeps what it has of its picture and ends


def worker_main(argv: list[str]) -> int:
    """Render the job files named in ``argv`` one after another, on this process's own GPU device (SlangPy holds
    Python's lock while it waits on the GPU, so the app renders in a child process). Prints ``RENDER_PROGRESS
    <job> <done> <spp>`` and ``RENDER_DONE <json>`` (or ``RENDER_FAILED <json>``) per job."""
    from contextlib import closing

    with one_card(), closing(Kept()) as kept:
        return _work(argv, kept)


def _work(argv: list[str], kept: Kept) -> int:
    import json
    import pickle
    import sys

    from ..core import render_options as RO

    if not argv:
        print("usage: --render <job.pkl> [...]", file=sys.stderr)
        return 2
    failed = 0
    stop = Path(argv[0]).parent / STOP_FILE
    for i, path in enumerate(argv):
        made: list = []
        if stop.exists():
            return 3
        try:
            with open(path, "rb") as fh:
                job = pickle.load(fh)  # noqa: S301 - our own job file, written by write_job in the parent
            files, options = job.get("files") or [], Settings.of(job["settings"]).options
            if files and not RO.claim(files, options):  # another machine has it
                print("RENDER_DONE " + json.dumps({"job": i, "exr": job["exr"], "png": job["png"], "kept": True, "notes": [], "seconds": 0.0}), flush=True)
                continue
            made = files
            res = render_scene(job["scene"], Settings.of(job["settings"]), job["exr"], job["png"], job["exposure"],
                               job["view"], progress=lambda d, n, i=i: print(f"RENDER_PROGRESS {i} {d} {n}",
                                                                              flush=True),
                               display=job.get("display"), info=job.get("info"), whole=job.get("whole"), kept=kept,
                               cancelled=stop.exists)
            for k in ("image", "alpha", "eyes"):
                res.pop(k, None)
            if job.get("video"):  # the last frame of a video: put it together
                v = job["video"]
                res["video"] = join_video(v["path"], v["frames"], v["fps"], Settings.of(job["settings"]).options, job.get("info"), v.get("lines", ()))
            print("RENDER_DONE " + json.dumps({"job": i, **res}), flush=True)
        except Cancelled:
            RO.unclaim(made)
            return 3
        except Exception as e:  # noqa: BLE001 - reported to the app; the next job still runs
            failed += 1
            RO.unclaim(made)
            kept.close()  # (before the device it is on)
            drop_card()
            print("RENDER_FAILED " + json.dumps({"job": i, "error": f"{type(e).__name__}: {e}"}), flush=True)
    return 1 if failed else 0
