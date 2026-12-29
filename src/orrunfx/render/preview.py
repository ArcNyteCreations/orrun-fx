# SPDX-License-Identifier: GPL-3.0-or-later
"""Pictures for agents: the scene, a run of frames, a before/after pair and the node graph, as PNG files.

Everything here draws into a QImage with QPainter, off-screen: no window, no GPU, so a headless agent, CI and
the app's worker thread can all call it. The pictures favour what a vision model reads well: flat shading,
strong outlines, object names written next to the objects, and a caption strip with the frame and counts.
Every picture is returned as ``{"image": path, "width", "height", "caption", ...}`` (the image convention in
docs/AGENTS.md); the MCP layer attaches the PNG so the agent sees it.
"""

from __future__ import annotations

import itertools
import math
import os
import tempfile
import threading
from pathlib import Path

import numpy as np

MAX_EDGE = 1568  # Claude's vision works at up to this many pixels on the long edge; more is downscaled anyway
MIN_EDGE = 128
MAX_PARTICLES = 40_000
MAX_TRIANGLES = 60_000
VIEWS = ("persp", "front", "side", "top")
_counter = itertools.count(1)
_lock = threading.Lock()

# colours (the app's theme, repeated so this module never needs the app)
BG_TOP, BG_BOTTOM = "#3d3d3d", "#303030"
GRID, GRID_MAJOR = "#474747", "#545454"
TEXT, TEXT_DIM = "#e6e6e6", "#a6a6a6"
RIGID, FLUID, ACTIVE, ERROR, OK = "#c9a7ff", "#4cc2ff", "#ffa028", "#ff8f9f", "#3ddc97"
CLOTH = ("#f2b880", "#8fd694", "#f28fb1", "#a0c4ff", "#ffd166", "#b5a1e0")  # one per cloth object, in order
HARDWARE, COLLIDER, SKIN = "#cfd6dc", "#7d8590", "#d9a38a"
MODEL = "#b8bec6"  # field models and brick objects: clay grey, so form reads first
MAX_SURFELS = 400_000  # surface cells drawn per picture (more are thinned evenly)


def ensure_qt():
    """A Qt application for fonts and images. Created off-screen when none exists (only from the main thread)."""
    from PySide6.QtCore import QCoreApplication

    app = QCoreApplication.instance()
    if app is not None:
        return app
    if threading.current_thread() is not threading.main_thread():
        from ..core.commands import CommandError

        raise CommandError("pictures need Qt started on the main thread (orrunfx-mcp does this at start)")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication  # not QGuiApplication: a widget window may come later in-process

    return QApplication(["orrunfx-images"])


def out_path(path: str | os.PathLike | None, stem: str) -> Path:
    """Where a picture goes: the caller's path, or a fresh file in the temp folder."""
    if path:
        if not isinstance(path, (str, os.PathLike)) or "\0" in str(path):
            from ..core.commands import CommandError

            raise CommandError("path must be a file path (text), or left out for a temp file")
        p = Path(path).expanduser()
        if p.suffix.lower() != ".png":
            p = p.with_suffix(".png")
    else:
        with _lock:
            n = next(_counter)
        p = Path(tempfile.gettempdir()) / "orrastra-images" / f"{stem}-{os.getpid()}-{n:04d}.png"
    p.parent.mkdir(parents=True, exist_ok=True)
    return p.resolve()


def clamp_size(width: int, height: int | None, aspect: float = 16 / 10) -> tuple[int, int]:
    from ..core.commands import CommandError

    if not isinstance(width, int) or isinstance(width, bool) or width < MIN_EDGE:
        raise CommandError(f"width must be a whole number of pixels, at least {MIN_EDGE}")
    if height is not None and (not isinstance(height, int) or isinstance(height, bool) or height < MIN_EDGE):
        raise CommandError(f"height must be a whole number of pixels, at least {MIN_EDGE}")
    h = height or round(width / aspect)
    s = min(1.0, MAX_EDGE / max(width, h))
    return max(MIN_EDGE, round(width * s)), max(MIN_EDGE, round(h * s))


def save(img, path: Path, caption: str, **extra) -> dict:
    if not img.save(str(path), "PNG"):
        from ..core.commands import CommandError

        raise CommandError(f"could not write {path}")
    return {"image": str(path), "width": img.width(), "height": img.height(), "caption": caption, **extra}


# -- the scene ---------------------------------------------------------------------------------------------
class _Cam:
    """The app's orbit camera (same views, same framing), without importing any widget code."""

    VIEWS = {"persp": (58.0, 24.0), "front": (90.0, 0.0), "side": (180.0, 0.0), "top": (90.0, 85.9)}

    def __init__(self, view: str, lo, hi, w: int, h: int):
        yaw, pitch = self.VIEWS[view]
        self.yaw, self.pitch, self.fov = math.radians(yaw), math.radians(pitch), math.radians(40.0)
        lo, hi = np.asarray(lo, float), np.asarray(hi, float)
        self.target = (lo + hi) / 2
        radius = max(float(np.linalg.norm(hi - lo)) / 2, 0.05)
        fov = min(self.fov, 2 * math.atan(math.tan(self.fov / 2) * w / h))  # fit the narrower side
        self.distance = radius / math.sin(0.5 * fov) * 1.08
        self.w, self.h = w, h
        self.mid = (0.5 * w, 0.5 * h)  # the pixel the camera looks at
        cp = math.cos(self.pitch)
        self.f = np.array([cp * math.cos(self.yaw), cp * math.sin(self.yaw), -math.sin(self.pitch)])
        self.r = np.cross(self.f, [0.0, 0.0, 1.0])
        self.r /= np.linalg.norm(self.r)
        self.u = np.cross(self.r, self.f)
        self.eye = self.target - self.f * self.distance
        self.s = 0.5 * h / math.tan(0.5 * self.fov)

    @classmethod
    def through(cls, cam: dict, w: int, h: int) -> _Cam:
        """A scene camera's own view ({eye, target, up, fov}, core/render_camera.py)."""
        self = cls("persp", (0, 0, 0), (1, 1, 1), w, h)
        self.eye, self.target = np.asarray(cam["eye"], float), np.asarray(cam["target"], float)
        f = self.target - self.eye
        self.distance = float(np.linalg.norm(f))
        self.f = f / self.distance
        r = np.cross(self.f, np.asarray(cam.get("up") or (0.0, 0.0, 1.0), float))
        self.r = r / np.linalg.norm(r) if np.linalg.norm(r) > 1e-9 else np.array([1.0, 0.0, 0.0])
        self.u = np.cross(self.r, self.f)
        self.fov = math.radians(float(cam["fov"]))
        self.s = 0.5 * h / math.tan(0.5 * self.fov)
        lens = cam.get("lens") or {}  # its shift, in picture widths
        self.mid = (w * (0.5 - float(lens.get("shift_x", 0.0))), 0.5 * h + w * float(lens.get("shift_y", 0.0)))
        return self

    def project(self, p):
        rel = np.atleast_2d(np.asarray(p, float)) - self.eye
        z = rel @ self.f
        zc = np.maximum(z, 1e-4)
        return np.stack([self.mid[0] + (rel @ self.r) / zc * self.s, self.mid[1] - (rel @ self.u) / zc * self.s], 1), z


_CORNERS = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], dtype=np.float64)
_FACES = (((0, 1, 3, 2), (-1, 0, 0)), ((4, 6, 7, 5), (1, 0, 0)), ((0, 4, 5, 1), (0, -1, 0)),
          ((2, 3, 7, 6), (0, 1, 0)), ((0, 2, 6, 4), (0, 0, -1)), ((1, 5, 7, 3), (0, 0, 1)))  # fmt: skip
_LIGHT = np.array([0.35, -0.5, 0.8]) / np.linalg.norm([0.35, -0.5, 0.8])


def _quat(q) -> np.ndarray:
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])  # fmt: skip


def _euler(deg) -> np.ndarray:
    ax, ay, az = np.radians(deg)
    cx, sx, cy, sy, cz, sz = math.cos(ax), math.sin(ax), math.cos(ay), math.sin(ay), math.cos(az), math.sin(az)
    rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return rz @ ry @ rx


def gather(engine, detail: int = 0, frame: float | None = None, focus: str = "", paint: bool = False) -> dict:
    """What is in the scene right now, as plain arrays: the one place that knows how solvers store state."""
    scene, sim = engine.scene, engine.sim
    out = {"boxes": [], "particles": None, "speeds": None, "radius": 0.0, "cloth": [], "colliders": [],
           "water_blocks": [], "warnings": []}  # fmt: skip
    solvers = sim.solvers if sim is not None else {}
    # rigid boxes: simulated transforms when built, start poses otherwise
    rigid = solvers.get("rigid")
    xf = rigid.body_transforms() if rigid is not None else None
    for i, b in enumerate(scene.rigid_boxes):
        if xf is not None and i < len(xf):
            out["boxes"].append((b.name, np.asarray(b.half_extents, float), xf[i, :3], _quat(xf[i, 3:]), RIGID))
        else:
            out["boxes"].append((b.name, np.asarray(b.half_extents, float), np.asarray(b.position, float),
                                 _euler(getattr(b, "rotation", (0, 0, 0))), RIGID))  # fmt: skip
    anim = solvers.get("anim")
    axf = anim.body_transforms() if anim is not None else None
    for i, b in enumerate(getattr(scene, "animated_boxes", [])):
        if axf is not None and i < len(axf):
            out["boxes"].append((b.name, np.asarray(b.half_extents, float), axf[i, :3], _quat(axf[i, 3:]), COLLIDER))
        elif b.keys:
            k = b.keys[0]
            out["boxes"].append((b.name, np.asarray(b.half_extents, float), np.asarray(k.position, float),
                                 _euler(getattr(k, "rotation", (0, 0, 0))), COLLIDER))  # fmt: skip
    water = solvers.get("liquid")
    if water is not None:
        here = water.flags() < 2
        out["particles"] = np.asarray(water.positions())[here]
        out["speeds"] = np.linalg.norm(water.velocities()[here], axis=1)
        out["radius"] = water.particle_radius()
    else:
        out["water_blocks"] = [(b.name, np.asarray(b.lo, float), np.asarray(b.hi, float)) for b in scene.liquid_bodies if b.flow == "body"]
    cloth = solvers.get("cloth")
    if cloth is not None:
        try:
            objects = getattr(cloth, "objects", {})
            for i, name in enumerate(objects):
                out["cloth"].append((name, np.asarray(cloth.positions(name), float),
                                     np.asarray(cloth.triangles(name), int), CLOTH[i % len(CLOTH)]))  # fmt: skip
            q = cloth.body_transforms()
            body_of = getattr(cloth, "body_of", {})
            for h in scene.hardware:
                if h.name in body_of and any(h.half_extents):
                    j = body_of[h.name]
                    out["boxes"].append((h.name, np.asarray(h.half_extents, float), q[j, :3], _quat(q[j, 3:]),
                                         HARDWARE))  # fmt: skip
        except Exception as e:  # noqa: BLE001 - a picture with a note beats no picture
            out["warnings"].append(f"cloth not drawn: {type(e).__name__}: {e}")
    else:
        for h in scene.hardware:
            if any(h.half_extents):
                out["boxes"].append((h.name, np.asarray(h.half_extents, float), np.asarray(h.position, float),
                                     _euler(h.rotation), HARDWARE))  # fmt: skip
    posed = set()
    try:  # characters, posed at this frame (the shared core's skin, or an imported package's body)
        from ..core.character_view import gather as characters

        for name, c in characters(engine).items():
            if c.get("mesh") is not None and len(c["mesh"]["triangles"]):
                out["cloth"].append((name, np.asarray(c["mesh"]["points"], float),
                                     np.asarray(c["mesh"]["triangles"], int), SKIN))  # fmt: skip
                posed.add(name)
            for part, x in (c.get("outfit") or {}).items():
                for panel, _fabric, ids in x["panels"]:
                    out["cloth"].append((f"{part}.{panel}" if panel else part, np.asarray(x["points"], float),
                                         np.asarray(x["triangles"], int)[ids], "#%02x%02x%02x" % tuple(round(255 * v) for v in x["colours"][panel])))  # fmt: skip
    except Exception as e:  # noqa: BLE001
        out["warnings"].append(f"characters not drawn: {type(e).__name__}: {e}")
    out["models"], out["shown"] = [], []  # (shown: the models drawn as triangles)
    try:  # field models (the displayed node) and brick objects: surface cells, as the viewport traces them
        _models(engine, out, detail, frame, focus, paint)
    except Exception as e:  # noqa: BLE001
        out["warnings"].append(f"models not drawn: {type(e).__name__}: {e}")
    for m in getattr(scene, "mesh_colliders", []):
        if m.name not in posed and m.points and m.triangles:
            out["colliders"].append((m.name, np.asarray(m.points, float) + np.asarray(m.position, float),
                                     np.asarray(m.triangles, int), COLLIDER))  # fmt: skip
    return out


def _models(engine, out: dict, detail: int = 0, frame: float | None = None, focus: str = "", paint: bool = False) -> None:
    """Brick objects, the node with the display flag and every other object that is shown, as surface cells (points,
    normals, cell size, colour) or, for a polygon node, triangles. ``detail``: cells across a field model (0: the quick store,
    which every model but ``focus`` gets when there is one). ``frame``: field models as they are then (None: the simulation's
    frame). ``paint``: in their own colours, paint layers included. Code mode's agents model with fields and bricks; they must
    see them headless too."""
    from ..unified import views
    from ..unified.gen import to_store

    for b in getattr(engine.scene, "bricks", []):
        st = views._resolved(to_store(engine.brick_gen(b["name"])))
        if not st.levels:
            continue
        lv = 0
        while lv + 1 < len(st.levels) and len(st.levels[lv]) * 64 > MAX_SURFELS:  # ~64 surface cells per brick
            lv += 1
        sv = views.surface(st, lv)
        if len(sv.P):
            out["models"].append((b["name"], np.asarray(sv.P, float), np.asarray(sv.N, float), float(sv.cell), MODEL))
    graph = engine.scene.graph or {"nodes": {}}
    from PySide6.QtGui import QColor

    from ..core import scene_objects as SO
    from ..core.nodegraph import type_for

    at = frame if frame is not None else engine.sim.frame if engine.sim is not None else 0
    first = graph.get("display")
    nodes = [first] if first in graph["nodes"] and SO.display_shown(graph) else []
    bare, owners = _bare(graph), SO.Owners(graph)
    for k in nodes + [k for k in SO.shown(graph) if k not in nodes]:
        if not any(s.type in ("field", "geometry") for s in type_for(graph["nodes"][k]).outputs):
            continue  # a body or a solver: drawn from the simulation
        name = owners.of(k) or k
        try:
            had, look = len(out["models"]), SO.look(graph, name)
            real = QColor.fromRgbF(*(min(1.0, max(0.0, float(c))) for c in look["colour"][:3])).name() if paint and look.get("colour") else None
            _model(engine, bare, k, name, look, detail if focus in ("", name) else 0, float(at), out, real)
            if paint and engine.paints(k, graph):
                for i in range(had, len(out["models"])):
                    n, P, N, cell, colour = out["models"][i]
                    if (c := _painted(engine, k, float(at), P, N)) is not None:
                        colour = c
                    else:
                        out["warnings"].append(f"{name}: its paint is not in this picture, because more was modelled after painting; show its Paint Surface node to see it")
                    out["models"][i] = (n, P, N, cell, colour)
        except Exception as e:  # noqa: BLE001 - one broken object must not hide the others
            out["warnings"].append(f"{name} not drawn: {type(e).__name__}: {e}")


def _bare(graph: dict) -> dict:
    """``graph`` with every Paint Surface node passing its shape through: paint never moves the surface, and baking it takes far
    longer than this picture. The nodes keep their names, so an attached object still goes where it is carried."""
    paints = {k for k, n in graph["nodes"].items() if n["type"] == "field_paint"}
    if not paints:
        return graph
    from ..core import nodegraph as G

    t = G.NODE_TYPES["field_transform"]
    plain = {"type": "field_transform", "version": t.version, "params": {a: G._plain(v) for a, v in t.defaults.items()}}
    nodes = {k: {**plain, "pos": n["pos"], **({"net": n["net"]} if n.get("net") else {})} if k in paints else n for k, n in graph["nodes"].items()}
    return {**graph, "nodes": nodes, "links": [e for e in graph["links"] if e["to"] not in paints or e["in"] == "field"]}


def _painted(engine, k: str, frame: float, P, N):
    """The paint (sRGB, 0 to 1) at each surface point, or None where the model is more than one painted piece, moved or not."""
    from ..core.import_nodes import _matrix, store_of, textured_parts
    from ..unified import views

    f = engine.field(k, frame)
    if f is None:
        return None
    parts = textured_parts(f)
    if parts is None and (st := store_of(f)) is not None:
        parts = [(st, _matrix(f.nodes[f.root].get("transform")))]
    if not parts or len(parts) != 1 or not parts[0][0].levels:
        return None
    st, m = parts[0]
    p = (np.asarray(P) - m[:, 3]) @ np.linalg.inv(m[:, :3]).T
    n = np.asarray(N) @ m[:, :3]
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    c = np.clip(views._colour(st, p, n, 0), 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)


def _model(engine, graph: dict, k: str, name: str, look: dict, detail: int, frame: float, out: dict, real: str | None = None) -> None:
    from ..core.field_nodes import PREVIEW_BRICKS, PREVIEW_RESOLUTION, view_bricks
    from ..core.nodegraph import type_for
    from ..unified import views

    colour = MODEL
    if look.get("colour"):
        colour = "#" + "".join(f"{round(255 * (0.4 + 0.5 * float(c))):02x}" for c in look["colour"])  # a tint: form reads first
    colour = real or colour
    field = engine.field(k, frame, graph) if detail and any(s.type == "field" for s in type_for(graph["nodes"][k]).outputs) else None
    if field is not None:  # (None after an error too: geometry says which)
        st, lv = view_bricks(field, detail, False), 0
        if getattr(st, "terrain_tile", None) is not None:  # a terrain tile is its full store whatever was asked: a level that fits
            most = min(PREVIEW_BRICKS * (detail / PREVIEW_RESOLUTION) ** 2, MAX_SURFELS / 16)
            while lv + 1 < len(st.levels) and len(st.levels[lv].coord) > most:
                lv += 1
        sv = views.surface(st, lv)
        if len(sv.P):
            out["models"].append((name, np.asarray(sv.P, float), np.asarray(sv.N, float), float(sv.cell), colour))
        return
    geo = engine.geometry(k, frame=frame, graph=graph)
    tris, _ = geo.triangles()  # (point indices per triangle, owning polygon)
    if len(tris):
        out["cloth"].append((name, np.asarray(geo.P, float), np.asarray(tris, int), real or MODEL))
        out["shown"].append(name)
    elif geo.has_attrib("point", "N"):  # a field node: one point per surface cell of its quick store
        P = np.asarray(geo.P, float)
        cell = float(np.max(np.ptp(P, 0))) / PREVIEW_RESOLUTION if len(P) else 0.01
        out["models"].append((name, P, np.asarray(geo.attrib("point", "N"), float), cell, colour))


def _draw_models(p, cam, models, shading: str, w: int, h: int) -> np.ndarray | None:
    """Surface cells as small shaded squares, nearest wins (a z-buffer in numpy, returned: the depth at each pixel)."""
    from PySide6.QtGui import QColor, QImage

    total = sum(len(m[1]) for m in models)
    if not total:
        return None
    zbuf = np.full(h * w, np.inf)
    rgb = np.zeros((h * w, 3), np.float64)
    for _name, P, N, cell, colour in models:
        base = np.array(QColor(colour).getRgbF()[:3]) if isinstance(colour, str) else np.asarray(colour, float)
        base = np.broadcast_to(base, (len(P), 3))
        nn = N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
        facing = (nn @ cam.f) < 0.05  # back-facing cells are hidden by the front ones anyway
        P, nn, base = P[facing], nn[facing], base[facing]
        xy, z = cam.project(P)
        ok = (z > 0.01) & (np.abs(xy - (w / 2, h / 2)) < (w / 2 + 24, h / 2 + 24)).all(1)
        xy, z, nn, base = xy[ok], z[ok], nn[ok], base[ok]
        if len(z) > MAX_SURFELS:  # only what is in the picture is thinned, so a close look keeps its detail
            sel = np.linspace(0, len(z) - 1, MAX_SURFELS).astype(int)
            xy, z, nn, base, cell = xy[sel], z[sel], nn[sel], base[sel], cell * (len(z) / MAX_SURFELS) ** 0.5
        sh = np.minimum(_shade(cam, nn, 0.3, 1.0, shading), 1.2)
        r = np.clip(np.ceil(0.7 * cell * cam.s / z + 0.5), 1, 24).astype(int)  # squares of 2r - 1 pixels: as wide as a cell's diagonal, so no holes
        for rr in np.unique(r):
            m = r == rr
            for dx in range(-int(rr) + 1, int(rr)):
                for dy in range(-int(rr) + 1, int(rr)):
                    x = np.round(xy[m, 0]).astype(int) + dx
                    y = np.round(xy[m, 1]).astype(int) + dy
                    inside = (x >= 0) & (x < w) & (y >= 0) & (y < h)
                    idx = y[inside] * w + x[inside]
                    zz, ss = z[m][inside], base[m][inside] * sh[m][inside][:, None]
                    order = np.argsort(-zz)  # far first, so the nearest write lands last
                    idx, zz, ss = idx[order], zz[order], ss[order]
                    near = zz < zbuf[idx]
                    idx, zz, ss = idx[near], zz[near], ss[near]
                    zbuf[idx] = zz
                    rgb[idx] = np.clip(ss, 0, 1)
    hit = np.isfinite(zbuf)
    rgba = np.zeros((h * w, 4), np.uint8)
    rgba[hit, :3] = (rgb[hit] * 255).astype(np.uint8)
    rgba[hit, 3] = 255
    img = QImage(rgba.tobytes(), w, h, 4 * w, QImage.Format.Format_RGBA8888)
    p.drawImage(0, 0, img)
    return zbuf.reshape(h, w)


def _in_front(p, cam, under, zbuf, items, w: int, h: int) -> None:
    """Put back the pixels of ``under`` (the picture before ``items`` were painted over it) where a surface cell is nearer than
    the nearest item: each item is drawn again as a flat number, and its plane gives its depth at every pixel."""
    from PySide6.QtCore import QPointF
    from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPolygonF

    ids = QImage(w, h, QImage.Format.Format_RGB32)
    ids.fill(0)
    q = QPainter(ids)
    for i, (_d, geo, *_rest) in enumerate(items, 1):
        number = QColor(i >> 16 & 255, i >> 8 & 255, i & 255)
        q.setBrush(number)
        q.setPen(QPen(number, 1.0))  # its rim too: the picture's edges are soft and reach half a pixel further
        if isinstance(geo, tuple):
            q.drawEllipse(QPointF(*geo[0]), geo[1], geo[1])
        else:
            q.drawPolygon(QPolygonF([QPointF(float(x), float(y)) for x, y in geo]))
    q.end()
    which = (np.frombuffer(ids.constBits(), np.uint32).reshape(h, w) & 0xFFFFFF).astype(int)
    planes, least, most = np.zeros((len(items) + 1, 3)), np.zeros(len(items) + 1), np.full(len(items) + 1, np.inf)  # 1 / depth = plane . (x, y, 1): a flat face's depth is even in that
    for i, (d, geo, *_rest) in enumerate(items, 1):
        planes[i] = (0.0, 0.0, 1.0 / max(d, 1e-4))
        if len(_rest) > 2 and _rest[2] is not None:
            each = 1.0 / np.maximum(_rest[2], 1e-4)
            least[i], most[i] = each.min(), each.max()  # (a sliver's plane runs off between its pixels)
            corners = np.column_stack([np.asarray(geo)[:3] - (w / 2, h / 2), np.ones(3)])
            if abs(np.linalg.det(corners)) > 1e-3:
                planes[i] = np.linalg.solve(corners, each[:3])
    y, x = np.nonzero((which > 0) & np.isfinite(zbuf))
    a = planes[which[y, x]]
    inv = np.clip(a[:, 0] * (x + 0.5 - w / 2) + a[:, 1] * (y + 0.5 - h / 2) + a[:, 2], least[which[y, x]], most[which[y, x]])
    near = zbuf[y, x] * inv < 0.999  # nearer than the item
    keep = np.zeros((h, w), np.uint8)
    keep[y[near], x[near]] = 255
    top = under.convertToFormat(QImage.Format.Format_RGBA8888)
    px = np.frombuffer(top.constBits(), np.uint8).reshape(h, w, 4).copy()
    px[..., 3] = keep
    p.drawImage(0, 0, QImage(px.tobytes(), w, h, 4 * w, QImage.Format.Format_RGBA8888))


def _bounds(scene, g) -> tuple[np.ndarray, np.ndarray]:
    pts = []
    if scene.tank is not None:
        pts += [scene.tank.lo, scene.tank.hi]
    for _, half, pos, R, _c in g["boxes"]:
        pts += list((_CORNERS * half) @ R.T + pos)
    if g["particles"] is not None and len(g["particles"]):
        pts += [g["particles"].min(0), g["particles"].max(0)]
    for _, lo, hi in g["water_blocks"]:
        pts += [lo, hi]
    for _, p, *_ in g["cloth"] + g["colliders"] + g.get("models", []):
        if len(p):
            pts += [p.min(0), p.max(0)]
    if not pts:
        return np.array([-0.5, -0.5, 0.0]), np.array([0.5, 0.5, 1.0])
    a = np.array(pts, float)
    a = a[np.isfinite(a).all(1)]
    if not len(a):
        return np.array([-0.5, -0.5, 0.0]), np.array([0.5, 0.5, 1.0])
    return a.min(0), a.max(0)


def _decimate(tris: np.ndarray, limit: int) -> np.ndarray:
    return tris if len(tris) <= limit else tris[np.linspace(0, len(tris) - 1, limit).astype(int)]


SHADINGS = ("matcap", "studio")


def _shade(cam, nrm, lo: float, hi: float, shading: str, two_sided: bool = False) -> np.ndarray:
    """Brightness of faces with world normals ``nrm``: Clay matcap brightness (the default: form reads from
    every view, which is what agents and judges need) or the old fixed studio light."""
    n = np.atleast_2d(np.asarray(nrm, float))
    if shading == "studio":
        d = n @ _LIGHT
        return lo + (hi - lo) * (np.abs(d) if two_sided else np.clip(d, 0, 1))
    from ..app import matcap as MC

    nv = np.stack([n @ cam.r, n @ cam.u, -(n @ cam.f)], -1)
    if two_sided:
        nv = np.where(nv[:, 2:3] < 0, -nv, nv)
    rgb = MC.lookup(MC.DEFAULT, nv)
    return np.clip((rgb @ np.array([0.2126, 0.7152, 0.0722])) * 1.7, 0.08, 1.35)


def _through(engine, camera: str, frame: float | None) -> dict:
    """The pose of the Camera node called ``camera``, now or at ``frame``."""
    from ..camera.solve import cameras
    from ..core.commands import CommandError
    from ..core.render_camera import camera_at

    found = cameras(engine.scene)
    node = next((k for k, v in found.items() if camera in (k, v.get("name"))), None)
    if node is None:
        raise CommandError(f"no camera {camera!r}; cameras are {[v.get('name') or k for k, v in found.items()]}")
    at = frame if frame is not None else engine.sim.frame if engine.sim is not None else 0
    return camera_at(engine.scene, float(at), node)


def render_scene(engine, view: str = "persp", width: int = 1024, height: int | None = None,
                 path=None, labels: bool = True, title: str = "", shading: str = "matcap", detail: int = 0, focus: str = "",
                 frame: float | None = None, camera: str = "", paint: bool = False) -> dict:
    """Draw the scene as it is now (simulated state when built) to a PNG. ``detail``: cells across each field model
    (0: the quick store). ``focus``: the model to fill the picture with. ``frame``: field models as they are
    then (None: now). ``camera``: look through this Camera node. ``paint``: real colours, with paint layers. ``shading`` is "matcap" (Clay
    matcap brightness on each object's colour, the default) or "studio" (one fixed light)."""
    from PySide6.QtCore import QPointF, QRectF, Qt
    from PySide6.QtGui import QColor, QFont, QImage, QLinearGradient, QPainter, QPen, QPolygonF

    from ..core.commands import CommandError

    if view not in VIEWS:
        raise CommandError(f"view must be one of {', '.join(VIEWS)}, not {view!r}")
    if shading not in SHADINGS:
        raise CommandError(f"shading must be one of {', '.join(SHADINGS)}, not {shading!r}")
    ensure_qt()
    pose = _through(engine, camera, frame) if camera else None
    if pose is not None and height is None:  # the picture this camera takes
        from ..core.render_options import picture_size

        size = picture_size(engine.scene.render, pose.get("size"))
        w, h = clamp_size(width, None, size[0] / size[1])
    else:
        w, h = clamp_size(width, height)
    scene, g = engine.scene, gather(engine, detail, frame, focus, paint)
    lo, hi = _bounds(scene, g)
    if focus:
        near = [m[1] for m in g["models"] + g["cloth"] if m[0] == focus and len(m[1])]
        if not near:
            raise CommandError(f"no shown model named {focus!r}; focus takes one of: {', '.join(m[0] for m in g['models'] + g['cloth']) or 'none'}")
        lo, hi = near[0].min(0), near[0].max(0)
    cam = _Cam(view, lo, hi, w, h)
    if pose is not None:
        cam, view = _Cam.through(pose, w, h), "camera"
        if (kind := (pose.get("lens") or {}).get("kind", "perspective")) != "perspective":
            g["warnings"].append(f"this camera's lens is {kind}; the picture shows a plain perspective view from the same place")
    img = QImage(w, h, QImage.Format.Format_ARGB32_Premultiplied)
    p = QPainter(img)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    grad = QLinearGradient(0, 0, 0, h)
    grad.setColorAt(0, QColor(BG_TOP))
    grad.setColorAt(1, QColor(BG_BOTTOM))
    p.fillRect(0, 0, w, h, grad)

    def line(a, b, colour, width_px=1.0):
        xy, z = cam.project([a, b])
        if (z > 0.01).all():
            p.setPen(QPen(QColor(colour), width_px))
            p.drawLine(QPointF(*xy[0]), QPointF(*xy[1]))

    # ground grid at z = 0, 0.1 m squares (the caption says so)
    span = float(max(hi[0] - lo[0], hi[1] - lo[1], 0.5)) * 0.75 + 0.2
    c = cam.target
    step = 0.1 if span < 3 else 1.0
    n = int(span / step) + 1
    x0, y0 = round(c[0] / step) * step, round(c[1] / step) * step
    for i in range(-n, n + 1):
        major = round(x0 / step + i) % 5 == 0
        line((x0 + i * step, y0 - n * step, 0), (x0 + i * step, y0 + n * step, 0), GRID_MAJOR if major else GRID)
        major = round(y0 / step + i) % 5 == 0
        line((x0 - n * step, y0 + i * step, 0), (x0 + n * step, y0 + i * step, 0), GRID_MAJOR if major else GRID)

    tank_edges = []
    if scene.tank is not None:
        tlo, thi = np.array(scene.tank.lo), np.array(scene.tank.hi)
        corners = [np.array([x, y, z]) for x in (tlo[0], thi[0]) for y in (tlo[1], thi[1]) for z in (tlo[2], thi[2])]
        tank_edges = [(corners[a], corners[b]) for a in range(8) for b in range(a + 1, 8) if bin(a ^ b).count("1") == 1]
        centre = (tlo + thi) / 2
        for a, b in tank_edges:  # back edges first, dim
            if np.linalg.norm((a + b) / 2 - cam.eye) > np.linalg.norm(centre - cam.eye):
                line(a, b, "#5a5a5a", 1.2)

    depth_of = _draw_models(p, cam, g.get("models", []), shading, w, h)
    items: list = []  # (depth, polygon points, fill QColor, outline QColor | None, depth at each point | None) drawn back to front
    for name, half, pos, R, colour in g["boxes"]:
        world = (_CORNERS * half) @ R.T + pos
        xy, z = cam.project(world)
        if (z < 0.01).any():
            continue
        base = QColor(colour)
        for idx, nrm in _FACES:
            nrm = R @ np.array(nrm, float)
            ctr = world[list(idx)].mean(0)
            if np.dot(nrm, cam.eye - ctr) <= 0:
                continue
            sh = min(1.0, float(_shade(cam, nrm, 0.45, 1.0, shading)[0]))
            items.append((float((ctr - cam.eye) @ cam.f), xy[list(idx)],
                          QColor.fromRgbF(base.redF() * sh, base.greenF() * sh, base.blueF() * sh), QColor(0, 0, 0, 110), z[list(idx)]))
    for name, pts, tris, colour in g["cloth"] + g["colliders"]:
        if not len(tris):
            continue
        tris = _decimate(tris, MAX_TRIANGLES)
        a, b, cc = pts[tris[:, 0]], pts[tris[:, 1]], pts[tris[:, 2]]
        nrm = np.cross(b - a, cc - a)
        nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
        sh = np.minimum(_shade(cam, nrm, 0.35, 1.0, shading, two_sided=True), 1.0)  # cloth has no inside
        xy, z = cam.project(np.concatenate([a, b, cc]))
        k = len(tris)
        sxy = np.stack([xy[:k], xy[k:2 * k], xy[2 * k:]], 1)
        depth = (z[:k] + z[k:2 * k] + z[2 * k:]) / 3
        base = QColor(colour)
        edge = QColor(0, 0, 0, 40) if k < 4000 else None
        for i in np.nonzero((z[:k] > 0.01) & (z[k:2 * k] > 0.01) & (z[2 * k:] > 0.01))[0]:
            s = float(sh[i])
            items.append((float(depth[i]), sxy[i], QColor.fromRgbF(base.redF() * s, base.greenF() * s, base.blueF() * s),
                          edge, z[[i, k + i, 2 * k + i]]))  # fmt: skip
    for name, flo, fhi in g["water_blocks"]:  # water not built yet: its block, see-through
        half, pos = (fhi - flo) / 2, (fhi + flo) / 2
        world = _CORNERS * half + pos
        xy, z = cam.project(world)
        if (z > 0.01).all():
            col = QColor(FLUID)
            col.setAlphaF(0.25)
            for idx, _n in _FACES:
                items.append((float((world[list(idx)].mean(0) - cam.eye) @ cam.f), xy[list(idx)], col, QColor(FLUID), z[list(idx)]))
    parts = g["particles"]
    if parts is not None and len(parts):
        sel = np.arange(len(parts))
        if len(parts) > MAX_PARTICLES:
            sel = np.linspace(0, len(parts) - 1, MAX_PARTICLES).astype(int)
        xy, z = cam.project(parts[sel])
        sp = g["speeds"][sel] if g["speeds"] is not None else np.zeros(len(sel))
        fc = QColor(FLUID)
        r_world = g["radius"] * (1 + 0.6 * (len(parts) > MAX_PARTICLES))
        for i in np.nonzero(z > 0.01)[0]:
            t = min(1.0, float(sp[i]) / 1.5)
            col = QColor.fromRgbF(min(1.0, fc.redF() + (1 - fc.redF()) * t * 0.8),
                                  min(1.0, fc.greenF() + (1 - fc.greenF()) * t * 0.8),
                                  min(1.0, fc.blueF() + (1 - fc.blueF()) * t * 0.5), 0.35 + 0.4 * t)  # fmt: skip
            items.append((float(z[i]), (xy[i], max(1.0, r_world * cam.s / float(z[i]))), col, None))
    items.sort(key=lambda it: -it[0])
    under = img.copy() if depth_of is not None and items else None
    for _d, geo, fill, edge, *_z in items:
        p.setBrush(fill)
        p.setPen(QPen(edge, 1.0) if edge is not None else Qt.PenStyle.NoPen)
        if isinstance(geo, tuple):
            p.drawEllipse(QPointF(*geo[0]), geo[1], geo[1])
        else:
            p.drawPolygon(QPolygonF([QPointF(float(x), float(y)) for x, y in geo]))
    if under is not None:
        _in_front(p, cam, under, depth_of, items, w, h)
    if scene.tank is not None:
        for a, b in tank_edges:
            if np.linalg.norm((a + b) / 2 - cam.eye) <= np.linalg.norm(centre - cam.eye):
                line(a, b, TEXT_DIM, 1.4)

    font = QFont()
    font.setPixelSize(max(11, round(h / 48)))
    p.setFont(font)
    fm = p.fontMetrics()
    named = []
    if labels:  # names next to things: small vision models read labels far better than shapes
        for name, half, pos, _R, _c in g["boxes"]:
            named.append((name, pos + np.array([0, 0, half[2]])))
        for name, pts, _t, _c in g["cloth"]:
            if len(pts):
                named.append((name, pts[np.argmax(pts[:, 2])]))
        for name, flo, fhi in g["water_blocks"]:
            named.append((name, (flo + fhi) / 2))
        for name, pts, *_ in g.get("models", []):
            if len(pts):
                named.append((name, pts[np.argmax(pts[:, 2])]))
        if parts is not None and len(parts) and scene.liquid_bodies:
            named.append((scene.liquid_bodies[0].name, parts[np.argmax(parts[:, 2])]))
        placed: list[QRectF] = []
        for name, at in named[:60]:
            xy, z = cam.project([at])
            if z[0] <= 0.01:
                continue
            tw, th = fm.horizontalAdvance(name) + 8, fm.height() + 2
            r = QRectF(xy[0][0] - tw / 2, xy[0][1] - th - 6, tw, th)
            for _ in range(6):  # nudge up past labels already placed
                if not any(r.intersects(o) for o in placed):
                    break
                r.translate(0, -th - 1)
            placed.append(r)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(0, 0, 0, 150))
            p.drawRoundedRect(r, 3, 3)
            p.setPen(QColor(TEXT))
            p.drawText(r, Qt.AlignmentFlag.AlignCenter, name)

    # orientation gizmo
    o = QPointF(34, h - 34)
    for axis, colour, label in (((1, 0, 0), "#ff5c7a", "X"), ((0, 1, 0), "#3ddc97", "Y"), ((0, 0, 1), "#4cc2ff", "Z")):
        a = np.array(axis, float)
        d = QPointF(float(a @ cam.r) * 20, -float(a @ cam.u) * 20)
        p.setPen(QPen(QColor(colour), 2))
        p.drawLine(o, o + d)
        p.drawText(o + d * 1.4 + QPointF(-4, 4), label)

    sim = engine.sim
    now = sim.frame if sim is not None else 0
    t = sim.time if sim is not None else 0.0
    if frame is None:
        frame = now
    elif frame != now:
        t = frame / scene.settings.fps
    counts = []
    if scene.rigid_boxes:
        counts.append(f"{len(scene.rigid_boxes)} rigid")
    if parts is not None and len(parts):
        counts.append(f"{len(parts):,} water particles")
    elif g["water_blocks"]:
        counts.append(f"{len(g['water_blocks'])} water (not built)")
    n_cloth = sum(1 for *_x, colour in g["cloth"] if colour != SKIN) - len(g["shown"])
    n_char = sum(1 for *_x, colour in g["cloth"] if colour == SKIN)
    shown = [m[0] for m in g.get("models", [])] + g["shown"]
    if n_char:
        counts.append(f"{n_char} character{'s' if n_char > 1 else ''}")
    if n_cloth:
        counts.append(f"{n_cloth} cloth")
    elif scene.garments or scene.straps:
        counts.append(f"{len(scene.garments) + len(scene.straps)} cloth (not built)")
    if shown:
        counts.append(f"{len(shown)} model{'s' if len(shown) > 1 else ''} ({', '.join(shown[:4])})")
    head = (title + " · " if title else "") + f"frame {frame} · {t:.2f} s · {view} view" + (f" · simulated objects at frame {now}" if sim is not None and now != frame else "")
    caption = head + (" · " + ", ".join(counts) if counts else "") + f" · grid {step:g} m"
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor(0, 0, 0, 140))
    p.drawRect(QRectF(0, 0, w, fm.height() + 10))
    p.setPen(QColor(TEXT))
    p.drawText(QRectF(8, 0, w - 16, fm.height() + 10), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, caption)
    p.end()
    return save(img, out_path(path, f"scene-{view}"), caption, frame=frame, view=view, warnings=g["warnings"],
                labelled=[n for n, _ in named])


# -- several pictures in one -----------------------------------------------------------------------------
def tile(paths: list[str], labels: list[str], cols: int, width: int, path=None, stem: str = "sheet",
         caption: str = "") -> dict:
    """Pictures in a grid, each with its label in a corner."""
    from PySide6.QtCore import QRectF, Qt
    from PySide6.QtGui import QColor, QFont, QImage, QPainter

    ensure_qt()
    imgs = [QImage(str(x)) for x in paths]
    if any(i.isNull() for i in imgs):
        from ..core.commands import CommandError

        bad = [str(x) for x, i in zip(paths, imgs, strict=True) if i.isNull()]
        raise CommandError(f"cannot read {', '.join(bad)} as an image")
    cols = max(1, min(cols, len(imgs)))
    rows = math.ceil(len(imgs) / cols)
    aspect = imgs[0].width() / max(1, imgs[0].height())
    W = min(width, MAX_EDGE)
    cw = (W - 4 * (cols + 1)) // cols
    ch = round(cw / aspect)
    H = rows * ch + 4 * (rows + 1)
    if H > MAX_EDGE:  # keep the long edge inside what a vision model looks at
        s = MAX_EDGE / H
        cw, ch = int(cw * s), int(ch * s)
        W, H = cols * cw + 4 * (cols + 1), rows * ch + 4 * (rows + 1)
    out = QImage(W, H, QImage.Format.Format_ARGB32_Premultiplied)
    out.fill(QColor("#1d1d1d"))
    p = QPainter(out)
    p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
    font = QFont()
    font.setPixelSize(max(12, ch // 12))
    font.setBold(True)
    p.setFont(font)
    for k, (im, label) in enumerate(zip(imgs, labels, strict=True)):
        x, y = 4 + (k % cols) * (cw + 4), 4 + (k // cols) * (ch + 4)
        p.drawImage(QRectF(x, y, cw, ch), im)
        lw = p.fontMetrics().horizontalAdvance(label) + 12  # bottom right: clear of the axis gizmo
        r = QRectF(x + cw - lw - 4, y + ch - p.fontMetrics().height() - 8, lw, p.fontMetrics().height() + 4)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(0, 0, 0, 170))
        p.drawRoundedRect(r, 3, 3)
        p.setPen(QColor(ACTIVE))
        p.drawText(r, Qt.AlignmentFlag.AlignCenter, label)
    p.end()
    return save(out, out_path(path, stem), caption or " | ".join(labels), tiles=labels)


def compare(before: str, after: str, labels: tuple[str, str] = ("before", "after"), width: int = 1536,
            path=None) -> dict:
    """Before, after, and where they differ (changed pixels lit up), side by side."""
    from PySide6.QtGui import QImage

    ensure_qt()
    a, b = QImage(str(before)), QImage(str(after))
    if a.isNull() or b.isNull():
        from ..core.commands import CommandError

        raise CommandError(f"cannot read {before if a.isNull() else after} as an image")
    b = b.scaled(a.width(), a.height()).convertToFormat(QImage.Format.Format_RGB32)
    a = a.convertToFormat(QImage.Format.Format_RGB32)
    pa, pb = _pixels(a), _pixels(b)
    diff = np.abs(pa.astype(np.int16) - pb.astype(np.int16)).max(2)
    changed = diff > 24
    heat = (pb.astype(np.float32) * 0.25).astype(np.uint8)
    heat[changed] = np.array([0x28, 0xa0, 0xff], np.uint8)  # BGR order of Format_RGB32: orange
    tmp = out_path(None, "diff")
    _image(heat).save(str(tmp), "PNG")
    frac = float(changed.mean())
    if frac == 0:
        where = "no visible change"
    else:
        ys, xs = np.nonzero(changed)
        hh, ww = changed.shape
        cx, cy = xs.mean() / ww, ys.mean() / hh
        where = (f"{frac:.1%} of pixels changed, mostly {'top' if cy < 0.4 else 'bottom' if cy > 0.6 else 'middle'}-"
                 f"{'left' if cx < 0.4 else 'right' if cx > 0.6 else 'centre'}")
    out = tile([before, after, str(tmp)], [labels[0], labels[1], "changed"], 3, width, path, "compare",
               f"{labels[0]} | {labels[1]} | changed pixels in orange: {where}")
    tmp.unlink(missing_ok=True)
    out["changed_fraction"] = round(frac, 4)
    return out


def _pixels(img) -> np.ndarray:
    ptr = img.constBits()
    arr = np.frombuffer(ptr, np.uint8, count=img.sizeInBytes()).reshape(img.height(), img.bytesPerLine())
    return arr[:, : img.width() * 4].reshape(img.height(), img.width(), 4)[:, :, :3].copy()


def _image(bgr: np.ndarray):
    from PySide6.QtGui import QImage

    h, w, _ = bgr.shape
    rgba = np.concatenate([bgr, np.full((h, w, 1), 255, np.uint8)], 2).copy()
    return QImage(rgba.data, w, h, w * 4, QImage.Format.Format_RGB32).copy()


# -- the node graph -----------------------------------------------------------------------------------------
def render_graph(graph: dict, width: int = 1536, path=None, status: dict | None = None) -> dict:
    """The node graph as the node editor draws it (render/node_look.py): each node with its sentence,
    sockets, counts and cook time, wires sized by what they carry, and problems in red on the node.

    ``graph`` is what ``describe_graph`` returns; ``status`` is ``get_node_status()["nodes"]`` (optional)."""
    from PySide6.QtCore import QPointF, QRectF, Qt
    from PySide6.QtGui import QColor, QImage, QPainter

    from . import node_look as L

    ensure_qt()
    status = status or {}
    nodes = graph.get("nodes", [])
    links = graph.get("links") or graph.get("edges") or []
    issues = {}
    for msg in graph.get("warnings", []) + graph.get("errors", []):
        text = msg if isinstance(msg, str) else msg.get("message", str(msg))
        node = None if isinstance(msg, str) else msg.get("node")
        for n in nodes:
            nid = n["id"]
            if node == nid or (node is None and f"'{nid}'" in text):
                issues.setdefault(nid, text)
    for nid, st in status.items():
        if st.get("error"):
            issues.setdefault(nid, st["error"])
    tokens = dict(L.NODE_TOKENS)
    lays, pos = {}, {}
    for i, n in enumerate(nodes):
        xy = n.get("pos") or n.get("position") or (110.0 * (i % 5), 70.0 * (i // 5))
        pos[n["id"]] = QPointF(float(xy[0]) * L.SPREAD[0], float(xy[1]) * L.SPREAD[1])
        lays[n["id"]] = L.layout(n, status.get(n["id"], {}), tokens)
    if pos:
        boxes = [QRectF(at.x(), at.y(), lays[k].w, lays[k].h) for k, at in pos.items()]
        r = boxes[0]
        for box in boxes[1:]:
            r = r.united(box)
        r = r.adjusted(-40, -40, 40, 40)
    else:
        r = QRectF(0, 0, 400, 200)
    w, h = clamp_size(width, None, aspect=max(0.5, min(3.0, r.width() / max(r.height(), 1))))
    s = min(w / r.width(), (h - 30) / r.height())
    img = QImage(w, h, QImage.Format.Format_ARGB32_Premultiplied)
    img.fill(QColor(tokens["nodecard.preview"]))
    p = QPainter(img)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.save()
    p.translate((w - r.width() * s) / 2, 30)
    p.scale(s, s)
    p.translate(-r.left(), -r.top())
    p.setPen(QColor("#151d26"))
    by_id = {n["id"]: n for n in nodes}
    for e in links:
        f, t = e.get("from"), e.get("to")
        if f in pos and t in pos and e.get("out") in lays[f].outputs and e.get("in") in lays[t].inputs:
            a = pos[f] + lays[f].outputs[e["out"]]
            b = pos[t] + lays[t].inputs[e["in"]]
            kind = by_id[f].get("socket_types", {}).get(e["out"], "objects")
            got = L.wire_count(status.get(f, {}), e["out"])
            L.paint_wire(p, L.wire_path(a, b), kind, tokens, count=got[0] if got else None,
                         faint=bool(by_id[f].get("flags", {}).get("bypass")) or (got is not None and got[0] == 0))
    for n in nodes:
        nid = n["id"]
        st = dict(status.get(nid, {}))
        if nid in issues and not st.get("error"):
            st["error"] = issues[nid]
            lays[nid] = L.layout(n, st, tokens)
        p.save()
        p.translate(pos[nid])
        L.paint_node(p, n, st, lays[nid], tokens)
        p.restore()
    p.restore()
    p.setFont(L.font(tokens, 14))
    p.setPen(QColor(tokens["nodecard.key"]))
    caption = f"node graph: {len(nodes)} nodes, {len(links)} wires" + (
        f"; {len(issues)} with problems (red): " + "; ".join(f"{k}: {v}" for k, v in issues.items()) if issues else "")
    p.drawText(QRectF(8, 4, w - 16, 24), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, caption[:200])
    p.end()
    return save(img, out_path(path, "graph"), caption, problems=issues)


def _short(v) -> str:
    if isinstance(v, float):
        return f"{v:.3g}"
    if isinstance(v, list | tuple):
        return "(" + ", ".join(_short(x) for x in v[:3]) + (", …" if len(v) > 3 else "") + ")"
    s = str(v)
    return s if len(s) < 18 else s[:16] + "…"
