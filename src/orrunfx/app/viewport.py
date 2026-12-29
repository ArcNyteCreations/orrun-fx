# SPDX-License-Identifier: GPL-3.0-or-later
"""First viewport: a software-drawn 3D view of the shared scene.

It draws the tank, rigid boxes and particles from the latest
snapshot with an orbit camera. It is a stand-in until the GPU (Slang)
viewport arrives; the camera and drawing API stay the same.

Mouse: left-drag orbits, right-drag or middle-drag pans, wheel zooms.
F frames the scene.
"""

from __future__ import annotations

import copy
import math
import time
import weakref
from collections import OrderedDict
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, cast

import numpy as np
from PySide6.QtCore import QEasingCurve, QEvent, QLineF, QObject, QPointF, QRectF, Qt, QVariantAnimation
from PySide6.QtGui import QBrush, QColor, QImage, QLinearGradient, QMouseEvent, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QApplication, QWidget

from . import character_view as CV
from ..core.character_view import shown_triangles
from . import cloth_view as ClothV
from . import object_marks as MK
from . import shader_check as SC
from . import view_modes as VM
from .stage.selection import sel_colour
from .theme import TOKENS
from .view_panes import HEAD, ViewPanes
from .widgets import EditorFocus

# Unit cube corners and faces (outward normals), for drawing boxes.
_CORNERS = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], dtype=np.float64)
_FACES = [
    ((0, 1, 3, 2), (-1, 0, 0)), ((4, 6, 7, 5), (1, 0, 0)),
    ((0, 4, 5, 1), (0, -1, 0)), ((2, 3, 7, 6), (0, 1, 0)),
    ((0, 2, 6, 4), (0, 0, -1)), ((1, 5, 7, 3), (0, 0, 1)),
]  # fmt: skip
def _rgba(rgb, a: float = 1.0) -> QColor:
    """A QColor from float rgb (clamped to 0..1) and alpha."""
    r, g, b = (min(1.0, max(0.0, float(x))) for x in rgb[:3])
    return QColor.fromRgbF(r, g, b, float(a))


_LIGHT = np.array([0.35, -0.5, 0.8]) / np.linalg.norm([0.35, -0.5, 0.8])
ORBIT_STEP = 0.008  # radians per pixel of mouse at orbit speed 1
PAN_STEP = 0.0015  # camera distances per pixel at pan speed 1
ZOOM_STEP = 0.9  # distance factor per wheel notch at zoom speed 1
NAV = {"orbit": 1.0, "pan": 1.0, "zoom": 1.0, "invert_zoom": False, "zoom_to_mouse": True, "auto_depth": True, "alt_orbit": True,
       "orbit_selection": False, "auto_perspective": True, "zoom_axis": "vertical"}
EDITOR_KEYS = {Qt.Key.Key_T, Qt.Key.Key_R, Qt.Key.Key_S, Qt.Key.Key_F, Qt.Key.Key_H, Qt.Key.Key_X, Qt.Key.Key_D, Qt.Key.Key_A}  # the view's, not for the editors laid over it
DRAG_START = 5  # px the mouse moves with a button held before it is a drag (Preferences > Editing > Drag Threshold)
HANDLE_FINE = 0.1  # with Shift held, a handle drag follows a tenth of the mouse movement


def quat_to_matrix(q) -> np.ndarray:
    x, y, z, w = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])  # fmt: skip


def _picture_files(data) -> list[str]:
    """The pictures and videos among files dragged in."""
    from .reference_view import is_picture_file

    return [u.toLocalFile() for u in data.urls() if u.isLocalFile() and is_picture_file(u.toLocalFile())]


class OrbitCamera:
    def __init__(self):
        self.target = np.zeros(3)
        self.yaw = math.radians(58.0)  # front-left three-quarter view
        self.pitch = math.radians(24.0)
        self.distance = 2.5
        self.angle = math.radians(40.0)

    # Orthographic: ``project``, ``ray`` and the drawn picture are exactly parallel. What asks only for a place and an angle
    # (highlights, how fine a tree is drawn) gets an eye FAR_EYE times further off with a lens as much narrower, which
    # sees the same picture at the target.
    FAR_EYE = 250.0
    DEEP = 50.0  # view distances the picture reaches before and behind the target
    ortho = False
    on_axis = False  # a front, side or top view that Auto Perspective made orthographic
    before = False  # what it was before that

    @property
    def fov(self) -> float:
        return 2.0 * math.atan(math.tan(0.5 * self.angle) / self.FAR_EYE) if self.ortho else self.angle

    @fov.setter
    def fov(self, v: float) -> None:
        self.angle = v

    def back(self) -> float:
        """How far off the eye is."""
        return self.distance * (self.FAR_EYE if self.ortho else 1.0)

    def lens_view(self) -> OrbitCamera:
        """This view through a lens: itself, or what an orthographic view turns into."""
        if not self.ortho:
            return self
        out = copy.copy(self)
        out.ortho = False
        return out

    def wide(self, h: float) -> float:
        """Pixels a metre is at the target, in a view ``h`` pixels high."""
        return 0.5 * h / (math.tan(0.5 * self.angle) * self.distance)

    def facing_axis(self) -> int | None:
        """The axis an orthographic view looks straight along (0 X, 1 Y, 2 Z)."""
        f = np.abs(self.basis()[0])
        return int(f.argmax()) if self.ortho and f.max() > 1.0 - 1e-6 else None

    def to_axis(self, auto: bool) -> None:
        """It was turned to a front, side or top view: orthographic, with Auto Perspective on."""
        if auto:
            if not self.on_axis:
                self.before = self.ortho
            self.ortho = self.on_axis = True

    def off_axis(self) -> None:
        """It is turned away again."""
        if self.on_axis:
            self.ortho, self.on_axis = self.before, False

    def _key(self) -> tuple:
        return (self.yaw, self.pitch, self.distance, *np.asarray(self.target, float).tolist())

    def eye(self) -> np.ndarray:
        key = (self.ortho, *self._key())
        memo = self.__dict__.get("_eye")
        if memo is not None and memo[0] == key:
            return memo[1].copy()
        cp = math.cos(self.pitch)
        # view direction: positive pitch looks down at the scene from above
        d = np.array([cp * math.cos(self.yaw), cp * math.sin(self.yaw), -math.sin(self.pitch)])
        e = self.target - d * self.back()
        self._eye = (key, e.copy())
        return e

    def basis(self):
        # kept until the camera moves: drawing asks for it once per handle shape (hundreds on a posed body)
        key = self._key()
        memo = self.__dict__.get("_basis")
        if memo is not None and memo[0] == key:
            return tuple(v.copy() for v in memo[1])
        cy, sy, cp, sp = math.cos(self.yaw), math.sin(self.yaw), math.cos(self.pitch), math.sin(self.pitch)
        f = np.array([cp * cy, cp * sy, -sp])
        r = np.array([sy, -cy, 0.0])  # level, straight down too
        u = np.cross(r, f)
        self._basis = (key, (f.copy(), r.copy(), u.copy()))
        return f, r, u

    def project(self, p: np.ndarray, w: int, h: int):
        """World points (N, 3) -> screen (N, 2) and view depth (N,)."""
        f, r, u = self.basis()
        rel = np.atleast_2d(p) - self.eye()
        z = rel @ f
        if self.ortho:
            k = self.wide(h)
            return np.stack([w * 0.5 + (rel @ r) * k, h * 0.5 - (rel @ u) * k], 1), z
        zc = np.maximum(z, 1e-4)
        s = 0.5 * h / math.tan(0.5 * self.fov)
        sx = w * 0.5 + (rel @ r) / zc * s
        sy = h * 0.5 - (rel @ u) / zc * s
        return np.stack([sx, sy], 1), z

    VIEWS = {  # yaw, pitch in degrees
        "persp": (58.0, 24.0),
        "front": (90.0, 0.0),  # looking along +Y
        "side": (180.0, 0.0),  # looking along -X
        "top": (90.0, 90.0),
    }

    def pose_now(self) -> tuple:
        """Where it is: angle, tilt, distance and what it turns about."""
        return self._key()

    def put_between(self, a: tuple, b: tuple, t: float) -> None:
        """Between two poses: the short way round, and the distance by its factor, so near and far go at one pace."""
        turn = (b[0] - a[0] + math.pi) % (2 * math.pi) - math.pi
        self.yaw, self.pitch = (b[0], b[1]) if t >= 1.0 else (a[0] + turn * t, a[1] + (b[1] - a[1]) * t)
        self.distance = b[2] if t >= 1.0 else a[2] * (b[2] / a[2]) ** t
        self.target = np.asarray(a[3:], float) * (1.0 - t) + np.asarray(b[3:], float) * t

    def set_view(self, name: str) -> None:
        yaw, pitch = self.VIEWS[name]
        self.yaw, self.pitch = math.radians(yaw), math.radians(pitch)

    def ray(self, x: float, y: float, w: int, h: int):
        """Camera ray through a pixel: (origin, unit direction). Inverse of project()."""
        f, r, u = self.basis()
        if self.ortho:
            k = self.wide(h)
            return self.target - f * self.distance * self.DEEP + ((x - w * 0.5) * r + (h * 0.5 - y) * u) / k, f
        s = 0.5 * h / math.tan(0.5 * self.fov)
        d = f + ((x - w * 0.5) / s) * r + ((h * 0.5 - y) / s) * u
        return self.eye(), d / np.linalg.norm(d)

    def aim_at(self, p) -> None:
        """Keep the picture, and turn, slide and zoom by point ``p``'s distance from now on (Blender's Auto Depth)."""
        e, (f, _r, _u) = self.eye(), self.basis()
        depth = float((np.asarray(p, float) - e) @ f)
        if self.ortho:
            if np.isfinite(depth):  # its distance is how much it shows: that stays
                self.target = e + f * depth
        elif np.isfinite(depth) and depth > 1e-4:
            self.target, self.distance = e + f * depth, depth

    def turn_about(self, p, yaw: float, pitch: float) -> None:
        """Turn to ``yaw`` and ``pitch`` round point ``p``, which stays where it is on the screen."""
        rel, was = np.asarray(p, float) - self.target, self.basis()
        at = [float(rel @ v) for v in was]
        self.yaw, self.pitch = yaw, pitch
        now = self.basis()
        self.target = np.asarray(p, float) - sum(a * v for a, v in zip(at, now, strict=True))

    MIN_FRAME_RADIUS = 0.05  # framing a single point (zero-size bounds) still leaves the camera 5 cm of room

    def frame(self, lo, hi) -> bool:
        """Look at the box; False (and the view kept) when it holds no finite numbers."""
        lo, hi = np.asarray(lo, float), np.asarray(hi, float)
        if not (np.all(np.isfinite(lo)) and np.all(np.isfinite(hi))):
            return False  # nothing sensible to frame: keep the view
        self.target = (lo + hi) / 2
        radius = max(float(np.linalg.norm(hi - lo)) / 2, self.MIN_FRAME_RADIUS)
        self.distance = radius / math.sin(0.5 * self.angle) * 1.05  # never 0: pan and zoom divide by it
        return True


class ViewportControls(ViewPanes):
    """Display toggles and camera views shared by the software and GPU viewports."""

    TOOLS = ("select", "move", "add", "groom", "field")
    parts_look: Any = None  # Parts mode's: what is seen through, lifted off or swung open
    parts_core: Any = None  # and the base shape behind the parts (a LiveField)

    if TYPE_CHECKING:  # set by the window or the widget class this mixes into
        scene: Any
        snapshot: Any
        camera: Any
        update: Any

    def rest_view(self, seconds: float) -> None:
        """Rendered's still view stops refining for so long (the Vulkan view)."""

    solo_light: str | None = None  # the lamp that shines alone in the view (Lighting panel, Solo); renders keep them all
    look_frame: float | None = None  # the frame the window shows, for lamps that hang on something

    def render_look(self):
        """The Look Lit and Rendered light the scene with (``_whole_look``), with one lamp alone while it is on Solo."""
        return self.frame_look or self._look_now()

    frame_look: Any = None  # that Look while one frame is drawn, which asks for each object in each lamp's shadow

    def _look_now(self):
        look, name = self._whole_look(), self.solo_light
        if not name or not any(li.name == name for li in look.lights):
            return look
        was = getattr(self, "_solo_look", None)
        if was is None or was[0] is not look or was[1] != name:
            from dataclasses import replace

            from ..look import World

            alone = replace(look, lights=[replace(li, enabled=True) for li in look.lights if li.name == name], night=None,
                            world=World(kind="const", color=(0.0, 0.0, 0.0)))
            was = self._solo_look = (look, name, alone)
        return was[2]

    def _whole_look(self):
        """The Look Lit and Rendered light the scene with: one set with ``set_look`` (Vulkan viewport), else the scene's
        lighting (Light verb, docs/plans/lighting.md), else the studio. The same object while the lighting is unchanged
        (Rendered keys its scene on it)."""
        from ..camera import motion
        from ..core import groups
        from ..core.attach import LIGHT, carry_look, lamps
        from ..core.lighting_commands import scene_look

        own = getattr(self, "_look", None)
        if own is not None:
            return own
        scene = getattr(self, "scene", None)
        d = getattr(scene, "lighting", None) if scene is not None else None
        if scene is not None and (lamps(scene) or any(k.startswith(LIGHT) for k in groups.off(getattr(scene, "graph", None), "view"))):  # one hangs on something, or is hidden
            m = motion.of(scene)
            at = float(getattr(getattr(self, "snapshot", None), "frame", 0) or 0) if self.look_frame is None else self.look_frame
            look = carry_look(scene_look(scene), scene, at, m, view=True)
            was = getattr(self, "_carried_look", None)
            if was is None or was != look:
                was = self._carried_look = look
            return was
        cached = getattr(self, "_scene_look", None)
        if cached is None or cached[0] != d:
            import copy

            cached = self._scene_look = (copy.deepcopy(d), scene_look(scene))
        return cached[1]

    def _init_controls(self) -> None:
        self.tool = "select"
        # set by the window: on_pick(name | None), on_move(name, delta xyz), on_add(position xyz)
        self.on_pick = self.on_move = self.on_add = None
        # Stage (Gamma phase 3): on_hover(name | None) when the object under the mouse changes; on_painted() after
        # every frame drawn, so the selection marks follow the camera and the sim
        self.on_hover = self.on_painted = None
        self._hover_name: str | None = None
        # on_pick_node(node): a click on the displayed mesh where a field node made it (its ``shape`` faces)
        self.on_pick_node = None
        self.into_part = False  # this press is a double click: it goes into the object, to the shape under the cursor
        # field modeling tools (F4): tool "field" with field_kind pull | bevel | slot | loopcut; the window gets
        # on_field_drag(kind, data) while dragging (a live preview) and on_field_gesture(kind, data) on release
        self.field_kind = "pull"
        self.field_draw_shape = "box"  # the draw-cut tool's shape: box | circle | ngon | lasso
        self.field_preview = None  # world points of the outline being drawn (a closed loop), or None
        self.field_drag = None
        # live dimensions: (text, (x, y) widget pixels) drawn beside the cursor while a field tool drags, or None
        self.field_label = None
        self.on_field_drag = self.on_field_gesture = None
        self.on_library_drop = None  # on_library_drop(ref, point): a library item dragged in
        self.on_picture_drop = None  # on_picture_drop(file, floor position xyz | None): a picture dragged in from outside
        self.on_drop = None  # on_drop(tool key, floor position xyz | None): a shelf tool dragged in
        self.on_groom = None  # on_groom(points [[x, y, z], ...], invert): a Groom brush stroke drawn on the skin
        self.on_cloth = None  # on_cloth({garment, tri, bary, point}): a click on the cloth with a 3D cloth tool
        # how the active cloth tool is used (cloth.tools kind): click | two_clicks | drag | stroke
        self.cloth_kind = "click"
        # on_cloth_drag(hit, points [[x, y, z]...], seconds): Drag released; on_cloth_stroke(hits): a Pinch stroke
        self.on_cloth_drag = None
        self.on_cloth_stroke = None
        self.on_cloth_key = None  # on_cloth_key("D") -> True when it picked a cloth tool (keymap viewport.cloth)
        self.cloth_drag: tuple | None = None  # (hit, plane normal, [points], [times]) while dragging cloth
        self.cloth_stroke: list | None = None  # hits along a Pinch stroke being drawn
        self.cloth_mark: np.ndarray | None = None  # a two-click tool's first point, until the second click
        self.groom_stroke: list | None = None  # the stroke being drawn
        self.groom_invert = False  # Ctrl held while stroking: shorten, thin, unclump
        self.groom_smooth = False  # Shift held while stroking: the stroke smooths, whatever the brush
        # the brush the Groom tool draws with: groom_brush() -> (radius m, strength); on_groom_brush(radius,
        # strength) when F / Shift+F change it
        self.groom_brush = lambda: (0.03, 1.0)
        self.on_groom_brush = None
        self.groom_curves = lambda: False  # whether strokes go into a Groom Curves: they may start on a curve itself
        self.groom_hover: np.ndarray | None = None  # where the brush circle sits on the skin
        self.brush_ring: np.ndarray | None = None  # (line pairs) the circle of a brush that draws its own (weight_paint.py)
        self._groom_adjust = None  # ("radius" | "strength", start x, start value, current value) during F / Shift+F
        self.setAcceptDrops(True)
        self.setMouseTracking(True)  # the Groom brush circle follows the mouse
        self.ghost: tuple[str, np.ndarray] | None = None  # object being dragged, and its offset
        self.ghost_form: tuple[str, np.ndarray, np.ndarray] | None = None  # one being turned or scaled: (name, turn, scale)
        self.on_view_key = None  # (key event) -> True when the window acted on it (keymap context "viewport")
        self.on_drag_object = None  # (tool) the Move, Rotate or Scale tool was pressed on the picked object
        self.ghosts: dict[str, tuple] = {}  # several objects following the mouse: name -> (offset, turn, scale)
        self.lamp_marks: list[tuple] = []  # (key, line pairs, on) of the lamps drawn: app/loose_objects.py
        self.loose_at = None  # (place) -> the lamp or camera there
        self.on_pick_loose = None  # (key) one of them was clicked
        self.empties: list[tuple] = []  # (object, 4x4 place, size, how it is drawn): app/object_pick.py
        self.carried = np.zeros(3)  # how far what the picked object hangs on has taken it: its handles go along
        self.ties = np.zeros((0, 3), np.float32)  # line pairs between what is picked and what it hangs on
        self.picked_objects = lambda: ()  # every picked object, the active one last
        self.shape_node = lambda key: None  # the last node of an object made of nodes
        self.extend = False  # Shift was held on the last pick: it adds to what is picked
        self.on_context = None  # (place) a right click that was not a drag
        self._menu_press: QPointF | None = None
        self.on_box = None  # (press place) a drag began in the Select tool
        self._box_press = None
        self.on_grab_move = None  # (name, offset) while G moves an object: the window shows the distance
        self.on_grab_end = None  # (name, kept) when G ends
        self._tool_drag = None
        self.show_grid = True
        self.show_tank = True
        self.show_particles = True
        self.show_outline = True  # round what is picked
        # the Flesh panel's layers, per character: {"skin": shown?, "muscles" | "bones": (points, triangles)}
        self.flesh_layers: dict[str, dict] = {}
        self.on_flesh = None  # (origin, direction) -> bool: the Flesh panel took a click on what lies under the skin
        self.recorded: dict = {}  # the cooked frames (MainWindow.frames), for motion paths
        self.hidden: set[str] = set()  # object names hidden from the outliner's eye toggle
        self.away: frozenset[str] = frozenset()  # what Local View (Numpad /) leaves out: the view's own, never the scene's
        self.cloth_highlight: tuple[str, str] | None = None  # (garment, panel) picked in the pattern window
        self.glide_ms = 0  # how long the view takes to a new angle; 0 = at once
        self._gliding, self._glide_anim, self._glide_to = False, None, None
        self.orbit_about = None  # () -> the middle of what is picked, or None (Preferences > Navigation > Orbit Around Selection)
        self.nav = dict(NAV)  # Preferences > Navigation (speeds are factors of the defaults)
        # arrangement points shown on the body (cloth.arrange): a click on one puts the selected panel there
        self.arrange_points: list[dict] = []
        self.arrange_body: Any = ()  # (K, 2, 3) lines round the body those points belong to, where it is not drawn in that pose
        self.on_arrange = None  # on_arrange(point name)
        # how the scene is shaded (Z pie, header buttons): lit (film look), solid (fast studio light) or debug
        self.shading = "lit"
        self.film = None
        # Solid mode's options, as Blender's Solid popover has them: lighting (studio, matcap or flat), which
        # matcap, matcap tinted by the object's colour or not, cavity (ridges and valleys) and outline
        self.solid_light = "studio"
        self.heat_quantity = "speed"  # Heatmap: what it colours by (view_modes.HEAT_QUANTITIES)
        self.color_by = "own"  # Color: everything's own colour, a shade per object, or one colour per solver
        self.matcap = "Clay"
        self.matcap_tint = False
        self.cavity = False
        self.cavity_ridge = 1.0
        self.cavity_valley = 1.0
        self.outline = False
        self.shader_check = False  # a rack of library-material spheres in front of the scene (shader_check.py)
        # display and template flags: what the displayed node and template nodes look like (geo_overlay)
        self.overlay_display = None  # OverlayMesh | None
        # the displayed field node as its brick store (field_store.LiveField): traced on the GPU in every view mode,
        # picked on the CPU from the same bricks. Fields are never meshed for the view (the mesher is for export)
        self.overlay_field = None
        self.overlay_frame: float | None = None  # the frame the displayed geometry was drawn for
        self.overlay_templates: list = []
        self.overlay_object_fields: tuple = ()  # LiveField of each other object in the scene that is a field (core/scene_objects.py)
        self.overlay_effects: tuple = ()  # OverlayMesh of each Effect Output that is not the displayed node
        self.overlay_template_fields: list = []  # template-flagged field nodes (LiveField), faint lines
        self._stream_poll = None  # QTimer while a huge cloud's streamed LOD builds (repaint when it is ready)
        self.handles: list = []  # parameter handles (handles_view.Gizmo), drawn on top of everything
        self.on_handle = None  # set by the window: on_handle(gizmo, part, args, final)
        self.on_handle_cancel = None  # set by the window: the drag was cancelled (Esc / right-click)
        # the scene's cameras (set by the window): all of them, the one in use, its path
        self._init_panes()
        self.pane_y = 0  # while a view is drawn: its top in the frame, device pixels
        self.shot_cameras: list = []
        self.camera_in_use = ""
        self.camera_path: np.ndarray | None = None
        self.view_options: dict = {}
        self.free_camera = self.camera
        self.outlined: frozenset = frozenset()  # the selected object: its id and its nodes' (set_outlined)
        self.picked_copy: tuple | None = None  # (node, copy): the one of its copies that was clicked (core/copies_draw)
        self._copy_hit: tuple | None = None  # the same for the ray looked at last
        self.outlined_each: tuple = ()  # the same, one set of names for each selected thing
        self.plain = False  # True while the view is taken as pictures: no handles, camera frames or names over it
        self.settle_pictures = True  # a picture waits for a changed Rendered shot, however long that takes; view_image says no
        self.picture_area = None  # set by the Stage: () -> QRect of the view that nothing covers
        self.picture_ratio = None  # set by the window: () -> width / height of a render to outline in the free view, or None
        self.camera_picture = lambda: None  # (h, w, 4) uint8: the picture behind the camera in use
        self.on_left_camera = None  # the view left the camera it looked through (an orbit)
        self.lock_camera = False  # orbiting and zooming move the camera looked through
        self.on_camera_moved = None  # (ShotCamera, orbit camera, final): with the lock on
        self.on_view_zoom = self.on_view_pan = None  # the wheel and a pan while looking through a camera
        self._pivot: np.ndarray | None = None  # what lay under the mouse where a turn or slide of the view began
        self.on_spot = None  # (world point | None, object there | None): the one click a panel waits for
        self.on_focus_pick = None  # (world point, camera of the view): Ctrl+Alt+click while looking through a camera
        self._handle_drag = None  # (handles_view.Drag, last args, virtual mouse, last real mouse)
        self.setMouseTracking(True)  # hover lights up handle parts

    def stream_overlay(self) -> str:
        """Pick huge displayed or template clouds' points for the current camera (geo_overlay.refresh_stream,
        gathered off the UI thread). While a build or a pick is pending, repaint on a timer until it lands;
        builds of clouds no longer shown are cancelled. Returns ``pending`` or ``done``."""
        from ..core import stream
        from . import geo_overlay as O

        if self._guest:  # one camera picks the points: the live view's
            return "done"
        shown = [m for m in (self.overlay_display, *self.overlay_effects, *self.overlay_templates) if m is not None]
        streamed = [m for m in shown if m.stream is not None]
        stream.keep_only([m.stream for m in streamed])
        if not streamed and self._stream_poll is None:
            return "done"
        _x, _y, vw, vh = self.view_rect()
        h = max(1, int(vh * self.devicePixelRatioF()))
        eye = self.camera.eye()
        f, r, u = self.camera.basis()
        frustum = (f, r, u, vw / vh)
        states = [O.refresh_stream(m, eye, self.camera.fov, h, frustum=frustum) for m in streamed]
        pending = "pending" in states
        if pending and self._stream_poll is None:
            from PySide6.QtCore import QTimer

            self._stream_poll = QTimer(self)
            self._stream_poll.setInterval(100)
            self._stream_poll.timeout.connect(self.update)
            self._stream_poll.start()
        elif not pending and self._stream_poll is not None:
            self._stream_poll.stop()
            self._stream_poll.deleteLater()
            self._stream_poll = None
        return "pending" if pending else "done"

    # Rendered is Orrastra Render's: only once it has registered (view_modes.register_renderer, gate R8)
    SHADINGS = ("wire", "solid", "xray", "heatmap", "color", "debug", "lit", "rendered")

    def set_shading(self, mode: str) -> None:
        if mode not in self.SHADINGS:
            raise ValueError(f"unknown shading {mode!r}")
        if mode == "rendered" and VM.renderer() is None:
            raise ValueError("Rendered needs Orrastra Render, which is not part of the app yet")
        if mode == "lit" and getattr(self, "ready", False) and self.film is None:
            mode = "solid"  # no float render targets on this GPU
        was, renderer = self.shading, VM.renderer()
        self.shading = mode
        if renderer is not None and was == "rendered" and mode != "rendered":
            renderer.stop(self)
        if renderer is not None and mode == "rendered" and was != "rendered":
            renderer.start(self)
        self.update()

    def set_heat(self, quantity: str) -> None:
        """Heatmap's quantity (view_modes.HEAT_QUANTITIES)."""
        if quantity not in VM.HEAT_QUANTITIES:
            raise ValueError(f"unknown heatmap quantity {quantity!r}")
        self.heat_quantity = quantity
        self.update()

    def set_color_by(self, by: str) -> None:
        """Color mode: everything's own colour, one shade per object, or one colour per solver."""
        if by not in VM.COLOR_BY:
            raise ValueError(f"unknown color grouping {by!r}")
        self.color_by = by
        self.update()

    def heat(self) -> tuple[dict, tuple[float, float] | None]:
        """Heatmap's values for this frame and the scale's (min, max) (None: nothing has the quantity). Kept per
        snapshot, so both the drawing and the scale in the bottom arm read the same numbers."""
        snap, cached = self.snapshot, getattr(self, "_heat", None)
        if cached is None or cached[0] is not snap or cached[1] != self.heat_quantity:  # held, not by id()
            vals = VM.heat_values(snap, self.heat_quantity)
            self._heat = cached = (snap, self.heat_quantity, vals, VM.heat_range(vals))
        return cached[2], cached[3]

    def mode_colour(self, kind: str, name: str | None = None) -> tuple | None:
        """The flat colour a view mode gives an object of this kind, or None to draw it in its own colours: Color's
        object or solver colour (None by Material), Wire's edge colour, Heatmap's no-data grey."""
        if self.shading == "color":
            if self.color_by != "solver" and (own := MK.colour_of(self.scene, name)) is not None:
                return own
            if self.color_by == "own":
                return None
            index = self.object_index(kind, name) if name is not None and self.color_by == "object" else 0
            return VM.object_colour(kind, index, self.color_by)
        if self.shading == "wire":
            return VM.wire_colour()
        if self.shading == "heatmap":
            return VM.nodata_colour()
        return None

    def fabric_rgb(self, fabric: str) -> tuple:
        """A fabric's colour (sRGB): the one it is rendered in where the view shows materials, and its label colour, the same as in the
        pattern window, where it does not."""
        from ..cloth.materials import SHEETS

        if self.shading in ("lit", "rendered") and fabric in SHEETS:
            return tuple(float(c) ** (1 / 2.2) for c in self.render_look().material(SHEETS[fabric].look or fabric).base_color)
        return ClothV.shade_rgb(fabric)

    def own_look(self, name: str | None) -> dict:
        """The look an object was given ({}: none), looked up once for each edit: every draw of every object asks."""
        from ..core import scene_objects as SO

        g = getattr(self.scene, "graph", None) if self.scene is not None else None
        if not g:
            return {}
        was = self.__dict__.get("_own_looks")
        if was is None or was[0] is not g:  # (an edit publishes another graph)
            was = self._own_looks = (g, SO.Owners(g), {})
        if name not in was[2]:
            was[2][name] = SO.look(g, name, was[1])
        return was[2][name]

    def object_rgb(self, name: str | None, default: tuple) -> tuple:
        """An object's colour (sRGB) as its look says, for every mode that shows objects in their own colours."""
        lk = self.own_look(name)
        if "colour" in lk:
            return tuple(float(c) for c in lk["colour"])
        if "material" in lk:
            return tuple(float(c) ** (1 / 2.2) for c in self.render_look().material(lk["material"]).base_color)
        return default

    def object_material(self, name: str | None) -> dict | None:
        """The material (``look.Material`` as a dict, its colour linear) of an object that was given a look, else None."""
        from dataclasses import asdict

        lk = self.own_look(name)
        if not lk:
            return None
        d = asdict(self.render_look().material(lk.get("material", "plastic")))
        if "colour" in lk:
            d["base_color"] = tuple(float(c) ** 2.2 for c in lk["colour"])
        return d | {k: float(lk[k]) for k in ("roughness", "metallic") if k in lk}

    def object_index(self, kind: str, name: str) -> int:
        """Where an object sits among the objects of its kind (Color's shade per object). The names are listed
        once per scene and frame, not per draw."""
        if kind == "geo":
            shown = [m.label for m in (self.overlay_display, *self.overlay_effects) if m is not None]
            return shown.index(name) if name in shown else 0
        sc, snap = self.scene, self.snapshot
        cache = self.__dict__.setdefault("_object_index", {})
        hit = cache.get(kind)
        if hit is None or hit[0] is not sc or hit[1] is not snap:
            names: list = []
            if kind == "rigid" and sc is not None:
                names = [b.name for b in sc.rigid_boxes] + [b.name for b in getattr(sc, "breakables", ())]
            elif kind == "character":
                names = sorted(self.characters())
            elif kind == "cloth":
                names = sorted(self.cloth())
            elif kind == "metal" and snap is not None:
                names = sorted(getattr(snap, "sheets", {}) or {})
            hit = cache[kind] = (sc, snap, {n: i for i, n in enumerate(names)})
        return hit[2].get(name, 0)

    SOLID_LIGHTS = ("studio", "matcap", "flat")

    def solid_shade(self, normals, lo: float, hi: float) -> np.ndarray:
        """Brightness for world-space face normals in the software views: the studio light, or in Solid's
        MatCap and Flat lighting the matcap's brightness (this view keeps object colours) or none at all."""
        n = np.atleast_2d(np.asarray(normals, float))
        light = self.solid_light if self.shading == "solid" else "flat" if self.shading in ("color", "wire") \
            else "studio"
        if light == "flat":
            return np.ones(len(n))
        if light == "matcap":
            from . import matcap as MC

            f, r, u = self.camera.basis()
            nv = np.stack([n @ r, n @ u, -(n @ f)], -1)
            rgb = MC.lookup(self.matcap, nv)
            return np.clip((rgb @ np.array([0.2126, 0.7152, 0.0722])) * 1.6, 0.05, 1.4)
        return lo + (hi - lo) * np.clip(n @ _LIGHT, 0, 1)

    def set_solid(self, light: str | None = None, matcap: str | None = None, tint: bool | None = None,
                  cavity: bool | None = None, outline: bool | None = None) -> None:
        """Change Solid mode's options (any left as None stay as they are)."""
        from . import matcap as MC

        if light is not None:
            if light not in self.SOLID_LIGHTS:
                raise ValueError(f"unknown solid lighting {light!r}")
            self.solid_light = light
        if matcap is not None:
            if matcap not in MC.MATCAPS:
                raise ValueError(f"unknown matcap {matcap!r}")
            self.matcap = matcap
        if tint is not None:
            self.matcap_tint = bool(tint)
        if cavity is not None:
            self.cavity = bool(cavity)
        if outline is not None:
            self.outline = bool(outline)
        self.update()

    # -- the picture a render takes ----------------------------------------------------------------------------------
    def picture_room(self) -> tuple[float, float, float, float]:
        """(left, top, right, bottom) px of the view that the panels and the view's controls cover."""
        if not self.whole():  # an area has only its own header over it
            return (8.0, float(HEAD), 8.0, 8.0) if min(self.view_rect()[2:]) > 3 * HEAD else (0.0, 0.0, 0.0, 0.0)
        r = self.picture_area() if self.picture_area is not None else None
        if r is None or r.width() < 160 or r.height() < 120:
            return (0.0, 0.0, 0.0, 0.0)
        return (float(r.x()), float(r.y()), float(max(0, self.width() - r.x() - r.width())), float(max(0, self.height() - r.y() - r.height())))

    def view_picture(self, ratio: float) -> tuple[float, float, float, float]:
        """(x, y, width, height) px, from the live view's corner, of the picture a render takes of it: as large as fits what the panels leave."""
        left, top, right, bottom = self.picture_room()
        _x, _y, W, H = self.view_rect()
        w, h = max(16.0, W - left - right), max(16.0, H - top - bottom)
        fw = min(w, h * ratio)
        return left + 0.5 * (w - fw), top + 0.5 * (h - fw / ratio), fw, fw / ratio

    def view_aim(self, ratio: float) -> dict:
        """{eye, target, fov (degrees)} of a camera that sees what a render of the free view takes. The view's middle is not the
        window's (panels cover part of it): the camera stands aside for that, and looks the same way, so a front view stays one."""
        cam = (self.free_camera if self.looking_through() else self.camera).lens_view()
        _x, _y, W, H = self.view_rect()
        x, y, w, h = self.view_picture(ratio)
        eye, d = cam.ray(x + 0.5 * w, y + 0.5 * h, W, H)
        fwd = cam.basis()[0]
        far = float(np.dot(np.asarray(cam.target, float) - eye, fwd)) / max(1e-3, float(np.dot(d, fwd)))
        fov = 2.0 * math.atan(h / H * math.tan(0.5 * cam.fov))
        aim = eye + far * d
        eye = aim - far * float(np.dot(d, fwd)) * fwd
        return {"eye": [round(float(v), 5) for v in eye], "target": [round(float(v), 5) for v in aim], "fov": round(math.degrees(fov), 3)}

    # -- views: one, or two side by side in Compare ------------------------------------------
    def panes(self) -> list[tuple]:
        """(x, y, width, height, camera) of the live view."""
        if self.looking_through():
            self.camera.inset = self.picture_room()
        return [(*self.view_rect(), self.camera)]

    def pane_at(self, pos) -> tuple:
        """The live view, the one the mouse is over: (x, y, width, height, camera)."""
        return self.panes()[0]

    # -- the scene's cameras (app/shot_view.py) ---------------------------------------------------------------------------
    def looking_through(self) -> bool:
        return hasattr(self.camera, "pose")

    def look_through(self, shot) -> None:
        """Draw through a ShotCamera, or None: back to the orbit camera as it was left."""
        if shot is None:
            if self.looking_through():
                self.camera = self.free_camera
        else:
            if not self.looking_through():
                self.free_camera = self.camera
            self.camera = shot
        self.update()

    def leave_camera(self) -> None:
        """Out of the camera, at the same place: what an orbit or a zoom does."""
        if self.looking_through():
            self.free_camera = self.camera.orbit()
            self.camera = self.free_camera
            if self.on_left_camera:
                self.on_left_camera()

    def set_outlined(self, *things) -> None:
        """What is selected, each thing by every name the view may draw it under: an outline goes round them."""
        each = tuple(t for t in (frozenset(n for n in names if n) for names in things) if t)
        if each != self.outlined_each:
            self.outlined_each = each
            self.outlined = frozenset().union(*each)
            if self.picked_copy is not None and self.picked_copy[0] not in self.outlined:
                self.picked_copy = None
            self.update()

    @property
    def unseen(self) -> frozenset:
        """Objects that are not shown: the outliner's eye, and "In viewport" switched off in the Lens, and what Local View leaves out."""
        return frozenset(self.hidden) | self.away | MK.hidden(self.scene)

    @property
    def undrawn(self) -> frozenset:
        """:attr:`unseen`, and those that show their wires or bounds in place of a surface."""
        return self.unseen | MK.undrawn(self.scene)

    def object_marks(self) -> list[tuple]:
        """[(line pairs, colour, alpha, hidden by what is in front)] the objects' display settings ask for."""
        out = self.unseen
        paths = self.__dict__.setdefault("_motion_paths", MK.Paths())
        now = int(getattr(self.snapshot, "frame", 0) or 0)
        picked = set(self.picked_objects())
        own = [(MK.empty_lines(M, size, show), "select" if k in picked else "text.dim", 0.95, False) for k, M, size, show in self.empties
               if isinstance(show, str) or k in picked or show.image is None]
        if len(self.ties):  # from what is picked to what it hangs on
            own.append((self.ties, "active", 0.6, False))
        return [*own, *MK.marks(self.scene, self.snapshot, out, self.shading == "wire"), *paths.lines(self.scene, self.recorded, now, out)]

    def camera_lines(self) -> list[tuple]:
        """[(line pairs, colour, alpha)] of the lamps and cameras drawn in the scene, without the one looked through."""
        from . import shot_view as SV

        g, out = self.view_options, []
        if g and g.get("lamps") and not self.plain:
            out += [(pts, "state.warning" if on else "text.disabled", 0.7 if on else 0.4) for _k, pts, on in self.lamp_marks]
        if not self.shot_cameras or not g:
            return out
        here = getattr(self.camera, "node", None)
        for c in self.shot_cameras:
            if c.node == here:
                continue
            tone = "active" if c.node == self.camera_in_use else "text.dim"
            if g["bodies"]:
                out.append((SV.body_lines(c, g["body_size"]), tone, 0.95))
            if g["limits"]:
                out.append((SV.limit_lines(c, g["body_size"]), tone, 0.6))
            faces = SV.stereo_faces(c, g["stereo_plane"], g["stereo_volume"])
            if len(faces):
                out.append((faces, tone, 0.45))
        if g["paths"] and self.camera_path is not None and len(self.camera_path) > 1 and here != self.camera_in_use:
            out.append((np.repeat(self.camera_path, 2, 0)[1:-1], "active", 0.5))
        return out

    def camera_names(self) -> list[tuple]:
        """[(name, world place)] written beside the cameras."""
        g = self.view_options
        if not g or not g["bodies"] or not g["names"]:
            return []
        here = getattr(self.camera, "node", None)
        return [(c.name, c.eye()) for c in self.shot_cameras if c.node != here]

    def paint_cameras(self, p) -> None:
        """Every view's camera frame and guides, and the cameras' names (2D, over everything)."""
        if self.plain:
            return
        for v in self.each_view():
            if v.rect is not None:
                p.setClipRect(QRectF(*v.rect))
            self._paint_view_cameras(p)
            if v.rect is not None:
                p.setClipping(False)

    def _paint_view_cameras(self, p) -> None:
        from .shot_view import outline, paint_frame

        panes = self.panes()
        ink = QColor(TOKENS["vp.label"])
        for x, y, w, h, cam in panes:
            if hasattr(cam, "pose"):
                paint_frame(p, cam, w, h, x, y)
        x, y, w, h, cam = panes[0]
        ratio = self.picture_ratio() if self.picture_ratio is not None and len(panes) == 1 and not self.looking_through() else None
        if ratio:
            a, b, fw, fh = self.view_picture(ratio)
            outline(p, x + a, y + b, fw, fh, QColor(TOKENS["vp.label"]), 0.45)
        for name, at in [*self.camera_names(), *MK.labels(self.scene, self.snapshot, self.unseen)]:
            xy, z = cam.project(np.asarray([at], float), w, h)
            if z[0] > 0.01 and 0 <= xy[0][0] <= w and 0 <= xy[0][1] <= h:
                p.setPen(ink)
                p.drawText(QRectF(x + float(xy[0][0]) + 8, y + float(xy[0][1]) - 18, 220, 16), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop, name)

    def view_span(self) -> tuple[int, int]:
        """(left edge, width) of the live view."""
        x, _y, w, _h = self.view_rect()
        return x, w

    drew = False  # it has drawn a picture (the start picture goes then)
    coming: dict[str, dict] = {}  # name -> a body an import has shaped so far (MainWindow._on_body_shaped)

    def characters(self) -> dict:
        snap = self.snapshot
        chars = snap.characters if snap is not None and getattr(snap, "characters", None) else {}
        if self.coming:  # a body being imported: plain until its character is in the scene
            if self.coming.keys() <= chars.keys():
                self.coming = {}
            chars = {**self.coming, **chars}
        live = getattr(self, "live_characters", None)  # the Pose tool's live skin replaces the cooked frame
        if live:
            chars = {**chars, **{n: {"look": c.get("look"), **chars.get(n, {}), "mesh": c["mesh"], "source": c["source"]}
                                 for n, c in live.items()}}
            for n, c in live.items():
                if c.get("outfit") and c["outfit"][1] is not None:  # the skin under the clothes isn't drawn
                    mesh, look = c["mesh"], chars[n].get("look")
                    tris = mesh["triangles"] if look is None else look.live(mesh["triangles"])
                    chars[n]["mesh"] = {**mesh, "triangles": shown_triangles(tris, c["outfit"][1])}
                    chars[n]["hidden"] = c["outfit"][1]
        return {n: c for n, c in chars.items() if n not in self.unseen}

    def hair_lines(self) -> list:
        """[(segments, colours)] of the hair in the shot; a character posed live brings its own."""
        snap, live = self.snapshot, getattr(self, "live_characters", None) or {}
        cooked = (getattr(snap, "hair", None) if snap is not None else None) or {}
        hair = {**cooked, **{n: c["hair"] for n, c in live.items() if "hair" in c}}
        return [h for n, h in hair.items() if h is not None and n not in self.unseen]

    def character_bounds(self):
        return CV.bounds(self.characters())

    def cloth(self) -> dict:
        snap = self.snapshot
        cloth = snap.cloth if snap is not None and getattr(snap, "cloth", None) else {}
        live = {n: c for n, c in (getattr(self, "live_characters", None) or {}).items() if c.get("outfit")}
        if live:  # posed live: the clothes come along
            cloth = {n: c for n, c in cloth.items() if c.get("of") not in live}
            for c in live.values():
                cloth |= c["outfit"][0]
        bare = {n for n, shows in self.flesh_layers.items() if not shows.get("skin", True)}  # looked at under the skin
        return {n: c for n, c in cloth.items() if n not in self.unseen and c.get("of") not in self.unseen | bare}

    def set_display(self, what: str, on: bool) -> None:
        setattr(self, f"show_{what}", bool(on))
        self.update()

    def frame_all(self, near: float = 1.0) -> None:
        """Frame the tank, the objects, the characters and the displayed geometry together; ``near`` under 1 goes closer than where a ball round it all fits."""
        b = self.scene_bounds()
        if b is not None and self.shader_check:
            rb = SC.bounds(self.shader_spheres())
            b = (np.minimum(b[0], rb[0]), np.maximum(b[1], rb[1]))
        if b is not None:
            with self.glide():
                if self.camera.frame(*b):
                    self.camera.distance *= near
                    self._framed()
        self.update()

    def _fit_room(self) -> None:
        """A pinned bench frame leaves the shot less than the window: back the camera off so what was just framed
        fits the shot's shorter side (``frame_room()`` -> (w, h) px the shot keeps; set by the Stage)."""
        room = getattr(self, "frame_room", None)
        if self.whole() and room is None:
            return
        w, h = room() if self.whole() else self.view_rect()[2:]  # (an area narrower than it is high fits its width)
        side = min(int(w), int(h))
        if 0 < side < self.view_height():
            self.camera.distance *= self.view_height() / side

    def shows_floor(self) -> bool:
        """Whether the lighting's solid floor is on (the Render page's Floor, the overlays menu)."""
        from ..core import render_options as RO

        return bool(RO.of(getattr(self.scene, "render", None))["floor"])

    def shows_land(self) -> bool:
        """Built terrain is among what is shown."""
        nodes = (getattr(self.scene, "graph", None) or {}).get("nodes") or {}
        shown = (self.overlay_field, *(getattr(self, "overlay_object_fields", None) or ()))
        return any((nodes.get(getattr(f, "node", None)) or {}).get("type") == "terrain_to_field" for f in shown)

    def floor_seen(self) -> bool:
        """Whether the view draws the floor: not from under it, where it would hide the whole scene (Front view, framed high)."""
        if getattr(self.camera, "ortho", False) and self.camera.facing_axis() in (0, 1):
            return False  # edge on
        return self.shows_floor() and float(self.camera.eye()[2]) > self.ground_height()

    def ground_height(self) -> float:
        tank = self.scene.tank if self.scene is not None else None
        return min(0.0, float(tank.lo[2])) - 1e-4 if tank is not None else 0.0

    def shader_spheres(self):
        """Shader Check's spheres: (material, centre, radius), in front of what the scene holds."""
        b = self.scene_bounds()
        return SC.layout(*(b if b is not None else (None, None)), ground=self.ground_height())

    def set_shader_check(self, on: bool) -> None:
        self.shader_check = bool(on)
        self.update()

    def scene_bounds(self):
        """(lo, hi) around the tank, the objects, the characters and the displayed geometry, or None."""
        if self.scene is None:
            return None
        lo, hi = [], []
        if self.scene.tank is not None:
            lo.append(np.array(self.scene.tank.lo, float))
            hi.append(np.array(self.scene.tank.hi, float))
        elif self.scene.rigid_boxes or self.scene.liquid_bodies:
            # each box by the ball round it: right however it is turned, and never a view from inside it
            pts = [np.array(b.position) + s * float(np.linalg.norm(b.half_extents)) / 3**0.5 for b in self.scene.rigid_boxes for s in (-1, 1)]
            pts += [np.array(c) for b in self.scene.liquid_bodies if b.flow != "drops" for c in (b.lo, b.hi)]
            if pts:
                lo.append(np.min(pts, 0) - 0.1)
                hi.append(np.max(pts, 0) + 0.1)
        cb = self.character_bounds()
        clb = ClothV.bounds(self.cloth())
        if clb is not None:
            lo.append(np.asarray(clb[0], float) - 0.1)
            hi.append(np.asarray(clb[1], float) + 0.1)
        if cb is not None:
            lo.append(np.asarray(cb[0], float) - 0.05)
            hi.append(np.asarray(cb[1], float) + 0.05)
        # the displayed node's geometry (a groom, a mesh) and the effects
        for shown in (getattr(self, "overlay_display", None), *getattr(self, "overlay_effects", ())):
            if shown is None:
                continue
            pts = shown.box if shown.box is not None else shown.points
            if len(pts):  # a streamed geometry: its whole box, not just the triangles drawn now
                lo.append(np.min(pts, 0).astype(float))
                hi.append(np.max(pts, 0).astype(float))
        for live in self.shown_fields():  # the fields in the scene: their bricks' boxes
            lo.append(np.asarray(live.lo, float))
            hi.append(np.asarray(live.hi, float))
        if lo:
            return np.min(lo, 0), np.max(hi, 0)
        return None

    def set_view(self, name: str) -> None:
        if self.looking_through():
            self.leave_camera()
        with self.glide():
            self.camera.set_view(name)
            if name == "persp":
                self.camera.ortho = self.camera.on_axis = False
            else:
                self.camera.to_axis(self.nav["auto_perspective"])
            self.frame_all()

    def toggle_ortho(self) -> None:
        """Between perspective and orthographic (Blender's Numpad 5)."""
        if self.looking_through():
            self.leave_camera()
        self.settle()
        self.camera.ortho, self.camera.on_axis = not self.camera.ortho, False
        self.update()

    def set_view_lift(self, px: float | tuple[float, float], animate: bool = False) -> None:
        """Lift the shot by ``px`` screen pixels (0: back where it was) by panning the camera along its up axis.

        The Stage calls this when the timeline drawer opens or closes (bible: the view shifts up so the subject
        stays visible above the drawer, and returns when it closes). The pan is kept as a world vector, so closing
        takes back exactly what opening added, even if the user orbited in between; the camera moves at no other
        time. ``animate`` eases it over the drawer's slide (off for Reduce motion and tests)."""
        self.settle()
        cam = self.free_camera if self.looking_through() else self.camera  # a shot's camera stays: its frame makes room instead
        h = max(1, self.height())
        s = 0.5 * h / math.tan(0.5 * cam.angle)  # px per unit of view-plane offset at depth 1 (as in project())
        _, r, u = cam.basis()
        # a pinned bench frame (Stage with benches) moves the subject sideways and up into what the shot keeps:
        # px may be (dx, dy), screen px to move the subject by (y down); a plain number lifts it by that many px
        dx, dy = (float(px[0]), float(px[1])) if isinstance(px, tuple | list) else (0.0, -float(px or 0.0))
        k = cam.distance / s
        want = (u * (dy * k) - r * (dx * k)) if (dx or dy) else np.zeros(3)
        self._lift_px = (dx, dy) if dx else -dy
        if self.looking_through():
            self.camera.inset = (max(0.0, 2.0 * dx), max(0.0, 2.0 * dy), max(0.0, -2.0 * dx), max(0.0, -2.0 * dy))
        anim = getattr(self, "_lift_anim", None)
        if anim is not None:  # a slide still running stops where it is: the new one starts from there
            anim.stop()
        applied = getattr(self, "_view_lift", None)  # what the camera carries now, half a slide included
        delta = want - (np.zeros(3) if applied is None else applied)
        if not np.any(delta):
            return
        if not animate:
            self._lift_by(delta)
            self.update()
            return
        from PySide6.QtCore import QEasingCurve, QVariantAnimation

        if anim is None:
            anim = QVariantAnimation(self)  # one animation, reused: nothing piles up as drawers open and close
            anim.setStartValue(0.0)
            anim.setEndValue(1.0)
            anim.setEasingCurve(QEasingCurve.OutCubic)  # the same curve as the drawer, so they move as one
            anim.valueChanged.connect(lambda v: self._lift_step(float(v)))
            self._lift_anim = anim
        anim.setDuration(TOKENS["motion.drawer"])
        self._lift_left = (delta, 0.0)  # the whole move, and how much of it is done
        anim.start()

    def _lift_by(self, delta) -> None:
        cam = self.free_camera if self.looking_through() else self.camera
        cam.target = cam.target + delta
        applied = getattr(self, "_view_lift", None)
        self._view_lift = delta.copy() if applied is None else applied + delta

    def _framed(self) -> None:
        """The camera was just framed afresh: framing centres the whole window, so lift again for an open drawer
        (by what the drawer covers now: the window may have been resized since it opened)."""
        self._fit_room()
        anim = getattr(self, "_lift_anim", None)
        if anim is not None:
            anim.stop()
        self._lift_left = None
        self._view_lift = None
        if getattr(self, "_lift_px", 0.0):
            now = getattr(self, "lift_now", None)
            self.set_view_lift(now() if now is not None else self._lift_px)

    def _lift_step(self, t: float) -> None:
        left = getattr(self, "_lift_left", None)
        if left is None:
            return
        delta, done = left
        self._lift_by(delta * (t - done))
        self._lift_left = None if t >= 1.0 else (delta, t)
        self.update()

    def _ray(self, pos):
        x0, y0, vw, vh, cam = self.pane_at(pos)
        return cam.ray(pos.x() - x0, pos.y() - y0, max(1, vw), max(1, vh))

    def follow_handles(self) -> None:
        """Put an object's handles on the object where this frame shows it (a sim may have carried it away
        from its start place). Frozen during a drag, so the handle stays under the mouse."""
        if self._handle_drag is not None or not self.handles or self.scene is None:
            return
        bodies = getattr(self.snapshot, "bodies", None)
        index = {b.name: i for i, b in enumerate(self.scene.rigid_boxes)}
        for g in self.handles:
            i = index.get(g.node)
            if i is None or bodies is None or i >= len(bodies) or "origin" not in g.raw:
                g.offset = np.asarray(self.carried, float)
                continue
            g.offset = np.asarray(bodies[i][:3], float) - np.asarray(g.raw["origin"], float)
        if self.ghost is not None:  # G or the Move tool: the handles ride with the object being moved
            for g in self.handles:
                if g.node == self.ghost[0]:
                    g.offset = np.asarray(g.offset, float) + self.ghost[1]

    def _handle_at(self, pos):
        from . import handles_view as HV

        if not self.handles:
            return None
        self.follow_handles()
        x0, y0, vw, vh, cam = self.pane_at(pos)
        return HV.pick(self.handles, cam, max(1, vw), max(1, vh), pos.x() - x0, pos.y() - y0)

    def cancel_handle_drag(self) -> bool:
        """Drop the handle drag in progress: nothing is committed (Esc or right-click, as in Blender)."""
        if self._handle_drag is None:
            return False
        drag = self._handle_drag[0]
        self._handle_drag = None
        drag.g.hot = None
        if self.on_handle_cancel:
            self.on_handle_cancel(drag.g)
        self.update()
        return True

    def nav_drag(self, kind: str, dx: float, dy: float) -> None:
        """Turn, slide or zoom the view by a drag of (dx, dy) px: the mouse in the view, or its round buttons. Looking
        through a camera, an orbit leaves it and a pan or zoom moves the picture, unless the camera is locked to the view."""
        self.settle()
        if self.looking_through():
            if self.lock_camera:
                self._move_shot(lambda c: self._navigate(c, kind, dx, dy))
                return
            if kind == "orbit":
                self.leave_camera()
            elif kind == "zoom":
                if self.on_view_zoom:
                    self.on_view_zoom(ZOOM_STEP ** (self._zoom_px(dx, dy) / 40.0 * self.nav["zoom"]))
                return
            else:  # a pan slides the picture in the view, as in Blender
                if self.on_view_pan:
                    self.on_view_pan(dx / self.view_rect()[2], -dy / self.view_height())
                return
        self._navigate(self.camera, kind, dx, dy)
        self.update()

    FAR = 20.0  # times the view's distance: ground further off than this is background, not a thing to turn round

    def _nav_from(self, pos) -> None:
        """A turn, slide or zoom begins at ``pos``: by what lies under it (Preferences > Navigation > Auto Depth), or as
        before over empty space."""
        self._pivot = None
        if not self.nav["auto_depth"] or self.looking_through() or not isinstance(self.camera, OrbitCamera):
            return
        at = self.surface_at(pos)
        if at is not None and np.linalg.norm(np.asarray(at) - self.camera.lens_view().eye()) < self.FAR * self.camera.distance:
            self.camera.aim_at(at)
            self._pivot = np.asarray(at, float)

    def _move_shot(self, change, final: bool = False) -> None:
        """Move the camera looked through as if it were the orbit camera (Lock Camera to View)."""
        shot = self.camera
        orbit = self._locked or shot.orbit()
        change(orbit)
        self._locked = None if final else orbit
        shot.set_pose({**shot.pose, "eye": orbit.eye().tolist(), "target": np.asarray(orbit.target, float).tolist()}, shot.size)
        if self.on_camera_moved:
            self.on_camera_moved(shot, orbit, final)
        self.update()

    def _zoom_px(self, dx: float, dy: float) -> float:
        """How far a zoom drag went, down as positive: up or to the right goes closer (Preferences > Navigation > Zoom Axis)."""
        return -dx if self.nav["zoom_axis"] == "horizontal" else dy

    @contextmanager
    def glide(self):
        """What moves the view inside this is seen as a short move instead of a jump (Preferences > Navigation > Smooth View)."""
        self.settle()
        cam = self.camera
        if self._gliding or self.glide_ms <= 0 or not isinstance(cam, OrbitCamera):
            yield
            return
        was = cam.pose_now()
        self._gliding = True
        try:
            yield
        finally:
            self._gliding = False
        to = cam.pose_now()
        if cam is not self.camera or to == was:
            return
        anim = self._glide_anim = QVariantAnimation(cast(QWidget, self))
        anim.setDuration(int(self.glide_ms))
        anim.setStartValue(0.0)
        anim.setEndValue(1.0)
        anim.setEasingCurve(QEasingCurve.Type.InOutQuad)
        self._glide_to = (cam, to)
        last = [was]

        def step(t) -> None:
            if self._glide_anim is not anim:
                return
            if cam.pose_now() != last[0]:  # something else moved the view: that wins
                self._glide_anim = self._glide_to = None
                anim.stop()
                anim.deleteLater()
                return
            cam.put_between(was, to, float(t))
            last[0] = cam.pose_now()
            cast(QWidget, self).update()

        cam.put_between(was, to, 0.0)
        last[0] = cam.pose_now()
        anim.valueChanged.connect(step)
        anim.finished.connect(lambda: self.settle() if self._glide_anim is anim else None)
        anim.start()

    def settle(self) -> None:
        """End a glide at once, where it was going."""
        anim, to = self._glide_anim, self._glide_to
        self._glide_anim = self._glide_to = None
        if to is not None:
            to[0].put_between(to[1], to[1], 1.0)
        if anim is not None:
            anim.stop()
            anim.deleteLater()

    def _navigate(self, camera, kind: str, dx: float, dy: float) -> None:
        if kind == "orbit":
            k = ORBIT_STEP * self.nav["orbit"]
            yaw, pitch = camera.yaw - dx * k, min(1.5, max(-1.5, camera.pitch + dy * k))  # under the floor too, as in Blender
            camera.off_axis()
            about = self.orbit_about() if self.nav["orbit_selection"] and self.orbit_about is not None else None
            about = self._pivot if about is None else about
            if about is not None and camera is self.camera:
                camera.turn_about(about, yaw, pitch)
            else:
                camera.yaw, camera.pitch = yaw, pitch
        elif kind == "zoom":
            camera.distance *= ZOOM_STEP ** (-self._zoom_px(dx, dy) / 40.0 * self.nav["zoom"])
        else:
            _, r, u = camera.basis()
            k = camera.distance * PAN_STEP * self.nav["pan"]
            if self._pivot is not None and camera is self.camera:  # what was grabbed goes with the mouse
                k = camera.distance * 2.0 * math.tan(0.5 * camera.angle) / max(1, self.view_height()) * self.nav["pan"]
            camera.target = camera.target + (-dx * r + dy * u) * k

    def zoom_wheel(self, e) -> None:
        """Wheel zoom: speed, direction and zoom-to-mouse from Preferences > Navigation."""
        self.settle()
        notches = e.angleDelta().y() / 120.0
        if self.nav["invert_zoom"]:
            notches = -notches
        factor = ZOOM_STEP ** (notches * self.nav["zoom"])
        if self.looking_through():
            if self.lock_camera:
                self._move_shot(lambda c: setattr(c, "distance", c.distance * factor), final=True)
            elif self.on_view_zoom:
                self.on_view_zoom(1.0 / factor)
            return
        if self.nav["zoom_to_mouse"]:
            # the point under the mouse stays under the mouse (Blender's Zoom to Mouse Position)
            self._nav_from(e.position())
            self._pivot = None
            o, d = self._ray(e.position())
            f = self.camera.basis()[0]
            depth = float((self.camera.target - o) @ f) / max(float(d @ f), 1e-3)
            p = o + d * depth
            self.camera.target = p + (self.camera.target - p) * factor
        self.camera.distance *= factor
        self.update()

    def mousePressEvent(self, e):
        if self._groom_adjust is not None:  # a click ends F / Shift+F: left keeps, right cancels
            self._end_groom_adjust(keep=e.button() == Qt.LeftButton)
            return
        if self.groom_stroke is not None and e.button() == Qt.RightButton:  # a right-click cancels a stroke
            self.groom_stroke = None
            self.update()
            return
        if (self.cloth_drag is not None or self.cloth_stroke is not None) and e.button() == Qt.RightButton:
            self.cloth_drag = self.cloth_stroke = None  # a right-click cancels a cloth drag or stroke
            self.update()
            return
        if self.field_drag is not None and e.button() == Qt.RightButton:  # a right-click cancels a field tool
            self.field_drag = None
            if self.on_field_drag:
                self.on_field_drag(None, None)
            self.update()
            return
        alt = e.modifiers() & Qt.AltModifier and self.nav["alt_orbit"]
        if self._handle_drag is not None:  # any other button during a drag cancels it
            if e.button() != Qt.LeftButton:
                self.cancel_handle_drag()
            return
        if self.on_spot is not None and e.button() == Qt.LeftButton and not e.modifiers() & Qt.KeyboardModifier.AltModifier:
            self.on_spot(*self.thing_at(e.position()))
            return
        if e.button() == Qt.LeftButton and e.modifiers() & Qt.AltModifier and e.modifiers() & Qt.ControlModifier and self.on_focus_pick \
                and hasattr(self.pane_at(e.position())[4], "pose"):
            at = self.surface_at(e.position())
            if at is not None:
                self.on_focus_pick(at, self.pane_at(e.position())[4])
            return
        if e.button() == Qt.LeftButton and not alt:
            hit = self._handle_at(e.position())
            if hit is not None:  # a handle under the mouse wins over the tool
                from . import handles_view as HV

                g, part = hit
                g.hot = part
                pane = self.pane_at(e.position())
                drag = HV.Drag(g, part, pane[4], max(1, pane[3]), self._ray(e.position()),
                               (e.position().x(), e.position().y()))
                self._handle_drag = (drag, None, e.position(), e.position())
                self.setFocus()  # so Esc reaches us
                self.update()
                return
        if e.button() == Qt.LeftButton and not alt and self.scene is not None:
            self._tool_press(e)
            return
        if e.button() == Qt.MiddleButton or (e.button() == Qt.LeftButton and alt):
            mods = e.modifiers()
            mode = "pan" if mods & Qt.ShiftModifier else "zoom" if mods & Qt.KeyboardModifier.ControlModifier else "orbit"
        else:
            mode = "pan"
        busy = self._tool_drag is not None or e.buttons() & (Qt.MouseButton.LeftButton | Qt.MouseButton.MiddleButton)
        self._menu_press = QPointF(e.position()) if e.button() == Qt.MouseButton.RightButton and not busy else None
        self._nav_from(e.position())
        self._drag = (mode, e.position())

    def mouseReleaseEvent(self, e):
        self._drag = self._box_press = self._pivot = None
        asked, self._menu_press = self._menu_press, None
        if self._locked is not None:
            self._move_shot(lambda c: None, final=True)
        if asked is not None and e.button() == Qt.MouseButton.RightButton and self.on_context is not None:
            self.on_context(asked)
            return
        if self.cloth_drag is not None or self.cloth_stroke is not None:
            if e.button() != Qt.LeftButton:
                return
            drag, stroke = self.cloth_drag, self.cloth_stroke
            self.cloth_drag = self.cloth_stroke = None
            self.update()
            if drag is not None and len(drag[2]) >= 2 and self.on_cloth_drag:
                hit, _, pts, times = drag
                self.on_cloth_drag(hit, [[float(v) for v in q] for q in pts], [t - times[0] for t in times])
            if stroke is not None and len(stroke) >= 2 and self.on_cloth_stroke:
                self.on_cloth_stroke(stroke)
            return
        if self.field_drag is not None:
            if e.button() != Qt.LeftButton:
                return
            fd, self.field_drag = self.field_drag, None
            self.field_label = None
            self.update()
            if self.on_field_gesture and (fd["kind"] == "plug" or fd["end"] is not None or abs(fd["amount"]) > 0
                                          or fd.get("style")):
                self.on_field_gesture(fd["kind"], fd)
            return
        if self.groom_stroke is not None:
            if e.button() != Qt.LeftButton:
                return
            pts, self.groom_stroke = self.groom_stroke, None
            self.update()
            if len(pts) >= 2 and self.on_groom:
                smooth = {"smooth": True} if self.groom_smooth else {}  # Shift: a smooth stroke
                self.on_groom([[float(v) for v in q] for q in pts], self.groom_invert, **smooth)
            return
        if self._handle_drag is not None:
            if e.button() != Qt.LeftButton:
                return
            drag, args = self._handle_drag[:2]
            self._handle_drag = None
            if getattr(drag.g, "clicks", False) and drag.still(e.position()):  # a click, not a drag
                if args is not None and self.on_handle_cancel:
                    self.on_handle_cancel(drag.g)
                args = {"click": True}
            elif args is None and e.modifiers() & Qt.KeyboardModifier.ShiftModifier and self.tool == "select" and self.scene is not None:
                self._tool_press(e)  # Shift+click where a handle lies: it was the object that was meant
                self._box_press = None
                return
            if args is not None and self.on_handle:
                self.on_handle(drag.g, drag.part, args, True)
            self.update()
            return
        # A G move started while a button was held ends on the next click, not on this release: ending it here
        # left the grab on with no drag, and that click then crashed the window (ui-stress seeds 28103, 29217)
        if self._tool_drag is not None:
            name, _, _ = self._tool_drag
            offset = self.ghost[1] if self.ghost else None
            self._tool_drag, self.ghost = None, None
            self.update()
            if offset is not None and np.linalg.norm(offset) > 1e-6 and self.on_move:
                self.on_move(name, [float(v) for v in offset])

    def mouseMoveEvent(self, e):
        if self._menu_press is not None:
            if (e.position() - self._menu_press).manhattanLength() < DRAG_START:
                return  # still a click: nothing moves
            self._menu_press = None  # a right drag pans
        if self._box_press is not None and self.on_box is not None:
            if not e.buttons() & Qt.MouseButton.LeftButton:
                self._box_press = None
            elif (e.position() - self._box_press).manhattanLength() >= DRAG_START:
                at, self._box_press = self._box_press, None
                self.on_box(at)
                return
        if self._groom_adjust is not None:
            what, x0, v0, _ = self._groom_adjust
            dx = e.position().x() - x0
            v = max(0.001, min(1.0, v0 * 1.01 ** dx)) if what == "radius" else max(0.0, min(1.0, v0 + dx / 300))
            self._groom_adjust = (what, x0, v0, v)
            self.update()
            return
        if self.tool == "groom" and not self._drag:  # the brush circle follows the mouse over the skin
            o, d = self._ray(e.position())
            self.groom_hover = self.groom_hit(o, d)
            self.update()
        if self.cloth_drag is not None:
            hit, normal, pts, times = self.cloth_drag
            o, d = self._ray(e.position())
            den = float(np.dot(d, normal))
            if abs(den) > 1e-9:
                t = float(np.dot(hit["point"] - o, normal)) / den
                if t > 0:
                    pts.append(np.asarray(o, float) + t * np.asarray(d, float))
                    times.append(time.monotonic())
                    self.update()
            return
        if self.cloth_stroke is not None:
            o, d = self._ray(e.position())
            hit = self.cloth_pick(o, d)
            if (hit is not None and hit["garment"] == self.cloth_stroke[0]["garment"]
                    and np.linalg.norm(hit["point"] - self.cloth_stroke[-1]["point"]) > self.camera.distance * 0.004):
                self.cloth_stroke.append(hit)
                self.update()
            return
        if self.field_drag is not None:
            self._field_move(e)
            return
        if self.groom_stroke is not None:
            self.groom_invert |= bool(e.modifiers() & Qt.ControlModifier)
            self.groom_smooth |= bool(e.modifiers() & Qt.KeyboardModifier.ShiftModifier)
            o, d = self._ray(e.position())
            hit = self.groom_hit(o, d)
            if hit is not None and np.linalg.norm(hit - self.groom_stroke[-1]) > self.camera.distance * 0.004:
                self.groom_stroke.append(hit)
                self.update()
            return
        if self._handle_drag is not None:
            drag, args, virt, last = self._handle_drag
            if args is None and getattr(drag.g, "clicks", False) and drag.still(e.position()):
                return  # it may still be a click
            mods = e.modifiers()
            # Shift: fine control (the handle follows a tenth of the mouse); Ctrl: snap to grid / 5 degree steps
            virt = virt + (e.position() - last) * (HANDLE_FINE if mods & Qt.ShiftModifier else 1.0)
            new = drag.args(self._ray(virt), (virt.x(), virt.y()), snap=bool(mods & Qt.ControlModifier))
            self._handle_drag = (drag, new if new is not None else args, virt, e.position())
            args = new
            if args is not None:
                if self.on_handle:
                    self.on_handle(drag.g, drag.part, args, False)
            self.update()
            return
        if not e.buttons() and self.handles:  # hover: light up the part under the mouse
            hit = self._handle_at(e.position())
            hot = (hit[0], hit[1]) if hit else (None, None)
            changed = False
            for g in self.handles:
                want = hot[1] if g is hot[0] else None
                if g.hot != want:
                    g.hot, changed = want, True
            if changed:
                self.setCursor(Qt.PointingHandCursor if hit else Qt.ArrowCursor)
                self.update()
        if not e.buttons():
            self._hover_soon(e.position())
            if self.tool == "field" and self.field_kind == "plug" and self.on_field_drag:  # a click places it: show it first
                self._plug_hover(e.position())
        if self._tool_drag is not None:
            self._tool_move(e)
            return
        if not self._drag:
            return
        mode, last = self._drag
        d = e.position() - last
        self._drag = (mode, e.position())
        self.nav_drag(mode, d.x(), d.y())

    def floor_point(self, pos):
        """Where a screen point lands on the tank floor, lifted to drop height (None if it misses)."""
        from .picking import ray_plane_z

        if self.scene is None:
            return None
        o, d = self._ray(pos)
        floor = self.scene.tank.lo[2] if self.scene.tank is not None else 0.0
        hit = ray_plane_z(o, d, floor)
        if hit is None:
            return None
        top = self.scene.tank.hi[2] if self.scene.tank is not None else floor + 1.0
        return [float(hit[0]), float(hit[1]), float(floor + 0.85 * (top - floor))]

    def picture_of(self) -> tuple:
        """What a picture of the view is made from, to tell whether the one on screen shows it."""
        return (self.scene, self.snapshot, self.overlay_field, self.overlay_frame, self.overlay_display,
                tuple(self.overlay_effects), tuple(self.overlay_object_fields), tuple(self.overlay_templates))

    def traced_field(self):
        """The LiveField drawn from its bricks right now (every view mode), or None."""
        return self.overlay_field

    def shown_fields(self) -> list:
        """The LiveFields drawn as solid things: the active one and the scene's other objects."""
        return [lv for lv in (self.overlay_field, *self.overlay_object_fields) if lv is not None]

    def surface_at(self, pos) -> list[float] | None:
        """The world point under a screen point: on the shown field, an object's box, else the ground."""
        from .field_store import surface_point
        from .picking import object_boxes, ray_obb, ray_plane_z

        if self.scene is None:
            return None
        o, d = self._ray(pos)
        d = np.asarray(d, float) / np.linalg.norm(d)
        forces = {f.name for f in getattr(self.scene, "forces", ())}  # drawn, but nothing lies on them
        hits = [t for n, c, R, h in object_boxes(self.scene, self.snapshot, self.unseen)
                if n not in forces and (t := ray_obb(o, d, c, R, h)) is not None and np.isfinite(t) and t > 0]
        hits += [float((p - o) @ d) for live in self.shown_fields() if (p := surface_point(live, o, d)) is not None]
        if (g := ray_plane_z(o, d, max(0.0, self.ground_height()))) is not None:
            hits.append(float((np.asarray(g, float) - o) @ d))
        return None if not hits else [float(x) for x in np.asarray(o, float) + min(hits) * d]

    def _things(self, pos, forces_too: bool = False) -> list[tuple[float, str | None, bool]]:
        """(distance, the object's name in the scene, is a person) of all a ray under a screen point meets; no name: the ground.
        ``forces_too``: the boxes of wind, fans and magnets as well, which a click picks."""
        from ..core.scene_objects import Owners
        from .field_store import pick as pick_field
        from .picking import object_boxes, ray_obb, ray_plane_z, ray_triangle_hit

        if self.scene is None:
            return []
        o, d = self._ray(pos)
        o, d = np.asarray(o, float), np.asarray(d, float) / np.linalg.norm(d)
        data = self.scene.graph
        forces = {f.name for f in getattr(self.scene, "forces", ())}  # drawn, but nothing lies on them
        owners = Owners(data)
        out: list[tuple[float, str | None, bool]] = []
        for n, c, R, h in object_boxes(self.scene, self.snapshot, self.unseen):
            if (forces_too or n not in forces) and (t := ray_obb(o, d, c, R, h)) is not None:
                out.append((float(t), n, False))
        for live in self.shown_fields():
            node, t = pick_field(live, o, d)
            if node is not None and t is not None:
                out.append((float(t), owners.of(live.node) or live.node, False))
        for m in (self.overlay_display, *self.overlay_effects):  # every object of triangles, the displayed one or not
            if m is None or not len(m.tris) or (got := ray_triangle_hit(o, d, m.points, m.tris)) is None:
                continue
            node = m.label or data.get("display")
            out.append((got[0], owners.of(node) or node, False))
        for n, c in self.characters().items():
            mesh = c.get("mesh")
            if mesh and (got := ray_triangle_hit(o, d, mesh["points"], mesh["triangles"])) is not None:
                out.append((got[0], n, True))
        if (g := ray_plane_z(o, d, max(0.0, self.ground_height()))) is not None:
            out.append((float((np.asarray(g, float) - o) @ d), None, False))
        return [x for x in out if np.isfinite(x[0]) and x[0] > 0]

    def thing_at(self, pos) -> tuple[list[float] | None, str | None]:
        """The world point under a screen point and the object it is on (None: the ground); (None, None) in the empty sky."""
        near = min(self._things(pos), key=lambda x: x[0], default=None)
        if near is None:
            return None, None
        o, d = self._ray(pos)
        d = np.asarray(d, float) / np.linalg.norm(d)
        return [float(x) for x in np.asarray(o, float) + near[0] * d], near[1]

    def pickable_at(self, pos) -> str | None:
        """The object a click at a screen point is on, forces and empties too."""
        if self.loose_at is not None and (key := self.loose_at(pos)) is not None:
            return key
        near = min(self._things(pos, forces_too=True), key=lambda x: x[0], default=None)
        return self.empty_at(pos) or (near[1] if near is not None else None)

    def person_at(self, pos) -> str | None:
        """The person under a screen point, when nothing is in front of them."""
        near = min(self._things(pos), key=lambda x: x[0], default=None)
        return near[1] if near is not None and near[2] else None

    def middle_point(self) -> list[float]:
        """Where something added without a place goes: on the ground under what the camera looks at."""
        t = self.camera.target
        return [float(t[0]), float(t[1]), max(0.0, self.ground_height())]

    def dragEnterEvent(self, e):
        from .library_panel import MIME as LIBRARY
        from .shelf import MIME

        if e.mimeData().hasFormat(MIME) or e.mimeData().hasFormat(LIBRARY) or _picture_files(e.mimeData()):
            e.acceptProposedAction()

    dragMoveEvent = dragEnterEvent

    def dropEvent(self, e):
        from .library_panel import MIME as LIBRARY
        from .shelf import MIME

        if e.mimeData().hasFormat(LIBRARY) and self.on_library_drop is not None:
            self.on_library_drop(bytes(e.mimeData().data(LIBRARY)).decode(), self.surface_at(e.position()))
            e.acceptProposedAction()
            return
        if (files := _picture_files(e.mimeData())) and self.on_picture_drop is not None:
            at = self.floor_point(e.position())
            for f in files:
                self.on_picture_drop(f, None if at is None else [at[0], at[1], max(0.0, self.ground_height())])
            e.acceptProposedAction()
            return
        if not e.mimeData().hasFormat(MIME) or self.on_drop is None:
            return
        key = bytes(e.mimeData().data(MIME)).decode()
        self.on_drop(key, self.floor_point(e.position()))
        e.acceptProposedAction()

    def arrange_point_at(self, o, d) -> str | None:
        """The arrangement point the ray passes closest to, within a small angle of it."""
        best, name = 0.03, None
        for pt in self.arrange_points:
            rel = np.asarray(pt["position"], float) - o
            along = float(rel @ d)
            if along <= 0:
                continue
            miss = float(np.linalg.norm(rel - along * d)) / along
            if miss < best:
                best, name = miss, pt["name"]
        return name

    def pick_at(self, pos) -> None:
        """Pick what is under a point, as a plain click with the Select tool does."""
        tool, box, self.tool, self.on_box = self.tool, self.on_box, "select", None
        try:
            self._tool_press(QMouseEvent(QEvent.Type.MouseButtonPress, pos, cast(QWidget, self).mapToGlobal(pos), Qt.MouseButton.LeftButton,
                                         Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier))
        finally:
            self.tool, self.on_box = tool, box

    def _tool_press(self, e):
        from .picking import pick, ray_plane_z

        o, d = self._ray(e.position())
        if self.flesh_layers and self.on_flesh is not None and self.tool == "select" and self.on_flesh(o, d):
            return
        if self.arrange_points and self.on_arrange:
            hit = self.arrange_point_at(o, d)
            if hit is not None:
                self.on_arrange(hit)
                return
        if self.tool == "groom":
            hit = self.groom_hit(o, d)
            if hit is not None:
                self.groom_stroke = [hit]
                self.groom_invert = bool(e.modifiers() & Qt.ControlModifier)
                self.groom_smooth = bool(e.modifiers() & Qt.KeyboardModifier.ShiftModifier)
            return
        if self.tool == "cloth":  # a 3D cloth tool (cloth.tools): the window does the job at the hit
            hit = self.cloth_pick(o, d)
            if hit is None:
                return
            if self.cloth_kind == "drag":  # pull the point on a plane facing the camera through it
                view = self.camera.eye() - hit["point"]
                view /= max(np.linalg.norm(view), 1e-12)
                self.cloth_drag = (hit, view, [hit["point"].copy()], [time.monotonic()])
            elif self.cloth_kind == "stroke":
                self.cloth_stroke = [hit]
            elif self.on_cloth:
                self.on_cloth(hit)
            self.update()
            return
        if self.tool == "field":  # a field modeling tool: start on the traced field's surface
            from .field_store import pick as pick_field

            live = self.overlay_field
            if live is None:
                return
            node, dist = pick_field(live, o, d)
            if node is None:
                return
            self.field_drag = {"kind": self.field_kind, "node": live.node, "shape": node, "origin": list(map(float, o)),
                               "direction": list(map(float, d)), "dist": dist, "press": (e.position().x(),
                               e.position().y()), "end": None, "amount": 0.0}
            if self.field_kind == "draw":  # draw on the face's plane: where the ray met it, square to it
                at = np.asarray(o, float) + dist * np.asarray(d, float)
                nrm = live.field.gradient(at[None])[0]
                self.field_drag.update(plane=(at, nrm / max(np.linalg.norm(nrm), 1e-12)), points=[at.tolist()])
            self.setFocus()
            return
        if self.tool == "add":
            at = self.floor_point(e.position())
            if at is not None and self.on_add:
                self.on_add(at)
            return
        choosing = self.tool in ("select", "move", "rotate", "scale")
        skip = self.unseen | MK.locked(self.scene)
        self.extend = choosing and bool(e.modifiers() & Qt.KeyboardModifier.ShiftModifier)
        self._box_press = QPointF(e.position()) if self.tool == "select" and self.on_box is not None else None
        if choosing and not self.extend and self.on_pick_loose is not None and (key := self.loose_at(e.position())) is not None:
            self.on_pick_loose(key)
            return
        if choosing and self.on_pick_node is not None and (empty := self.empty_at(e.position())) is not None:
            self.on_pick_node(self.shape_node(empty) or empty)
            if self.tool != "select" and not self.extend and self.on_drag_object is not None:
                self.on_drag_object(self.tool)
            return
        name = pick(self.scene, self.snapshot, o, d, skip)
        if self.tool == "select" and self.on_pick and self.characters() and (who := self.person_at(e.position())) is not None and who not in skip:
            self.on_pick(who)
            return
        if choosing and self.on_pick_node is not None:
            from .picking import object_boxes, ray_obb

            near = None
            if name is not None:
                near = next((ray_obb(o, d, c, R, h) for n, c, R, h in object_boxes(self.scene, self.snapshot,
                                                                                    self.unseen) if n == name), None)
            locked = self._node_locks(skip)
            lives = [lv for lv in self.shown_fields() if not locked(lv.node)]
            node, near = self._mesh_at(o, d, near, skip)
            if lives:  # the fields' bricks, as drawn: the nearest one under the cursor
                from .field_store import pick as pick_field

                got = [(dist, k, lv) for lv in lives for k, dist in [pick_field(lv, o, d, near)] if k is not None]
                if got:
                    _dist, node, lv = min(got, key=lambda g: g[0])
                    if lv is not self.overlay_field:
                        node = lv.node  # another object: all of it, not the shape in it
            if self.empties and (picture := self.picture_at(o, d, near)) is not None:
                node = self.shape_node(picture) or picture
            if node is not None:  # the field node that made the surface under the cursor
                self.picked_copy = self._copy_hit if self._copy_hit is not None and self._copy_hit[0] == node else None
                self.on_pick_node(node)
                if self.tool != "select" and not self.extend and self.on_drag_object is not None:
                    self.on_drag_object(self.tool)
                return
        if self.extend:  # beside everything: what is picked stays
            if name is not None and self.on_pick:
                self.on_pick(name)
            return
        if self.on_pick and (name is not None or self.tool not in ("rotate", "scale")):
            self.on_pick(name)
        if self.tool in ("rotate", "scale"):  # beside the object too: a turn needs room to swing
            if self.on_drag_object is not None:
                self.on_drag_object(self.tool)
            return
        if self.tool == "move" and name is not None:
            from .picking import object_boxes

            centre = next(c for n, c, _, _ in object_boxes(self.scene, self.snapshot, self.unseen) if n == name)
            start = ray_plane_z(o, d, centre[2])
            self._tool_drag = (name, start, e.position())
            self.ghost = (name, np.zeros(3))

    def mouseDoubleClickEvent(self, e) -> None:
        self.into_part = True
        try:
            self.mousePressEvent(e)
        finally:
            self.into_part = False

    def _node_locks(self, skip):
        """Whether a node belongs to an object in ``skip``, as a function of the node."""
        if not skip or self.scene is None:
            return lambda node: False
        from ..core.scene_objects import Owners

        owners = Owners(self.scene.graph)
        return lambda node: (owners.of(node) or node) in skip

    def _mesh_at(self, o, d, near: float | None, skip) -> tuple[str | None, float | None]:
        """(what the nearest mesh under the ray is, its distance), or (None, ``near``): the shape under the cursor in the
        displayed object's mesh, the last node of any other object."""
        from .picking import ray_triangle_hit, shape_of

        out, locked = None, self._node_locks(skip)
        self._copy_hit = None
        for m in (self.overlay_display, *self.overlay_effects):
            if m is not None and m.copies is not None and m.label and not locked(m.label):
                got = m.copies.hit(o, d)
                if got is not None and (near is None or got[0] < near):
                    out, near, self._copy_hit = m.label, got[0], (m.label, got[1])
            if m is None or not len(m.tris):
                continue
            hit = ray_triangle_hit(o, d, m.points, m.tris)
            if hit is None or (near is not None and hit[0] >= near):
                continue
            node = (shape_of(m, hit[1]) if m is self.overlay_display and self.overlay_field is None else None) or m.label
            if node and not locked(node):
                out, near, self._copy_hit = node, hit[0], None
        return out, near

    def paint_field_label(self, p) -> None:
        """The live dimensions of a field tool drag (BoxCutter-style): a small tag beside the cursor."""
        lab = self.field_label
        if not lab:
            return
        text, (x, y) = lab
        from PySide6.QtGui import QFont, QFontMetricsF

        f = QFont(self.font())
        f.setFamilies([n.strip().strip("'\"") for n in TOKENS["font.mono"].split(",")])
        f.setStyleHint(QFont.Monospace)
        f.setPointSizeF(max(8.0, f.pointSizeF()))
        p.setFont(f)
        fm = QFontMetricsF(f)
        lines = text.split("\n")
        tw = max(fm.horizontalAdvance(t) for t in lines) + 12
        th = fm.height() * len(lines) + 6
        vx, vy, vw, vh = self.view_rect()
        bx = min(max(vx + 4.0, x + 18), vx + vw - tw - 4)
        by = min(max(vy + 4.0, y + 14), vy + vh - th - 4)
        bg = QColor(TOKENS["bg.panel"])
        bg.setAlpha(215)
        p.setPen(QPen(QColor(TOKENS["border.strong"]), 1))
        p.setBrush(QBrush(bg))
        p.drawRect(QRectF(bx, by, tw, th))
        p.setPen(QColor(TOKENS["text"]))
        for i, t in enumerate(lines):
            p.drawText(QRectF(bx + 6, by + 3 + i * fm.height(), tw, fm.height()), Qt.AlignLeft | Qt.AlignVCenter, t)

    def _plug_hover(self, pos) -> None:
        from .field_store import pick as pick_field

        o, d = self._ray(pos)
        if self.overlay_field is not None and pick_field(self.overlay_field, o, d)[0] is not None:
            self.on_field_drag("plug", {"origin": list(map(float, o)), "direction": list(map(float, d))})
        else:
            self.drop_plug_outline()

    def drop_plug_outline(self) -> None:
        """Take the hovering plug's outline off the part (another tool's, and a drag's own, stay)."""
        if self.tool == "field" and self.field_kind == "plug" and self.field_drag is None and self.field_preview is not None:
            self.field_preview = None
            self.update()

    def _field_move(self, e):
        """A field tool drag: pull and bevel read how far the mouse went (metres at the surface's depth; up
        pulls out, Shift for a tenth), slot and loop cut follow the ray to where the stroke ends."""
        fd = self.field_drag
        x0, y0 = fd["press"]
        dx, dy = e.position().x() - x0, e.position().y() - y0
        cam = self.camera
        unit = (cam.distance if cam.ortho else fd["dist"]) * 2.0 * math.tan(0.5 * cam.angle) / max(1, self.view_height())
        fine = 0.1 if e.modifiers() & Qt.ShiftModifier else 1.0
        fd["cursor"] = (e.position().x(), e.position().y())
        if fd["kind"] == "panel":  # a panel line: the stroke's rays, one every few pixels
            rays = fd.setdefault("rays", [[fd["origin"], fd["direction"]]])
            last = fd.setdefault("last_px", fd["press"])
            if math.hypot(e.position().x() - last[0], e.position().y() - last[1]) >= 12:
                o, d = self._ray(e.position())
                rays.append([list(map(float, o)), list(map(float, d))])
                fd["last_px"] = (e.position().x(), e.position().y())
                fd["end"] = rays[-1]
        elif fd["kind"] == "draw":
            at, nrm = fd["plane"]
            o, d = self._ray(e.position())
            den = float(np.dot(d, nrm))
            if abs(den) < 1e-9:
                return
            p = np.asarray(o, float) + float(np.dot(at - o, nrm)) / den * np.asarray(d, float)
            if self.field_draw_shape == "lasso":
                if np.linalg.norm(p - fd["points"][-1]) > unit * 4:
                    fd["points"].append(p.tolist())
            else:
                fd["points"] = [fd["points"][0], p.tolist()]
            fd["end"] = fd["points"][-1]
        elif fd["kind"] == "pull":
            fd["amount"] = -dy * unit * fine
        elif fd["kind"] == "editbevel":  # right or up: wider
            fd["amount"] = (dx - dy) * unit * 0.5 * fine
        elif fd["kind"] in ("bevel", "edgebevel"):
            fd["amount"] = math.hypot(dx, dy) * unit * 0.5 * fine
        else:
            o, d = self._ray(e.position())
            fd["end"] = (list(map(float, o)), list(map(float, d)))
        if self.on_field_drag:
            self.on_field_drag(fd["kind"], fd)
        self.update()

    def _tool_move(self, e):
        from .picking import ray_plane_z

        name, start, press = self._tool_drag
        if e.modifiers() & Qt.ShiftModifier:  # Shift: move up and down
            dz = -(e.position().y() - press.y()) * self.camera.distance * 0.002
            self.ghost = (name, np.array([0.0, 0.0, dz]))
        elif start is not None:
            o, d = self._ray(e.position())
            hit = ray_plane_z(o, d, start[2])
            if hit is not None:
                off = hit - start
                off[2] = 0.0
                self.ghost = (name, off)
        self.update()

    def cloth_pick(self, o, d) -> dict | None:
        """The garment cloth a ray first meets: {garment, tri, bary, point}, or None."""
        from ..cloth.tools import ray_hit

        best = None
        for name, c in self.cloth().items():
            if c.get("kind") != "garment" or name in self.unseen:
                continue
            h = ray_hit(c["points"], c["triangles"], o, d)
            if h is not None and (best is None or h[2] < best[2]):
                best = (name, h[0], h[1], h[2])
        if best is None:
            return None
        return {"garment": best[0], "tri": best[1], "bary": best[2],
                "point": np.asarray(o, float) + best[3] * np.asarray(d, float)}  # fmt: skip

    def groom_hit(self, o, d) -> np.ndarray | None:
        """Where the Groom brush is: on the skin; for a Groom Curves, on the nearest curve under the mouse, and once a stroke
        has begun, on the plane through its start that faces the view (so grass can be pulled through the air)."""
        if not self.groom_curves():
            return self.skin_hit(o, d)
        o, d = np.asarray(o, float), np.asarray(d, float) / np.linalg.norm(d)
        if self.groom_stroke:
            at = np.asarray(self.groom_stroke[0], float)
            n = at - self.camera.eye()
            den = float(np.dot(d, n))
            t = float(np.dot(at - o, n)) / den if abs(den) > 1e-9 else -1.0
            return o + t * d if t > 0 else None
        m = self.overlay_display
        P = np.concatenate([m.fibres, m.lines, m.edges]) if m is not None else np.zeros((0, 3))
        if len(P):
            v = P - o
            t = v @ d
            off = np.linalg.norm(v - t[:, None] * d, axis=1) / np.maximum(t, 1e-9)
            i = int(np.argmin(np.where(t > 0, off, np.inf)))
            if t[i] > 0 and off[i] < 0.02:  # about a finger's width on the screen
                return P[i].astype(float)
        return self.skin_hit(o, d)

    def skin_hit(self, o, d) -> np.ndarray | None:
        """Where a ray first meets the faces of the displayed or template geometry (the skin a groom grows
        on), or None."""
        from .picking import ray_triangles

        best = None
        for m in [*self.overlay_templates, self.overlay_display]:
            if m is None or not len(m.tris):
                continue
            t = ray_triangles(o, d, m.points, m.tris)
            if t is not None and (best is None or t < best):
                best = t
        for live in [*self.overlay_template_fields, *self.shown_fields()]:  # fields: their bricks, as drawn
            if live is None:
                continue
            from .field_store import ray_hit

            dn = np.asarray(d, float) / np.linalg.norm(d)
            t = ray_hit(live, o, dn)
            if t is not None:
                t /= np.linalg.norm(d)
                if best is None or t < best:
                    best = t
        return None if best is None else np.asarray(o, float) + best * np.asarray(d, float)

    def groom_cursor(self) -> np.ndarray:
        """The brush circle (line pairs): its radius on the skin where the mouse is, facing the camera."""
        if self.brush_ring is not None:
            return self.brush_ring
        if self.tool != "groom" or self.groom_hover is None:
            return np.zeros((0, 3), np.float32)
        radius, strength = self.groom_brush()
        if self._groom_adjust is not None:
            what, _, _, v = self._groom_adjust
            radius, strength = (v, strength) if what == "radius" else (radius, v)
        view = self.camera.eye() - self.groom_hover
        view /= max(np.linalg.norm(view), 1e-12)
        a = np.cross(view, [0.0, 0.0, 1.0] if abs(view[2]) < 0.9 else [1.0, 0.0, 0.0])
        a /= np.linalg.norm(a)
        b = np.cross(view, a)
        rings = [radius] if strength >= 0.999 else [radius, radius * max(strength, 0.05)]  # inner ring: strength
        out = []
        t = np.linspace(0, 2 * np.pi, 49)
        for r in rings:
            c = self.groom_hover + r * (np.cos(t)[:, None] * a + np.sin(t)[:, None] * b)
            out.append(np.stack([c[:-1], c[1:]], 1).reshape(-1, 3))
        return np.concatenate(out).astype(np.float32)

    def cloth_key(self, e) -> bool:
        """A plain letter that picks a 3D cloth tool (cloth.tools shortcuts); the window decides when they apply."""
        if self.on_cloth_key is None or e.modifiers() & ~Qt.KeypadModifier:
            return False
        text = e.text().upper()
        return bool(text) and len(text) == 1 and bool(self.on_cloth_key(text))

    def other_editors_key(self, e) -> bool:
        """A key that another editor has the focus for and no use of (T over the Dope Sheet): not the view's."""
        f = QApplication.focusWidget()
        if f is None or f is self or e.key() not in EDITOR_KEYS or not any(isinstance(c, EditorFocus) for c in f.children()):
            return False
        e.ignore()
        return True

    def groom_key(self, e) -> bool:
        """The Groom tool's keys (app/keymap.py, viewport.groom): F radius, Shift+F strength, Esc cancels."""
        if self.tool != "groom":
            return False
        if e.key() == Qt.Key_Escape and (self.groom_stroke is not None or self._groom_adjust is not None):
            self.groom_stroke = None
            if self._groom_adjust is not None:
                self._end_groom_adjust(keep=False)
            self.update()
            return True
        if e.key() == Qt.Key_F and not (e.modifiers() & ~(Qt.ShiftModifier | Qt.KeypadModifier)):
            self.start_groom_adjust("strength" if e.modifiers() & Qt.ShiftModifier else "radius")
            return True
        return False

    def start_groom_adjust(self, what: str) -> None:
        """F (radius) or Shift+F (strength): drag left and right, click to keep, right-click or Esc to cancel."""
        from PySide6.QtGui import QCursor

        radius, strength = self.groom_brush()
        v0 = radius if what == "radius" else strength
        self._groom_adjust = (what, self.mapFromGlobal(QCursor.pos()).x(), v0, v0)
        self.update()

    def _end_groom_adjust(self, keep: bool) -> None:
        what, _, _, v = self._groom_adjust
        self._groom_adjust = None
        self.update()
        if keep and self.on_groom_brush:
            radius, strength = self.groom_brush()
            self.on_groom_brush(v if what == "radius" else radius, v if what == "strength" else strength)

    def groom_preview(self) -> np.ndarray:
        """The stroke being drawn, as line pairs."""
        if not self.groom_stroke or len(self.groom_stroke) < 2:
            return np.zeros((0, 3), np.float32)
        pts = np.asarray(self.groom_stroke, np.float32)
        return np.stack([pts[:-1], pts[1:]], 1).reshape(-1, 3)

    def force_lines(self) -> list[tuple[np.ndarray, tuple[str, float]]]:
        """Force objects (app/force_view.py), taps and drains (app/tap_view.py) as (line pairs, (colour token, strength));
        one that is off is faint."""
        scene = self.scene
        if scene is None or not (getattr(scene, "forces", None) or getattr(scene, "liquid_bodies", None) or getattr(scene, "mpm_bodies", None)):
            return []
        from . import force_view as FV
        from . import tap_view as TV
        from .picking import rides as rides_on

        rides = rides_on(scene, self.snapshot, [])
        frame = float(getattr(self.snapshot, "frame", 0) or 0)
        return [(pts, ("select" if n == self.selected else "geo.points", 1.0 if on else 0.35))
                for n, on, pts in (*FV.lines(scene, frame, rides, self.hidden | self.away), *TV.lines(scene, frame, rides, self.hidden | self.away))]

    def cloth_preview(self) -> np.ndarray:
        """What a cloth tool is doing, as line pairs: the drag from the grabbed point to the mouse, a Pinch
        stroke, and a cross on a two-click tool's first point."""
        out = []
        if self.cloth_drag is not None:
            pts = np.asarray(self.cloth_drag[2], np.float32)
            if len(pts) >= 2:
                out.append(np.stack([pts[:-1], pts[1:]], 1).reshape(-1, 3))
                out.append(np.stack([pts[0], pts[-1]]))  # straight from the cloth to where it is pulled
        if self.cloth_stroke and len(self.cloth_stroke) >= 2:
            pts = np.asarray([h["point"] for h in self.cloth_stroke], np.float32)
            out.append(np.stack([pts[:-1], pts[1:]], 1).reshape(-1, 3))
        if self.cloth_mark is not None:
            c = np.asarray(self.cloth_mark, np.float32)
            r = max(self.camera.distance * 0.01, 1e-3)
            for ax in np.eye(3, dtype=np.float32):
                out.append(np.stack([c - r * ax, c + r * ax]))
        return np.concatenate(out).astype(np.float32) if out else np.zeros((0, 3), np.float32)

    def ghost_offset(self, name: str) -> np.ndarray | None:
        if name in self.ghosts:
            return self.ghosts[name][0]
        return self.ghost[1] if self.ghost and self.ghost[0] == name else None

    def ghost_shape(self, box, xf: np.ndarray):
        """(the box, its pose) as R or S shows them while they follow the mouse."""
        many = self.ghosts.get(box.name)
        if many is None and (self.ghost_form is None or self.ghost_form[0] != box.name):
            return box, xf
        from dataclasses import replace

        from scipy.spatial.transform import Rotation

        _, R, s = many if many is not None else self.ghost_form
        xf[3:] = (Rotation.from_matrix(R) * Rotation.from_quat(xf[3:])).as_quat()
        return replace(box, half_extents=tuple(np.asarray(box.half_extents, float) * s)), xf

    # -- Stage selection: where an object is on screen, and what is under the mouse ------------------------
    def object_corners(self, name: str) -> np.ndarray | None:
        """World points round an object as this frame shows it: a box's 8 corners (a body where the sim carried
        it), or the corners of a character's or garment's bounds. None when it is hidden or has no shape here."""
        from .picking import object_boxes
        from .stage.selection import box_corners

        if self.scene is None or name in self.unseen:
            return None
        for n, c, R, half in object_boxes(self.scene, self.snapshot, self.unseen):
            if n == name:
                off = self.ghost_offset(name)
                return box_corners(c if off is None else c + off, R, half)
        b = CV.bounds({k: v for k, v in self.characters().items() if k == name})
        if b is None:
            b = ClothV.bounds({k: v for k, v in self.cloth().items() if k == name})
        if b is None:
            b = self.shape_bounds(name)
        if b is None and self.shape_node(name) is None:  # rigid bodies and grains: where the simulation has them
            got = MK.surface(self.scene, self.snapshot, name)
            pts = got[0] if got is not None else MK.loose(self.scene, self.snapshot, name)
            b = (pts.min(0), pts.max(0)) if pts is not None and len(pts) else None
        if b is None:
            return None
        lo, hi = np.asarray(b[0], float), np.asarray(b[1], float)
        return box_corners((lo + hi) / 2, np.eye(3), (hi - lo) / 2)

    def shape_bounds(self, name: str) -> tuple | None:
        """(low, high) corner of an object made of nodes, from what is drawn of it now."""
        for k, M, size, show in self.empties:
            if k == name and not isinstance(show, str):
                P = show.placed(M)
                return P.min(0), P.max(0)
            if k == name:
                return M[:3, 3] - size, M[:3, 3] + size
        node = self.shape_node(name)
        if node is None:
            return None
        live = next((lv for lv in self.shown_fields() if lv.node == node), None)
        if live is not None:
            b = live.field.bounds()  # (roomy for a soft shape; the bricks are closer)
            return b if b is None else (np.maximum(b[0], live.lo), np.minimum(b[1], live.hi))
        m = next((m for m in (self.overlay_display, *self.overlay_effects) if m is not None and m.label == node and len(m.points)), None)
        return None if m is None else (m.points.min(0), m.points.max(0))

    def pictures(self, cam, depth: str | None = None) -> list[tuple]:
        """[(object, its four corners, how it is shown)] of the reference pictures a camera sees, the far ones first."""
        out = [(k, show.placed(M), show) for k, M, _size, show in self.empties
               if not isinstance(show, str) and (depth is None or show.depth == depth) and show.seen(M, cam)]
        f, eye = cam.basis()[0], cam.eye()
        return sorted(out, key=lambda r: -float((r[1].mean(0) - eye) @ f))

    def picture_at(self, o, d, near: float | None) -> str | None:
        """The reference picture a ray meets first, when nothing nearer than it does."""
        far = {"front": 0, "default": 1, "back": 2}
        got = [(far[show.depth], t, k) for k, M, _size, show in self.empties if not isinstance(show, str) and show.seen(M, self.camera)
               and k not in MK.locked(self.scene) and (t := show.hit(M, o, d)) is not None]
        rank, t, k = min(got, default=(3, 0.0, None))
        return k if near is None or rank == 0 or (rank == 1 and t < near) else None

    def empty_at(self, pos) -> str | None:
        """The empty whose mark is within a few pixels of a screen point."""
        best, name = 9.0, None
        x0, _y, w, h, cam = self.pane_at(pos)
        at = np.array([pos.x() - x0, pos.y() - _y])
        for k, M, size, show in self.empties:
            if k in MK.locked(self.scene) or not isinstance(show, str) and show.image is not None and not show.seen(M, cam):
                continue
            pts = MK.empty_lines(M, size, show)
            xy, z = cam.project(pts, max(1, w), max(1, h))
            a, b = np.asarray(xy[0::2], float), np.asarray(xy[1::2], float)
            ok = (np.asarray(z[0::2]) > 0.01) & (np.asarray(z[1::2]) > 0.01)
            if not ok.any():
                continue
            a, b = a[ok], b[ok]
            t = np.clip(np.sum((at - a) * (b - a), 1) / np.maximum(np.sum((b - a) ** 2, 1), 1e-9), 0, 1)
            d = float(np.min(np.linalg.norm(a + t[:, None] * (b - a) - at, axis=1)))
            if d < best:
                best, name = d, k
        return name

    def object_rect(self, name: str):
        """The object's box on screen (QRectF, in the first view), or None when it is not in view."""
        from .stage.selection import screen_rect

        pts = self.object_corners(name)
        if pts is None:
            return None
        x0, w = self.view_span()
        r = screen_rect(self.camera, pts, w, self.view_height(), x0)
        return None if r is None else r.translated(0.0, self.view_rect()[1])

    def frame_object(self, *names: str) -> bool:
        """Frame one object or several (Frame Selected); False when none has a shape in this frame."""
        got = [p for n in names if (p := self.object_corners(n)) is not None]
        if not got:
            return False
        pts = np.concatenate(got)
        with self.glide():
            if self.camera.frame(pts.min(0), pts.max(0)):
                self._framed()
        cast(QWidget, self).update()
        return True

    def _hover_at(self, pos) -> None:
        """The object under the mouse (select tool, no button held): tell the window when it changes."""
        if self.on_hover is None or self.scene is None:
            return
        from .picking import pick

        name = None
        if self.tool == "select":
            o, d = self._ray(pos)
            name = pick(self.scene, self.snapshot, o, d, self.unseen)
        if name != self._hover_name:
            self._hover_name = name
            self.on_hover(name)

    def _hover_soon(self, pos) -> None:
        """Mouse moves: pick at the last position a moment later, so sweeping the mouse costs one pick, not one
        per move event."""
        if self.on_hover is None:
            return
        self._hover_pos = pos
        t = getattr(self, "_hover_timer", None)
        if t is None:
            from PySide6.QtCore import QTimer

            t = self._hover_timer = QTimer(cast(QObject, self))
            t.setSingleShot(True)
            t.timeout.connect(lambda: self._hover_at(self._hover_pos))
        if not t.isActive():
            t.start(40)

    def leaveEvent(self, e):
        self.drop_plug_outline()
        t = getattr(self, "_hover_timer", None)
        if t is not None:
            t.stop()
        if self._hover_name is not None and self.on_hover is not None:
            self._hover_name = None
            self.on_hover(None)
        cast(Any, super()).leaveEvent(e)  # the Qt widget class this mixes into

    def painted(self) -> None:
        self.drew = True
        if self.on_painted is not None:
            self.on_painted()


class FieldPictures:
    """The software view's drawn fields: (left, top, picture) by all that decides the look, the last used kept."""

    MOST = 128 << 20  # bytes of pictures

    def __init__(self):
        self.made: OrderedDict = OrderedDict()

    def get(self, key):
        got = self.made.get(key)
        if got is None or any(ref() is None for ref in got[1]):  # (another shape may have a gone one's id)
            return None
        self.made.move_to_end(key)
        return got[0]

    def keep(self, key, made: tuple, stores: list) -> None:
        """``stores``: the shapes the key names by id."""
        self.made[key] = (made, [weakref.ref(s) for s in stores])
        while len(self.made) > 1 and sum(m[2].sizeInBytes() for m, _ in self.made.values() if m[2] is not None) > self.MOST:
            self.made.popitem(last=False)


class Viewport(ViewportControls, QWidget):
    fallback = ""  # why the renderer's own view isn't here instead ("": this one was asked for)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(320, 240)
        self.setFocusPolicy(Qt.StrongFocus)
        self.camera = OrbitCamera()
        self.snapshot = None
        self.scene = None
        self.selected: str | None = None
        self._init_controls()
        self._drag = None
        self._field_pictures = FieldPictures()

    # -- data -----------------------------------------------------------------------
    def set_scene(self, scene) -> None:
        self.scene = scene
        if scene is not None and scene.tank is not None:
            if self.camera.frame(scene.tank.lo, scene.tank.hi):
                self._framed()
        self.update()

    def set_snapshot(self, snap) -> None:
        self.snapshot = snap
        self.update()

    def resizeEvent(self, e):
        super().resizeEvent(e)

    # -- drawing --------------------------------------------------------------------------
    def paintEvent(self, _):
        p = QPainter(self)
        try:
            p.setRenderHint(QPainter.Antialiasing)
            p.fillRect(self.rect(), QColor(TOKENS["bg.app"]))
            for _v in self.each_view():
                self._paint_view(p)
            self.paint_cameras(p)
            self.paint_field_label(p)
        finally:  # a painter left open by an error takes the app down with it
            p.end()
        self.painted()

    def _paint_view(self, p) -> None:
        x0, y0, w, h = self.view_rect()
        p.save()
        p.setClipRect(x0, y0, w, h)
        p.translate(x0, y0)
        g = QLinearGradient(0, 0, 0, h)
        g.setColorAt(0, QColor(TOKENS["vp.top"]))
        g.setColorAt(1, QColor(TOKENS["vp.bottom"]))
        p.fillRect(0, 0, w, h, g)
        if self.show_grid:
            self._draw_grid(p, w, h)
        tank = self.show_tank and self.scene is not None and self.scene.tank is not None
        if tank:
            self._draw_tank(p, w, h, back=True)
        self._draw_contents(p, w, h)
        if tank:
            self._draw_tank(p, w, h, back=False)
        self._draw_overlay(p, w, h)
        for pts, tone, alpha, *_ in [*self.camera_lines(), *self.object_marks()]:
            c = QColor(TOKENS[tone])
            c.setAlphaF(alpha)
            self._segments(p, np.asarray(pts), w, h, c, 1.0)
        p.restore()

    def _segments(self, p, pts: np.ndarray, w, h, colour: QColor, width: float) -> None:
        """Line pairs, projected and drawn ``width`` logical pixels wide (Qt scales by the pixel ratio)."""
        if len(pts) < 2:
            return
        pts = pts[: (len(pts) // 2) * 2][:400_000]
        xy, z = self.camera.project(pts, w, h)
        ok = (z[0::2] > 0.01) & (z[1::2] > 0.01)
        a, b = xy[0::2][ok], xy[1::2][ok]

        p.setPen(QPen(colour, width, Qt.SolidLine, Qt.SquareCap))
        p.drawLines([QLineF(*a[i], *b[i]) for i in range(len(a))])

    def _sheet(self, p, pts, tris, rgb, hides: float, w, h) -> None:
        """A window's flat faces in their own colours."""
        xy, z = self.camera.project(pts, w, h)
        tris = tris[(z[tris] > 0.01).all(1)]
        p.setPen(Qt.PenStyle.NoPen)
        shade = rgb[tris].mean(1).astype(np.uint8)
        kinds, which = np.unique(shade, axis=0, return_inverse=True)
        for k, c in enumerate(kinds):
            p.setBrush(QColor(*(int(x) for x in c), round(255 * hides)))
            for a, b, d in xy[tris[which.reshape(-1) == k]]:
                p.drawConvexPolygon([QPointF(*a), QPointF(*b), QPointF(*d)])
        p.setBrush(Qt.BrushStyle.NoBrush)

    def _draw_field(self, p, w, h, live, colour: QColor) -> None:
        """A field in the software view: the surface cells of its bricks (U2's surface view) splatted into a closed,
        shaded surface (soft_field.py). The GPU view traces the same bricks; neither meshes the field. Its picture is
        kept until its shape, its look or the camera changes."""
        from .field_store import CORE_RGB, shown_parts

        rgb = (colour.redF(), colour.greenF(), colour.blueF())
        solids = [(live, rgb, [np.eye(4)])]
        if live.pieces:  # an assembly has no store of its own: each of its parts, where it stands
            solids = shown_parts(live, self.parts_look)
            if self.parts_core is not None and self.parts_core.node == live.node:
                solids.append((self.parts_core, CORE_RGB, [np.eye(4)]))
        if w < 1 or h < 1:
            return
        cam = self.camera
        key = (w, h, cam.ortho, cam.fov, cam.eye().tobytes(), np.stack(cam.basis()).tobytes(), colour.alphaF(),
               self.shading, self.solid_light, self.matcap, tuple((id(one.store), tuple(c), np.stack(at).tobytes()) for one, c, at in solids))
        made = self._field_pictures.get(key)
        if made is None:
            made = self._field_picture(w, h, solids, colour.alphaF())
            self._field_pictures.keep(key, made, [one.store for one, _, _ in solids])
        if made[2] is not None:
            p.drawImage(*made)

    def _field_picture(self, w, h, solids, alpha: float) -> tuple:
        """(left, top, picture) of ``solids`` (LiveField, colour, places) in this view, no larger than what they cover."""
        from . import soft_field as SF

        # about how wide the cells may be (a brick has some 64 of the surface's), then the cells of a level that fine
        wide = SF.even_width([(64 * one.field.cached(("soft_bricks", id(one.store)), lambda one=one: SF.crossed(one.store)) * len(at),
                               one.store.cell) for one, _, at in solids if one.store.levels])
        shown = [(one.field.cached(("soft_view", id(one.store), lv), lambda one=one, lv=lv: SF.cells(one.store, lv)), c, at)
                 for one, c, at in solids if one.store.levels for lv in [SF.level_for(one.store, wide)]]
        shown = [(s, c, at) for s, c, at in shown if len(s.P)]
        width = SF.even_width([(len(s.P) * len(at), s.cell) for s, _, at in shown])
        P, N, cell, tint = [], [], [], []
        for s, c, places in shown:
            some, wide = SF.thinned(s.P, s.N, s.cell, width)
            for M in places:
                P.append(s.P[some] @ M[:3, :3].T + M[:3, 3])
                N.append(s.N[some].astype(float) @ M[:3, :3].T)
                cell.append(np.full(len(some), wide))
                tint.append(np.tile(np.asarray(c, float), (len(some), 1)))
        if not P:
            return 0, 0, None
        P, N, cell, tint = (np.concatenate(v) for v in (P, N, cell, tint))
        lit = 0.35 + 0.65 * np.clip(self.solid_shade(N, 0.35, 1.0), 0.0, 1.0)
        lit, on = SF.splat(self.camera, P, N, lit[:, None] * tint, cell, w, h)
        ys, xs = np.flatnonzero(on.any(1)), np.flatnonzero(on.any(0))
        if not len(ys):
            return 0, 0, None
        x0, y0 = int(xs[0]), int(ys[0])
        part = np.s_[y0:ys[-1] + 1, x0:xs[-1] + 1]
        rgba = np.zeros((*on[part].shape, 4), np.uint8)
        rgba[..., :3] = np.round(lit[part] * 255)
        rgba[..., 3] = np.where(on[part], round(alpha * 255), 0)
        return x0, y0, QImage(rgba.data, rgba.shape[1], rgba.shape[0], 4 * rgba.shape[1], QImage.Format.Format_RGBA8888).copy()

    def _draw_overlay(self, p, w, h) -> None:
        from . import geo_overlay as O

        self.stream_overlay()  # huge clouds: this camera's points from their streamed LOD
        cross = max(self.camera.distance * 0.012, 1e-4)
        tc = QColor(TOKENS["geo.template"])
        tc.setAlphaF(0.45)
        for t in self.overlay_templates:
            for pts in (t.edges, t.boxes, O.crosses(t.crosses, cross)):
                self._segments(p, pts, w, h, tc, 1.0)
            self._segments(p, t.lines, w, h, tc, 1.0)
        for live in self.overlay_template_fields:
            self._draw_field(p, w, h, live, tc)
        for live in self.shown_fields():
            c = QColor(TOKENS["geo.display"])
            self._draw_field(p, w, h, live, QColor.fromRgbF(*self.object_rgb(live.node, (c.redF(), c.greenF(), c.blueF()))))
        for seg, rgb in self.hair_lines():
            eye = self.camera.eye()  # simulated hair in the shot (Hair Solver), drawn like groomed hair
            light = eye + np.array([0.6, -0.4, 1.0]) * max(self.camera.distance, 0.1)
            step = max(1, len(seg) // 40_000) * 2
            for pts, col in O.shade_fibres(seg.reshape(-1, 2, 3)[:: step // 2].reshape(-1, 3), rgb[:: step // 2],
                                           eye, light):
                self._segments(p, pts, w, h, QColor.fromRgbF(*col), 1.0)
        for m in (self.overlay_display, *self.overlay_effects):
            if m is None:
                continue
            if len(m.fibres):  # hair: the software view draws at most 20k segments, in shade bands
                eye = self.camera.eye()
                light = eye + np.array([0.6, -0.4, 1.0]) * max(self.camera.distance, 0.1)
                step = max(1, len(m.fibres) // 40_000) * 2
                sub = m.fibres.reshape(-1, 2, 3)[:: step // 2].reshape(-1, 3)
                for pts, col in O.shade_fibres(sub, m.fibre_rgb[:: step // 2], eye, light):
                    self._segments(p, pts, w, h, QColor.fromRgbF(*col), 1.0)
            self._segments(p, O.shown_edges(m, self.shading), w, h, QColor(TOKENS["geo.display"]), 1.0)
            if m.stream_kind == "mesh" and len(m.tris):  # a streamed mesh: the software view draws a sample's wires
                t = m.points[m.tris[:: max(1, len(m.tris) // 30_000)]]
                self._segments(p, t[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 3), w, h, QColor(TOKENS["geo.display"]), 1.0)
            if len(m.crosses) and len(m.cross_rgb) == len(m.crosses):  # points with a colour (Cd)
                for pts, col in O.colour_groups(m.crosses, m.cross_rgb):
                    self._segments(p, O.crosses(pts, cross), w, h, QColor.fromRgbF(*col), 1.5)
            else:
                self._segments(p, O.crosses(m.crosses, cross), w, h, QColor(TOKENS["geo.points"]), 1.5)
            self._segments(p, m.boxes, w, h, QColor(TOKENS["geo.points"]), 1.5)
            for pts, col in O.colour_groups(m.lines.reshape(-1, 6), m.line_rgb) if len(m.lines) else ():
                self._segments(p, pts.reshape(-1, 3), w, h, QColor.fromRgbF(*col), 1.5)  # curves and effects in their own colours
        for sheet in O.far_first((self.overlay_display, *self.overlay_effects), self.camera.eye()):
            self._sheet(p, *sheet, w, h)
        for pts, (token, strength) in self.force_lines():
            col = QColor(TOKENS[token])
            col.setAlphaF(strength)
            self._segments(p, pts, w, h, col, 1.5)
        self._segments(p, self.groom_preview(), w, h, QColor(TOKENS["select"]), 2.5)
        self._segments(p, self.cloth_preview(), w, h, QColor(TOKENS["select"]), 2.0)
        self._segments(p, self.groom_cursor(), w, h, QColor(TOKENS["vp.cursor"]), 1.0)
        self._draw_handles(p, w, h)

    def _draw_handles(self, p, w, h) -> None:
        """Parameter handles, on top of everything (the software viewport draws in logical pixels)."""
        self.follow_handles()
        for g in self.handles:
            if g.node in self.unseen:  # H hides an object's handles with it
                continue
            for s in g.shapes(self.camera, h):
                c = QColor(TOKENS.get(s.token, s.token))
                c.setAlphaF(s.alpha)
                if len(s.lines):
                    self._segments(p, s.lines, w, h, c, s.width)
                if len(s.dots):
                    pts, z = self.camera.project(s.dots, w, h)
                    p.setPen(Qt.NoPen)
                    p.setBrush(c)
                    for q, zz in zip(pts, z, strict=True):
                        if zz > 1e-3:
                            p.drawRect(QRectF(q[0] - s.dot / 2, q[1] - s.dot / 2, s.dot, s.dot))
                    p.setBrush(Qt.NoBrush)

    def _line(self, p, a, b, w, h):
        pts, z = self.camera.project(np.array([a, b]), w, h)
        if (z > 0.01).all():
            p.drawLine(QPointF(*pts[0]), QPointF(*pts[1]))

    def _draw_grid(self, p, w, h):
        c = self.camera.target
        step, n = 0.1, 20
        x0, y0 = round(c[0] / step) * step, round(c[1] / step) * step
        for i in range(-n, n + 1):
            major = (round((x0 / step) + i) % 5) == 0
            p.setPen(QPen(QColor(TOKENS["vp.grid.major" if major else "vp.grid"]), 1))
            self._line(p, (x0 + i * step, y0 - n * step, 0), (x0 + i * step, y0 + n * step, 0), w, h)
            major = (round((y0 / step) + i) % 5) == 0
            p.setPen(QPen(QColor(TOKENS["vp.grid.major" if major else "vp.grid"]), 1))
            self._line(p, (x0 - n * step, y0 + i * step, 0), (x0 + n * step, y0 + i * step, 0), w, h)

    def _tank_edges(self):
        lo, hi = np.array(self.scene.tank.lo), np.array(self.scene.tank.hi)
        c = [np.array([x, y, z]) for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]
        edges = [(a, b) for a in range(8) for b in range(a + 1, 8) if bin(a ^ b).count("1") == 1]
        return c, edges, (lo + hi) / 2

    def _draw_tank(self, p, w, h, back: bool):
        corners, edges, centre = self._tank_edges()
        eye = self.camera.eye()
        for a, b in edges:
            mid = (corners[a] + corners[b]) / 2
            # edges farther than the centre are drawn behind the contents, dimmer
            is_back = np.linalg.norm(mid - eye) > np.linalg.norm(centre - eye)
            if is_back != back:
                continue
            col = QColor(TOKENS["vp.tank.back"] if back else TOKENS["vp.tank"])
            col.setAlpha(110 if back else 170)
            p.setPen(QPen(col, 1.2))
            self._line(p, corners[a], corners[b], w, h)

    def _draw_contents(self, p, w, h):
        items: list[tuple[float, int, Any]] = []  # (depth, kind, payload) drawn back to front
        snap = self.snapshot
        mode = self.shading
        see_through = mode in ("wire", "xray")
        alpha = VM.XRAY_ALPHA if mode == "xray" else 1.0
        heat_vals, heat_rng = self.heat() if mode == "heatmap" else ({}, None)
        wire_col = QColor.fromRgbF(*VM.wire_colour())
        eye = self.camera.eye()
        fwd = self.camera.basis()[0]
        for name, c in self.cloth().items():  # cloth: both sides lit, each panel in its fabric's colour (kind 5)
            pts3, tris = c["points"], c["triangles"]
            xy, z = self.camera.project(pts3, w, h)
            a, b, cc = pts3[tris[:, 0]], pts3[tris[:, 1]], pts3[tris[:, 2]]
            n = np.cross(b - a, cc - a)
            nn = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
            centre = (a + b + cc) / 3
            flip = np.einsum("ij,ij->i", nn, eye - centre) < 0
            nn[flip] *= -1
            shade = self.solid_shade(nn, 0.35, 1.0)
            depth = (centre - eye) @ fwd
            visible = (z[tris] > 0.01).all(1)
            flat = self.mode_colour("cloth", name)
            for panel, fabric, ids in c["panels"]:
                rgb = flat or self.object_rgb(name, (c.get("colours") or {}).get(panel) or self.fabric_rgb(fabric))
                hi = self.cloth_highlight == (name, panel) or (name == self.selected and not panel)
                for t in ids[visible[ids]]:
                    items.append((depth[t], 5, (xy[tris[t]], shade[t], rgb, hi)))
        for name, c in self.characters().items():  # characters: triangles (kind 2)
            if c.get("mesh"):
                pts3 = c["mesh"]["points"]
                tris = c["mesh"]["triangles"]
                xy, z = self.camera.project(pts3, w, h)
                a, b, cc = pts3[tris[:, 0]], pts3[tris[:, 1]], pts3[tris[:, 2]]
                n = np.cross(b - a, cc - a)
                centre = (a + b + cc) / 3
                facing = np.einsum("ij,ij->i", n, eye - centre) > 0
                if see_through:  # Wire and X-ray draw the far side too
                    facing[:] = True
                front = facing & (z[tris] > 0.01).all(1)
                nn = n[front] / np.maximum(np.linalg.norm(n[front], axis=1, keepdims=True), 1e-12)
                shade = self.solid_shade(nn, 0.35, 1.0)
                depth = (centre[front] - eye) @ fwd
                rgb = self.mode_colour("character", name)
                for t, s_, d in zip(tris[front], shade, depth, strict=True):
                    items.append((d, 2, (xy[t], s_, name == self.selected, rgb)))
        fluid_hidden = self.scene is not None and any(b.name in self.undrawn for b in self.scene.liquid_bodies)
        dots, dot_size = VM.water_dots(snap, self.heat_quantity if mode == "heatmap" else "")
        if self.show_particles and not fluid_hidden and len(dots):
            pts, z = self.camera.project(dots, w, h)
            for i in range(len(pts)):
                items.append((z[i], 0, (pts[i], z[i], i)))
        gas_hidden = self.scene is not None and any(d.name in self.undrawn for d in getattr(self.scene, "gas_domains", ()))
        if self.show_particles and not gas_hidden and snap is not None and snap.gas_points is not None \
                and len(snap.gas_points):
            stride = -(-len(snap.gas_points) // 6000)  # QPainter dots are slow: a thinner preview here
            gp, gz = self.camera.project(snap.gas_points, w, h)
            for i in range(0, len(gp), stride):
                items.append((gz[i], 4, (gp[i], gz[i], snap.gas_density[i], snap.gas_heat[i], i)))
        if snap is not None and snap.bodies is not None and self.scene is not None:
            for i, b in enumerate(self.scene.rigid_boxes):
                if i < len(snap.bodies) and b.name not in self.undrawn:
                    xf = snap.bodies[i].copy()
                    off = self.ghost_offset(b.name)
                    if off is not None:
                        xf[:3] += off
                    b, xf = self.ghost_shape(b, xf)
                    pos = xf[:3]
                    zc = (pos - self.camera.eye()) @ self.camera.basis()[0]
                    items.append((zc, 1, (b, xf)))
        elif self.scene is not None:
            for b in [b for b in self.scene.rigid_boxes if b.name not in self.undrawn]:  # not built: start positions
                pos = np.array(b.position)
                zc = (pos - self.camera.eye()) @ self.camera.basis()[0]
                items.append((zc, 1, (b, np.array(b.start_pose()))))
        items.sort(key=lambda it: -it[0])
        fluid = QColor(TOKENS["solver.fluid"])
        s = 0.5 * h / math.tan(0.5 * self.camera.fov)
        radius = 0.8 * dot_size
        zs = [it[0] for it in items if it[1] == 0]
        znear, zfar = (min(zs), max(zs)) if zs else (0.0, 1.0)
        p.setPen(Qt.NoPen)
        part_rgb = gas_rgb = None  # Heatmap and Color: one colour per particle or gas point, worked out at once
        if mode == "heatmap":
            nodata = np.array(VM.nodata_colour())
            if len(dots):
                part_rgb = VM.heat_rgb(heat_vals["particles"], heat_rng or (0.0, 1.0)) if "particles" in heat_vals else \
                    np.broadcast_to(nodata, (len(dots), 3))
            if snap is not None and snap.gas_points is not None:
                gas_rgb = VM.heat_rgb(heat_vals["gas"], heat_rng or (0.0, 1.0)) if "gas" in heat_vals else \
                    np.broadcast_to(nodata, (len(snap.gas_points), 3))
        elif mode == "color":
            if len(dots):
                part_rgb = np.broadcast_to(np.array(VM.object_colour("fluid", 0, self.color_by)), (len(dots), 3))
            if snap is not None and snap.gas_points is not None:
                gas_rgb = np.broadcast_to(np.array(VM.object_colour("gas", 0, self.color_by)), (len(snap.gas_points), 3))
        for _, kind, payload in items:
            if kind == 0:
                xy, z, k = payload
                if z <= 0.01:
                    continue
                r = max(1.0, radius * s / z)
                if mode == "wire":  # particles as points
                    p.setBrush(wire_col)
                    p.drawEllipse(QPointF(*xy), max(0.8, r * VM.WIRE_POINT), max(0.8, r * VM.WIRE_POINT))
                    continue
                depth = (z - znear) / max(zfar - znear, 1e-6)  # 0 near, 1 far
                shade = 1.0 - 0.45 * depth
                if part_rgb is not None:  # Heatmap's ramp or Color's flat colour, depth-shaded a little
                    rgb = part_rgb[k] * (shade if mode == "heatmap" else 1.0)
                    p.setBrush(_rgba(rgb, 0.85))
                    if mode == "color":  # flat, with a darker rim to tell drops apart (as the GPU view)
                        p.setPen(QPen(_rgba(rgb * 0.65, 0.9), 0.8))
                    p.drawEllipse(QPointF(*xy), r, r)
                    p.setPen(Qt.PenStyle.NoPen)
                    continue
                p.setBrush(_rgba(np.array([fluid.redF(), fluid.greenF(), fluid.blueF()]) * shade, 0.6 * alpha))
                p.drawEllipse(QPointF(*xy), r, r)
            elif kind in (2, 5):  # a character triangle (clay) or a cloth triangle (its fabric's colour)
                if kind == 5:
                    poly, shade, rgb, sel = payload
                    active = 0.28
                else:
                    poly, shade, sel, rgb = payload
                    rgb, active = rgb or QColor(TOKENS["char.clay"]).getRgbF()[:3], 0.0
                if sel and active and mode not in ("wire", "color"):
                    rgb = tuple(0.72 * c + 0.28 * a for c, a in zip(rgb, QColor(TOKENS["active"]).getRgbF()[:3], strict=True))
                col = QColor.fromRgbF(*(min(1.0, c * shade) for c in rgb), 1.0)
                face = QPolygonF([QPointF(*v) for v in poly])
                if mode == "wire":
                    p.setBrush(Qt.NoBrush)
                    p.setPen(QPen(QColor(TOKENS["active"]) if sel and kind == 2 else wire_col, 0.8))
                elif mode == "xray":
                    col.setAlphaF(alpha)
                    p.setBrush(col)
                    edge = QColor.fromRgbF(*VM.wire_colour(), VM.XRAY_EDGE_ALPHA)
                    p.setPen(QPen(edge, 0.6))
                else:
                    p.setBrush(col)
                    p.setPen(QPen(QColor(TOKENS["active"]) if sel and kind == 2 else col, 0.6))
                p.drawPolygon(face)
                p.setPen(Qt.NoPen)
            elif kind == 4:  # smoke and fire: grey puffs, warming to flame orange
                xy, z, dens, heat, k = payload
                if z <= 0.01:
                    continue
                r = max(1.0, 0.45 * snap.gas_voxel * s / z)
                if mode == "wire":
                    p.setBrush(wire_col)
                    r = max(0.8, r * VM.WIRE_POINT)
                elif gas_rgb is not None:
                    p.setBrush(_rgba(gas_rgb[k], min(0.75, 0.3 + 0.5 * max(dens, heat))))
                else:
                    p.setBrush(QColor.fromRgbF(0.45 + 0.55 * heat, 0.45 + 0.1 * heat, 0.47 - 0.32 * heat,
                                               min(0.6, 0.1 + 0.25 * dens + 0.5 * heat) * alpha))
                p.drawEllipse(QPointF(*xy), r, r)
            else:
                self._draw_box(p, w, h, *payload)
        self._draw_seam_lines(p, w, h)
        self._draw_arrange_points(p, w, h)

    def _draw_arrange_points(self, p, w, h):
        if not self.arrange_points:
            return
        col = QColor(TOKENS["solver.cloth"])
        if len(self.arrange_body):
            xy, z = self.camera.project(self.arrange_body.reshape(-1, 3), w, h)
            faint = QColor(col)
            faint.setAlphaF(0.35)
            p.setPen(QPen(faint, 1.0))
            for (a, b), front in zip(xy.reshape(-1, 2, 2), (z > 0.01).reshape(-1, 2).all(1), strict=True):
                if front:
                    p.drawLine(QPointF(*a), QPointF(*b))
        for pt in self.arrange_points:
            pos = np.asarray(pt["position"], float)
            (a, b), z = self.camera.project(np.stack([pos, pos + 0.05 * np.asarray(pt["normal"], float)]), w, h)
            if z[0] <= 0.01:
                continue
            p.setPen(QPen(col, 1.4))
            p.drawLine(QPointF(*a), QPointF(*b))
            p.setBrush(col)
            p.drawEllipse(QPointF(*a), 4.5, 4.5)

    def _draw_seam_lines(self, p, w, h):
        """Seams of unsimulated garments over everything: both edges in the seam's colour, thread lines between."""
        for c in self.cloth().values():
            for line, rgb, _dia in c.get("stitches", ()):
                xy, z = self.camera.project(line, w, h)
                if (z > 0.01).all():
                    p.setPen(QPen(QColor.fromRgbF(*[min(1.0, x ** (1 / 2.2)) for x in rgb]), 1.6))
                    p.drawPolyline(QPolygonF([QPointF(*q) for q in xy]))
            for fpts, _ftris, rgb in c.get("fasteners", ()):
                xy, z = self.camera.project(fpts.mean(0, keepdims=True), w, h)
                if z[0] > 0.01:
                    p.setPen(QPen(QColor(TOKENS["vp.outline"]), 1.0))
                    p.setBrush(QColor.fromRgbF(*[min(1.0, x ** (1 / 2.2)) for x in rgb]))
                    p.drawEllipse(QPointF(*xy[0]), 3.5, 3.5)
            for sm in c.get("seams", ()):
                col = QColor(ClothV.SEAM_COLOURS[sm["index"] % len(ClothV.SEAM_COLOURS)])
                p.setPen(QPen(col, 2.6, Qt.SolidLine, Qt.RoundCap))
                for e in (sm["a"], sm["b"]):
                    xy, _ = self.camera.project(e, w, h)
                    p.drawPolyline(QPolygonF([QPointF(*q) for q in xy]))
                p.setPen(QPen(QColor(TOKENS["state.error"]) if sm["twisted"] else col, 1.2, Qt.DashLine))
                ra, _ = self.camera.project(sm["rungs"][:, 0], w, h)
                rb, _ = self.camera.project(sm["rungs"][:, 1], w, h)
                p.drawLines([QLineF(*ra[i], *rb[i]) for i in range(len(ra))])

    def _draw_box(self, p, w, h, box, xf):
        R = quat_to_matrix(xf[3:])
        world = (_CORNERS * np.array(box.half_extents)) @ R.T + xf[:3]
        pts, z = self.camera.project(world, w, h)
        if (z < 0.01).any():
            return
        eye = self.camera.eye()
        flat = self.mode_colour("rigid", box.name)
        own = QColor(TOKENS["solver.rigid"])
        base = QColor.fromRgbF(*(flat or self.object_rgb(box.name, (own.redF(), own.greenF(), own.blueF()))))
        selected = box.name == self.selected
        mode = self.shading
        if mode == "wire":  # a collider as its outline: twelve edges
            edges = [(a, b) for a in range(8) for b in range(a + 1, 8) if bin(a ^ b).count("1") == 1]
            if selected:
                p.setPen(QPen(sel_colour("sel.keyline"), 4.0))
                p.drawLines([QLineF(*pts[a], *pts[b]) for a, b in edges])
            p.setPen(QPen(sel_colour("sel.line") if selected else base, 2.0 if selected else 1.0))
            p.drawLines([QLineF(*pts[a], *pts[b]) for a, b in edges])
            p.setPen(Qt.NoPen)
            return
        for idx, n in _FACES:
            n = R @ np.array(n, float)
            centre = world[list(idx)].mean(0)
            if np.dot(n, eye - centre) <= 0 and mode != "xray":
                continue
            shade = float(self.solid_shade(n, 0.45, 1.0)[0])
            col = QColor.fromRgbF(*(min(1.0, c * shade) for c in (base.redF(), base.greenF(), base.blueF())),
                                  VM.XRAY_ALPHA if mode == "xray" else 1.0)
            p.setBrush(QBrush(col))
            if mode == "xray" and not selected:
                p.setPen(QPen(QColor.fromRgbF(*VM.wire_colour(), VM.XRAY_EDGE_ALPHA * 2), 1.0))
            elif selected:  # white over a dark keyline (Stage); Classic's keyline is clear (its orange alone)
                p.setPen(QPen(sel_colour("sel.keyline"), 4.0))
                p.drawPolygon(QPolygonF([QPointF(*pts[k]) for k in idx]))
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.setPen(QPen(sel_colour("sel.line"), 2.0))
            else:
                p.setPen(QPen(QColor(0, 0, 0, 90), 1.0))
            p.drawPolygon(QPolygonF([QPointF(*pts[k]) for k in idx]))
        p.setPen(Qt.NoPen)

    # -- interaction -----------------------------------------------------------------------
    def wheelEvent(self, e):
        self.zoom_wheel(e)

    def keyPressEvent(self, e):
        if e.key() == Qt.Key_Escape and self.cancel_handle_drag():
            return
        if self.groom_key(e) or self.cloth_key(e):
            return
        if self.other_editors_key(e):
            return
        if self.on_view_key is not None and self.on_view_key(e):
            return
        if e.key() == Qt.Key_F:
            self.frame_all()
        else:
            super().keyPressEvent(e)
