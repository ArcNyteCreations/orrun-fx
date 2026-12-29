# SPDX-License-Identifier: GPL-3.0-or-later
"""Nodes that read what is outside the graph (docs/VALUES.md "Camera, bones, sound" and "Files"): the camera, a rig's bones, a sound,
pictures, tables and shapes in files."""

from __future__ import annotations

import math
import os
from collections import OrderedDict

import numpy as np

from . import file_read as F
from . import value_nodes as VN
from . import values as V
from .geometry import Geometry, GeometryError
from .nodegraph import Socket
from .params import ParamSpec
from .value_geo_nodes import geo_node
from .value_nodes import choice, num, value_node
from .values import Matrix
from .volume_nodes import frame_file

SENSOR = 24.0  # mm high: a full frame camera's
WINDOWS = ("hann", "hamming", "blackman", "rectangular")
FFT = ("512", "1024", "2048", "4096", "8192", "16384", "32768")
_FILE = lambda help: (ParamSpec("File", text=True, max_len=4096, help=help), "")  # noqa: E731


def constant(m: np.ndarray) -> Matrix:
    return Matrix([V.const(tuple(float(x) for x in r)) for r in np.asarray(m, float)])


# -- the camera ---------------------------------------------------------------------------------------------------------------------
@value_node("scene_camera", "Active Camera", options={"near": (num("Clip Start", 0.1, 1e-6, unit="m", help="Where the view matrix starts").spec, 0.1),
                                                      "far": (num("Clip End", 1000.0, 1e-3, unit="m", help="Where the view matrix ends").spec, 1000.0)},
            outs=("place", "position", "toward", "lens", "angle", "sensor", "aspect", "target_distance", "view"),
            summary="Where the camera is and what it sees")  # fmt: skip
def _camera(S, p, ctx):
    """The render camera: where it is, which way it looks, its lens. Scatter only what is in the picture, turn cards to face it, put
    detail near it. place turns the camera's space (it looks along -z, y up) into the world; view is its projection."""
    c = ctx.view
    if c is None:
        raise V.ValueError_("the scene has no render camera yet: set one in the render settings")
    eye, at = np.asarray(c["eye"], float), np.asarray(c["target"], float)
    ahead = at - eye
    far_off = float(np.linalg.norm(ahead))
    ahead = ahead / far_off
    right = np.cross(ahead, np.asarray(c["up"], float))
    if np.linalg.norm(right) < 1e-9:  # straight up or down
        right = np.cross(ahead, (0.0, 1.0, 0.0))
    right /= np.linalg.norm(right)
    M = np.eye(4)
    M[:3, :4] = np.stack([right, np.cross(right, ahead), -ahead, eye], 1)
    angle, aspect = math.radians(c["fov"]), c["width"] / c["height"]
    t = math.tan(0.5 * angle)
    near, far = float(p["near"]), max(float(p["far"]), float(p["near"]) * 1.001)
    proj = np.zeros((4, 4))
    proj[0, 0], proj[1, 1] = 1.0 / (t * aspect), 1.0 / t
    proj[2, 2], proj[2, 3], proj[3, 2] = -(far + near) / (far - near), -2.0 * far * near / (far - near), -1.0
    return (constant(M), V.const(tuple(eye), "vector"), V.const(tuple(ahead), "vector"), V.const(0.5 * SENSOR / t, "number"), V.const(angle, "number"),
            V.const((SENSOR * aspect, SENSOR, 0.0), "vector"), V.const(aspect, "number"), V.const(far_off, "number"), constant(proj))  # fmt: skip


@value_node("scene_final", "Is Final Render", summary="Yes in the final picture, no in the viewport")
def _final(S, p, ctx):
    """Yes while the final picture is made and no in the viewport: work with few copies, render them all."""
    return V.const(1.0 if ctx.final else 0.0, "yes/no")


# -- bones --------------------------------------------------------------------------------------------------------------------------
_BONE_OUTS = ("place", "moved", "local", "rest", "head", "tail", "length", "exists")


@geo_node("scene_bone", "Bone Info", options={"bone": (ParamSpec("Bone", text=True, max_len=200, help="The bone's or body's name in the rig"), "")},
          geos=(Socket("field", "field"),), outs=tuple(Socket(k, "value") for k in _BONE_OUTS), category="value", texts=("bone",), summary="Where a bone is[: {bone}]")  # fmt: skip
def _bone(G, S, p, ctx):
    """Where a bone of a rig is now. place is its matrix, moved how it moved since rest, local what its own joint does, rest where it
    was modelled. A bone's y runs from its head to its tail. Wire place into Transform Copies to put something in a hand."""
    from ..rig import nodes as R
    from ..rig import solve as K

    rig = R.rig_of(G["field"])
    if rig is None:
        raise GeometryError("this field has no rig: wire in a Rig or Pose node")
    name = p["bone"].strip()
    body = rig["bodies"].get(name)
    if body is None:
        zero = V.const((0.0, 0.0, 0.0), "vector")
        return V.identity(), V.identity(), V.identity(), V.identity(), zero, zero, 0.0, V.const(0.0, "yes/no")
    pose = R.pose_of(G["field"])
    T = pose["T"] if pose else {}

    def moved(b: str) -> np.ndarray:
        got = (pose or {}).get("extra", {}).get(b) or T.get(b, K.IDENT)
        return _matrix(np.asarray(got[0], float), np.asarray(got[1], float))

    up = next((j for j in rig["joints"] if j.get("child") == name), None)
    if body.get("bone"):
        head, tail = (np.asarray(body["bone"][k], float) for k in ("head", "tail"))
        turn = K.min_rot(np.array([0.0, 1.0, 0.0]), (tail - head) / max(float(np.linalg.norm(tail - head)), 1e-12))
    else:  # a body without a bone turns about its joint
        head = tail = np.asarray(up["anchor"] if up and up.get("anchor") else (0.0, 0.0, 0.0), float)
        turn = np.eye(3)
    rest = _matrix(turn, head)
    M = moved(name)
    above = moved(up["parent"]) if up and up.get("parent") in rig["bodies"] else np.eye(4)
    local = np.linalg.inv(rest) @ np.linalg.inv(above) @ M @ rest
    end = [tuple((M @ [*q, 1.0])[:3]) for q in (head, tail)]
    return (constant(M @ rest), constant(M), constant(local), constant(rest), V.const(end[0], "vector"), V.const(end[1], "vector"),
            float(np.linalg.norm(tail - head)), V.const(1.0, "yes/no"))  # fmt: skip


def _matrix(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    M = np.eye(4)
    M[:3, :3], M[:3, 3] = R, t
    return M


# -- sound --------------------------------------------------------------------------------------------------------------------------
_SOUNDS: OrderedDict = OrderedDict()


def sound(path: str) -> tuple[np.ndarray, int]:
    from ..audio import wav

    try:
        st = os.stat(path)
        key = (path, st.st_mtime_ns, st.st_size)
        if key not in _SOUNDS:
            _SOUNDS[key] = wav.read(path)
            while len(_SOUNDS) > 4:
                _SOUNDS.popitem(last=False)
        return _SOUNDS[key]
    except FileNotFoundError:
        raise GeometryError(f"there is no file {path!r}") from None
    except (OSError, ValueError) as e:
        raise GeometryError(f"can't read {path!r}: {e}; WAV files work") from None


def window(kind: str, n: int) -> np.ndarray:
    c = np.cos(2.0 * np.pi * np.arange(n) / (n - 1))
    if kind == "blackman":
        return 0.42 - 0.5 * c + 0.08 * (2.0 * c * c - 1.0)
    return {"hann": 0.5 - 0.5 * c, "hamming": 0.54 - 0.46 * c, "rectangular": np.ones(n)}[kind]


def loudness(x: np.ndarray, rate: int, at: np.ndarray, low: np.ndarray, high: np.ndarray, size: int, kind: str) -> np.ndarray:
    """How strong the pitches from ``low`` to ``high`` (Hz) are at each time ``at`` (seconds): the spectrum of ``size`` samples round it."""
    w = window(kind, size)
    times, which = np.unique(at, return_inverse=True)
    out = np.zeros(len(at))
    for k, t in enumerate(times):
        a = max(0, int(round(float(t) * rate)) - size // 2) if np.isfinite(t) and t >= 0 else len(x)
        s = np.zeros(size)
        got = x[a : a + size]
        s[: len(got)] = got
        c = np.concatenate([[0.0], np.cumsum(np.abs(np.fft.rfft(s * w)))]) / w.sum()
        m = which == k
        lo, hi = (np.interp(v[m] * size / rate, np.arange(len(c)), c) for v in (low, high))
        out[m] = np.maximum(hi - lo, 0.0)
    return out


@value_node("value_sound", "Sample Sound Frequencies", {"seconds": VN.free("number"), "low": num("Low", 0.0, 0.0, 1e5, (20.0, 2000.0), 1.0, 1, "Hz"), "high": num("High", 10000.0, 0.0, 1e5, (20.0, 10000.0), 1.0, 1, "Hz")},
            {"file": _FILE("A .wav file"), "channel": (VN.whole("Channel", 0, 0, 64, (0, 8), help="0 mixes all of them; 1 is the first").spec, 0),
             "size": (choice("FFT Size", FFT, help="More hears pitches finer, fewer hears beats sooner"), "4096"),
             "window": (choice("Window Function", WINDOWS), "hann"), "start": (num("Start", 0.0, unit="s", help="When in the shot the sound begins").spec, 0.0)},
            texts=("file",), summary="{low} to {high} Hz[ of {file}]", time_dependent=True)  # fmt: skip
def _sound(S, p, ctx):
    """How loud a sound is between two pitches, now or at the seconds you wire in: make things move to music. Wire a different low and
    high into each copy for the bars of an equalizer."""
    if not p["file"].strip():
        return 0.0
    x, rate = sound(p["file"].strip())
    ch = int(p["channel"])
    if ch > x.shape[1]:
        raise V.ValueError_(f"the sound has {x.shape[1]} channel{'s' * (x.shape[1] > 1)}, not {ch}")
    x = x.mean(1) if ch == 0 else x[:, ch - 1]
    at = S["seconds"] if S["seconds"] is not None else V.const(ctx.time - float(p["start"]), "number")

    def level(h):
        t, lo, hi = (np.asarray(a, float).reshape(-1) for a in h.read(at, S["low"], S["high"]))
        return loudness(x, rate, t, lo, hi, int(p["size"]), p["window"])

    known = [V.constant(v) for v in (at, S["low"], S["high"])]
    if None not in known:  # one number for everything: any node can use it
        a = [np.array([float(k[0])]) for k in known if k is not None]
        return V.const(float(loudness(x, rate, *a, int(p["size"]), p["window"])[0]), "number")
    return V.host(1, level, "number")


# -- files --------------------------------------------------------------------------------------------------------------------------
@value_node("value_image_info", "Image Info", options={"image": _FILE("The picture's file")}, outs=("width", "height", "aspect", "see_through"),
            texts=("image",), summary="How big a picture is[: {image}]")  # fmt: skip
def _image_info(S, p, ctx):
    """How many pixels a picture is wide and high, its shape, and whether parts of it can be see-through."""
    from .pictures import source, texels

    if not p["image"].strip():
        return V.const(0, "integer"), V.const(0, "integer"), 1.0, V.const(0.0, "yes/no")
    a = texels(source("image", p["image"], "data"))
    h, w = a.shape[:2]
    return V.const(w, "integer"), V.const(h, "integer"), w / h, V.const(1.0 if (a[..., 3] < 1.0).any() else 0.0, "yes/no")


@geo_node("file_table", "Import CSV", options={"file": _FILE("A .csv file; #### stands for the frame's number"),
                                                 "between": (choice("Delimiter", ("comma", "semicolon", "tab", "space")), "comma"),
                                                 "place": (ParamSpec("Position Columns", text=True, max_len=200, help="Three columns that say where the points are, like x y z; empty: all at 0"), "x y z")},
          geos=(), category="geometry", cls="geometry", texts=("file",), summary="A point for each row[ of {file}]", time_dependent=True)  # fmt: skip
def _table(G, S, p, ctx):
    """Reads a table: a point for each row, and each column of numbers an attribute named by the table's first row. Make charts, place
    things from a spreadsheet, replay measurements."""
    n, cols = F.table(F.load(frame_file(p["file"], ctx)), {"comma": ",", "semicolon": ";", "tab": "\t", "space": " "}[p["between"]])
    P = np.zeros((n, 3))
    for i, k in enumerate(p["place"].replace(",", " ").split()[:3]):
        if k in cols:
            P[:, i] = cols[k]
    g = Geometry.from_points(P)
    for k, a in cols.items():
        if k != "P":
            g.set_attrib("point", k, a)
    return g


@geo_node("file_shape", "Import Shape", options={"file": _FILE("A .ply, .stl or .obj file; #### stands for the frame's number"),
                                                 "up": (choice("Up Axis", ("z", "y"), help="y: turned so that it stands up here"), "z"),
                                                 "scale": (num("Scale", 1.0, 1e-6, 1e6, (0.001, 10.0), help="0.001 for a file in millimeters").spec, 1.0)},
          geos=(), category="geometry", cls="geometry", texts=("file",), summary="Reads a shape[, {file}]", time_dependent=True)  # fmt: skip
def _shape(G, S, p, ctx):
    """Reads points and faces from a PLY, STL or OBJ file, with their colours, uv, normals, materials and the numbers they carry. An
    OBJ's objects are told apart by the piece attribute."""
    g = F.shape(frame_file(p["file"], ctx))
    if p["up"] == "y":
        turn = lambda a: np.stack([a[:, 0], -a[:, 2], a[:, 1]], 1)  # noqa: E731
        g.set_attrib("point", "P", turn(np.asarray(g.P)))
        for cls in ("point", "vertex"):
            if g.has_attrib(cls, "N"):
                g.set_attrib(cls, "N", turn(np.asarray(g.read(cls, "N"), float)))
    if p["scale"] != 1.0:
        g.set_attrib("point", "P", np.asarray(g.P) * float(p["scale"]))
    return g


def stamp(param: str, *more: str):
    """A node's key part for the file (or files) it reads: its time and size, so a changed file is read again."""
    if more:
        each = [stamp(p) for p in (param, *more)]
        return lambda run, node_id: " ".join(k(run, node_id) for k in each)

    def key(run, node_id: str) -> str:
        try:
            text = run.params_of(node_id)[param]
            for e in run.incoming(node_id, param):  # a wired name
                text = run.value(e["from"])[e["out"]]
            s = os.stat(frame_file(text, run))
            return f"{s.st_mtime_ns}:{s.st_size}"
        except Exception:  # noqa: BLE001 - no such file, or a broken node in front: the cook says so
            return "none"

    return key


def _register() -> None:
    from . import nodegraph

    for k, param in {"value_sound": "file", "value_image_info": "image", "value_image": "image", "value_ies": "file", "file_table": "file", "file_shape": "file", "volume_import": "file"}.items():
        nodegraph.KEY_EXTRA[k] = stamp(param)


_register()
