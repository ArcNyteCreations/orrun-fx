# SPDX-License-Identifier: GPL-3.0-or-later
"""Check the face of an imported FBX body: numbers, a sheet of poses and a short talking preview of the head.

    python scripts/check_import_face.py body.fbx --out folder [--sound line.wav] [--like body.obj]

Nothing leaves the folder. Only the head and neck are drawn, in plain light on the processor (a second or so a frame). ``--like``:
the same body from another program, to compare its height. Plan: docs/plans/import-face.md (F5).
"""

from __future__ import annotations

import argparse
import io
import json
import re
import subprocess
import sys
import time
import wave
from pathlib import Path

import numpy as np
import warp as wp

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "src"), str(Path(__file__).resolve().parents[1] / "packages/splatchar/src")]

from PIL import Image  # noqa: E402

from orrunfx.audio import wav  # noqa: E402
from orrunfx.audio.voice import lipsync  # noqa: E402
from orrunfx.audio.voice.mouth import Mouth  # noqa: E402
from orrunfx.character import cc_look, gaze  # noqa: E402
from orrunfx.character import face as F  # noqa: E402
from orrunfx.character.look_read import FileLook  # noqa: E402
from orrunfx.character.look_read import Material as Look  # noqa: E402
from orrunfx.core.commands import Engine  # noqa: E402
from orrunfx.interchange import images  # noqa: E402
from orrunfx.interchange.model import triangles  # noqa: E402
from orrunfx.interchange.props import body_parts, body_scene  # noqa: E402
from orrunfx.solvers.character import load_character  # noqa: E402

CLEAR = re.compile(r"cornea|occlu|tear", re.I)  # see-through parts: left out here
CARDS = re.compile(r"brow|lash", re.I)  # hair drawn on cards: with its opacity picture, or not at all
LAYERS = 64  # cards a pixel looks through; brows can lie over 40 deep
SIZE = 640
POSES = {"rest": {}, "blink": {"eyeBlinkLeft": 1, "eyeBlinkRight": 1}, "jaw open": {"jawOpen": 1}, "talk": {"jawOpen": 0.35},
         "m": {"jawOpen": 0.35, "mouthClose": 0.35}, "smile": {"mouthSmileLeft": 1, "mouthSmileRight": 1}, "o": {"mouthFunnel": 0.8, "jawOpen": 0.3},
         "pucker": {"mouthPucker": 1}, "look left": {"eyeLookOutLeft": 1, "eyeLookInRight": 1}, "look up": {"eyeLookUpLeft": 1, "eyeLookUpRight": 1},
         "brows": {"browInnerUp": 1, "browOuterUpLeft": 1, "browOuterUpRight": 1}, "tongue": {"tongueOut": 1, "jawOpen": 0.5}}  # fmt: skip


@wp.kernel
def _ray(m: wp.uint64, o: wp.vec3, start: wp.array(dtype=float), d: wp.array(dtype=wp.vec3), face: wp.array(dtype=int),
         far: wp.array(dtype=float), uv: wp.array(dtype=wp.vec2)):  # fmt: skip
    i = wp.tid()
    q = wp.mesh_query_ray(m, o + d[i] * start[i], d[i], 10.0)
    face[i] = -1
    if q.result:
        face[i] = q.face
        far[i] = start[i] + q.t
        uv[i] = wp.vec2(q.u, q.v)


@wp.kernel
def _shade(m: wp.uint64, p: wp.array(dtype=wp.vec3), n: wp.array(dtype=wp.vec3), d: wp.array(dtype=wp.vec3), seen: wp.array(dtype=float)):
    i = wp.tid()
    k = float(0.0)
    for j in range(d.shape[0]):
        q = wp.mesh_query_ray(m, p[i] + n[i] * 2e-4, wp.normalize(n[i] + d[j] * 0.99), 0.06)
        if not q.result:
            k += 1.0
    seen[i] = k / float(d.shape[0])


INSIDE = re.compile(r"teeth|tooth|tongue|gum", re.I)  # parts in the mouth: lit only through the opening of the lips
AROUND = np.random.default_rng(1).normal(size=(64, 3))
AROUND /= np.linalg.norm(AROUND, axis=1, keepdims=True)


class Head:
    """The drawn triangles of the head, with a picture or a colour each."""

    def __init__(self, scene, points: np.ndarray, floor: float, body: Path):
        tris, uvs, self.what, self.of = [], [], [], []
        at = 0
        for n, x, _m in body_parts(scene):
            corner, poly = triangles(x.counts, x.indices)
            t = np.asarray(x.indices)[corner]
            mat = np.full(len(poly), -1) if x.material is None else np.asarray(x.material)[poly]
            for k in np.unique(mat):
                m = scene.materials[k] if k >= 0 else None
                label = f"{n.name} {m.name if m else ''}"
                if CLEAR.search(label):
                    continue
                im = m.images.get("colour") if m else None
                pic = _picture(im) if im and x.uv is not None else None
                if CARDS.search(label) and (m is None or (pic := _card(m.name, pic, body)) is None):
                    continue
                own = (mat == k) & (points[t + at][:, :, 2].min(1) > floor)
                self.of.append(np.full(int(own.sum()), len(self.what)))
                self.what.append((label, m.colour if m else (0.8, 0.6, 0.5), pic))
                tris.append(t[own] + at)
                uvs.append(np.zeros((int(own.sum()), 3, 2)) if x.uv is None else np.asarray(x.uv)[corner[own]])
            at += len(x.points)
        self.tris, self.uv, self.of = np.concatenate(tris), np.concatenate(uvs), np.concatenate(self.of)

        self.inside = self.named(INSIDE.pattern)

    def named(self, what: str) -> np.ndarray:
        return np.array([bool(re.search(what, label, re.I)) for label, _, _ in self.what])[self.of]


def _picture(im) -> np.ndarray | None:
    try:
        return np.asarray(Image.open(io.BytesIO(images.data_of(im))).convert("RGB").resize((1024, 1024)))
    except (OSError, ValueError):
        return None


def _card(name: str, pic: np.ndarray | None, body: Path) -> np.ndarray | None:
    """(h, w, 4) the colour and opacity of lashes or brows, by the settings beside the body; None without an opacity picture."""
    flat = np.full((4, 4, 3), 128, np.uint8)
    look = Look(name, flat if pic is None else pic, flat, np.full((4, 4), 255, np.uint8), mapped=pic is not None)
    cc_look.finish(FileLook(np.zeros(0, int), np.zeros((0, 3, 2)), [look]), body)
    if look.alpha.min() == 255:
        return None
    rgb, a = (np.asarray(Image.fromarray(x).resize((1024, 1024))) for x in (look.colour[..., :3], look.alpha))
    return np.dstack([rgb, a])


def camera(eye, at, fov: float, size: int):
    eye, at = np.asarray(eye, float), np.asarray(at, float)
    w = at - eye
    w /= np.linalg.norm(w)
    r = np.cross(w, [0, 0, 1.0])
    r /= np.linalg.norm(r)
    k = size / 2 / np.tan(np.radians(fov / 2))
    y, x = np.mgrid[0:size, 0:size] + 0.5
    d = w + ((x - size / 2) / k)[..., None] * r - ((y - size / 2) / k)[..., None] * np.cross(r, w)
    d = d.reshape(-1, 3)
    return eye, wp.array((d / np.linalg.norm(d, axis=1, keepdims=True)).astype(np.float32), dtype=wp.vec3)


def shoot(head: Head, points: np.ndarray, cam, size: int):
    """(solid triangle seen in each pixel or -1, the picture)."""
    mesh = wp.Mesh(wp.array(points.astype(np.float32), dtype=wp.vec3), wp.array(head.tris.ravel().astype(np.int32), dtype=int))
    n = size * size
    p, t, rays = points, head.tris, cam[1].numpy()
    fn = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
    vn = np.stack([np.bincount(t.ravel(), fn[:, j].repeat(3), len(p)) for j in range(3)], 1)
    sun = np.array([0.35, -0.75, 0.6]) / np.linalg.norm([0.35, -0.75, 0.6])
    out, clear, solid, start = np.zeros((n, 3)), np.ones(n), np.full(n, -1), np.zeros(n)
    left = np.arange(n)  # pixels still looking through cards
    for _ in range(LAYERS):
        m = len(left)
        f, far, uv = wp.zeros(m, dtype=int), wp.zeros(m, dtype=float), wp.zeros(m, dtype=wp.vec2)
        wp.launch(_ray, m, [mesh.id, wp.vec3(*cam[0]), wp.array(start[left], dtype=float), wp.array(rays[left], dtype=wp.vec3), f, far, uv])
        f, far, uv = f.numpy(), far.numpy(), uv.numpy()
        hit = f >= 0
        left, f, far, uv = left[hit], f[hit], far[hit], uv[hit]
        if not len(left):
            break
        b = np.c_[uv, 1 - uv.sum(1)]
        nn = np.einsum("ij,ijk->ik", b, vn[t[f]])
        nn /= np.maximum(np.linalg.norm(nn, axis=1, keepdims=True), 1e-12)
        nn *= -np.sign((nn * rays[left]).sum(1))[:, None]
        st = np.einsum("ij,ijk->ik", b, head.uv[f]) % 1.0
        rgb, a = np.empty((len(left), 3)), np.ones(len(left))
        for k, (_, colour, pic) in enumerate(head.what):
            mine = head.of[f] == k
            if pic is None:
                rgb[mine] = colour
                continue
            at = pic[((1 - st[mine, 1]) * 1023).astype(int), (st[mine, 0] * 1023).astype(int)] / 255.0
            rgb[mine] = at[:, :3]
            if pic.shape[2] == 4:
                a[mine] = at[:, 3]
        rgb *= (0.45 + 0.6 * np.clip(nn @ sun, 0, 1) + 0.1 * np.clip(nn[:, 2], 0, 1))[:, None]
        deep = head.inside[f]
        if deep.any():
            at = cam[0] + rays[left[deep]] * far[deep, None]
            open_ = wp.zeros(len(at), dtype=float)
            wp.launch(_shade, len(at), [mesh.id, wp.array(at.astype(np.float32), dtype=wp.vec3), wp.array(nn[deep].astype(np.float32), dtype=wp.vec3),
                                        wp.array(AROUND.astype(np.float32), dtype=wp.vec3), open_])  # fmt: skip
            rgb[deep] *= (0.15 + 0.85 * np.sqrt(open_.numpy()))[:, None]  # the root stands in for light that bounces about in the mouth
        out[left] += (clear[left] * a)[:, None] * rgb
        clear[left] *= 1 - a
        solid[left[a == 1.0]] = f[a == 1.0]
        start[left] = far + 1e-6
        left = left[a < 1.0]
        if not len(left):
            break
    else:  # still inside the cards: the rest of the pixel gets the last card's colour
        out[left] += clear[left][:, None] * rgb[a < 1.0]
        clear[left] = 0.0
    out += clear[:, None] * np.array([0.62, 0.68, 0.75])
    return solid, (np.clip(out, 0, 1) * 255).astype(np.uint8).reshape(size, size, 3)


def teeth_ahead(head: Head, rest: np.ndarray, lips: np.ndarray | None):
    """A measure for posed points: how many mm the teeth stick out past the lips, at worst (below 0: they are all behind). For each 2 mm of
    the mouth's width, the foremost tooth point against the foremost lip or cheek point above or below it."""
    teeth, skin = np.unique(head.tris[head.named("teeth|tooth")]), np.unique(head.tris[~head.inside])
    if lips is None or not len(teeth):
        return lambda _p: None
    mid = lips.mean((0, 1))
    near = np.abs(rest[skin] - mid)
    skin = skin[(near[:, 0] < 0.04) & (near[:, 2] < 0.014) & (rest[skin, 1] < rest[teeth, 1].max())]

    def measure(p: np.ndarray) -> float:
        a, b = (np.round((p[k, 0] - mid[0]) / 0.002).astype(int) for k in (teeth, skin))
        return round(1000 * max((p[skin[b == i], 1].min() - p[teeth[a == i], 1].min() for i in np.intersect1d(a, b)), default=-1.0), 2)

    return measure


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("body", type=Path, nargs="?")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--sound", type=Path, help="a WAV for the preview's line; without it there is no video")
    ap.add_argument("--track", type=Path, help="that sound's lip sync, solved elsewhere (see --solve)")
    ap.add_argument("--solve", type=Path, help="write the sound's lip sync here and stop; needs the audio2face component")
    ap.add_argument("--like", type=Path, help="the same body as an OBJ, for its height")
    a = ap.parse_args()
    if a.solve:
        x, rate = wav.read(a.sound)
        got = lipsync.track(np.asarray(x, float).reshape(len(x), -1).mean(1), rate)
        np.savez_compressed(a.solve, names=np.array(got.names), weights=got.weights, fps=got.fps, lips=got.lips,
                            sizes=got.mouth.sizes, lifts=got.mouth.lifts, spots=got.mouth.spots)
        return 0
    if a.body is None or a.out is None:
        ap.error("a body and --out are needed")
    if a.track:
        with np.load(a.track) as z:
            names = tuple(str(n) for n in z["names"])
            known = lipsync.FaceTrack(names, z["weights"], float(z["fps"]), Mouth(names, z["sizes"], z["lifts"], z["spots"]), z["lips"])
        lipsync.track = lambda *_a, **_k: known
    a.out.mkdir(parents=True, exist_ok=True)
    wp.config.quiet = True
    wp.init()
    t0 = time.time()
    e = Engine()
    r = e.import_body(str(a.body), "Figure", tier="far", look=False)
    got = {"face": r["face"], "fit_p90_mm": r["fit_p90_mm"], "import_s": round(time.time() - t0, 1)}
    c = e.scene.characters[0]
    f = F.find(c.package)
    if f is None:
        print(json.dumps(got, indent=1))
        return 1
    ch = load_character(c)
    rest = np.asarray(ch.body.points, float)
    got["height_m"] = round(float(np.ptp(rest[:, 2])), 4)
    if a.like:
        v = np.array([ln.split()[1:4] for ln in a.like.read_text(errors="replace").splitlines() if ln.startswith("v ")], float)
        got["height_like"] = round(float(np.ptp(v, axis=0).max()), 4)  # in that file's own unit
    centre = np.mean([x[1] for x in f.eyes], 0)
    head = Head(body_scene(a.body), rest, centre[2] - 0.24, a.body)
    front = camera(centre + [0.0, -1.2, 0.0], centre + [0, 0, -0.03], 13.0, SIZE)
    side = camera(centre + [0.75, -0.95, 0.0], centre + [0, 0, -0.03], 13.0, SIZE)

    def face(w: dict) -> np.ndarray:
        p = rest.copy()
        p[f.ids] += f.moves(f.vector(w))
        return p

    ball = np.zeros(len(rest), bool)
    for x in f.eyes:
        ball[f.ids[x[0]]] = True
    ball, teeth = ball[head.tris].all(1), head.inside
    lips = f.mouth().spots
    ahead = teeth_ahead(head, rest, rest[f.ids[lips]] if len(lips) else None)
    seen, tiles = {}, []
    for name, w in POSES.items():
        hit, im = shoot(head, face(w), front, SIZE)
        tiles.append(np.hstack([im, shoot(head, face(w), side, SIZE)[1]])[::2, ::2])
        hit = hit[hit >= 0]
        seen[name] = {"eye_px": int(ball[hit].sum()), "mouth_px": int(teeth[hit].sum()), "teeth_ahead_mm": ahead(face(w))}
    rows = [np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]
    Image.fromarray(np.vstack(rows)).save(a.out / "poses.png")
    got["seen"] = seen
    mouth = f.mouth()  # what the lip sync has to go by: found lips, and the sizes of her shapes against the voice's own face
    got["lips_found"] = mouth.lifts is not None
    got["sizes"] = {n: round(mouth.even(n), 3) for n in mouth.names if n.startswith(("jaw", "mouth"))}
    got["blink_leaves_open"] = round(seen["blink"]["eye_px"] / max(seen["rest"]["eye_px"], 1), 3)
    print(json.dumps(got, indent=1), flush=True)
    (a.out / "face.json").write_text(json.dumps(got, indent=1), encoding="utf-8")
    if not a.sound:
        return 0
    with wave.open(str(a.sound)) as w:
        seconds = w.getnframes() / w.getframerate()
    fps = float(e.scene.settings.fps)
    frames, start = int((seconds + 1.6) * fps), int(0.9 * fps)
    e.character_look_at("Figure", (centre + [0.5, -2.5, 0.25]).tolist(), frame=2, seconds=0.5)
    e.character_look_at("Figure", (centre + [0.0, -1.2, 0.0]).tolist(), frame=start - 4, seconds=0.5)
    e.character_say("Figure", sound=str(a.sound), frame=start)
    e.face_blink("Figure", 0, frames)
    e.face_expression("Figure", "smile", frame=start + int(seconds * fps), amount=0.7)
    ji, jw = np.asarray(ch.body.joint_indices), np.asarray(ch.body.joint_weights)
    inv = np.linalg.inv(np.asarray(ch.skeleton.bind))
    pipe = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{2 * SIZE}x{SIZE}", "-r", str(fps),
                             "-i", "-", "-i", str(a.sound), "-af", f"adelay={round(1000 * start / fps)}:all=1,aresample=48000", "-c:v", "libx264", "-crf", "18", "-pix_fmt",
                             "yuv420p", "-c:a", "aac", str(a.out / "talk.mp4")], stdin=subprocess.PIPE)  # fmt: skip
    assert pipe.stdin is not None
    poke, opening = [], []
    for k in range(frames):
        t = k / fps
        world = gaze._world(c, t)[1]
        m = np.einsum("nk,nkab->nab", jw, (world @ inv)[ji])
        p = face({n: float(v) for n, v in zip(f.names, F.weights_at(c, f, t), strict=True)})
        poke.append(ahead(p))
        opening.append(round(1000 * float((p - rest)[f.ids[lips]][:, 0, 2].mean() - (p - rest)[f.ids[lips]][:, 1, 2].mean()), 2) if len(lips) else None)
        p = np.einsum("nab,nb->na", m[:, :3, :3], p) + m[:, :3, 3]
        pipe.stdin.write(np.hstack([shoot(head, p, cam, SIZE)[1] for cam in (front, side)]).tobytes())
    pipe.stdin.close()
    got["talk"] = {"teeth_ahead_mm": poke, "lips_open_mm": opening}  # a value a frame
    (a.out / "face.json").write_text(json.dumps(got, indent=1), encoding="utf-8")
    return pipe.wait()


if __name__ == "__main__":
    sys.exit(main())
