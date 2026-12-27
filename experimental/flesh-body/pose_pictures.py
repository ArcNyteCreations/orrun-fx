# SPDX-License-Identifier: GPL-3.0-or-later
"""Four hard poses (squat, bent elbow, raised arms, fist) as grey pictures, each with the skeleton's plain skin and with the simulated
muscle, bone and fat, for any character package: a person made in the app or an imported body.

    python experimental/flesh-body/pose_pictures.py PACKAGE.usda OUT_DIR [--quality final|draft|rough] [--poses squat,elbow] [--redraw]

Bodies are bare: chest and groin are always painted over flat before a picture is written, and nothing is sent anywhere.
Every pose is also judged with the flesh check's own marks (numbers.json)."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

FINGERS = ("index", "middle", "ring", "pinky")
BOTH = lambda d: {f"{s}_{j}": v for s in "lr" for j, v in d.items()}  # noqa: E731
POSES = {
    "squat": BOTH({"upleg": {"flexion": 105}, "lowleg": {"flexion": 120}, "talocrural": {"dorsiflexion": 20}}),
    "elbow": BOTH({"lowarm": {"flexion": 125}}),
    "raised": BOTH({"uparm": {"abduction": 110}}),
    "fist": BOTH({"lowarm": {"flexion": 80, "pronation": 20}}),  # and each hand's own tight fist (character/fist.py)
}
# pose -> (name, what is looked at (joints, their middle), from where (body faces -Y, its left is +X), how wide [m])
VIEWS = {
    "squat": (("knee", ("l_lowleg",), (1.0, -0.7, 0.25), 0.42), ("side", ("l_upleg", "l_lowleg"), (1.0, 0.0, 0.1), 0.85)),
    "elbow": (("outside", ("l_lowarm",), (0.9, -0.6, 0.1), 0.36), ("inside", ("l_lowarm",), (-0.5, -1.0, 0.5), 0.36)),
    "raised": (("back", ("c_neck",), (0.0, 1.0, 0.2), 0.75), ("side", ("l_uparm",), (0.8, -0.9, 0.1), 0.5)),
    "fist": (("palm", ("l_middle1",), (-1.0, -0.3, 0.2), 0.2), ("back", ("l_middle1",), (1.0, -0.5, 0.4), 0.2)),
}


def euler_pose(ch, dofs: dict) -> dict:
    """{joint: [x, y, z]} of a pose given by the joints' own degrees of freedom, as it is, whatever the body's limits say."""
    from orrunfx.character.core.rig import control
    from orrunfx.character.core.rig.limits import JointLimits

    lim = JointLimits(ch, ligaments=[], muscles=False, bones=False, soft_tissue=False)
    return control.euler_of(lim, lim.vector(dofs))


def with_fists(ch) -> dict:
    """The fist pose with both hands shut as this body's own hands shut."""
    from orrunfx.character.core.rig.limits import JointLimits
    from orrunfx.character.fist import closed

    lim, out = JointLimits(ch, ligaments=[], muscles=False, bones=False, soft_tissue=False), {j: dict(d) for j, d in POSES["fist"].items()}
    for s in "lr":
        for (j, d), x in closed(lim, s).items():
            out.setdefault(j, {})[d] = x
    return out


def covered(rest, W, names, bind) -> np.ndarray:
    """The skin points of the chest's front and round the groin: painted over in every picture."""
    at = lambda j: bind[names.index(j), :3, 3]  # noqa: E731
    main = np.array(names)[W.argmax(1)]
    trunk = np.array([m == "root" or m.startswith(("c_spine", "l_clav", "r_clav")) for m in main])
    hip = 0.5 * (at("l_upleg") + at("r_upleg"))
    d = rest - hip
    groin = (np.linalg.norm(d * [1.0, 0.8, 1.0] + [0, 0, 0.06], axis=1) < 0.19) | (trunk & (d[:, 2] < 0.10))
    neck = at("c_neck")
    chest = trunk & (rest[:, 1] < neck[1] + 0.02) & (rest[:, 2] < neck[2] - 0.05)
    return groin | chest


def picture(points, faces, hide, eye_dir, centre, wide, px=760):
    import warp as wp

    f = np.asarray(faces)
    fn = np.cross(points[f[:, 1]] - points[f[:, 0]], points[f[:, 2]] - points[f[:, 0]])
    n = np.stack([np.bincount(f.ravel(), np.repeat(fn[:, k], 3), len(points)) for k in range(3)], 1)
    n /= np.maximum(np.linalg.norm(n, axis=1), 1e-20)[:, None]
    back = np.asarray(eye_dir, float) / np.linalg.norm(eye_dir)
    right = np.cross((0, 0, 1.0), back)
    right /= np.linalg.norm(right)
    up = np.cross(back, right)
    s = (np.arange(px) + 0.5) / px - 0.5
    o = centre + back * 0.6 + wide * (s[None, :, None] * right + -s[:, None, None] * up)
    mesh = wp.Mesh(wp.array(points, dtype=wp.vec3), wp.array(f.astype(np.int32).ravel(), dtype=int))
    hit, u, v = wp.zeros(px * px, dtype=int), wp.zeros(px * px, dtype=float), wp.zeros(px * px, dtype=float)
    wp.launch(_cast(), dim=px * px, inputs=[mesh.id, wp.array(o.reshape(-1, 3), dtype=wp.vec3), wp.vec3(*-back)], outputs=[hit, u, v])
    k, u, v = hit.numpy(), u.numpy()[:, None], v.numpy()[:, None]
    img = np.full((px * px, 3), 244.0)
    on = k >= 0
    t = f[k[on]]
    m = u[on] * n[t[:, 0]] + v[on] * n[t[:, 1]] + (1 - u[on] - v[on]) * n[t[:, 2]]
    m /= np.maximum(np.linalg.norm(m, axis=1), 1e-9)[:, None]
    key = back + 0.9 * up - 0.8 * right
    lit = 0.22 + 0.62 * np.clip(m @ (key / np.linalg.norm(key)), 0, 1) + 0.16 * np.clip(m @ back, 0, 1)
    img[on] = (np.clip(lit, 0, 1) ** (1 / 1.6) * 235)[:, None] * [1.0, 0.97, 0.94]
    img[np.flatnonzero(on)[hide[t].any(1)]] = (70, 84, 104)
    return img.reshape(px, px, 3).astype(np.uint8)


def save(path: Path, images: list, titles: list[str]) -> None:
    """The pictures side by side, each under its title."""
    from PySide6.QtGui import QColor, QFont, QGuiApplication, QImage, QPainter

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    app = QGuiApplication.instance() or QGuiApplication([])
    h, w = images[0].shape[:2]
    sheet = QImage(len(images) * (w + 10) - 10, h + 30, QImage.Format.Format_RGB888)
    sheet.fill(QColor("white"))
    g = QPainter(sheet)
    font = QFont()
    font.setPixelSize(18)
    g.setFont(font)
    for k, (im, title) in enumerate(zip(images, titles, strict=True)):
        g.drawImage(k * (w + 10), 30, QImage(im.tobytes(), w, h, 3 * w, QImage.Format.Format_RGB888))
        g.drawText(k * (w + 10) + 8, 21, title)
    g.end()
    sheet.save(str(path))
    del app


def _cast():
    import warp as wp

    global _KERNEL
    if _KERNEL is None:
        @wp.kernel
        def cast(mesh: wp.uint64, o: wp.array(dtype=wp.vec3), d: wp.vec3, hit: wp.array(dtype=int), u: wp.array(dtype=float), v: wp.array(dtype=float)):
            i = wp.tid()
            q = wp.mesh_query_ray(mesh, o[i], d, 3.0)
            hit[i] = -1
            if q.result:
                hit[i] = q.face
                u[i] = q.u
                v[i] = q.v

        _KERNEL = cast
    return _KERNEL


_KERNEL = None


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("package")
    a.add_argument("out")
    a.add_argument("--quality", default="final")
    a.add_argument("--poses", default=",".join(POSES))
    a.add_argument("--redraw", action="store_true", help="only draw again what an earlier run kept")
    a = a.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    from orrunfx.character.core.flesh.pose import world_from_spec
    from orrunfx.character.core.package import read_character
    from orrunfx.flesh.check import judge, shown
    from orrunfx.flesh.commands import QUALITY
    from orrunfx.flesh.model import TissueSettings
    from orrunfx.flesh.setup import prepare, triangles
    from orrunfx.flesh.solver import TissueSolver, skinned

    ch = read_character(a.package)
    names, bind = list(ch.skeleton.joints), np.asarray(ch.skeleton.bind, float)
    solver, numbers = None, {}
    POSES["fist"] = with_fists(ch)
    for p in a.poses.split(","):
        world = world_from_spec(ch, euler_pose(ch, POSES[p]))
        kept = out / f"{p}.npz"
        if a.redraw:
            d = np.load(kept)
            skins, W, rest, faces = {"plain skin": d["plain"], "muscle, bone and fat": d["tissue"]}, d["W"], d["rest"], d["faces"]
        else:
            if solver is None:
                rough = {"cell": 0.02, "substeps": 4, "newton": 1, "cg": 10}
                solver = TissueSolver(prepare(ch, a.package, TissueSettings.of(rough if a.quality == "rough" else QUALITY[a.quality]), print), ch)
            W, rest, faces = solver.W, solver.rest, triangles(ch)
            solver.reset()
            solver.set_pose(bind)
            solver.step_frame()
            n = 24
            for k in range(n + 8):
                w = min(1.0, (k + 1) / n)
                w = w * w * (3 - 2 * w)
                solver.set_pose(world_from_spec(ch, euler_pose(ch, {j: {d: v * w for d, v in q.items()} for j, q in POSES[p].items()})))
                solver.step_frame()
            skins = {"plain skin": skinned(rest, W, world @ solver.inv), "muscle, bone and fat": solver.points()}
            numbers[p] = {**judge(solver.model, solver.nodes), **shown(rest, faces, skins["muscle, bone and fat"])}
            print("RESULT", p, json.dumps(numbers[p]), flush=True)
            np.savez_compressed(kept, plain=skins["plain skin"], tissue=skins["muscle, bone and fat"], W=W, rest=rest, faces=faces)
            (out / "numbers.json").write_text(json.dumps(numbers, indent=1))
        hide = covered(rest, W, names, bind)
        for view, joints, way, wide in VIEWS[p]:
            centre = np.mean([world[names.index(j), :3, 3] for j in joints], 0)
            both = [picture(x, faces, hide, way, centre, wide) for x in skins.values()]
            save(out / f"{p}-{view}.png", both, [f"{p}, {view}: {t}" for t in skins])
    if solver is not None:
        solver.close()


if __name__ == "__main__":
    main()
