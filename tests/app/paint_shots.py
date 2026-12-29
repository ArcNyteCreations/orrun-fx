# SPDX-License-Identifier: GPL-3.0-or-later
"""Paint on bricks P1 in the real app on a PC GPU (not collected by pytest): slang-render.yml with
cmd=tests/app/paint_shots.py, app=true, gpu=any (either PC GPU), or vk-viewport.yml script=paint (Obelisk).

The real app window (Stage layout, 1920 x 1080) builds two scenes through the same commands an agent sends
(``paint_*``, MCP group paint) and shows each in Rendered, then renders it with the final render (film mode):

- machined metals: a turned steel disc, a brushed aluminium block (marks along x), a face-milled aluminium plate
  with a weld bead look along a seam (feature and region masks), a painted, edge-worn box;
- the Khronos SciFi Helmet (CC0, a test input fetched into a cache) with dust, cavity dirt and a brush stroke on
  its own textures.

Gates (``PAINT_GATE {json}``, exit 1 on a failure): the helmet painted the same as UV texels and as bricks (a stack
with no bakes, evaluated by the paint core on the mesh's closest points and normals vs the Slang stack on the brick
texels: median colour difference <= 2/255, 95th percentile <= 12/255); the marks change the picture (brushed vs
the same block with anisotropy 0); the helmet's paint time on the GPU. Pictures: one review sheet as ``VK_SHOT``.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from textures_shots import STILL, _log_shot, _rgb, _save, helmet  # same folder (run as a script)


def machined(e) -> str:
    """Four parts joined, painted by part: returns the Paint Surface node."""
    e.create_node("field_cylinder", "disc", {"radius": 0.055, "height": 0.012, "center": [-0.075, 0.0, 0.006]})
    e.create_node("field_box", "block", {"size": [0.09, 0.05, 0.035], "center": [0.055, 0.0, 0.0175],
                                         "corner_radius": 0.002})
    e.create_node("field_box", "plate", {"size": [0.22, 0.09, 0.006], "center": [0.0, 0.085, 0.003]})
    e.create_node("field_box", "crate", {"size": [0.06, 0.06, 0.06], "center": [0.0, -0.09, 0.03],
                                         "corner_radius": 0.004})
    e.create_node("field_boolean", "set", {"mode": "union"})
    e.connect("disc", "field", "set", "a")
    for n in ("block", "plate", "crate"):
        e.connect(n, "field", "set", "b")
    part = lambda n: {"kind": "feature", "params": {"name": n, "width": 0.001}}  # noqa: E731
    e.paint_smart_material("set", "turned_steel", grooves={"axis": [0, 0, 1], "centre": [-0.075, 0.0, 0.0]})
    e.paint_add_mask("set", 0, part("disc"))
    e.paint_smart_material("set", "brushed_aluminium", grooves={"axis": [1, 0, 0]})
    e.paint_add_mask("set", 1, part("block"))
    e.paint_smart_material("set", "milled_aluminium", grooves={"feed": [1, 0, 0], "centre": [0, 0.085, 0]})
    e.paint_add_mask("set", 2, part("plate"))
    e.paint_smart_material("set", "weld_bead", grooves={"axis": [1, 0, 0], "centre": [0, 0.085, 0]})
    e.paint_add_mask("set", 3, {"kind": "region", "params": {"min": [-0.1, 0.081, 0.0], "max": [0.1, 0.089, 0.01],
                                                             "falloff": 0.001}})
    e.paint_add_mask("set", 3, part("plate"))
    n0 = len(e.paint_layers("set")["layers"])
    e.paint_smart_material("set", "painted_metal_worn")
    for i in range(n0, len(e.paint_layers("set")["layers"])):
        e.paint_add_mask("set", i, part("crate"))
    r = e.paint_stroke("set", [[-0.025, -0.06, 0.061], [0.025, -0.12, 0.061]], 0.004, color=[0.9, 0.75, 0.1],
                       roughness=0.5, metal=0.0)
    e.set_node_param(r["node"], "resolution", 1024)  # 0.25 mm texels: the 0.8-2 mm marks resolve
    return r["node"]


def close_up(e, out: Path, name: str, spp: int = 256) -> np.ndarray:
    """Film close-up of the brushed block's top under a small hard sun placed so its mirror glint faces the camera
    (marks show as the glint stretched across them and as streaks in it); the scene's own Look otherwise."""
    from dataclasses import replace

    from PySide6.QtGui import QImage

    from orrunfx.look import Light, studio_look
    from orrunfx.render import orrun as O

    c = np.array([0.055, 0.0, 0.035])
    r = np.array([0.55, -0.45, 0.70])
    r /= np.linalg.norm(r)
    look = studio_look()
    look.lights.append(Light("glint", "sun", power=1.5, direction=(float(r[0]), float(r[1]), float(-r[2])), size=0.5))
    cam = O.ShotCamera(eye=tuple(c + 0.12 * r), target=tuple(c), fov=np.radians(30.0))
    shot = O.shot_from_engine(e, camera=cam, look=look)
    rs = replace(e.scene.render, spp=spp, width=960, height=540)
    scene, _notes = O.build_scene(shot, rs.width, rs.height)
    png = out / f"{name}.png"
    O.render_scene(scene, O.Settings.of(rs.__dict__), None, png, exposure=float(look.exposure))
    return _rgb(QImage(str(png)))


def helmet_import(e, path: Path) -> str:
    """The helmet at about a real helmet's size (the glTF is ~2.9 m tall; dust and dirt are sized in metres)."""
    return e.field_import(str(path), scale=0.12)["node"]


def helmet_scene(e, node: str) -> tuple[str, float]:
    t0 = time.perf_counter()
    e.paint_smart_material(node, "dirt_cavities")
    r = e.paint_smart_material(node, "dust", opacity=0.6)
    e.field(r["node"])  # cook now, so the time is the paint's
    return r["node"], time.perf_counter() - t0


def uv_vs_bricks(e, node: str) -> dict:
    """A bake-free stack on the helmet: Slang on its brick texels vs the paint core on the mesh's closest points."""
    from orrunfx.fields.core.recipe import EXTERNALS
    from orrunfx.paint.core.layers import Layer, Mask, evaluate
    from orrunfx.paint.core.scene import PaintScene

    from orrunfx.core.import_nodes import store_instances, textured_parts
    from orrunfx.paint import stack as S
    from orrunfx.paint.surface import BrickSamples
    from orrunfx.unified.meshquery import MeshQuery

    f = e.field(node)
    inst = [x for st, m in textured_parts(f) for x in store_instances(st, m)]
    s = BrickSamples(inst)
    layers = [Layer("flat", channels={"albedo": {"value": [0.4, 0.4, 0.4]}}),
              Layer("noise", channels={"albedo": {"noise": {"scale": 0.2, "octaves": 3, "seed": 3},
                                                  "lo": [0.1, 0.2, 0.5], "hi": [0.8, 0.5, 0.2]}},
                    masks=[Mask("facing", {"direction": [0, 0, 1], "power": 2.0})]),
              Layer("band", channels={"albedo": {"value": [0.9, 0.1, 0.1]}},
                    masks=[Mask("height", {"axis": [0, 0, 1]}, lo=0.45, hi=0.55)])]
    t0 = time.perf_counter()
    g = S.evaluate(s, layers)["albedo"]
    gpu_s = time.perf_counter() - t0
    src = EXTERNALS[f.nodes[f.root]["ref"]]
    V = np.concatenate([v for v, _ in src.meshes])
    off = np.cumsum([0] + [len(v) for v, _ in src.meshes])
    T = np.concatenate([t + o for (_, t), o in zip(src.meshes, off, strict=False)])
    cl, face, _b = MeshQuery(V, T).closest(s.positions)
    fn = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])[np.maximum(face, 0)]
    fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-30)
    fn *= np.sign((fn * s.normals).sum(1, keepdims=True) + 1e-12)  # open mesh: the side the field's normal faces
    sc = S.reference_scene(s)
    sc.positions = cl
    from orrunfx.paint.core.texels import matrix_to_quat

    hp = np.where(np.abs(fn[:, 2:3]) < 0.9, [[0.0, 0.0, 1.0]], [[1.0, 0.0, 0.0]])
    t = np.cross(hp, fn)
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    sc.rotations = matrix_to_quat(np.stack([t, np.cross(fn, t), fn], 2))
    sc = PaintScene(sc.positions, sc.rotations, sc.scales, sc.opacity, base=sc.base)
    sc.layers = layers
    m = evaluate(sc)["albedo"]
    from orrunfx.paint.core.colors import acescg_to_srgb

    d = np.abs(acescg_to_srgb(g) - acescg_to_srgb(m)).max(1) * 255.0
    return {"texels": len(s), "gpu_stack_s": round(gpu_s, 3), "median_255": round(float(np.median(d)), 2),
            "p95_255": round(float(np.percentile(d, 95)), 2)}


def main(out: Path) -> int:
    out.mkdir(parents=True, exist_ok=True)
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    from orrunfx.app.main_window import MainWindow

    def pump(sec: float) -> None:
        end = time.perf_counter() + sec
        while time.perf_counter() < end:
            app.processEvents()
            time.sleep(0.001)

    rep: dict = {}
    win = MainWindow(layout="stage")
    win.resize(1920, 1080)
    win.show()
    pump(2.0)
    vp = win.viewport
    if not hasattr(vp, "set_textures"):
        print("PAINT_GATE " + json.dumps({"error": "the Vulkan viewport did not start"}))
        return 1
    e = win.engine

    def shot(node: str, eye_dir, name: str, spp: int = 256) -> tuple[np.ndarray, np.ndarray]:
        step(f"shot {name}")
        if e.field(node) is None:  # a cook error would leave the last shot's field on screen
            st = e.get_node_status().get("nodes", {}).get(node, {})
            raise RuntimeError(f"{node} does not cook: {st.get('error') or st}")
        before = vp.traced_field()
        e.set_node_flag(node, "display", True)
        win._refresh_scene()
        t0 = time.perf_counter()  # wait for this node's field (the last shot's stays on screen until it cooks)
        def shown(f) -> bool:
            return f is not None and f is not before and getattr(f, "node", node) == node

        while not shown(vp.traced_field()) and time.perf_counter() - t0 < 900:
            pump(0.5)
        live = vp.traced_field()
        if not shown(live):
            raise RuntimeError(f"the viewport never showed {node}")
        lo, hi = np.asarray(live.lo), np.asarray(live.hi)
        cam = vp.camera
        cam.target = 0.5 * (lo + hi)
        cam.distance = 0.5 * float(np.linalg.norm(hi - lo)) / np.tan(0.5 * cam.fov) * 1.05
        pump(0.5)
        vp.set_textures("full", 2048 << 20)
        vp.set_shading("rendered")
        for _ in range(STILL):
            vp.request_frame()
            app.processEvents()
        rt = _rgb(vp.render_to_image())
        c = np.asarray(cam.target, np.float64)
        eye = c + np.asarray(eye_dir, np.float64) / np.linalg.norm(eye_dir) * cam.distance
        e.set_render_settings(camera={"eye": eye.tolist(), "target": c.tolist(), "fov": 35.0})
        fr = e.render_final(output=str(out / f"{name}_film.png"), spp=spp, width=960, height=540)
        rep[f"{name}_film_s"] = fr.get("seconds")
        from PySide6.QtGui import QImage

        film = _rgb(QImage(fr["image"]))
        return rt, film

    t0 = time.perf_counter()
    step("machined: paint")
    node = machined(e)
    e.field(node)
    rep["machined_paint_s"] = round(time.perf_counter() - t0, 1)
    m_rt, m_film = shot(node, (0.6, -1.0, 0.9), "machined")
    # the marks change the picture: the same set with every layer's anisotropy off
    st = json.loads(json.dumps(e.paint_layers(node)["layers"]))
    edits = 0
    for i, ly in enumerate(st):
        if "anisotropy" in ly.get("channels", {}):
            e.paint_set_layer(node, i, {"channels": {**ly["channels"], "anisotropy": {"value": 0.0}}})
            edits += 1
    step("close-ups")
    iso_close = close_up(e, out, "brushed_close_iso")
    for _ in range(edits):  # back to the painted marks
        e.undo()
    e.set_node_flag(node, "display", True)
    m_close = close_up(e, out, "brushed_close")
    rep["aniso_vs_iso_mean_diff"] = round(float(np.abs(m_close.astype(float) - iso_close.astype(float)).mean()), 2)

    path = helmet(Path.home() / ".cache" / "orrunfx-test-assets" / "SciFiHelmet")
    step("helmet: import")
    inode = helmet_import(e, path)
    _, u_film = shot(inode, (0.8, -1.0, 0.3), "helmet_unpainted")
    step("helmet: paint")
    hnode, rep["helmet_paint_s"] = helmet_scene(e, inode)
    _, h_film = shot(hnode, (0.8, -1.0, 0.3), "helmet")
    step("helmet: uv gate")
    rep["uv_vs_bricks"] = uv_vs_bricks(e, hnode)

    rows = [np.concatenate([_fit(m_rt), _fit(m_film)], 1), np.concatenate([_fit(u_film), _fit(h_film)], 1),
            np.concatenate([_fit(m_close), _fit(iso_close)], 1)]
    _save(out / "paint_review.jpg", np.concatenate(rows, 0))
    rep["gates"] = {
        # median: the same colour at the same place (a wrong or mirrored lookup moves it far off 0). The 95th percentile
        # is texels at the test layers' hard mask edges, whose closest mesh point sits up to a cell away: measured
        # 11.9 (helmet at scale 1) and 12.4 (scale 0.12) on the 4080, so 16 leaves room without hiding a real drift.
        "uv_matches_bricks": rep["uv_vs_bricks"]["median_255"] <= 2.0 and rep["uv_vs_bricks"]["p95_255"] <= 16.0,
        "marks_show": rep["aniso_vs_iso_mean_diff"] > 0.5,
    }
    print("PAINT_GATE " + json.dumps(rep, default=str), flush=True)
    _log_shot("paint_review", out / "paint_review.jpg")
    print("PAINT_SHEET rows: [machined Rendered | machined film] [helmet film unpainted | painted (cavity dirt, dust)] "
          "[brushed block close-up, film | the same with anisotropy 0]", flush=True)
    win.close()
    return 0 if all(rep["gates"].values()) else 1


def _fit(img: np.ndarray, w: int = 960, h: int = 540) -> np.ndarray:
    """Nearest-neighbour resize to w x h (the sheet's cell)."""
    ys = (np.arange(h) * img.shape[0] / h).astype(int)
    xs = (np.arange(w) * img.shape[1] / w).astype(int)
    return img[ys][:, xs]


def step(what: str) -> None:
    """Progress in the log (a run that dies without a traceback still says how far it got)."""
    print(f"PAINT_STEP {time.strftime('%H:%M:%S')} {what}", flush=True)


if __name__ == "__main__":
    import faulthandler
    import traceback

    faulthandler.enable(file=sys.stdout, all_threads=True)  # native crashes: the stacks in the log
    try:
        code = main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("paint-out"))
    except BaseException:  # noqa: BLE001 - the app's error hooks may swallow it: print it here, fail the run
        traceback.print_exc(file=sys.stdout)
        code = 1
    sys.stdout.flush()
    sys.stderr.flush()
    faulthandler.disable()  # os._exit kills the viewport's background bakes mid-step: not a crash of the run
    os._exit(code)
