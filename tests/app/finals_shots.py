# SPDX-License-Identifier: GPL-3.0-or-later
"""Final renders in the real app window on the 4090 (vk-viewport workflow, script "finals"; PRE_RELEASE 2.7: no
Cycles needed for a final). Not a pytest file: ``python tests/app/finals_shots.py <out>``.

The fluid tank (three boxes and water), cooked to frame 24, then:
- Render > Render Image at 1280x720, 64 spp, denoised: the EXR with Blender's passes and the display PNG;
- Render > Render Animation over frames 0-8 at 640x360, 16 spp (every frame its own file);
- motion blur and colour (Render Settings): frame 6 (boxes falling) with and without motion blur, and frame 24 in
  the ACES 2.0 view beside the AgX image above;
- Rendered with the film preview: the still view refines into the whole shot (boxes, water, floor, the Look's sky),
  as Render Image draws it.
Prints FINALS <json> (times and gates) and the pictures as VK_SHOT lines for the owner's review.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vk_gate import _log_shot  # noqa: E402


def main(out: Path) -> int:
    out.mkdir(parents=True, exist_ok=True)
    from PySide6.QtGui import QImage
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    from orrunfx.app.main_window import MainWindow

    def pump(sec: float) -> None:
        end = time.perf_counter() + sec
        while time.perf_counter() < end:
            app.processEvents()
            time.sleep(0.005)

    def until(cond, budget: float) -> bool:
        end = time.perf_counter() + budget
        while time.perf_counter() < end:
            if cond():
                return True
            pump(0.05)
        return cond()

    win = MainWindow(end_frame=24)
    win.resize(1600, 960)
    win.show()
    win._quiet_render = True
    pump(2.0)
    rep: dict = {"viewport": type(win.viewport).__name__}
    win.load_preset("fluid_tank_gate", spacing=0.02)
    rep["built"] = until(lambda: win.engine.sim is not None and not win.busy and 0 in win.frames, 300.0)
    win.cook_to(24)
    rep["cooked"] = until(lambda: 24 in win.frames and not win.busy, 600.0)
    win._scrub(24)
    pump(1.0)

    done: list[dict] = []
    fr = win._final()
    fr.finished.connect(done.append)

    def render(budget: float, start) -> dict:
        done.clear()
        t0 = time.perf_counter()
        if not start():
            return {"error": win.notice_label.text()}
        until(lambda: bool(done), budget)
        if not done:
            win.stop_render()
            return {"error": f"no result in {budget:.0f} s"}
        o = done[0]
        res = o["results"]
        return {"s": round(time.perf_counter() - t0, 1), "code": o["code"], "notes": o["notes"],
                "frames": [r.get("png") for r in res if "error" not in r],
                "errors": [r["error"] for r in res if "error" in r],
                "seconds": [r.get("seconds") for r in res], "denoised": [r.get("denoised") for r in res]}

    # Render Image
    q = os.environ.get("FINALS_QUICK")  # a smoke run on lavapipe: tiny pictures
    win.engine.set_render_settings(width=64 if q else 1280, height=36 if q else 720, spp=2 if q else 64, denoise=True,
                                   output=str(out / "image" / "tank_####.exr"))
    rep["image"] = render(900.0, win.render_image)
    pngs = rep["image"].get("frames") or []
    if pngs:
        img = QImage(pngs[-1])
        _log_shot("final-image", img)
        exr = Path(pngs[-1]).with_suffix(".exr")
        rep["image"]["exr_mb"] = round(exr.stat().st_size / 1e6, 1) if exr.exists() else None
    # Render Animation, frames 0-8
    win.slider.set_play_range(0, 8)
    win.engine.set_render_settings(width=48 if q else 640, height=27 if q else 360, spp=1 if q else 16, output=str(out / "anim" / "tank_####.exr"))
    rep["animation"] = render(1200.0, win.render_animation)
    for p in (rep["animation"].get("frames") or [])[::4]:
        _log_shot("final-anim-" + Path(p).stem, QImage(p))
    # Motion blur and colour (Render Settings): the app renders the frame on screen with its neighbour frames
    mw, mh, ms = (64, 36, 2) if q else (960, 540, 32)
    rep["motion"] = {}
    win._scrub(6)
    pump(1.0)
    for tag, blur in (("blur", True), ("sharp", False)):
        win.engine.set_render_settings(width=mw, height=mh, spp=ms, motion_blur=blur, shutter=0.5, view="AgX",
                                       output=str(out / "motion" / f"{tag}_####.png"))
        rep["motion"][tag] = render(900.0, win.render_image)
        for p in rep["motion"][tag].get("frames") or []:
            _log_shot(f"final-motion-{tag}", QImage(p))
    win._scrub(24)
    pump(1.0)
    win.engine.set_render_settings(width=mw, height=mh, spp=ms, motion_blur=False, view="ACES 2.0",
                                   output=str(out / "colour" / "aces_####.png"))
    rep["aces"] = render(900.0, win.render_image)
    for p in rep["aces"].get("frames") or []:
        _log_shot("final-aces2", QImage(p))
    win.engine.set_render_settings(view="AgX")

    def differs(a: dict, b: dict) -> bool:
        import numpy as np

        def px(path: str):
            im = QImage(path).convertToFormat(QImage.Format.Format_RGB888)
            return np.frombuffer(im.constBits(), np.uint8, im.sizeInBytes()).astype(np.float32)

        fa, fb = a.get("frames") or [], b.get("frames") or []
        if not fa or not fb:
            return False
        x, y = px(fa[-1]), px(fb[-1])
        return x.shape == y.shape and float(np.abs(x - y).mean()) > 0.01  # small boxes: a small mean

    # Rendered, real-time core only (the moving view): the whole shot minus smoke, once the shot has settled
    vp = win.viewport
    if hasattr(vp, "set_film_preview"):
        vp.set_shading("rendered")
        vp.set_film_preview(False)
        t0 = time.perf_counter()
        rv = None
        while time.perf_counter() - t0 < 120.0:
            vp.request_frame()
            pump(0.05)
            rv = getattr(vp, "_rendered", None)
            core = getattr(getattr(getattr(rv, "sv", None), "r", None), "scene", None)
            if core is not None and core.meshes and getattr(rv.info, "still_n", 0) >= 32:
                break
        core = getattr(getattr(getattr(rv, "sv", None), "r", None), "scene", None)
        rep["live"] = {"meshes": len(getattr(core, "meshes", []) or []), "lamps": len(getattr(core, "lamps", []) or []),
                       "s": round(time.perf_counter() - t0, 1), "notes": getattr(rv, "film_notes", [])}
        img = vp.render_to_image(chrome=False)
        img.save(str(out / "rendered-live-whole-shot.png"))
        _log_shot("rendered-live-whole-shot", img)
    # Rendered: the still view's film preview draws the whole shot
    if hasattr(vp, "set_film_preview"):
        vp.set_shading("rendered")
        vp.set_film_preview(True)
        t0 = time.perf_counter()
        info = None
        while time.perf_counter() - t0 < 240.0:
            vp.request_frame()
            pump(0.05)
            info = getattr(getattr(vp, "_rendered", None), "info", None)
            if info is not None and info.film_spp >= 64:
                break
        rv = getattr(vp, "_rendered", None)
        film = getattr(getattr(rv, "sv", None), "film", None)
        rep["rendered"] = {"film_spp": getattr(info, "film_spp", 0), "s": round(time.perf_counter() - t0, 1),
                           "status": getattr(film, "status", "none"), "notes": getattr(rv, "film_notes", [])}
        img = vp.render_to_image(chrome=False)
        img.save(str(out / "rendered-whole-shot.png"))
        _log_shot("rendered-whole-shot", img)
    else:
        rep["rendered"] = {"error": "not the Vulkan viewport"}
    an = rep["animation"].get("frames") or []
    rep["gates"] = {
        "image": bool(pngs) and bool(rep["image"].get("exr_mb")) and all(rep["image"].get("denoised") or [False]),
        "animation_9_frames": len(an) == 9 and len(set(an)) == 9,
        "rendered_whole_shot": rep["rendered"].get("film_spp", 0) >= 16,
        "motion_blur_changes_the_picture": differs(rep["motion"]["blur"], rep["motion"]["sharp"]),
        "aces_view_renders": bool(rep["aces"].get("frames")),
        "live_whole_shot": rep.get("live", {}).get("meshes", 0) >= 4,  # 3 boxes and the floor in the moving view
    }
    print("FINALS " + json.dumps(rep), flush=True)
    for d in ("image", "anim"):  # the artifact keeps the PNGs and the first EXR only
        for f in sorted((out / d).glob("*.exr"))[1:]:
            f.unlink()
    win._quiet_render = False
    win.close()
    shutil.rmtree(out / "tmp", ignore_errors=True)
    return 0 if all(rep["gates"].values()) else 1


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1] if len(sys.argv) > 1 else "finals-out")))
