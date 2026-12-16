# SPDX-License-Identifier: GPL-3.0-or-later
"""Surface textures in the real app on a 4090 (not collected by pytest; RunPod: slang-render.yml target=runpod,
cmd=tests/app/textures_pod.py).

The real app window (Stage layout, 1920 x 1080 viewport) imports the Khronos SciFi Helmet (CC0, glTF-Sample-Assets;
a test input, fetched into a cache) through File > Import Textured Prop's command, shows it in Rendered, and
renders it with full texel tiles, with the neural tier (baked here on the GPU, as auto does in the background),
and as the shape alone (the display colour, what Rendered showed before). Reported: the import's time and size,
the bake's time, Rendered's GPU ms a frame per tier, and how far neural is from full (PSNR, whole frame and the
close-up). Pictures for the owner: one labelled review sheet (full | neural | shape only, +1 stop, with a 3x
zoom of a decal), printed as ``VK_SHOT`` lines (artifacts are not readable from every reviewer's network).

Prints ``TEX_GATE {json}``; exits 1 when a gate fails: the textures show (full differs from shape only), neural
is within 30 dB of full over the frame, and Rendered keeps 1080p30 with either tier.
"""

from __future__ import annotations

import json
import os
import statistics
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

HELMET = "https://raw.githubusercontent.com/KhronosGroup/glTF-Sample-Assets/main/Models/SciFiHelmet/glTF/"
FILES = ("SciFiHelmet.gltf", "SciFiHelmet.bin", "SciFiHelmet_BaseColor.png", "SciFiHelmet_MetallicRoughness.png",
         "SciFiHelmet_Normal.png", "SciFiHelmet_AmbientOcclusion.png")
STILL = 256  # frames a still view converges before its picture (the viewport stops asking at 256)


def helmet(cache: Path) -> Path:
    cache.mkdir(parents=True, exist_ok=True)
    for f in FILES:
        p = cache / f
        if not p.exists():
            urllib.request.urlretrieve(HELMET + f, p)
    return cache / FILES[0]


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
    path = helmet(Path.home() / ".cache" / "orrunfx-test-assets" / "SciFiHelmet")
    win = MainWindow(layout="stage")
    win.resize(1920, 1080)
    win.show()
    pump(2.0)
    vp = win.viewport
    if not hasattr(vp, "set_textures"):
        print("TEX_GATE " + json.dumps({"error": "the Vulkan viewport did not start"}))
        return 1
    dpr = vp.devicePixelRatioF()
    dw, dh = vp.device_size()
    win.resize(win.width() + round((1920 - dw) / dpr), win.height() + round((1080 - dh) / dpr))
    pump(1.0)
    t0 = time.perf_counter()
    o = win.engine.field_import(str(path))  # what File > Import Textured Prop sends
    rep["import_s"] = round(time.perf_counter() - t0, 1)
    rep["import"] = o
    win._refresh_scene()
    t0 = time.perf_counter()
    while vp.traced_field() is None and time.perf_counter() - t0 < 600:
        pump(0.5)
    live = vp.traced_field()
    if live is None:
        print("TEX_GATE " + json.dumps({**rep, "error": "the import never showed in the viewport"}))
        return 1
    rep["view_bake_s"] = round(time.perf_counter() - t0, 1)
    lo, hi = np.asarray(live.lo), np.asarray(live.hi)
    cam = vp.camera  # the app's front-left three-quarter view, the prop filling most of the frame's height
    cam.target = 0.5 * (lo + hi)
    cam.distance = 0.5 * float(np.linalg.norm(hi - lo)) / np.tan(0.5 * cam.fov) * 0.95
    pump(0.5)

    def rendered(textures: str) -> tuple[np.ndarray, float | None]:
        vp.set_textures(textures, 2048 << 20)
        vp.set_shading("rendered")
        vp.timing = True
        ms = []
        for i in range(STILL):  # converge (and time) the still view, frame by frame as the window draws it
            vp.request_frame()
            app.processEvents()
            g = vp.gpu_ms()
            if g is not None and i > 4:
                ms.append(g[0])
        rep.setdefault("still_frames", {})[textures] = getattr(vp._rendered.info, "still_n", None)
        img = vp.render_to_image()
        return _rgb(img), (round(statistics.median(ms), 2) if ms else None)

    full, rep["full_ms"] = rendered("full")
    from orrunrender.slang import ntc as NTC

    seen = {id(f.bricks): f.bricks for f in vp._rendered.sv.r.scene.fields}
    texels = sum(bs.levels[0].ntiles * max(c.r for c in bs.channels.values()) ** 2 for bs in seen.values()
                 if bs.channels)
    rep["full_texel_mb"] = round(texels * NTC.TEXEL_BYTES / 2**20, 1)
    t0 = time.perf_counter()
    neural, rep["neural_ms"] = rendered("neural")  # bakes on first use (cached by content after)
    rep["neural_first_s"] = round(time.perf_counter() - t0, 1)
    models = list(vp._rendered.sv.r.ntc_models.values())
    rep["neural_models"] = len(models)
    rep["neural_mb"] = round(sum(m.nbytes() for m in models) / 2**20, 2)
    rep["neural_info"] = [{k: v for k, v in m.info.items() if isinstance(v, (int, float, str))} for m in models]
    # the shape alone: the view bake in the display colour (what Rendered drew before this phase)
    live.field._cache[("textured_parts",)] = None
    vp._rendered.drop()
    plain, rep["plain_ms"] = rendered("full")
    rep["psnr_neural_vs_full"] = _psnr(neural, full)
    rep["diff_full_vs_plain"] = round(float(np.abs(full - plain).mean()), 2)
    h, w = full.shape[:2]
    box = _detail_box(full, plain)
    rep["zoom_box"] = box
    y0, y1, x0, x1 = box
    rep["psnr_zoom"] = _psnr(neural[y0:y1, x0:x1], full[y0:y1, x0:x1])
    sheet = _sheet([("Full textures (texel tiles)", full), ("Neural textures (low memory)", neural),
                    ("Shape only (open mesh read as a shell)", plain)], box)
    _save(out / "textures_review.jpg", sheet)
    rep["gates"] = {
        "textures_show": bool(rep["diff_full_vs_plain"] > 3.0),
        "neural_close": bool(rep["psnr_neural_vs_full"] >= 30.0),
        "rendered_1080p30": all(v is not None and v < 33.3 for v in (rep["full_ms"], rep["neural_ms"])),
    }
    print("TEX_GATE " + json.dumps(rep, default=_plain), flush=True)
    _log_shot("textures_review", out / "textures_review.jpg")
    win.close()
    return 0 if all(rep["gates"].values()) else 1


def _plain(v):
    """numpy scalars and arrays in the report as JSON."""
    return v.tolist() if hasattr(v, "tolist") else str(v)


def _rgb(img) -> np.ndarray:
    from PySide6.QtGui import QImage

    img = img.convertToFormat(QImage.Format.Format_RGB888)
    w, h = img.width(), img.height()
    rows = np.frombuffer(img.constBits(), np.uint8, count=img.bytesPerLine() * h).reshape(h, img.bytesPerLine())
    return rows[:, : w * 3].reshape(h, w, 3).copy()


def _psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return round(float(10 * np.log10(255.0**2 / max(mse, 1e-9))), 2)


def _detail_box(img: np.ndarray, plain: np.ndarray) -> list[int]:
    """The most detailed (highest contrast) quarter-height square lying on the prop (the frame's background
    colour, read at its corner, covers under 5 % of it): where a zoom shows the texture, not the silhouette."""
    g = img.astype(np.float32).mean(-1)
    bg = plain[2, 2].astype(np.float32)
    on = np.abs(plain.astype(np.float32) - bg).sum(-1) > 12
    h, w = g.shape
    s = h // 4
    best, at = -1.0, (h // 2 - s // 2, w // 2 - s // 2)
    for y in range(0, h - s, s // 8):
        for x in range(0, w - s, s // 8):
            if on[y:y + s, x:x + s].mean() < 0.95:
                continue
            v = float(g[y:y + s, x:x + s].std())
            if v > best:
                best, at = v, (y, x)
    return [at[0], at[0] + s, at[1], at[1] + s]


def _sheet(panels: list, box: list[int]) -> np.ndarray:
    """Columns of (picture +1 stop, 3x zoom of ``box``), each labelled, on one sheet."""
    from PySide6.QtCore import QRect, Qt
    from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen

    y0, y1, x0, x1 = box
    cols = []
    for _label, img in panels:
        bright = np.clip(img.astype(np.float32) * 2.0 ** (1 / 2.2), 0, 255).astype(np.uint8)  # +1 stop (sRGB)
        small = bright[::2, ::2]
        crop = bright[y0:y1, x0:x1]
        k = max(1, small.shape[1] // crop.shape[1])
        zoom = np.repeat(np.repeat(crop, k, 0), k, 1)[:, : small.shape[1]]
        pad = np.zeros((zoom.shape[0], small.shape[1] - zoom.shape[1], 3), np.uint8)
        cols.append(np.concatenate([small, np.concatenate([zoom, pad], 1)], 0))
    top = 48
    sheet = np.full((cols[0].shape[0] + top, sum(c.shape[1] for c in cols) + 8 * (len(cols) - 1), 3), 24, np.uint8)
    x = 0
    for c in cols:
        sheet[top:, x:x + c.shape[1]] = c
        x += c.shape[1] + 8
    sheet = np.ascontiguousarray(sheet)
    q = QImage(sheet.data, sheet.shape[1], sheet.shape[0], 3 * sheet.shape[1], QImage.Format.Format_RGB888).copy()
    p = QPainter(q)
    p.setPen(QPen(QColor(235, 235, 235)))
    f = QFont()
    f.setPixelSize(26)
    p.setFont(f)
    x = 0
    for (label, _img), c in zip(panels, cols, strict=True):
        p.drawText(QRect(x + 10, 6, c.shape[1] - 20, top - 8), Qt.AlignmentFlag.AlignLeft, label + "  (+1 stop; 3x zoom below)")
        # mark the zoomed box on the picture
        p.setPen(QPen(QColor(255, 210, 0), 2))
        p.drawRect(x + x0 // 2, top + y0 // 2, (x1 - x0) // 2, (y1 - y0) // 2)
        p.setPen(QPen(QColor(235, 235, 235)))
        x += c.shape[1] + 8
    p.end()
    return _rgb(q)


def _save(path: Path, img: np.ndarray) -> None:
    from PySide6.QtGui import QImage

    img = np.ascontiguousarray(img)
    QImage(img.data, img.shape[1], img.shape[0], 3 * img.shape[1], QImage.Format.Format_RGB888).copy().save(
        str(path), "JPEG", 90)


def _log_shot(name: str, path: Path) -> None:
    import base64

    print(f"VK_SHOT {name} " + base64.b64encode(path.read_bytes()).decode(), flush=True)


if __name__ == "__main__":
    code = main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("textures-out"))
    sys.stdout.flush()
    sys.stderr.flush()
    # the report is out: skip interpreter teardown, which crashed (exit 139) after a real Windows swapchain on the
    # desktop runner. The app's own shutdown is covered by the crash-safety tests, not by this measurement.
    os._exit(code)
