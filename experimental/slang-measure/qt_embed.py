"""Qt embedding of a Slang/Vulkan (or D3D12) frame on Windows: 1280x720 FR1 'hard' bricks, inline ray queries
+ a shade pass, three ways:

- offscreen: render only (the floor);
- swapchain: a native child QWidget's HWND as a Vulkan/D3D12 surface, blit + present (no vsync);
- readback: render offscreen, copy to the CPU, show as a QImage in a QLabel (the cheap fallback).

    python qt_embed.py out_dir [vulkan,d3d12]
"""

from __future__ import annotations

import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
W, H, FRAMES = 1280, 720, 300


def run(api: str) -> dict:
    import slangpy as spy
    from PySide6 import QtCore, QtGui, QtWidgets

    import scenes as S
    from slang_side import SlangTracer, make_device

    r: dict = {}
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    dev = make_device(api)
    sc = S.fr1("hard", W, H)
    tr = SlangTracer(sc, api, "query", device=dev)
    tr.upload(sc.rays)
    shade = dev.create_compute_kernel(dev.load_program("rt.slang", ["shade"]))
    img = dev.create_texture(format=spy.Format.rgba8_unorm, width=W, height=H,
                             usage=spy.TextureUsage.unordered_access | spy.TextureUsage.shader_resource
                             | spy.TextureUsage.copy_source)

    def frame(enc=None):
        tr.trace()
        shade.dispatch(thread_count=[W, H, 1], res=tr.out, img=img, w=W, h=H)

    for _ in range(5):
        frame()
    dev.wait()
    t0 = time.perf_counter()
    for _ in range(FRAMES):
        frame()
    dev.wait()
    r["offscreen_ms"] = (time.perf_counter() - t0) / FRAMES * 1e3

    # readback into a QLabel
    try:
        lab = QtWidgets.QLabel()
        lab.resize(W, H)
        lab.show()
        app.processEvents()
        t0 = time.perf_counter()
        for _ in range(FRAMES // 3):
            frame()
            a = img.to_numpy()
            q = QtGui.QImage(a.data, W, H, 4 * W, QtGui.QImage.Format.Format_RGBA8888)
            lab.setPixmap(QtGui.QPixmap.fromImage(q))
            lab.repaint()
            app.processEvents()
        r["readback_qimage_ms"] = (time.perf_counter() - t0) / (FRAMES // 3) * 1e3
        lab.close()
    except Exception as e:  # noqa: BLE001
        r["readback_error"] = f"{type(e).__name__}: {e}"

    # native window surface
    try:
        host = QtWidgets.QWidget()
        host.resize(W, H)
        host.setAttribute(QtCore.Qt.WidgetAttribute.WA_NativeWindow)
        host.setAttribute(QtCore.Qt.WidgetAttribute.WA_PaintOnScreen)
        host.setAttribute(QtCore.Qt.WidgetAttribute.WA_NoSystemBackground)
        host.show()
        app.processEvents()
        hwnd = int(host.winId())
        surf = dev.create_surface(spy.WindowHandle(hwnd=hwnd))
        surf.configure(width=W, height=H, vsync=False)
        r["surface_format"] = str(surf.config.format)

        def present():
            frame()
            tex = surf.acquire_next_image()
            enc = dev.create_command_encoder()
            enc.blit(tex, img)
            dev.submit_command_buffer(enc.finish())
            del tex
            surf.present()
            app.processEvents()

        for _ in range(5):
            present()
        dev.wait()
        t0 = time.perf_counter()
        for _ in range(FRAMES):
            present()
        dev.wait()
        r["swapchain_ms"] = (time.perf_counter() - t0) / FRAMES * 1e3
        # resize once (the usual pain point): reconfigure and draw
        host.resize(W // 2, H // 2)
        app.processEvents()
        dev.wait()
        surf.configure(width=W // 2, height=H // 2, vsync=False)
        r["resize_ok"] = True
        host.close()
    except Exception as e:  # noqa: BLE001
        r["swapchain_error"] = f"{type(e).__name__}: {e}"
        r["swapchain_trace"] = traceback.format_exc()[-1500:]
    return r


def main():
    out = Path(sys.argv[1])
    apis = sys.argv[2].split(",") if len(sys.argv) > 2 else ["vulkan", "d3d12"]
    res = {}
    for api in apis:
        try:
            res[api] = run(api)
        except Exception as e:  # noqa: BLE001
            res[api] = {"error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-1500:]}
        print(api, res[api], flush=True)
    out.mkdir(parents=True, exist_ok=True)
    (out / "qt.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
