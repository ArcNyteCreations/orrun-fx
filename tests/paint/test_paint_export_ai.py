# SPDX-License-Identifier: GPL-3.0-or-later
"""Gates G7 (export presets, EXR, UDIM, DirectX normals) and G9 (AI texturing as an opt-in backend: a fake
ComfyUI and a fake HTTP image service on this machine; a service elsewhere is refused until the person allows
sending views to it) of docs/plans/field-painter.md."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("slangpy")


@pytest.fixture(scope="module")
def vk():
    from orrunfx.paint.gpu import gpu

    try:
        return gpu()
    except Exception as e:  # noqa: BLE001 - no Vulkan device at all
        pytest.skip(str(e))


@pytest.fixture(scope="module")
def painted(vk):
    from orrunfx.core.commands import Engine

    e = Engine()
    e.create_node("field_box", "crate", {"size": [0.06, 0.06, 0.06]})
    e.paint_add_layer("crate", {"channels": {"albedo": {"value": [0.2, 0.4, 0.8]}, "roughness": {"value": 0.3},
                                             "metal": {"value": 1.0}}})
    e.paint_stroke("crate", [[-0.02, -0.03, 0], [0.02, -0.03, 0]], 0.008, color=[0.9, 0.1, 0.1],
                   channels={"height": 0.5, "roughness": 0.8})
    return e


def test_g7_presets_write_what_each_app_wants(painted, tmp_path):
    from orrunfx.paint.core.exr import read_exr

    from orrunfx.core.commands import CommandError

    e = painted
    r = e.paint_export("crate", str(tmp_path / "ue"), preset="unreal", size=256, exr=True, udim=2, faces=600)
    names = set(r["maps"])
    for t in (1001, 1002, 1011, 1012):
        assert f"T_crate_paint_BC.{t}.exr" in names and f"T_crate_paint_ORM.{t}.exr" in names
    assert r["normal"] == "directx" and "crate_paint.obj" in r["mesh"]
    # EXR round trip: roughness 0.3 / 0.8 (soft brush rims between) and metal 1 come back as written (linear, half float)
    rough = np.concatenate([read_exr(tmp_path / "ue" / f"T_crate_paint_ORM.{t}.exr")[0][..., 1].ravel()
                            for t in (1001, 1002, 1011, 1012)])
    metal = np.concatenate([read_exr(tmp_path / "ue" / f"T_crate_paint_ORM.{t}.exr")[0][..., 2].ravel()
                            for t in (1001, 1002, 1011, 1012)])
    cov = rough < 0.99  # texels no triangle covers read 1 (ORM's padding)
    assert cov.mean() > 0.2 and np.abs(metal[cov] - 1.0).max() < 0.01
    near = lambda x, v: np.abs(x - v) < 0.02  # noqa: E731
    assert (near(rough[cov], 0.3) | near(rough[cov], 0.8)).mean() > 0.95 and near(rough[cov], 0.8).any()
    # OBJ UVs span the 2 x 2 tiles
    vt = np.array([[float(x) for x in ln.split()[1:]] for ln in (tmp_path / "ue" / "crate_paint.obj").read_text()
                   .splitlines() if ln.startswith("vt ")])
    assert vt.min() >= 0 and vt.max() <= 2 and vt.max() > 1
    # the same normals for Blender (OpenGL): green flipped against Unreal's
    b = e.paint_export("crate", str(tmp_path / "bl"), preset="blender", size=256, faces=600)
    u = e.paint_export("crate", str(tmp_path / "ue1"), preset="unreal", size=256, faces=600)
    assert "crate_paint_Normal.png" in b["maps"] and "T_crate_paint_N.png" in u["maps"]
    from PySide6.QtGui import QImage

    def green(p):
        q = QImage(str(p)).convertToFormat(QImage.Format.Format_RGB888)
        a = np.frombuffer(q.constBits(), np.uint8).reshape(q.height(), q.bytesPerLine())[:, :q.width() * 3]
        return a.reshape(q.height(), q.width(), 3)[..., 1].astype(int)

    gb, gu = green(tmp_path / "bl" / "crate_paint_Normal.png"), green(tmp_path / "ue1" / "T_crate_paint_N.png")
    m = gb != 0
    assert np.abs((gb + gu)[m] - 255).max() <= 1
    # the height map: 16 bits, its range in the scales file, a soft stroke's slope kept (not two flat values)
    from orrunfx.unified.texture_export import read_png16

    lo, hi = json.loads((tmp_path / "bl" / "crate_paint.scales.json").read_text())["height_mm"]
    h = lo + read_png16(tmp_path / "bl" / "crate_paint_Height.png") / 65535 * (hi - lo)
    assert abs(hi - 0.5) < 0.01 and abs(lo) < 0.01 and len(np.unique(h.round(3))) > 20
    # the other presets write their own maps and meshes
    un = e.paint_export("crate", str(tmp_path / "un"), preset="unity", size=256, faces=600)
    assert {"crate_paint_Albedo.png", "crate_paint_MetallicSmoothness.png", "crate_paint_Normal.png"} <= set(un["maps"])
    q = QImage(str(tmp_path / "un" / "crate_paint_MetallicSmoothness.png")).convertToFormat(
        QImage.Format.Format_RGBA8888)
    ms = np.frombuffer(q.constBits(), np.uint8).reshape(q.height(), q.width(), 4) / 255.0
    sm = ms[..., 3][ms[..., 3] > 0.01]  # A smoothness = 1 - roughness (0.3 fill, 0.8 stroke; uncovered reads 0)
    assert np.abs(ms[..., 0][ms[..., 3] > 0.01] - 1.0).max() < 0.01 and sm.size > 5000  # R metal
    assert (near(sm, 0.7) | near(sm, 0.2)).mean() > 0.9
    g = e.paint_export("crate", str(tmp_path / "gl"), preset="gltf", size=256, faces=600)
    assert g["mesh"] and all((tmp_path / "gl" / n).is_file() for n in g["mesh"])
    pytest.importorskip("pxr")
    us = e.paint_export("crate", str(tmp_path / "us"), preset="usd", size=256, faces=600)
    assert len(us["mesh"]) == 2 and all((tmp_path / "us" / n).is_file() for n in us["mesh"])
    for bad in (lambda: e.paint_export("crate", str(tmp_path), preset="maya"),
                lambda: e.paint_export("crate", str(tmp_path), preset="gltf", udim=2),
                lambda: e.paint_export("crate", str(tmp_path), preset="gltf", exr=True),
                lambda: e.paint_export("crate", str(tmp_path), size=300)):
        with pytest.raises(CommandError):
            bad()


def _png(rgb) -> bytes:
    from PySide6.QtCore import QBuffer, QByteArray, QIODevice
    from PySide6.QtGui import QColor, QImage

    q = QImage(64, 64, QImage.Format.Format_RGB888)
    q.fill(QColor(*rgb))
    ba = QByteArray()
    buf = QBuffer(ba)
    buf.open(QIODevice.OpenModeFlag.WriteOnly)
    q.save(buf, "PNG")
    return bytes(ba.data())


class _Fake(BaseHTTPRequestHandler):
    """A ComfyUI (upload, prompt, history, view) and a plain image endpoint, both answering red pictures."""

    seen: list = []
    fail = False  # the workflow ends in an error

    def log_message(self, *a):
        pass

    def _send(self, body: bytes, ctype: str):
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):  # noqa: N802
        n = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(n)
        self.seen.append((self.path, self.headers.get("Authorization"), len(body)))
        if self.path == "/upload/image":
            self._send(json.dumps({"name": "x.png"}).encode(), "application/json")
        elif self.path == "/prompt":
            wf = json.loads(body)["prompt"]
            assert wf["6"]["inputs"]["text"] == "red paint"
            self._send(json.dumps({"prompt_id": "p1"}).encode(), "application/json")
        else:  # /texture
            assert b"red paint" in body and b"_depth.png" in body and b"_normal.png" in body
            self._send(_png((230, 10, 10)), "image/png")

    def do_GET(self):  # noqa: N802
        self.seen.append((self.path, None, 0))
        if self.path.startswith("/history/") and self.fail:
            self._send(json.dumps({"p1": {"outputs": {}, "status": {"status_str": "error", "completed": False, "messages": [
                ["execution_error", {"exception_message": "out of memory"}]]}}}).encode(), "application/json")
        elif self.path.startswith("/history/"):
            self._send(json.dumps({"p1": {"outputs": {"9": {"images": [{"filename": "o.png"}]}}}}).encode(),
                       "application/json")
        else:  # /view
            self._send(_png((230, 10, 10)), "image/png")


@pytest.fixture
def server():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Fake)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    _Fake.seen = []
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


def test_g9_ai_texture_through_comfyui_and_http_backends(vk, server, tmp_path, monkeypatch):
    from orrunfx.core.commands import CommandError, Engine
    from orrunfx.core.import_nodes import store_of
    from orrunfx.paint import ai
    from orrunfx.paint.surface import BrickSamples

    monkeypatch.setenv("ORRUNFX_PAINT_AI_CONFIG", str(tmp_path / "ai.json"))
    monkeypatch.setenv("ORRUNFX_PAINT_CACHE_DIR", str(tmp_path / "cache"))
    e = Engine()
    e.create_node("field_sphere", "ball", {"radius": 0.05})
    with pytest.raises(CommandError, match="AI texturing is off"):
        e.paint_ai_texture("ball", "red paint")
    wf = tmp_path / "wf.json"
    wf.write_text(json.dumps({"3": {"inputs": {"image": "{depth}"}}, "6": {"inputs": {"text": "{prompt}"}},
                              "7": {"inputs": {"seed": "{seed}"}}}))
    ai.save_backend("comfy", {"kind": "comfyui", "url": server, "workflow": str(wf)})
    r = e.paint_ai_texture("ball", "red paint", views=4, size=256)
    lay = e.paint_layers("ball")["layers"][r["index"]]
    assert lay["kind"] == "folder" and lay["meta"]["made_by"] == "ai" and lay["meta"]["recipe"]["prompt"] == "red paint"
    s = BrickSamples([(store_of(e.field("ball_paint")), np.eye(3, 4))])
    a = s.base()["albedo"]
    red = (a[:, 0] > 0.4) & (a[:, 1] < 0.1)
    side = (s.normals[:, 2] > -0.4) & (s.normals[:, 2] < 0.6)  # what four views round it, 20 degrees up, see
    assert red[side].mean() > 0.95, red[side].mean()
    assert sum(p == "/upload/image" for p, _a, _n in _Fake.seen) == 12  # depth, normal, mask a view
    monkeypatch.setattr(_Fake, "fail", True)  # a failed workflow says why, at once
    with pytest.raises(CommandError, match="out of memory"):
        e.paint_ai_texture("ball", "red paint", views=1, size=256)
    monkeypatch.setattr(_Fake, "fail", False)
    # a plain HTTP endpoint with a key from the environment
    monkeypatch.setenv("MY_IMG_KEY", "k123")
    ai.save_backend("http", {"kind": "http", "url": server + "/texture", "key_env": "MY_IMG_KEY"})
    _Fake.seen = []
    e.paint_ai_texture("ball", "red paint", views=2, size=256)
    assert all(auth == "Bearer k123" for p, auth, _n in _Fake.seen if p == "/texture")
    assert "k123" not in (tmp_path / "ai.json").read_text()
    # a service on another machine: refused until the person allows sending views there (nothing is sent)
    ai.save_backend("cloud", {"kind": "http", "url": "https://images.example.com/v1"})
    with pytest.raises(CommandError, match="Allow it in Preferences"):
        e.paint_ai_texture("ball", "red paint")
    with pytest.raises(ai.AIError):
        ai.save_backend("bad", {"kind": "http", "url": server, "key": "secret"})
    # pictures made elsewhere come back the same way, no backend needed
    v = e.paint_ai_views("ball", str(tmp_path / "views"), views=2, size=256)
    assert len(v["cameras"]) == 2 and (Path(v["folder"]) / "view0_depth.png").is_file()
    img = tmp_path / "blue.png"
    img.write_bytes(_png((10, 10, 230)))
    e.paint_ai_texture("ball", images=[str(img), str(img)], cameras=v["cameras"])
