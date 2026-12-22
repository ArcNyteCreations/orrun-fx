# SPDX-License-Identifier: GPL-3.0-or-later
"""AI texturing as an opt-in plug-in (docs/plans/field-painter.md, decision 10). Nothing here runs or downloads
unless the person sets it up; whatever it makes is one ordinary, editable paint folder.

Tiers:

1. **Code mode** (no download): an agent writes layers, masks, generators and smart materials through the paint
   commands (``paint_describe`` reads the stack back in words). Not in this module.
2. **Image-model adapter** (this module): ``render_views`` draws depth, normal and mask pictures of the field from
   N cameras round it (on the CPU, from the paint samples); ``texture_layer`` sends them with a prompt to a
   backend the person configured and projects the pictures it returns back onto the surface: one decal layer a
   view, each where its camera sees the surface (SDF visibility) and squarely (a facing mask), in a folder marked
   ``meta.made_by = "ai"`` with its recipe.
3. **Local model** (optional component ``paint-ai-sdxl``): the ``local`` backend runs ``orrunfx.paint.ai_local`` in
   the component's own Python with SDXL + depth ControlNet weights, fetched from the components window only when
   the person asks.

Backends live in ``~/.orrunfx/paint/ai_backends.json`` (``ORRUNFX_PAINT_AI_CONFIG``; Preferences > AI texturing
writes it): ``{"default": name, "backends": {name: {"kind": "comfyui" | "http" | "local", "url", "workflow" (a
ComfyUI API workflow JSON with "{depth}", "{normal}", "{mask}", "{prompt}", "{seed}" where the inputs go),
"key_env" (the variable that holds the person's key; keys are never stored here), "send_ok": true}}}``. A backend
on another machine (not loopback) is refused until ``send_ok`` is true: the person said the views may leave it.
"""

from __future__ import annotations

import base64
import ipaddress
import json
import os
import time
import urllib.parse
import urllib.request
import uuid
from pathlib import Path

import numpy as np

TIMEOUT_S = 600.0


class AIError(ValueError):
    """AI texturing can't run as asked (the message says why and what to set)."""


def config_path() -> Path:
    return Path(os.environ.get("ORRUNFX_PAINT_AI_CONFIG") or Path.home() / ".orrunfx" / "paint" / "ai_backends.json")


def load_config() -> dict:
    p = config_path()
    if not p.is_file():
        return {"backends": {}}
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise AIError(f"can't read {p}: {e}") from None
    return data if isinstance(data, dict) else {"backends": {}}


def save_backend(name: str, spec: dict, default: bool = True) -> Path:
    """Write one backend into the config (Preferences > AI texturing)."""
    if spec.get("kind") not in ("comfyui", "http", "local"):
        raise AIError("kind is comfyui, http or local")
    if "key" in spec:
        raise AIError("keys are not stored in the config: put the key in an environment variable and give key_env")
    cfg = load_config()
    cfg.setdefault("backends", {})[str(name)] = dict(spec)
    if default:
        cfg["default"] = str(name)
    p = config_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(cfg, indent=1), encoding="utf-8")
    return p


def is_local(url: str) -> bool:
    """True for a URL on this machine (loopback): nothing leaves it."""
    host = urllib.parse.urlparse(url).hostname or ""
    if host in ("localhost",):
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def backend(name: str = "") -> tuple[str, dict]:
    cfg = load_config()
    bs = cfg.get("backends", {})
    name = name or cfg.get("default", "")
    if not bs or not name:
        raise AIError("AI texturing is off: set up a backend in Preferences > AI texturing (a ComfyUI server you "
                      "run, an HTTP image endpoint with your own key, or the optional local model), or pass images")
    if name not in bs:
        raise AIError(f"no AI backend {name!r} (have {', '.join(sorted(bs))})")
    spec = bs[name]
    if spec.get("kind") in ("comfyui", "http"):
        url = str(spec.get("url", ""))
        if not url.startswith(("http://", "https://")):
            raise AIError(f"backend {name!r}: url must start with http:// or https://")
        if not is_local(url) and not spec.get("send_ok"):
            raise AIError(f"backend {name!r} is on another machine ({urllib.parse.urlparse(url).hostname}): the depth "
                          "and normal views of your model would be sent there. Allow it in Preferences > AI "
                          "texturing (\"send views to this service\") first")
    return name, spec


# -- views ---------------------------------------------------------------------------------------------------------
def cameras(field, views: int, fov: float = 40.0) -> list[dict]:
    """``views`` cameras round the field's bounds at 20 degrees up, framing all of it."""
    lo, hi = (np.asarray(b, np.float64) for b in field.bounds())
    c = (lo + hi) / 2
    r = float(np.linalg.norm(hi - lo)) / 2
    dist = r / np.sin(np.radians(fov) / 2) * 1.05
    out = []
    for i in range(views):
        az = 2 * np.pi * i / views - np.pi / 2
        el = np.radians(20.0 if views > 1 else 10.0)
        d = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
        out.append({"position": [float(v) for v in c + dist * d], "target": [float(v) for v in c],
                    "up": [0.0, 0.0, 1.0], "fov": float(fov)})
    return out


def _basis(cam: dict):
    pos = np.asarray(cam["position"], np.float64)
    fw = np.asarray(cam["target"], np.float64) - pos
    fw /= max(np.linalg.norm(fw), 1e-12)
    rt = np.cross(fw, np.asarray(cam.get("up", (0, 0, 1)), np.float64))
    rt /= max(np.linalg.norm(rt), 1e-12)
    return pos, fw, rt, np.cross(rt, fw)


def splat_view(P: np.ndarray, N: np.ndarray, cam: dict, size: int) -> dict:
    """Depth (0 far .. 1 near, as depth ControlNets take it), camera-space normals (0..1, OpenGL) and a mask of
    the samples seen by ``cam``, by z-buffered splats of the paint samples, holes closed by a 3 x 3 nearest pass."""
    pos, fw, rt, up = _basis(cam)
    t = np.tan(np.radians(cam["fov"]) / 2)
    rel = P - pos
    z = rel @ fw
    ok = (z > 1e-6) & ((N * rel).sum(1) < 0)
    x = (rel @ rt) / (z * t)
    y = (rel @ up) / (z * t)
    col = np.floor((x * 0.5 + 0.5) * size).astype(np.int64)
    row = np.floor((0.5 - y * 0.5) * size).astype(np.int64)
    ok &= (col >= 0) & (col < size) & (row >= 0) & (row < size)
    zb = np.full(size * size, np.inf)
    nb = np.zeros((size * size, 3))
    idx = row[ok] * size + col[ok]
    order = np.argsort(-z[ok])  # far first: the nearest write wins
    zb[idx[order]] = z[ok][order]
    ncam = np.stack([N @ rt, N @ up, -(N @ fw)], 1)[ok]
    nb[idx[order]] = ncam[order]
    zb = zb.reshape(size, size)
    nb = nb.reshape(size, size, 3)
    for _ in range(2):  # close pinholes between splats
        hole = ~np.isfinite(zb)
        if not hole.any():
            break
        best, bn = zb.copy(), nb.copy()
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                zz = np.roll(np.roll(zb, dy, 0), dx, 1)
                nn = np.roll(np.roll(nb, dy, 0), dx, 1)
                take = hole & (zz < best)
                best[take] = zz[take]
                bn[take] = nn[take]
        zb, nb = best, bn
    seen = np.isfinite(zb)
    zn = zb[seen]
    depth = np.zeros((size, size))
    if zn.size:
        lo, hi = float(zn.min()), float(zn.max())
        depth[seen] = 1.0 - (zb[seen] - lo) / max(hi - lo, 1e-9) * 0.9
    nrm = np.where(seen[..., None], nb * 0.5 + 0.5, np.array([0.5, 0.5, 1.0]))
    return {"depth": depth, "normal": nrm, "mask": seen.astype(np.float64)}


def render_views(field, folder, views: int = 4, size: int = 768) -> dict:
    """Depth, normal and mask PNGs of ``field`` from ``views`` cameras into ``folder``, and cameras.json."""
    from ..unified.texture_export import save_png
    from .node import _samples_for

    if not 1 <= views <= 12:
        raise ValueError("views is 1 to 12")
    if not 256 <= size <= 2048:
        raise ValueError("size is 256 to 2048")
    folder = Path(folder).expanduser().resolve()
    folder.mkdir(parents=True, exist_ok=True)
    _inst, s, _cell = _samples_for(field, 256, 0, [])
    cams = cameras(field, views)
    files = []
    for i, cam in enumerate(cams):
        v = splat_view(s.positions, s.normals, cam, size)
        for k in ("depth", "normal", "mask"):
            a = v[k]
            f = folder / f"view{i}_{k}.png"
            save_png(f, np.round(np.clip(a, 0, 1) * 255).astype(np.uint8))
            files.append(f.name)
        cam["files"] = {k: str(folder / f"view{i}_{k}.png") for k in ("depth", "normal", "mask")}
    (folder / "cameras.json").write_text(json.dumps(cams, indent=1), encoding="utf-8")
    return {"folder": str(folder), "files": files, "cameras": cams}


# -- backends ------------------------------------------------------------------------------------------------------
def _multipart(fields: dict, files: dict) -> tuple[bytes, str]:
    b = uuid.uuid4().hex
    out = []
    for k, v in fields.items():
        out += [f"--{b}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n".encode()]
    for k, (fname, data) in files.items():
        out += [f"--{b}\r\nContent-Disposition: form-data; name=\"{k}\"; filename=\"{fname}\"\r\n"
                f"Content-Type: image/png\r\n\r\n".encode(), data, b"\r\n"]
    out.append(f"--{b}--\r\n".encode())
    return b"".join(out), f"multipart/form-data; boundary={b}"


def _open(req, timeout=60.0):
    try:
        return urllib.request.urlopen(req, timeout=timeout)  # noqa: S310 - the person's own configured backend
    except OSError as e:
        raise AIError(f"the AI backend did not answer ({req.full_url}): {e}") from None


def _http(spec: dict, prompt: str, seed: int, view: dict) -> bytes:
    """POST the views and prompt as multipart; the reply is a PNG, or JSON {"image": base64}."""
    fields = {"prompt": prompt, "seed": str(seed)}
    files = {k: (Path(view["files"][k]).name, Path(view["files"][k]).read_bytes()) for k in ("depth", "normal", "mask")}
    body, ctype = _multipart(fields, files)
    req = urllib.request.Request(spec["url"], data=body, method="POST", headers={"Content-Type": ctype})
    if spec.get("key_env"):
        key = os.environ.get(str(spec["key_env"]), "")
        if not key:
            raise AIError(f"the key variable {spec['key_env']} is empty")
        req.add_header("Authorization", f"Bearer {key}")
    with _open(req, TIMEOUT_S) as r:
        data = r.read()
        ctype = r.headers.get("Content-Type", "")
    if ctype.startswith("application/json"):
        try:
            return base64.b64decode(json.loads(data)["image"])
        except (ValueError, KeyError) as e:
            raise AIError(f"the AI backend's JSON has no image: {e}") from None
    return data


def _fill(obj, subs: dict):
    if isinstance(obj, str):
        for k, v in subs.items():
            if obj == "{" + k + "}":
                return v
            obj = obj.replace("{" + k + "}", str(v))
        return obj
    if isinstance(obj, list):
        return [_fill(x, subs) for x in obj]
    if isinstance(obj, dict):
        return {k: _fill(v, subs) for k, v in obj.items()}
    return obj


def _comfyui(spec: dict, prompt: str, seed: int, view: dict) -> bytes:
    """ComfyUI's HTTP API: upload the views (/upload/image), queue the person's workflow with them (/prompt),
    wait for its history (/history/<id>) and fetch the first image it saved (/view)."""
    base = spec["url"].rstrip("/")
    wf_path = spec.get("workflow")
    if not wf_path or not Path(wf_path).is_file():
        raise AIError("a ComfyUI backend needs its workflow: an API-format JSON (Save (API) in ComfyUI) with "
                      "\"{depth}\", \"{normal}\", \"{mask}\", \"{prompt}\" and \"{seed}\" where those go")
    names = {}
    for k in ("depth", "normal", "mask"):
        body, ctype = _multipart({"overwrite": "true"}, {"image": (Path(view["files"][k]).name,
                                                                    Path(view["files"][k]).read_bytes())})
        req = urllib.request.Request(base + "/upload/image", data=body, method="POST", headers={"Content-Type": ctype})
        with _open(req) as r:
            names[k] = json.loads(r.read()).get("name", Path(view["files"][k]).name)
    wf = _fill(json.loads(Path(wf_path).read_text(encoding="utf-8")), {**names, "prompt": prompt, "seed": seed})
    req = urllib.request.Request(base + "/prompt", data=json.dumps({"prompt": wf, "client_id": "orrunfx"}).encode(),
                                 method="POST", headers={"Content-Type": "application/json"})
    with _open(req) as r:
        pid = json.loads(r.read()).get("prompt_id")
    if not pid:
        raise AIError("ComfyUI did not queue the workflow (no prompt_id)")
    t0 = time.monotonic()
    while time.monotonic() - t0 < TIMEOUT_S:
        with _open(urllib.request.Request(f"{base}/history/{pid}")) as r:
            hist = json.loads(r.read())
        entry = hist.get(pid) or {}
        outs = entry.get("outputs") or {}
        for node in outs.values():
            for im in node.get("images", []):
                q = urllib.parse.urlencode({"filename": im["filename"], "subfolder": im.get("subfolder", ""),
                                            "type": im.get("type", "output")})
                with _open(urllib.request.Request(f"{base}/view?{q}")) as r2:
                    return r2.read()
        status = entry.get("status") or {}
        if status.get("status_str") == "error":
            why = next((m[1].get("exception_message", "") for m in status.get("messages") or []
                        if m and m[0] == "execution_error"), "")
            raise AIError(f"ComfyUI's workflow failed: {str(why).strip()[:300] or 'see its console'}")
        if status.get("completed"):
            raise AIError("ComfyUI's workflow finished without a picture (it needs a Save Image node)")
        time.sleep(0.5)
    raise AIError(f"ComfyUI did not finish within {TIMEOUT_S:.0f} s")


def _local(spec: dict, prompt: str, seed: int, view: dict, out: Path) -> bytes:
    """The optional local model (component paint-ai-sdxl) in its own Python."""
    import subprocess

    py = os.environ.get("ORRUNFX_PAINTAI_PYTHON") or spec.get("python", "")
    if not py or not Path(py).exists():
        raise AIError("the local AI texturing model is not installed: Help > Components > \"AI texturing (SDXL + "
                      "depth ControlNet)\"")
    cmd = [py, "-I", str(Path(__file__).with_name("ai_local.py")), "--depth", view["files"]["depth"],
           "--prompt", prompt, "--seed", str(seed), "--out", str(out)]
    try:
        subprocess.run(cmd, check=True, timeout=TIMEOUT_S, capture_output=True)
    except (OSError, subprocess.SubprocessError) as e:
        raise AIError(f"the local AI model failed: {e}") from None
    return out.read_bytes()


def texture_layer(field, prompt: str, backend_name: str = "", views: int = 4, size: int = 768,
                  images: list | None = None, cams: list | None = None, seed: int = 0) -> dict:
    """A paint folder (one projected layer a view) from a backend's pictures, or from ``images`` given with
    ``cams`` (paint_ai_views' cameras). Raises AIError with what to set up."""
    folder = Path(os.environ.get("ORRUNFX_PAINT_CACHE_DIR") or Path.home() / ".cache" / "orrunfx" / "paint") / \
        f"ai-{uuid.uuid4().hex[:12]}"
    if images is not None:
        if not isinstance(images, list) or not images:
            raise AIError("images is a list of picture files, one per camera")
        if cams is None:
            cams = cameras(field, len(images))
        if len(cams) != len(images):
            raise AIError("give one camera per image (paint_ai_views lists them)")
        for f in images:
            if not isinstance(f, str) or not Path(f).is_file():
                raise AIError(f"no image file {f!r}")
        bname, kind = "images", "given"
        files = [str(Path(f).resolve()) for f in images]
    else:
        if not str(prompt).strip():
            raise AIError("a prompt says what to paint (\"rusty green steel, scratched\")")
        bname, spec = backend(backend_name)
        kind = spec["kind"]
        try:
            rv = render_views(field, folder, views, size)
        except ValueError as e:
            raise AIError(str(e)) from None
        cams = rv["cameras"]
        files = []
        for i, cam in enumerate(cams):
            out = folder / f"view{i}_ai.png"
            if kind == "comfyui":
                data = _comfyui(spec, prompt, seed + i, cam)
            elif kind == "http":
                data = _http(spec, prompt, seed + i, cam)
            else:
                data = _local(spec, prompt, seed + i, cam, out)
            if not data.startswith(b"\x89PNG") and not data[:3] == b"\xff\xd8\xff":
                raise AIError("the AI backend's answer is not a PNG or JPEG image")
            out.write_bytes(data)
            files.append(str(out))
    layers = []
    for i, (cam, f) in enumerate(zip(cams, files, strict=True)):
        c = {k: cam[k] for k in ("position", "target", "up", "fov")}
        spec_p = {"image": f, "camera": c}
        look = np.asarray(c["target"], float) - np.asarray(c["position"], float)
        look /= max(np.linalg.norm(look), 1e-12)
        layers.append({"name": f"View {i + 1}", "channels": {"albedo": {"projection": spec_p}},
                       "masks": [{"kind": "projection", "params": spec_p},
                                 {"kind": "facing", "params": {"direction": [float(-v) for v in look], "power": 2.0},
                                  "lo": 0.05, "hi": 0.45}]})  # full weight to 48 degrees off: views overlap
    recipe = {"prompt": str(prompt), "backend": bname, "kind": kind, "seed": int(seed), "views": len(layers)}
    return {"kind": "folder", "name": f"AI: {str(prompt)[:40] or 'images'}", "layers": layers,
            "meta": {"made_by": "ai", "recipe": recipe}}
