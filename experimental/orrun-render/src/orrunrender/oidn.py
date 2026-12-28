# SPDX-License-Identifier: GPL-3.0-or-later
"""Intel Open Image Denoise (OIDN 2.x, Apache-2.0) through its C API with ctypes: the film renderer's denoiser.

OIDN's ``RT`` filter turns a noisy path-traced picture into a clean one from the beauty plus the first hit's albedo
and normal. It runs on the best device it finds (CUDA on NVIDIA, HIP on AMD, else the CPU). The library is the
``oidn`` component (``ORRUNFX_OIDN_DIR``, components.toml); ``available()`` says whether it can be loaded.
"""

from __future__ import annotations

import ctypes
import os
import sys
import threading
from pathlib import Path

import numpy as np

_DEVICE_TYPES = {"default": 0, "cpu": 1, "sycl": 2, "cuda": 3, "hip": 4, "metal": 5}
_QUALITY = {"default": 0, "fast": 4, "balanced": 5, "high": 6}
_FLOAT3 = 3
PREFILTERS = ("accurate", "fast", "none")

_lock = threading.RLock()
_lib: ctypes.CDLL | None = None
_lib_error: str | None = None
_devices: dict[str, int] = {}


def _names() -> list[str]:
    if sys.platform == "win32":
        return ["OpenImageDenoise.dll"]
    if sys.platform == "darwin":
        return ["libOpenImageDenoise.2.dylib", "libOpenImageDenoise.dylib"]
    return ["libOpenImageDenoise.so.2", "libOpenImageDenoise.so"]


def _candidates() -> list[str]:
    out = []
    d = os.environ.get("ORRUNFX_OIDN_DIR")
    if d:
        out += [str(Path(d) / n) for n in _names()]
    try:  # the installed (or bundled) component, when the app is not running with its env yet
        from orrunfx.components import manifest as M, store as S

        st = S.status(M.load().get("oidn"))
        if st.installed and st.dest:
            out += [str(Path(st.dest) / n) for n in _names()]
    except Exception:  # noqa: BLE001 - the renderer also runs without the app's packages
        pass
    return out + _names()  # last: the system's search path


def _load() -> ctypes.CDLL | None:
    global _lib, _lib_error
    with _lock:
        if _lib is not None or _lib_error is not None:
            return _lib
        errors = []
        for p in _candidates():
            try:
                if os.path.isabs(p):
                    if not os.path.exists(p):
                        continue
                    if sys.platform == "win32":
                        os.add_dll_directory(str(Path(p).parent))  # its core and device dlls sit beside it
                    else:  # the release's .so files carry no rpath: load tbb and the core from the same folder first
                        for dep in ("libtbb.so.12", "libOpenImageDenoise_core.so.2.5.1"):
                            if (Path(p).parent / dep).exists():
                                ctypes.CDLL(str(Path(p).parent / dep), mode=ctypes.RTLD_GLOBAL)
                lib = ctypes.CDLL(p)
                break
            except OSError as e:
                errors.append(f"{p}: {e}")
        else:
            _lib_error = "Open Image Denoise not found (" + "; ".join(errors[-2:]) + ")"
            return None
        vp, cp, sz = ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t
        sig = {
            "oidnNewDevice": ([ctypes.c_int], vp), "oidnCommitDevice": ([vp], None),
            "oidnGetDeviceError": ([vp, ctypes.POINTER(cp)], ctypes.c_int),
            "oidnGetDeviceInt": ([vp, cp], ctypes.c_int), "oidnReleaseDevice": ([vp], None),
            "oidnNewBuffer": ([vp, sz], vp), "oidnWriteBuffer": ([vp, sz, sz, vp], None),
            "oidnReadBuffer": ([vp, sz, sz, vp], None), "oidnReleaseBuffer": ([vp], None),
            "oidnNewFilter": ([vp, cp], vp), "oidnReleaseFilter": ([vp], None),
            "oidnSetFilterImage": ([vp, cp, vp, ctypes.c_int, sz, sz, sz, sz, sz], None),
            "oidnSetFilterBool": ([vp, cp, ctypes.c_bool], None), "oidnSetFilterInt": ([vp, cp, ctypes.c_int], None),
            "oidnCommitFilter": ([vp], None), "oidnExecuteFilter": ([vp], None),
        }
        for name, (args, res) in sig.items():
            f = getattr(lib, name)
            f.argtypes, f.restype = args, res
        _lib = lib
        return lib


def available() -> bool:
    """Whether the OIDN library loads here."""
    return _load() is not None


def why_not() -> str | None:
    """Why ``available()`` is False (None when it is True)."""
    _load()
    return _lib_error


class DenoiseError(RuntimeError):
    pass


def _check(lib: ctypes.CDLL, dev: int) -> None:
    msg = ctypes.c_char_p()
    if lib.oidnGetDeviceError(dev, ctypes.byref(msg)) != 0:
        raise DenoiseError((msg.value or b"unknown error").decode(errors="replace"))


def _device(kind: str) -> int:
    lib = _load()
    if lib is None:
        raise DenoiseError(_lib_error or "Open Image Denoise not found")
    with _lock:
        if kind not in _devices:
            dev = lib.oidnNewDevice(_DEVICE_TYPES[kind])
            if not dev:
                raise DenoiseError(f"Open Image Denoise has no {kind} device here")
            lib.oidnCommitDevice(dev)
            _check(lib, dev)
            _devices[kind] = dev
        return _devices[kind]


def denoise(color: np.ndarray, albedo: np.ndarray | None = None, normal: np.ndarray | None = None, *,
            hdr: bool = True, quality: str = "high", prefilter: str = "fast", device: str = "default") -> np.ndarray:
    """The ``RT`` filter on ``color`` (h, w, 3), linear radiance when ``hdr``. ``albedo`` (0-1) and ``normal``
    (-1..1, any fixed space) are the guides, averaged over the pixel like the colour. ``prefilter`` as in Blender:
    accurate cleans the guides by themselves first and then trusts them (finals), fast cleans them along with the
    picture, none trusts them as they are. Returns (h, w, 3) float32."""
    if prefilter not in PREFILTERS:
        raise ValueError(f"prefilter is {prefilter!r}, one of {PREFILTERS}")
    normal = normal if albedo is not None else None
    if prefilter == "accurate" and albedo is not None:
        albedo = _filter({"albedo": albedo}, quality=quality, device=device)
        normal = None if normal is None else _filter({"normal": normal}, quality=quality, device=device)
    return _filter({"color": color, "albedo": albedo, "normal": normal}, hdr=hdr, clean_aux=prefilter != "fast",
                   quality=quality, device=device)


def _filter(imgs: dict[str, np.ndarray | None], *, quality: str, device: str, hdr: bool = False,
            clean_aux: bool = False) -> np.ndarray:
    lib = _load()
    if lib is None:
        raise DenoiseError(_lib_error or "Open Image Denoise not found")
    h, w = next(a.shape[:2] for a in imgs.values() if a is not None)
    with _lock:  # one OIDN device per kind, shared; filters run one at a time
        dev = _device(device)
        nbytes = h * w * 12
        bufs, flt = {}, None
        try:
            flt = lib.oidnNewFilter(dev, b"RT")
            for name, a in [*imgs.items(), ("output", None)]:
                if name != "output" and a is None:
                    continue
                buf = lib.oidnNewBuffer(dev, nbytes)
                if not buf:
                    _check(lib, dev)
                    raise DenoiseError("Open Image Denoise could not allocate a buffer")
                bufs[name] = buf
                if a is not None:
                    data = np.ascontiguousarray(np.asarray(a, np.float32)[..., :3])
                    if data.shape != (h, w, 3):
                        raise DenoiseError(f"{name} is {data.shape}, not {(h, w, 3)}")
                    lib.oidnWriteBuffer(buf, 0, nbytes, data.ctypes.data)
                lib.oidnSetFilterImage(flt, name.encode(), buf, _FLOAT3, w, h, 0, 0, 0)
            if imgs.get("color") is not None:
                lib.oidnSetFilterBool(flt, b"hdr", hdr)
                lib.oidnSetFilterBool(flt, b"cleanAux", clean_aux)
            lib.oidnSetFilterInt(flt, b"quality", _QUALITY[quality])
            lib.oidnCommitFilter(flt)
            lib.oidnExecuteFilter(flt)
            _check(lib, dev)
            out = np.empty((h, w, 3), np.float32)
            lib.oidnReadBuffer(bufs["output"], 0, nbytes, out.ctypes.data)
            _check(lib, dev)
            return out
        finally:
            if flt:
                lib.oidnReleaseFilter(flt)
            for b in bufs.values():
                lib.oidnReleaseBuffer(b)
