# SPDX-License-Identifier: GPL-3.0-or-later
"""From a render's light to files: white balance, look, view, gamma and curves; text burned in; 3D pairs put together; still
pictures in every common format, layered EXR in every compression, and video (docs/CAMERAS.md "Files").

Stills and video other than PNG and EXR go through FFmpeg's libraries (PyAV)."""

from __future__ import annotations

import math
import struct
import zlib
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

import numpy as np

from ..core import render_options as RO

# our own numbers: the power each look puts on light about middle grey, and its colourfulness
LOOKS = {"very low contrast": (0.75, 1.0), "low contrast": (0.85, 1.0), "medium low contrast": (0.93, 1.0), "medium high contrast": (1.08, 1.0),
         "high contrast": (1.18, 1.0), "very high contrast": (1.32, 1.0), "punchy": (1.12, 1.18), "greyscale": (1.0, 0.0)}  # fmt: skip
GREY = 0.18
LUMA = np.array([0.2126390059, 0.7151686788, 0.0721923154])
TO_XYZ = np.array([[0.4123907993, 0.3575843394, 0.1804807884], [0.2126390059, 0.7151686788, 0.0721923154], [0.0193308187, 0.1191947798, 0.9505321522]])
BRADFORD = np.array([[0.8951, 0.2664, -0.1614], [-0.7502, 1.7135, 0.0367], [0.0389, -0.0685, 1.0296]])


class PictureError(RuntimeError):
    pass


# -- colour ----------------------------------------------------------------------------------------------------------
@lru_cache(maxsize=64)
def white_of(kelvin: float, tint: float) -> tuple[float, float, float]:
    """The XYZ (Y = 1) of light at ``kelvin`` moved ``tint`` (3000 to a unit of u, v 1960) towards green."""
    from orrunrender.spectral import planck, tables

    lam, bar, _ = tables()

    def uv(t):
        xyz = np.asarray(planck(lam, t))[:, None] * bar
        x, y, z = xyz.sum(0)
        return np.array([4.0 * x, 6.0 * y]) / (x + 15.0 * y + 3.0 * z)

    a, b = uv(kelvin * 0.999), uv(kelvin * 1.001)
    along = (b - a) / np.linalg.norm(b - a)
    up = np.array([-along[1], along[0]])
    up = up if up[1] > 0.0 else -up  # above the locus is green
    u, v = uv(kelvin) + up * tint / 3000.0
    x, y = 3.0 * u / (2.0 * u - 8.0 * v + 4.0), 2.0 * v / (2.0 * u - 8.0 * v + 4.0)
    return (float(x / y), 1.0, float((1.0 - x - y) / y))


def balance(kelvin: float, tint: float) -> np.ndarray:
    """(3, 3): scene light seen so that light at ``kelvin`` looks white (Bradford adaptation to D65)."""
    d65 = TO_XYZ.sum(1)
    ratio = (BRADFORD @ d65) / (BRADFORD @ np.asarray(white_of(float(kelvin), float(tint))))
    adapt = np.linalg.inv(BRADFORD) @ np.diag(ratio) @ BRADFORD
    return np.linalg.inv(TO_XYZ) @ adapt @ TO_XYZ


def _curve(points, x: np.ndarray) -> np.ndarray:
    """A smooth curve through ``points`` that never swings past them (monotone cubic), held flat outside."""
    from scipy.interpolate import PchipInterpolator

    px, py = np.asarray(points, float).T
    return PchipInterpolator(px, py)(np.clip(x, px[0], px[-1]))


def to_display(img, view: str, exposure: float = 0.0, display: str = "sRGB", options: dict | None = None) -> np.ndarray:
    """Scene light (h, w, 3) as display values from 0 to 1. Without options it is exactly the renderer's own transform."""
    from orrunrender.display import to_display as plain

    g = RO.full(options)
    x = np.asarray(img, np.float64)[..., :3]
    if g["white_balance"]:
        x = x @ balance(g["temperature"], g["tint"]).T
    if g["look"] != "none":
        power, colour = LOOKS[g["look"]]
        x = np.maximum(x, 0.0) * 2.0**exposure
        if power != 1.0:
            x = GREY * np.power(x / GREY, power)
        if colour != 1.0:
            grey = (x @ LUMA)[..., None]
            x = np.maximum(grey + (x - grey) * colour, 0.0)
        exposure = 0.0
    return _shown(plain(x, view, exposure, display), g)


def _shown(out: np.ndarray, g: dict) -> np.ndarray:
    """Display values after gamma and the curves."""
    if g["gamma"] != 1.0:
        out = np.power(np.clip(out, 0.0, 1.0), 1.0 / g["gamma"])
    whole = RO.curve(g["curve"])
    for k, name in enumerate(("curve_red", "curve_green", "curve_blue")):
        for pts in (RO.curve(g[name]), whole):
            if pts:
                out = np.array(out)
                out[..., k] = _curve(pts, out[..., k])
    return np.clip(out, 0.0, 1.0)


GRADES = ("white_balance", "temperature", "tint", "look", "gamma", "curve", "curve_red", "curve_green", "curve_blue")


def grade_table(options: dict | None, n: int = 1024) -> np.ndarray | None:
    """The same colour settings as numbers for the Rendered view's shader (post.slang), None when all are at rest."""
    g = RO.full(options)
    if not any(k in RO.slim(g) for k in GRADES):
        return None
    out = np.zeros((3 + n, 4), np.float32)
    out[:3, :3] = balance(g["temperature"], g["tint"]) if g["white_balance"] else np.eye(3)
    out[:3, 3] = (*(LOOKS[g["look"]] if g["look"] != "none" else (1.0, 1.0)), n)
    out[3:, :3] = _shown(np.repeat(np.linspace(0.0, 1.0, n)[:, None], 3, 1), g)
    return out


# -- text ------------------------------------------------------------------------------------------------------------
def text_mask(text: str, height: float) -> np.ndarray:
    """(h, w) how much of each pixel the letters cover; ``height``: a line in pixels."""
    from ..core import letters as L

    f = L.face()
    page = L.lay_out(f, text, size=1.0)
    w, h = int(math.ceil(0.9 * height * max(len(text), 1))) + 4, int(math.ceil(1.35 * height))
    up = 4
    cross = np.zeros((h * up, w * up + 1), np.int32)
    start = np.array([2.0 * up, 0.35 * height * up])
    rings = [np.asarray(r) + page.at[i] for i, c in enumerate(page.letters) if not c.isspace() for r in f.outline(c, 6)]
    for ring in rings:
        ring = ring * height * up + start
        for (x0, y0), (x1, y1) in zip(ring, np.roll(ring, -1, 0), strict=True):
            if y0 == y1:
                continue
            s = 1 if y1 > y0 else -1
            lo, hi = sorted((y0, y1))
            rows = np.arange(max(0, math.ceil(lo - 0.5)), min(h * up, math.ceil(hi - 0.5)))
            x = x0 + (rows + 0.5 - y0) * (x1 - x0) / (y1 - y0)
            np.add.at(cross, (rows, np.clip(np.ceil(x - 0.5), 0, w * up).astype(int)), s)
    inside = (np.cumsum(cross, 1)[:, : w * up] != 0).astype(np.float32)[::-1]
    m = inside.reshape(h, up, w, up).mean((1, 3))
    used = np.flatnonzero(m.any(0))
    return m[:, : used[-1] + 3] if len(used) else m[:, :1]


def burn(img: np.ndarray, text: str, percent: float) -> np.ndarray:
    """Text along the bottom left of a display picture, on a dark strip so it reads on anything."""
    if not text.strip():
        return img
    h, w = img.shape[:2]
    size = max(8.0, percent * 0.01 * h)
    m = text_mask(text, size)[:, :w]
    out = np.array(img)
    y, x = max(0, h - m.shape[0] - int(0.4 * size)), min(int(0.6 * size), max(0, w - m.shape[1]))
    m = m[: h - y]
    pad = int(0.3 * size)
    out[y : y + m.shape[0], max(0, x - pad) : x + m.shape[1] + pad] *= 0.35
    part = out[y : y + m.shape[0], x : x + m.shape[1]]
    part += (1.0 - part) * m[..., None]
    return out


def burn_line(options: dict, info: dict) -> str:
    g = RO.full(options)
    said = []
    for k in g["burn_what"].replace(",", " ").split():
        v = g["note"] if k == "note" else info.get(k)
        if v not in (None, ""):
            said.append(f"{k.capitalize()} {v}" if k in ("frame", "samples", "camera") else str(v))
    return "   ".join(said)


# -- 3D pairs --------------------------------------------------------------------------------------------------------
def pair(left: np.ndarray, right: np.ndarray, how: str) -> np.ndarray:
    """One picture from two (display values, or numbers in a layer)."""
    if how == "side by side":
        return np.concatenate([left, right], 1)
    if how == "top and bottom":
        return np.concatenate([left, right], 0)
    if how == "red cyan glasses":
        out = np.array(right)
        out[..., 0] = left[..., 0]
        return out
    if how == "interlaced lines":
        out = np.array(right)
        out[::2] = left[::2]
        return out
    raise PictureError(f"3D pictures can't be put together as {how!r}")


# -- stills ----------------------------------------------------------------------------------------------------------
def whole_numbers(img: np.ndarray, bits: int) -> np.ndarray:
    top = (1 << bits) - 1
    return np.floor(np.clip(np.asarray(img, np.float64), 0.0, 1.0) * top + 0.5).astype(np.uint8 if bits <= 8 else np.uint16)


def write_png(path, img: np.ndarray, texts: dict[str, str] | None = None) -> None:
    """(h, w, 3 or 4) uint8 or uint16, with ``texts`` as the file's own text entries."""
    h, w, c = img.shape
    deep = img.dtype == np.uint16
    raw = np.ascontiguousarray(img.astype(">u2") if deep else img).view(np.uint8).reshape(h, -1)
    lines = np.zeros((h, raw.shape[1] + 1), np.uint8)
    lines[:, 1:] = raw

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    out = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 16 if deep else 8, 6 if c == 4 else 2, 0, 0, 0))
    for k, v in (texts or {}).items():
        out += chunk(b"iTXt", k.encode("latin-1", "replace")[:79] + b"\0\0\0\0\0" + str(v).encode("utf-8"))
    out += chunk(b"IDAT", zlib.compress(lines.tobytes(), 6)) + chunk(b"IEND", b"")
    Path(path).write_bytes(out)


def write_cineon(path, img: np.ndarray) -> None:
    """Kodak Cineon, 10 bits of film density (ACES' and Kodak's: 0.002 a step, white at 685, black at 95)."""
    x = np.clip(np.asarray(img, np.float64)[..., :3], 0.0, 1.0)
    light = np.where(x <= 0.04045, x / 12.92, np.power((x + 0.055) / 1.055, 2.4))
    low = 10.0 ** ((95 - 685) * 0.002 / 0.6)
    code = np.clip(np.round(685.0 + 0.6 / 0.002 * np.log10(np.maximum(light * (1.0 - low) + low, 1e-6))), 0, 1023).astype(np.uint32)
    h, w = x.shape[:2]
    words = (code[..., 0] << 22) | (code[..., 1] << 12) | (code[..., 2] << 2)
    data = words.astype(">u4").tobytes()
    head = bytearray(2048)
    struct.pack_into(">5I", head, 0, 0x802A5FD7, 2048, 1024, 1024, 0)
    struct.pack_into(">I8s", head, 20, 2048 + len(data), b"V4.5\0\0\0\0")
    struct.pack_into("BB", head, 192, 0, 3)  # left to right, top to bottom; three channels
    for k in range(3):
        struct.pack_into(">BBBBII4f", head, 196 + 28 * k, 0, k + 1, 10, 0, w, h, 0.0, 0.0, 1023.0, 2.046)
    struct.pack_into(">BBBBIIII", head, 680, 0, 5, 0, 0, 0, 0, 0, 0)  # pixel interleaved, packed left in 32 bits
    Path(path).write_bytes(bytes(head) + data)


def _av():
    try:
        import av
    except ImportError as e:
        raise PictureError("this file format needs PyAV (pip install av)") from e
    return av


WITH_ALPHA = (".png", ".tif", ".tiff", ".webp", ".dpx")


def own_colour(img, alpha) -> np.ndarray:
    """Light with see-through edges as those formats keep it: the colour of what is there, not what is left of it at its edge."""
    a = np.asarray(alpha)[..., None]
    return np.where(a > 1e-4, np.asarray(img) / np.maximum(a, 1e-4), img)


def write(path, img: np.ndarray, options: dict | None = None, alpha: np.ndarray | None = None, texts: dict | None = None) -> None:
    """A display picture (h, w, 3; 0 to 1) as the format of ``path``'s ending. ``alpha`` (h, w) goes along where the format has
    it; other formats show the picture on black."""
    g = RO.full(options)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    end, bits = path.suffix.lower(), int(g["bits"])
    img = np.asarray(img, np.float64)
    if alpha is not None and end in WITH_ALPHA:
        img = np.concatenate([img, np.asarray(alpha, np.float64)[..., None]], -1)
    if end == ".png":
        return write_png(path, whole_numbers(img, 16 if bits > 8 else 8), texts)
    if end == ".cin":
        return write_cineon(path, img)
    av = _av()
    deep = bits > 8
    four = img.shape[2] == 4
    codec, opts = {".jpg": ("mjpeg", {}), ".jpeg": ("mjpeg", {}), ".tif": ("tiff", {"compression_algo": "deflate"}), ".tiff": ("tiff", {"compression_algo": "deflate"}),
                   ".webp": ("libwebp", {"quality": str(g["quality"]), "lossless": "1" if g["quality"] == 100 else "0"}), ".avif": ("libsvtav1", {}), ".dpx": ("dpx", {}),
                   ".jp2": ("jpeg2000", {"format": "jp2"})}.get(end, ("", {}))  # fmt: skip
    if not codec:
        raise PictureError(f"can't write {end or 'a file without an ending'}; choose from {' '.join(RO.STILLS)}")
    kind, target = "rgb24", None
    if end in (".tif", ".tiff"):
        kind = ("rgba64le" if four else "rgb48le") if deep else ("rgba" if four else "rgb24")
    elif end == ".dpx":
        kind = "rgba64be" if four else ("rgb48be" if bits == 16 else "gbrp10be" if bits != 12 else "gbrp12be")
    elif end == ".jp2":
        kind = "rgb48le" if deep else "rgb24"
        opts["pred"] = "dwt53" if g["quality"] == 100 else "dwt97int"
    elif end == ".webp":
        kind, target = ("rgba", "bgra") if four else ("rgb24", "bgra")
    elif end == ".avif":
        kind, target = ("rgb48le", "yuv420p10le")
        opts.update(crf=str(int(round(63 - 0.6 * g["quality"]))), preset="6")
        opts["svtav1-params"] = "avif=1:lp=4"
    else:
        target = "yuvj444p"
    frame = _frame(av, img, kind)
    if end == ".avif":
        h, w = img.shape[0] // 2 * 2, img.shape[1] // 2 * 2
        with av.open(str(path), "w", format="avif") as f:
            s = f.add_stream(codec, rate=1, options=opts)
            s.codec_context.width, s.codec_context.height, s.codec_context.pix_fmt = w, h, target
            _colours(s.codec_context)
            _mux(f, s, [_frame(av, img[:h, :w], kind)], target or kind)
        return None
    ctx = av.codec.CodecContext.create(codec, "w")
    ctx.width, ctx.height, ctx.pix_fmt, ctx.time_base = img.shape[1], img.shape[0], target or kind, Fraction(1, 25)
    if end in (".jpg", ".jpeg"):
        ctx.qmin = ctx.qmax = q = max(1, int(round(31 - 0.3 * g["quality"])))
        ctx.flags |= 0x2  # a fixed quality
        ctx.global_quality = q * 118
        frame = frame.reformat(format=target, src_colorspace="ITU601", dst_colorspace="ITU601", dst_color_range="JPEG")
    elif target:
        frame = frame.reformat(format=target)
    if end == ".jp2":
        ctx.qmin = ctx.qmax = max(1, int(round(31 - 0.3 * g["quality"])))
    ctx.options = opts
    frame.pts = 0
    data = b"".join(bytes(p) for p in [*ctx.encode(frame), *ctx.encode(None)])
    if texts and end in (".jpg", ".jpeg"):  # a comment, as Blender writes it
        said = "\n".join(f"{k}: {v}" for k, v in texts.items()).encode()[:65000]
        data = data[:2] + b"\xff\xfe" + (len(said) + 2).to_bytes(2, "big") + said + data[2:]
    path.write_bytes(data)
    return None


def _frame(av, img: np.ndarray, kind: str):
    if kind.startswith("gbrp1"):
        bits = int(kind[4:6])
        a = whole_numbers(img, bits)
        f = av.VideoFrame(img.shape[1], img.shape[0], kind)
        for plane, k in zip(f.planes, (1, 2, 0), strict=True):
            row = np.zeros((plane.height, plane.line_size // 2), ">u2" if kind.endswith("be") else "<u2")
            row[:, : img.shape[1]] = a[..., k]
            plane.update(row.tobytes())
        return f
    deep = "48" in kind or "64" in kind
    a = whole_numbers(img, 16 if deep else 8)
    if kind.endswith("be"):
        kind, a = kind, a
    return av.VideoFrame.from_ndarray(np.ascontiguousarray(a), format=kind)


# -- layered EXR -----------------------------------------------------------------------------------------------------
KEEPS_32 = ("Depth", "Position", "Crypto", "Vector", "UV", "Index", "Mist")


def write_exr(path, layers, options: dict | None = None, texts: dict[str, str] | None = None) -> None:
    """The renderer's layers as one EXR. ZIP with 32-bit numbers is the renderer's own writer, byte for byte as before; every
    other choice goes through OpenEXR."""
    from orrunrender import aov
    from orrunrender import exr as own

    g = RO.full(options)
    if g["exr_codec"] == "zip" and not g["exr_half"] and not texts:
        aov.write_blender_exr(str(path), layers)
        return
    kept: dict = {}
    first = own.write_multilayer

    def catch(_path, chans, space="srgb", strings=None, compress=True):
        kept.update(chans=chans, space=space, strings=strings or {})

    own.write_multilayer = catch
    try:
        aov.write_blender_exr(str(path), layers)
    finally:
        own.write_multilayer = first
    strings = {**kept["strings"], **{f"orrun/{k}": str(v) for k, v in (texts or {}).items()}}
    if g["exr_codec"] == "zip" and not g["exr_half"]:
        first(str(path), kept["chans"], kept["space"], strings)
        return
    try:
        import OpenEXR
    except ImportError as e:
        raise PictureError("this EXR compression needs OpenEXR (pip install OpenEXR)") from e
    codec = getattr(OpenEXR, {"none": "NO"}.get(g["exr_codec"], g["exr_codec"].upper()) + "_COMPRESSION")
    chroma = own.ACESCG_CHROMATICITIES if kept["space"] == "acescg" else own.REC709_CHROMATICITIES
    chans = {}
    for k, v in kept["chans"].items():
        exact = any(w in k for w in KEEPS_32)
        a = np.asarray(v, np.float32)
        chans[k] = np.ascontiguousarray(a if exact or not g["exr_half"] else np.clip(a, -65504.0, 65504.0).astype(np.float16))
    head = {"compression": codec, "type": OpenEXR.scanlineimage, "chromaticities": tuple(float(c) for c in chroma), **strings}
    OpenEXR.File(head, chans).write(str(path))


# -- video -----------------------------------------------------------------------------------------------------------
CODECS = {"h264": "libx264", "h265": "libx265", "av1": "libsvtav1", "vp9": "libvpx-vp9", "prores": "prores_ks", "dnxhr": "dnxhd", "ffv1": "ffv1"}
HOLDS = {".mp4": ("h264", "h265", "av1", "vp9"), ".mov": ("h264", "h265", "prores", "dnxhr"), ".webm": ("vp9", "av1"), ".mkv": tuple(CODECS)}


def video_problem(path: str, options: dict | None) -> str:
    """Why this ending and codec don't go together ("" when they do)."""
    g, end = RO.full(options), Path(path).suffix.lower()
    if end not in HOLDS or g["video_codec"] in HOLDS[end]:
        return ""
    return f"{end} can't hold {g['video_codec']}; it takes {', '.join(HOLDS[end])}"


def write_video(path, frames, fps: float, options: dict | None = None, texts: dict | None = None) -> None:
    """``frames``: display pictures (h, w, 3; 0 to 1) one after another, all one size. Odd sizes lose a line: codecs need even
    ones."""
    av = _av()
    g = RO.full(options)
    if why := video_problem(str(path), g):
        raise PictureError(why)
    deep = int(g["bits"]) > 8
    q = g["video_quality"]
    name = g["video_codec"]
    fmt = "yuv420p10le" if deep else "yuv420p"
    opts: dict[str, str] = {}
    if name in ("h264", "h265"):
        opts = {"crf": str(int(round(40 - 0.28 * q))), "preset": "medium", "g": str(g["video_keys"])}
        if name == "h265":
            opts["x265-params"] = f"log-level=error:keyint={g['video_keys']}"
    elif name == "av1":
        opts = {"crf": str(int(round(60 - 0.45 * q))), "preset": "6", "g": str(g["video_keys"])}
    elif name == "vp9":
        opts = {"crf": str(int(round(55 - 0.45 * q))), "b": "0", "g": str(g["video_keys"]), "row-mt": "1"}
    elif name == "prores":
        fmt, opts = "yuv422p10le", {"profile": "3" if q > 60 else "2", "vendor": "apl0"}
    elif name == "dnxhr":
        fmt, opts = ("yuv422p10le", {"profile": "dnxhr_hqx"}) if deep else ("yuv422p", {"profile": "dnxhr_hq"})
    else:
        fmt = "gbrp10le" if deep else "bgr0"
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    it = iter(frames)
    head = next(it, None)
    if head is None:
        raise PictureError("there are no frames to put in the video")
    h, w = head.shape[0] // 2 * 2, head.shape[1] // 2 * 2
    with av.open(str(path), "w", options={"movflags": "+faststart+write_colr"} if path.suffix.lower() in (".mp4", ".mov") else {}) as f:
        for k, v in (texts or {}).items():
            f.metadata[str(k)] = str(v)
        s = f.add_stream(CODECS[name], rate=Fraction(fps).limit_denominator(1001), options=opts)
        s.codec_context.width, s.codec_context.height, s.codec_context.pix_fmt = w, h, fmt
        _colours(s.codec_context)
        sound = _sound(av, f, g["video_sound"], path.suffix.lower())

        def pictures():
            yield head
            yield from it

        kind = "rgb48le" if deep else "rgb24"
        count = 0

        def made():
            nonlocal count
            for img in pictures():
                if img.shape[0] < h or img.shape[1] < w:
                    raise PictureError("the frames of a video must all be one size")
                count += 1
                yield _frame(av, img[:h, :w], kind)

        _mux(f, s, made(), fmt)
        if sound is not None:
            sound(count / fps)


def _colours(ctx) -> None:
    ctx.color_primaries, ctx.color_trc, ctx.colorspace, ctx.color_range = 1, 13, 1, 1  # BT.709 with the sRGB curve, video levels


def _mux(f, s, frames, fmt: str) -> None:
    rgb = fmt.startswith(("gbr", "bgr", "rgb"))
    for i, frame in enumerate(frames):
        frame = frame.reformat(format=fmt) if rgb else frame.reformat(format=fmt, src_colorspace="ITU709", dst_colorspace="ITU709", src_color_range="JPEG", dst_color_range="MPEG")
        frame.pts = i
        frame.time_base = 1 / s.average_rate if s.average_rate else Fraction(1, 1)
        for p in s.encode(frame):
            f.mux(p)
    for p in s.encode(None):
        f.mux(p)


def _sound(av, f, path: str, end: str):
    """Adds a sound track; returns what writes it, cut to the video's length."""
    if not path.strip():
        return None
    p = Path(path.strip().strip('"')).expanduser()
    if not p.is_file():
        raise PictureError(f"the video's sound {path!r} is not there")
    codec = "libopus" if end in (".webm", ".mkv") else "pcm_s16le" if end == ".mov" else "aac"
    src = av.open(str(p))
    if not src.streams.audio:
        raise PictureError(f"{path!r} holds no sound")
    rate = 48000
    out = f.add_stream(codec, rate=rate)
    out.codec_context.layout = "stereo"
    if codec != "pcm_s16le":
        out.codec_context.bit_rate = 192_000

    def run(seconds: float) -> None:
        import av.audio.resampler as AR

        want = {"libopus": "s16", "pcm_s16le": "s16", "aac": "fltp"}[codec]
        size = out.codec_context.frame_size or None
        rs = AR.AudioResampler(format=want, layout="stereo", rate=rate, frame_size=size)
        pts = 0
        with src:
            for frame in src.decode(audio=0):
                for a in rs.resample(frame):
                    if pts >= seconds * rate:
                        break
                    a.pts, a.time_base = pts, Fraction(1, rate)
                    pts += a.samples
                    for pk in out.encode(a):
                        f.mux(pk)
                if pts >= seconds * rate:
                    break
        for pk in out.encode(None):
            f.mux(pk)

    return run


def read_png(path) -> np.ndarray:
    """A picture this module wrote (8 or 16 bits), as numbers from 0 to 1 (h, w, 3 or 4)."""
    b = Path(path).read_bytes()
    at, w, h, bits, kind, z = 8, 0, 0, 8, 2, b""
    while at < len(b):
        size, tag = struct.unpack(">I4s", b[at : at + 8])
        if tag == b"IHDR":
            w, h, bits, kind = struct.unpack(">IIBB", b[at + 8 : at + 18])
        elif tag == b"IDAT":
            z += b[at + 8 : at + 8 + size]
        at += 12 + size
    c = 4 if kind == 6 else 3
    a = np.frombuffer(zlib.decompress(z), np.uint8).reshape(h, -1)[:, 1:]
    a = np.ascontiguousarray(a).view(">u2").astype(np.float64) / 65535.0 if bits == 16 else a / 255.0
    return a.reshape(h, w, c)
