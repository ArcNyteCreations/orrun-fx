"""Progressive film preview: while a view stays still, film mode (``FilmRenderer``) renders it sample after sample
in a worker process and Open Image Denoise cleans each step, so a still view sharpens from a denoised first sample
to the final look (as Cycles' viewport with denoising). The viewport shows ``latest(camera)`` once there is one and
goes back to its real-time frames when the camera moves (the worker drops the half-done sample within a slice).

Why a process: SlangPy holds Python's lock while it compiles and while it waits on the GPU, so a film render on a
thread of the app stalls the window for as long as each wait (the film program's cold build: tens of seconds). The
worker has its own GPU device and shares nothing with the window but two pipes. ``command`` starts it (default:
this module under the same Python; the app passes its own entry so a frozen build works).

Protocol: pickled messages, each after MAGIC, its byte length, how many arrays follow it and CRC-32 (so text that
native code writes to the worker's stdout, which Windows can't redirect for it, is skipped). A scene's arrays follow
its message as they are: pickled into it, a painted object's gigabytes kept Python's lock, and so the app's window,
while they were copied. To the worker:
("scene", scene, renderer_kw, max_spp, slice_s, denoise), ("want", gen, camera, scenes sent before it),
("stop", gen), ("quit",). From
it: ("status", text[, gen]), ("frame", gen, spp, denoised, seconds, rgb float16 (h, w, 3) linear Rec.709)."""

from __future__ import annotations

import contextlib
import copy
import io
import logging
import os
import pickle
import struct
import subprocess
import sys
import threading
import time
import zlib
from dataclasses import dataclass

import numpy as np

log = logging.getLogger(__name__)

# Samples after which a denoised picture is published: doubling, so the first comes fast and later ones are cheap.
STEPS = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024)


@dataclass
class PreviewFrame:
    key: tuple  # the camera it shows (camera_key)
    rgb: np.ndarray  # (h, w, 3) float32 linear Rec.709, denoised when ``denoised``
    spp: int
    denoised: bool
    seconds: float  # since this camera's first sample began
    gen: int = 0  # the job it answers


def camera_key(camera) -> tuple:
    return (tuple(np.round(np.asarray(camera.position, np.float64), 9)),
            tuple(np.round(np.asarray(camera.target, np.float64), 9)),
            tuple(np.round(np.asarray(getattr(camera, "up", (0.0, 0.0, 1.0)), np.float64), 9)),
            round(float(camera.fov_deg), 9), int(camera.width), int(camera.height), *_more(camera))


def steps_to(most: int) -> list[int]:
    """The sample counts a picture is shown at, on the way to ``most``."""
    out = [n for n in STEPS if n < most]
    while out and out[-1] * 2 < most:
        out.append(out[-1] * 2)
    return [*out, most]


def _more(camera) -> tuple:
    """The lens of a film camera, as something that compares by value."""
    if not hasattr(camera, "extra"):
        return ()
    film = camera.extra()
    lens = (float(camera.fstop), float(camera.focus_distance), float(camera.lens_mm)) if camera.fstop else ()
    return lens if film is None else (*lens, pickle.dumps(film))


MAGIC = b"\x00OFXFP1\x00"  # starts every message: bytes before it (native code writing to stdout) are skipped
MAX_MSG = 1 << 28  # a 4K float16 picture is ~50 MB


HEAD = "<QII"  # after MAGIC: bytes of the message, arrays after it, CRC-32 of the message
APART = 1 << 16  # a scene's arrays of at least this many bytes go apart


class _Pickler(pickle.Pickler):
    """Arrays mapped from a file (a body's tiles, hundreds of MB) pickle as plain ones: numpy copies its subclasses into the
    message itself, never apart."""

    def reducer_override(self, x):
        return np.asarray(x).__reduce_ex__(pickle.HIGHEST_PROTOCOL) if type(x) is np.memmap else NotImplemented


def _drawn(scene):
    """The scene without what only the moving view draws."""
    from dataclasses import replace

    sc = copy.copy(scene)
    if any(m.moving is not None for m in sc.meshes):
        sc.meshes = [replace(m, moving=None) for m in sc.meshes]
    return sc


def _send(f, msg, apart: bool = False) -> None:
    """``apart``: big arrays follow the message uncopied and without a checksum, for a pipe that carries nothing but
    these messages (the one to the worker). ValueError for a message the other side would skip as junk."""
    bufs: list = []

    def keep_in(b) -> bool:  # pickle's rule: False = left out, the caller sends it
        raw = b.raw()
        if raw.nbytes < APART:
            return True
        bufs.append(raw)
        return False

    out = io.BytesIO()
    _Pickler(out, protocol=pickle.HIGHEST_PROTOCOL, buffer_callback=keep_in if apart else None).dump(msg)
    data = struct.pack(f"<{len(bufs)}Q", *(b.nbytes for b in bufs)) + out.getbuffer()
    if len(data) > MAX_MSG:
        raise ValueError(f"a message of {len(data) >> 20} MB, and {MAX_MSG >> 20} is the most")
    f.write(MAGIC + struct.pack(HEAD, len(data), len(bufs), zlib.crc32(data)) + data)
    for b in bufs:
        f.write(b)  # lets go of Python's lock
    f.flush()


class _Reader:
    """Messages from a byte stream: junk before a message's MAGIC, and a false MAGIC whose length or checksum
    don't hold, are skipped (the scan resumes one byte after it)."""

    def __init__(self, f):
        self.f = f
        self.buf = bytearray()

    def _fill(self, n: int) -> None:
        while len(self.buf) < n:
            b = self.f.read1(1 << 16) if hasattr(self.f, "read1") else self.f.read(1)
            if not b:
                raise EOFError
            self.buf += b

    def _array(self, n: int) -> bytearray:
        """The next ``n`` bytes of the stream, read straight into place."""
        out = bytearray(n)
        have = min(n, len(self.buf))
        out[:have] = self.buf[:have]
        del self.buf[:have]
        view = memoryview(out)
        while have < n:
            k = self.f.readinto(view[have:])
            if not k:
                raise EOFError
            have += k
        return out

    def recv(self):
        while True:
            i = self.buf.find(MAGIC)
            while i < 0:
                del self.buf[: max(0, len(self.buf) - len(MAGIC) + 1)]
                self._fill(len(self.buf) + 1)
                i = self.buf.find(MAGIC)
            del self.buf[:i]
            head = len(MAGIC) + struct.calcsize(HEAD)
            self._fill(head)
            n, apart, crc = struct.unpack(HEAD, bytes(self.buf[len(MAGIC): head]))
            if n <= MAX_MSG:
                self._fill(head + n)
                data = bytes(self.buf[head: head + n])
                if zlib.crc32(data) == crc:
                    del self.buf[: head + n]
                    sizes = struct.unpack_from(f"<{apart}Q", data)
                    arrays = [self._array(k) for k in sizes]
                    return pickle.loads(memoryview(data)[8 * apart:], buffers=arrays)  # noqa: S301 - our own child / parent on a private pipe
            del self.buf[:1]  # a false MAGIC: look again from the next byte


CLOSE_WAIT_S = 10.0  # a closed worker gets this long to quit before it is killed


def _reap(p) -> None:
    try:
        p.wait(timeout=CLOSE_WAIT_S)
    except subprocess.TimeoutExpired:
        p.kill()
        p.wait()


def worker_command() -> list[str]:
    return [sys.executable, "-m", "orrunrender.slang.film_preview"]


class FilmPreview:
    """``scene``: an orrunrender Scene (its camera is replaced by ``want``'s). ``max_spp``: where it stops.
    ``slice_ms``: GPU time a dispatch, so a camera move stops the worker within about that long and the viewport's
    own frames keep their share of the GPU. ``denoise``: publish denoised pictures (needs the ``oidn``
    component; without it raw ones are published). ``command``: the worker's command line."""

    def __init__(self, scene, api: str = "vulkan", max_spp: int = 1024, slice_ms: float = 60.0,
                 denoise: bool = True, renderer_kw: dict | None = None, command: list[str] | None = None):
        self.status = "starting"
        # where the worker's start went (seconds): device, pack, upload, bvh, compile (the renderer's), film_warm_s,
        # oidn_warm_s, ready_s (worker start to ready), first_frame_s (worker start to its first picture)
        self.timings: dict[str, float] = {}
        self._key_of: dict[int, tuple] = {}  # job gen -> camera key
        self._gen = 0
        self._want_key = None
        self._next_scene = None  # set_scene's, until a want needs it
        self._since = 0  # the job gen of the last set_scene: pictures of older ones show another scene
        self._sent = 0  # scenes sent after the first: a want names the one it is for
        self._latest: PreviewFrame | None = None
        self._lock = threading.Lock()
        # messages go out on a writer thread: a big scene into a pipe the worker isn't reading yet (it is still
        # starting) would block the caller, which is the app's window
        self._out: list = []
        self._out_cv = threading.Condition()
        from .renderer import worker_env

        env = worker_env(ORRUNRENDER_FILM_API=api)
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        self._proc = subprocess.Popen(command or worker_command(), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                      env=env, creationflags=flags)
        self._writer = threading.Thread(target=self._write, args=(self._proc,), name="film-preview-write",
                                        daemon=True)
        self._writer.start()
        self._post(("scene", _drawn(scene), dict(renderer_kw or {}), int(max_spp), float(slice_ms) / 1000.0,
                    bool(denoise)))
        self._reader = threading.Thread(target=self._read, args=(self._proc.stdout,), name="film-preview-read",
                                        daemon=True)
        self._reader.start()

    # -- the viewport's side --------------------------------------------------------------------------------------
    def want(self, camera) -> None:
        """Preview this still camera (a new one drops the old job); the same camera again changes nothing."""
        key = camera_key(camera)
        if key == self._want_key:
            return
        self._want_key = key
        self._gen += 1
        self._key_of[self._gen] = key
        if not self.status.startswith("no "):
            self.status = "starting"  # not the last camera's "done"
        if self._next_scene is not None:
            self._post(("scene", self._gen, _drawn(self._next_scene)))
            self._next_scene = None
            self._sent += 1
        self._post(("want", self._gen, copy.copy(camera), self._sent))

    def set_scene(self, scene) -> None:
        """Preview another scene from now on (the worker keeps its device, shader cache and denoiser): pictures of
        the old scene are dropped and the next ``want`` renders the new one. It is sent only then: a brush stroke is a
        new scene, and most are painted over before the view is still."""
        self._want_key = None
        self._latest = None
        self._gen += 1
        self._since = self._gen
        self._next_scene = copy.copy(scene)
        self._post(("stop", self._gen))

    def stop(self) -> None:
        """The view moved or left Rendered: stop rendering (the last picture is kept for its camera)."""
        if self._want_key is not None:
            self._want_key = None
            self._gen += 1
            self._post(("stop", self._gen))

    def latest(self, camera) -> PreviewFrame | None:
        """The newest picture of ``camera``, or None while there is none for it yet."""
        f = self._latest
        return f if f is not None and f.gen > self._since and f.key == camera_key(camera) else None

    @property
    def alive(self) -> bool:
        """The worker still takes scenes and cameras."""
        p = self.__dict__.get("_proc")
        return p is not None and p.poll() is None and not self.status.startswith("no ")

    @property
    def busy(self) -> bool:
        """Still refining the camera it was asked for."""
        return self._want_key is not None and self.status in ("starting", "rendering", "raw")

    def close(self, wait: bool = False) -> None:
        """Stop the worker. Returns at once (the window calls this): the quit goes out after anything still
        queued and a reaper thread waits for the worker, killing it after CLOSE_WAIT_S. ``wait``: block until it
        is gone (tests, the worker's own callers)."""
        p = self.__dict__.pop("_proc", None)
        if p is None:
            return
        with self._out_cv:
            self._out.append(("quit",))
            self._out.append(None)  # the writer closes stdin after the quit
            self._out_cv.notify()
        t = threading.Thread(target=_reap, args=(p,), name="film-preview-reap", daemon=True)
        t.start()
        if wait:
            t.join()

    def __del__(self):
        try:
            self.close()
        except Exception:  # noqa: BLE001 - interpreter shutdown
            pass

    def _post(self, msg) -> None:
        if self.__dict__.get("_proc") is None:
            return
        with self._out_cv:
            self._out.append(msg)
            self._out_cv.notify()

    def _write(self, p) -> None:
        """The writer thread: sends queued messages in order; None closes the worker's stdin and ends it."""
        while True:
            with self._out_cv:
                while not self._out:
                    self._out_cv.wait()
                msg = self._out.pop(0)
            try:
                if msg is None:
                    p.stdin.close()
                    return
                with self._lock:
                    _send(p.stdin, msg, apart=msg[0] == "scene")
            except OSError:
                self.status = "no film preview: the worker stopped"
                return
            except Exception as e:  # noqa: BLE001 - a scene that can't be sent: say so, and let the worker go
                log.exception("film preview: a message could not be sent")
                self.status = f"no film preview: the scene could not be sent ({type(e).__name__}: {e})"
                with contextlib.suppress(OSError):
                    p.stdin.close()
                return

    def _read(self, out) -> None:
        rd = _Reader(out)
        try:
            while True:
                msg = rd.recv()
                if msg[0] == "status":
                    if len(msg) < 3 or msg[2] == self._gen:  # not an older camera's
                        self.status = msg[1]
                elif msg[0] == "timing":
                    self.timings.update(msg[1])
                elif msg[0] == "frame":
                    _, gen, spp, den, secs, rgb = msg
                    key = self._key_of.get(gen)
                    if key is not None:
                        self._latest = PreviewFrame(key, np.asarray(rgb, np.float32), spp, den, secs, gen)
        except (EOFError, OSError):
            if not self.status.startswith("no ") and self.status != "done":
                code = None
                p = self.__dict__.get("_proc")
                if p is not None:
                    try:
                        code = p.wait(timeout=5.0)
                    except subprocess.TimeoutExpired:
                        pass
                # the exit code tells a crash (Windows 0xC0000005 = 3221225477) from a clean stop
                self.status = "no film preview: the worker stopped" + (f" (exit code {code})" if code else "")


# -- the worker process ---------------------------------------------------------------------------------------------
def private_stdin():
    """The job pipe on a descriptor of its own, with nothing left on standard input. On Windows a library's start-up
    code asks what standard input is, and that waits for as long as a thread reads the pipe: loading scipy for the
    first glare never came back."""
    fin = os.fdopen(os.dup(0), "rb")
    nul = os.open(os.devnull, os.O_RDONLY)
    os.dup2(nul, 0)
    os.close(nul)
    if sys.platform == "win32":  # the C runtime tells Windows itself only in console programs, which the app isn't
        import ctypes
        import msvcrt

        k = ctypes.WinDLL("kernel32", use_last_error=True)
        k.SetStdHandle.argtypes = (ctypes.c_ulong, ctypes.c_void_p)
        k.SetStdHandle(0xFFFFFFF6, msvcrt.get_osfhandle(0))  # STD_INPUT_HANDLE
    return fin


def serve(fin=None, fout=None) -> int:
    """The worker's loop (``python -m orrunrender.slang.film_preview``): reads jobs on stdin, writes pictures."""
    if fin is None:
        fin = private_stdin()
    if fout is None:  # the picture pipe gets a private descriptor; anything else writing to stdout (native code
        sys.stdout.flush()  # too: the Vulkan loader, Slang warnings) goes to stderr
        fout = os.fdopen(os.dup(1), "wb")
        os.dup2(2, 1)
    sys.stdout = sys.stderr
    t_proc = time.perf_counter()
    rd = _Reader(fin)
    msg = rd.recv()
    if msg[0] != "scene":
        return 2
    _, scene, kw, max_spp, slice_s, denoise = msg
    state = {"gen": 0, "cam": None, "quit": False, "scene": scene, "scene_n": 0}
    cv = threading.Condition()

    def read_jobs() -> None:
        try:
            while True:
                m = rd.recv()
                with cv:
                    if m[0] == "want":
                        if m[3] != state["scene_n"]:  # its scene never came: never the one before it instead
                            raise EOFError(f"scene {m[3]} is missing")
                        state["gen"], state["cam"] = m[1], m[2]
                    elif m[0] == "stop":
                        state["gen"], state["cam"] = m[1], None
                    elif m[0] == "scene":  # another scene: the next want renders it
                        state["gen"], state["cam"], state["scene"] = m[1], None, m[2]
                        state["scene_n"] += 1
                    else:
                        state["quit"] = True
                    cv.notify_all()
                if state["quit"]:
                    return
        except Exception as e:  # noqa: BLE001 - the pipe closed, or a job that can't be read: nothing more comes
            if not isinstance(e, (EOFError, OSError)) or str(e):
                log.error("film preview: %s: %s", type(e).__name__, e)
            with cv:
                state["quit"] = True
                cv.notify_all()

    threading.Thread(target=read_jobs, name="film-preview-jobs", daemon=True).start()
    from .. import glare as lens_glare
    from .. import oidn
    from .film import FilmRenderer, RenderAborted
    from .renderer import make_device, shader_cache_dir

    api = os.environ.get("ORRUNRENDER_FILM_API", "vulkan")
    timing: dict[str, float] = {}

    def warm_oidn() -> None:  # its first filter starts the GPU device (CUDA: seconds); ctypes frees the GIL meanwhile
        t = time.perf_counter()
        z = np.zeros((16, 16, 3), np.float32)
        try:
            oidn.denoise(z, z, z, hdr=True, quality="balanced")
        except Exception:  # noqa: BLE001 - no denoiser: raw pictures, as before
            return
        timing["oidn_warm_s"] = time.perf_counter() - t

    # Warm up before the first still view asks: the device (with the shader cache, so a later start skips the
    # compiles), the film program, the denoiser guides' program and the denoiser itself, the latter in parallel
    t_ow = None
    if denoise and oidn.available():
        t_ow = threading.Thread(target=warm_oidn, name="film-preview-oidn", daemon=True)
        t_ow.start()
    try:
        cache = shader_cache_dir()
        if cache is not None:
            cache.mkdir(parents=True, exist_ok=True)
        dev = make_device(api, cache=cache)
    except Exception:  # noqa: BLE001 - no cache folder or device options: the renderer makes its own device
        dev = None

    def build(cam, src):
        sc = copy.copy(src)
        sc.camera = copy.copy(cam)
        # guides: the denoiser's albedo / normal come from the film samples themselves (no first-hit program)
        rr = FilmRenderer(sc, api, device=dev, guides=True, **kw) if dev is not None else \
            FilmRenderer(sc, api, guides=True, **kw)
        rr.slice_s = slice_s
        rr.abort = lambda: state["gen"] != job["gen"] or state["quit"]
        return rr

    job = {"gen": -1}
    scene_n = 0  # which scene ``r`` draws (state["scene_n"] counts the scenes sent)
    try:
        r = build(scene.camera, scene)
    except Exception as e:  # noqa: BLE001 - a scene film mode can't draw: no preview
        _send(fout, ("status", f"no film preview: {e}"))
        return 0
    timing.update({k: float(v) for k, v in r.timings.items()})
    t = time.perf_counter()
    try:
        r.render(1, seed=0, _image=False)  # the film pipeline is made at its first dispatch
    except RenderAborted:
        pass
    r.reset()
    timing["film_warm_s"] = time.perf_counter() - t
    if t_ow is not None:
        t_ow.join()
    timing["ready_s"] = time.perf_counter() - t_proc
    _send(fout, ("timing", dict(timing)))
    done_gen = -1
    try:
        while True:
            with cv:
                while not state["quit"] and (state["cam"] is None or state["gen"] == done_gen):
                    cv.wait()
                if state["quit"]:
                    return 0
                gen, cam, src, n_src = state["gen"], state["cam"], state["scene"], state["scene_n"]
            job["gen"] = gen
            if r is not None and ((r.width, r.height) != (int(cam.width), int(cam.height)) or n_src != scene_n):
                r.close()
                r = None
            if r is not None and not r.move_camera(copy.copy(cam)):
                r.close()
                r = None
            if r is None:
                scene_n = n_src
                try:
                    r = build(cam, src)
                except Exception as e:  # noqa: BLE001 - this scene can't be drawn: wait for the next one
                    _send(fout, ("status", f"no film preview: {e}"))
                    done_gen = gen
                    continue
            most, clean = getattr(src, "preview", None) or (0, True)  # the shot's own choice of samples and denoising
            clean = clean and denoise
            den_ok = clean and oidn.available()
            _send(fout, ("status", "rendering" if den_ok or not clean else "raw", gen))
            t0, n_done = time.perf_counter(), 0
            try:
                for n in steps_to(most or max_spp):
                    r.render(n - n_done, seed=0, _image=False)
                    n_done = n
                    rgb = r.denoised("srgb", quality="balanced" if n < 64 else "high") if den_ok else r.image("srgb")
                    if getattr(r.scene, "glare", None) is not None:  # the final's glare, on every picture
                        rgb = lens_glare.apply(rgb, r.scene.glare)
                    if state["gen"] != gen:
                        break
                    if "first_frame_s" not in timing:
                        timing["first_frame_s"] = time.perf_counter() - t_proc
                        _send(fout, ("timing", {"first_frame_s": timing["first_frame_s"]}))
                    _send(fout, ("frame", gen, n, den_ok, time.perf_counter() - t0, np.clip(rgb, -6.0e4, 6.0e4).astype(np.float16)))
            except RenderAborted:
                continue
            if state["gen"] == gen:
                done_gen = gen
                _send(fout, ("status", "done", gen))
    except OSError:
        return 0
    finally:
        if r is not None:
            r.close()


if __name__ == "__main__":
    sys.exit(serve())
