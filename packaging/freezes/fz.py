"""Freeze finder: runs the real window (offscreen), does things, a second process samples stacks whenever the
window's event loop hasn't turned for FZ_THR s. python fz.py OUTDIR scenario [scenario...]"""
import os, sys, time, json, mmap, struct, subprocess, tempfile, traceback
os.name == "nt" or os.environ.setdefault("QT_QPA_PLATFORM", "offscreen"); os.environ.setdefault("ORRUNFX_NO_UPDATE_CHECK", "1")
os.environ.setdefault("ORRUNFX_STALL_S", "0")
here = os.path.dirname(os.path.abspath(__file__)); out = os.path.abspath(sys.argv[1]); os.makedirs(out, exist_ok=True)
SMALL = os.environ.get("FZ_SMALL") == "1"
mmf = os.path.join(out, f"beat-{os.getpid()}"); open(mmf, "wb").write(b"\0" * 512)
_f = open(mmf, "r+b"); M = mmap.mmap(_f.fileno(), 512)
def beat(): M[:8] = struct.pack("d", time.time())
def label(s): M[64:320] = s.encode()[:255].ljust(256, b"\0")
log = os.path.join(out, "stalls.jsonl"); res = open(os.path.join(out, "steps.jsonl"), "a", buffering=1)
beats = [time.time()]
if sys.platform == "linux":  # Ubuntu lets a process look only at its own children: mon.py is ours, and looks at us
    import ctypes
    ctypes.CDLL(None).prctl(0x59616D61, ctypes.c_ulong(-1 & 0xFFFFFFFFFFFFFFFF), 0, 0, 0)  # PR_SET_PTRACER, any
def main():
    label("startup"); beat()
    mon = subprocess.Popen([sys.executable, os.path.join(here, "mon.py"), str(os.getpid()), mmf, log])
    from PySide6.QtCore import QTimer, Qt
    from PySide6.QtWidgets import QApplication
    app = QApplication([]); app.setApplicationName("Orrastra")
    if SMALL: small()
    from orrunfx.app.main_window import MainWindow
    from orrunfx.app.__main__ import preload_native_libraries
    preload_native_libraries()
    t0 = time.time(); w = MainWindow(); print("window built", round(time.time() - t0, 2), flush=True)
    w.start_autosave(tempfile.mkdtemp()); w.resize(1600, 900); w.show()
    w.worker.failed.connect(lambda s: print("FAILED", s[:300], flush=True))
    hb = QTimer(); hb.setInterval(10); hb.setTimerType(Qt.PreciseTimer)
    def hbeat(): beats.append(time.time()); beat()
    hb.timeout.connect(hbeat); hb.start()
    import scen
    S = scen.Ctx(w, app)
    names = sys.argv[2:]
    def script():
        yield from S.quiet(120)
        for first in ("first: ", "") if os.environ.get("FZ_TWICE") == "1" else ("",):  # (gate.py leaves the first round out)
            for n in names:
                yield from S.fresh()
                for lab, act, wait in getattr(scen, "s_" + n)(S):
                    yield ("step", f"{first}{n}: {lab}", act, wait)
    gen = script(); st = {"step": None}
    def tick():
        try:
            cur = st["step"]
            if cur is not None:
                lab, wait, t0, n0 = cur
                el = time.time() - t0
                done = S.idle() if wait is None else (wait() if callable(wait) else el >= wait)
                if not (done and el > .4 or el > S.limit): return
                b = beats[n0:] + [time.time()]; gaps = [y - x for x, y in zip(b, b[1:])]
                res.write(json.dumps({"label": lab, "took": round(el, 2), "worst": round(max(gaps, default=0), 3),
                    "over100": sum(g > .1 for g in gaps), "frozen": round(sum(g for g in gaps if g > .1), 2), "timeout": not done}) + "\n")
                print(lab, "took", round(el, 1), "worst", round(max(gaps, default=0), 2), "frozen", round(sum(g for g in gaps if g > .1), 1), "" if done else "TIMEOUT", flush=True)
                st["step"] = None
            x = next(gen, "end")
            if x == "end": raise StopIteration
            if isinstance(x, tuple) and x[0] == "step":
                _, lab, act, wait = x
                label(lab); n0 = len(beats); beats.append(time.time()); beat()
                st["step"] = (lab, wait, time.time(), n0)
                try: act()
                except Exception: print("ACT ERROR", lab, traceback.format_exc()[-700:], flush=True)
        except StopIteration:
            tm.stop(); M[:8] = struct.pack("d", -1.0); print("DONE", flush=True)
            mon.wait(30); os._exit(0)
        except Exception:
            traceback.print_exc(); M[:8] = struct.pack("d", -1.0); os._exit(1)
    tm = QTimer(); tm.setInterval(30); tm.timeout.connect(tick); tm.start()
    jan = QTimer(); jan.setInterval(400)
    def janitor():
        m = app.activeModalWidget() or app.activePopupWidget()
        if m is not None:
            print("  closing", type(m).__name__, getattr(m, "windowTitle", lambda: "")(), flush=True); m.close()
    jan.timeout.connect(janitor); jan.start()
    app.exec()
def small():
    """Software drawing: the view is drawn at a sixth of its size, so what is left is the app's own work."""
    from orrunfx.app.vk import surface as SF
    def show(self):
        w, h = self.device_size(); w, h = max(16, w // 6), max(16, h // 6); t0 = time.perf_counter()
        shows = self.picture_of(); dev = self.device; self.present_mode = "readback"
        enc = dev.create_command_encoder(); tex = self.encode_frame(enc, w, h)
        dev.submit_command_buffer(enc.finish()); dev.wait()
        self._readback_img = SF.image_from_rgba(tex.to_numpy().reshape(h, w, 4)); self._own_paint = True
        SF.QWidget.update(self); self._drawing = shows; self.frame_ms = (time.perf_counter() - t0) * 1e3; self.frame_done(self.frame_ms)
    SF.VkSurfaceWidget._show_frame = show
main()
