# SPDX-License-Identifier: GPL-3.0-or-later
"""orrunfx-judge: a hands-on AI judge's driver for the real app, on any OS and on the real GPU.

Each judge gets a seat N: its own app process, its own preferences, live link file, log and pictures under
``<root>/dN`` (``ORRUNFX_JUDGE_DIR``, default ``<temp>/orrunfx-judges``), so several judges work side by side on one
PC. The app starts with ``--agent-input``, so the judge's clicks and keys enter through Qt's own input path
(app/ui_input.py) without moving the PC's real cursor or needing the window in front.

    orrunfx-judge 3 start [--scene F] [--shading matcap:Clay] [--size 1920x1080]
    orrunfx-judge 3 dump                    the visible UI as text, each widget with its @x,y click point
    orrunfx-judge 3 shot NAME [--width 1024]   a picture of the whole window (menus and popups drawn in)
    orrunfx-judge 3 click X Y | dclick X Y | rclick X Y | hover X Y | drag X1 Y1 X2 Y2 [left|right|middle]
    orrunfx-judge 3 key ctrl+k | type some text | scroll X Y up|down [N] | resize W H | wait S
    orrunfx-judge 3 call TOOL '{"json": "args"}'   any agent tool (scene, nodes, rigs, edit, render...) on the app
    orrunfx-judge 3 tools | status | stats | stop

Every command prints one short line or the JSON result, so a judge reads it cheaply.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

START_TIMEOUT = 180.0
MOUSE = {"click": ("left", False), "dclick": ("left", True), "rclick": ("right", False), "mclick": ("middle", False)}


def root() -> Path:
    return Path(os.environ.get("ORRUNFX_JUDGE_DIR") or Path(tempfile.gettempdir()) / "orrunfx-judges")


def seat(n: int) -> Path:
    d = root() / f"d{int(n)}"
    (d / "shots").mkdir(parents=True, exist_ok=True)
    return d


def _client(d: Path):
    from ..mcp.live import find_live

    c = find_live(d / "live.json")
    if c is None:
        raise SystemExit(f"seat {d.name}: the app is not running (orrunfx-judge {d.name[1:]} start)")
    return c


def call(d: Path, name: str, args: dict | None = None):
    from ..mcp.live import LiveClient  # noqa: F401 - the error type lives with it

    c = _client(d)
    try:
        return c.call(name, args or {})
    except Exception as e:  # noqa: BLE001 - a judge reads the reason and carries on
        raise SystemExit(f"{name} refused: {e}") from None


def _alive(pid: int) -> bool:
    try:
        import psutil

        return psutil.pid_exists(pid) and psutil.Process(pid).status() != psutil.STATUS_ZOMBIE
    except ImportError:
        return True


def start(n: int, scene: str | None, shading: str, size: str, fresh: bool) -> str:
    d = seat(n)
    if (d / "app.pid").exists():
        pid = int((d / "app.pid").read_text() or 0)
        if pid and _alive(pid) and (d / "live.json").exists():
            return f"seat {n} already running (pid {pid})"
    for f in ("live.json", "app.pid"):
        (d / f).unlink(missing_ok=True)
    prefs = d / "prefs.json"
    if fresh:
        for f in (prefs, d / "qsettings.ini"):
            f.unlink(missing_ok=True)
    env = dict(os.environ)
    env.update({"ORRUNFX_LIVE_FILE": str(d / "live.json"), "ORRUNFX_PREFS": str(prefs),
                "ORRUNFX_LOG_DIR": str(d / "logs"), "PYTHONUNBUFFERED": "1",
                "ORRUNFX_QSETTINGS": str(d / "qsettings.ini")})  # layouts never leak into the owner's own app
    if not prefs.exists():  # a fresh first run, its autosave kept apart from the owner's and other seats'
        from ..app.prefs import MARK

        prefs.write_text(json.dumps({MARK: 1, "version": 1, "values": {
            "paths.autosave": str(d / "autosave"), "paths.logs": str(d / "logs")}}), encoding="utf-8")
    cmd = [sys.executable, "-m", "orrunfx.app", "--agent-input"]
    if shading:
        cmd += ["--shading", shading]
    if scene:
        cmd.append(scene)
    log = open(d / "app.log", "w", encoding="utf-8")  # noqa: SIM115 - the child keeps it
    flags = subprocess.CREATE_NEW_PROCESS_GROUP if sys.platform == "win32" else 0
    p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, creationflags=flags,
                         start_new_session=sys.platform != "win32")
    (d / "app.pid").write_text(str(p.pid))
    t0 = time.monotonic()
    while time.monotonic() - t0 < START_TIMEOUT:
        if p.poll() is not None:
            raise SystemExit(f"the app exited during start (code {p.returncode}); log: {d / 'app.log'}")
        if (d / "live.json").exists():
            try:
                info = _client(d).info(timeout=2.0)
                if "ui_click" in info.get("tools", []):
                    break
            except Exception:  # noqa: BLE001 - not answering yet
                pass
        time.sleep(0.5)
    else:
        raise SystemExit(f"the app did not answer in {START_TIMEOUT:.0f} s; log: {d / 'app.log'}")
    secs = time.monotonic() - t0
    if size:
        w, h = (int(v) for v in size.lower().split("x"))
        call(d, "ui_resize", {"width": w, "height": h})
    time.sleep(2.0)  # let the first frames and the start screen settle
    pic = call(d, "ui_shot", {"path": str(d / "shots" / f"{time.strftime('%H%M%S')}-start.png")})
    return f"started seat {n} in {secs:.1f} s (pid {p.pid}); picture: {pic['image']}"


def stop(n: int) -> str:
    d = seat(n)
    pid = int((d / "app.pid").read_text() or 0) if (d / "app.pid").exists() else 0
    if pid and _alive(pid):
        try:
            import psutil

            proc = psutil.Process(pid)
            for c in proc.children(recursive=True):
                c.terminate()
            proc.terminate()
            proc.wait(10)
        except Exception:  # noqa: BLE001 - already gone
            pass
    for f in ("live.json", "app.pid"):
        (d / f).unlink(missing_ok=True)
    for f in (d / "autosave").glob("session-*.json") if (d / "autosave").exists() else []:
        f.unlink(missing_ok=True)  # a harness stop is not a crash: no recovery offer next start
    return f"stopped seat {n}"


def stats(n: int) -> dict:
    """The app's memory and the GPU's, for the speed and size audit."""
    d = seat(n)
    out: dict = {}
    pid = int((d / "app.pid").read_text() or 0) if (d / "app.pid").exists() else 0
    pids = {pid}
    try:
        import psutil

        p = psutil.Process(pid)
        tree = [p, *p.children(recursive=True)]  # a venv's python.exe on Windows is a launcher: the app is its child
        pids = {q.pid for q in tree}
        out["app_rss_mb"] = round(sum(q.memory_info().rss for q in tree) / 2**20, 1)
        out["app_cpu_percent"] = round(sum(q.cpu_percent(interval=0.25) for q in tree), 1)
    except Exception:  # noqa: BLE001
        out["app_rss_mb"] = None
    try:
        q = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total,power.draw",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10)
        u, used, total, power = (v.strip() for v in q.stdout.strip().splitlines()[0].split(","))
        out.update(gpu_util=float(u), gpu_mem_used_mb=float(used), gpu_mem_total_mb=float(total),
                   gpu_power_w=float(power))
        q = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=10)
        for line in q.stdout.splitlines():
            a, mem = (v.strip() for v in line.split(","))
            if a.isdigit() and int(a) in pids:
                out["app_gpu_mem_mb"] = float(mem)
    except Exception:  # noqa: BLE001 - no NVIDIA GPU: memory numbers only
        pass
    return out


def main(argv: list[str] | None = None) -> None:
    for stream in (sys.stdout, sys.stderr):  # the UI's text has symbols a Windows console code page lacks
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help") or not argv[0].isdigit() or len(argv) < 2:
        print(__doc__)
        raise SystemExit(0 if argv and argv[0] in ("-h", "--help") else 2)
    n, cmd, rest = int(argv[0]), argv[1], argv[2:]
    d = seat(n)
    stamp = time.strftime("%H%M%S")
    if cmd == "start":
        p = argparse.ArgumentParser(prog="orrunfx-judge N start")
        p.add_argument("--scene")
        p.add_argument("--shading", default=os.environ.get("JUDGE_SHADING", "matcap:Clay"))
        p.add_argument("--size", default="1920x1080")
        p.add_argument("--fresh", action="store_true", help="forget this seat's preferences first")
        a = p.parse_args(rest)
        print(start(n, a.scene, a.shading, a.size, a.fresh))
    elif cmd == "stop":
        print(stop(n))
    elif cmd == "status":
        try:
            print(json.dumps(_client(d).info(timeout=3.0)))
        except SystemExit as e:
            print(e)
    elif cmd == "tools":
        print(" ".join(_client(d).info(timeout=3.0).get("tools", [])) + " + every agent command (orrunfx-skill print)")
    elif cmd == "dump":
        r = call(d, "dump_ui", {"at": True, "max_lines": int(rest[0]) if rest else 400})
        print(r.get("text", r))
    elif cmd in ("shot", "shot1k"):
        name = rest[0] if rest else "shot"
        width = 1024 if cmd == "shot1k" else None
        if "--width" in rest:
            width = int(rest[rest.index("--width") + 1])
        r = call(d, "ui_shot", {"path": str(d / "shots" / f"{stamp}-{name}.png"), "width": width})
        print(r["image"] + (f"  (scale {r['scale']:.3f})" if r.get("scale", 1) != 1 else ""))
    elif cmd in MOUSE:
        button, double = MOUSE[cmd]
        mods = rest[2] if len(rest) > 2 else ""
        print(json.dumps(call(d, "ui_click", {"x": float(rest[0]), "y": float(rest[1]), "button": button,
                                               "double": double, "modifiers": mods})))
    elif cmd in ("move", "hover"):
        print(json.dumps(call(d, "ui_hover", {"x": float(rest[0]), "y": float(rest[1]),
                                               "wait": float(rest[2]) if len(rest) > 2 else 1.2})))
    elif cmd == "drag":
        button = rest[4] if len(rest) > 4 else "left"
        print(json.dumps(call(d, "ui_drag", {"x1": float(rest[0]), "y1": float(rest[1]), "x2": float(rest[2]),
                                              "y2": float(rest[3]), "button": button})))
    elif cmd == "key":
        print(json.dumps(call(d, "ui_key", {"keys": " ".join(rest)})))
    elif cmd == "type":
        print(json.dumps(call(d, "ui_type", {"text": " ".join(rest)})))
    elif cmd == "scroll":
        print(json.dumps(call(d, "ui_scroll", {"x": float(rest[0]), "y": float(rest[1]),
                                                "direction": rest[2] if len(rest) > 2 else "down",
                                                "clicks": int(rest[3]) if len(rest) > 3 else 3})))
    elif cmd == "resize":
        print(json.dumps(call(d, "ui_resize", {"width": int(rest[0]), "height": int(rest[1])})))
    elif cmd == "wait":
        time.sleep(max(0.0, min(float(rest[0]) if rest else 1.0, 600.0)))
        print("ok")
    elif cmd == "call":
        if not rest:
            raise SystemExit("call TOOL [JSON args]")
        args = json.loads(" ".join(rest[1:])) if len(rest) > 1 else {}
        t0 = time.perf_counter()
        r = call(d, rest[0], args)
        out = json.dumps(r, default=str)
        print(out if len(out) < 6000 else out[:6000] + f"... ({len(out)} characters)")
        print(f"[{time.perf_counter() - t0:.2f} s]")
    elif cmd == "stats":
        print(json.dumps(stats(n)))
    else:
        raise SystemExit(f"unknown command {cmd!r}; see orrunfx-judge --help")


if __name__ == "__main__":
    main()
