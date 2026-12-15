# SPDX-License-Identifier: GPL-3.0-or-later
"""Software OpenGL for machines without OpenGL 3.3 (owner's call, 2026-12-14: one viewport everywhere).

The viewport draws every field from its brick store with OpenGL 3.3 core shaders (gl_field). A PC whose graphics
driver offers less (Remote Desktop, a VM, Windows' Basic Display Adapter, very old drivers) gets Mesa's software
renderer instead of a second, CPU-only viewport: the component ``mesa-llvmpipe`` (Mesa's llvmpipe for Windows,
MIT, inside the installer; components.toml). Qt's own ``opengl32sw.dll`` is not used: it is Mesa 11.2 and gives
only OpenGL 3.0 on Windows.

How it is switched on, before Qt or PyOpenGL load any OpenGL: a child process (``--glprobe``) makes a 3.3 core
context with the system driver and reports its version, so a broken driver can only crash the child. When it fails
or reports less than 3.3, the app loads the component's ``opengl32.dll`` by full path and points Qt at that same
file (``QT_OPENGL_DLL``). Windows hands the already-loaded module to PyOpenGL's later ``LoadLibrary("opengl32")``,
so Qt's context and PyOpenGL's calls both go to Mesa, never half to the system driver. A machine that once passed
the probe skips it on later starts (the file ``gl-ok`` in the app's folder; Remote Desktop sessions always probe,
and the file is removed when the probe fails or the GPU viewport cannot start, so a driver that breaks is probed
again). ``ORRUNFX_GL=software`` forces it (tests, support); ``ORRUNFX_GL=hardware`` skips it.

Linux and macOS are left alone: Mesa (with llvmpipe) is the system OpenGL on Linux, and macOS has 4.1.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

MIN_VERSION = (3, 3)
MESA_VERSION = "26.3.1"  # the mesa-llvmpipe component (components.toml pins it)
PROBE_TIMEOUT = 20.0  # seconds; a driver that hangs counts as no OpenGL 3.3


def folder() -> Path:
    base = os.environ.get("LOCALAPPDATA") or str(Path.home() / ".local" / "share")
    return Path(base) / "OrrunFX" / "softgl"


def mesa_dll() -> Path | None:
    """The mesa-llvmpipe component's ``opengl32.dll`` (``components.activate()`` sets ORRUNFX_MESA_GL); None when
    it is not installed."""
    d = os.environ.get("ORRUNFX_MESA_GL")
    p = Path(d) / "opengl32.dll" if d else None
    return p if p is not None and p.is_file() and (p.parent / "libgallium_wgl.dll").is_file() else None


def probe_command() -> list[str]:
    return [sys.executable, *(["--glprobe"] if getattr(sys, "frozen", False) else ["-m", "orrunfx.app", "--glprobe"])]


def probe() -> tuple[int, int] | None:
    """The OpenGL core version the system driver gives (a child process), or None when it gives none."""
    try:
        r = subprocess.run(probe_command(), capture_output=True, text=True, timeout=PROBE_TIMEOUT,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except (OSError, subprocess.TimeoutExpired):
        return None
    for line in r.stdout.splitlines():
        if line.startswith("gl "):
            try:
                major, minor = (int(x) for x in line[3:].split("."))
                return major, minor
            except ValueError:
                return None
    return None


def probe_main() -> int:
    """``--glprobe``: print ``gl MAJOR.MINOR`` of a 3.3 core context made with the system driver (offscreen)."""
    from PySide6.QtGui import QGuiApplication, QOffscreenSurface, QOpenGLContext, QSurfaceFormat

    app = QGuiApplication.instance() or QGuiApplication(sys.argv[:1])  # noqa: F841 - Qt needs it alive
    fmt = QSurfaceFormat()
    fmt.setVersion(*MIN_VERSION)
    fmt.setProfile(QSurfaceFormat.OpenGLContextProfile.CoreProfile)
    ctx = QOpenGLContext()
    ctx.setFormat(fmt)
    if not ctx.create():
        print("gl 0.0")
        return 0
    surf = QOffscreenSurface()
    surf.setFormat(ctx.format())
    surf.create()
    if not ctx.makeCurrent(surf):
        print("gl 0.0")
        return 0
    v = ctx.format().version()
    ctx.doneCurrent()
    print(f"gl {v[0]}.{v[1]}")
    return 0


def use_software(dll: Path) -> bool:
    """Load Mesa as this process's ``opengl32.dll`` (Windows only). True when it is loaded."""
    import ctypes

    try:
        os.add_dll_directory(str(dll.parent))  # ty: ignore[missing-attribute]  # its libgallium_wgl.dll
        ctypes.WinDLL(str(dll))  # ty: ignore[missing-attribute]
    except (OSError, AttributeError):
        return False
    os.environ["ORRUNFX_SOFTWARE_GL"] = "1"
    # Qt loads the DLL named here (LoadLibrary of this very path: the module loaded above) and, as it isn't
    # "opengl32.dll", takes pixel formats and buffer swaps from it too instead of gdi32 (which would go to
    # System32's opengl32). PyOpenGL's bare "opengl32" resolves to the loaded module of that name: the same Mesa
    os.environ["QT_OPENGL_DLL"] = str(dll)
    os.environ.setdefault("QT_OPENGL", "desktop")
    os.environ.setdefault("GALLIUM_DRIVER", "llvmpipe")  # not Mesa's D3D12 driver, which needs a GPU
    os.environ.setdefault("LP_NUM_THREADS", str(max(1, (os.cpu_count() or 2) - 1)))  # llvmpipe's threads
    return True


def choose() -> str:
    """Pick the OpenGL this process uses; call before Qt or PyOpenGL touch OpenGL. Returns "hardware",
    "software" or "system" (not Windows, or no software OpenGL to fall back on)."""
    want = os.environ.get("ORRUNFX_GL", "").lower()
    if sys.platform != "win32" or want == "hardware":
        return "system"
    dll = mesa_dll()
    if dll is None:
        return "system"
    ok = folder() / "gl-ok"
    if want != "software":
        remote = os.environ.get("SESSIONNAME", "").upper().startswith("RDP")  # Remote Desktop: its own driver
        if ok.is_file() and not remote:
            return "hardware"
        v = probe()
        if v is not None and v >= MIN_VERSION:
            try:
                ok.parent.mkdir(parents=True, exist_ok=True)
                ok.write_text(f"{v[0]}.{v[1]}\n")
            except OSError:
                pass
            return "hardware"
        forget()
    return "software" if use_software(dll) else "system"


def forget() -> None:
    """Probe again at the next start (the GPU viewport could not start, or the driver failed the probe)."""
    try:
        (folder() / "gl-ok").unlink(missing_ok=True)
    except OSError:
        pass


def active() -> bool:
    """True when this process draws with Mesa's software OpenGL."""
    return os.environ.get("ORRUNFX_SOFTWARE_GL") == "1"
