# SPDX-License-Identifier: GPL-3.0-or-later
"""Which GPU the Slang renderer and the sims' GPU kit (orrunfx.simkit) run on, one rule for both (moved here
from orrunrender.slang.backend, which re-exports it, so Orrastra never imports the isolated renderer): a hardware
Vulkan adapter, else Mesa lavapipe (Vulkan on the CPU, the
shipped software fallback: same shaders, same pictures, slower), else none (the app then keeps its software
viewport).

Lavapipe comes from the system's Vulkan drivers (Linux: mesa-vulkan-drivers) or from a lavapipe folder whose
ICD file is named by ``ORRUNFX_LAVAPIPE_ICD``: that file is *added* to the Vulkan loader's drivers
(VK_ADD_DRIVER_FILES) before the first Vulkan call, so hardware drivers stay first and lavapipe is only picked
when no hardware adapter is there. ``ORRUNFX_RENDERER=lavapipe`` forces lavapipe, ``=none`` turns the Slang
renderer off."""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass

MESA_VENDOR = 0x10005  # VK_VENDOR_ID_MESA: lavapipe / llvmpipe
CPU_NAMES = ("llvmpipe", "lavapipe", "swiftshader", "microsoft basic render")


@dataclass(frozen=True)
class Backend:
    kind: str  # "vulkan" (hardware), "lavapipe" (CPU) or "none"
    adapter: str = ""
    luid: tuple = ()
    reason: str = ""

    @property
    def usable(self) -> bool:
        return self.kind != "none"


def is_cpu_adapter(name: str, vendor_id: int) -> bool:
    return vendor_id == MESA_VENDOR or any(k in name.lower() for k in CPU_NAMES)


def add_lavapipe_driver(env=os.environ) -> bool:
    """Put the installed lavapipe's ICD file in front of the Vulkan loader (call before any Vulkan use)."""
    icd = env.get("ORRUNFX_LAVAPIPE_ICD", "")
    if not icd or not os.path.isfile(icd):
        return False
    for var in ("VK_ADD_DRIVER_FILES",):  # loader 1.3.234+: adds to the system drivers instead of replacing them
        old = env.get(var, "")
        if icd not in old.split(os.pathsep):
            env[var] = os.pathsep.join(p for p in (old, icd) if p)
    return True


ELEVATED = "running as administrator: Vulkan ignores the bundled lavapipe then (start Orrastra without admin rights)"


def is_elevated() -> bool:
    """Windows: is this process running with administrator rights? The Vulkan loader then ignores the driver
    variables (VK_ADD_DRIVER_FILES and the rest, a security rule), so the bundled lavapipe can't be found."""
    if sys.platform != "win32":
        return False
    import ctypes

    try:
        return bool(ctypes.windll.shell32.IsUserAnAdmin())
    except (AttributeError, OSError):
        return False


def dll_version(path: str) -> tuple:
    """Windows: a DLL's file version (major, minor, build, private), () when it has none."""
    if sys.platform != "win32":
        return ()
    import ctypes
    from ctypes import wintypes

    ver = ctypes.windll.version
    n = ver.GetFileVersionInfoSizeW(path, None)
    if not n:
        return ()
    buf = ctypes.create_string_buffer(n)
    if not ver.GetFileVersionInfoW(path, 0, n, buf):
        return ()
    p, ln = ctypes.c_void_p(), wintypes.UINT()
    if not ver.VerQueryValueW(buf, "\\", ctypes.byref(p), ctypes.byref(ln)) or not p.value:
        return ()
    ms, ls = ctypes.cast(p.value + 8, ctypes.POINTER(wintypes.DWORD * 2)).contents
    return (ms >> 16, ms & 0xFFFF, ls >> 16, ls & 0xFFFF)


def loaded_loader() -> str:
    """Windows: path and version of the vulkan-1.dll loaded in this process, for messages."""
    if sys.platform != "win32":
        return ""
    import ctypes

    try:
        k32 = ctypes.windll.kernel32
        k32.GetModuleHandleW.restype = ctypes.c_void_p  # a 64-bit handle (the default int would cut it)
        h = k32.GetModuleHandleW("vulkan-1.dll")
        if not h:
            return "none loaded"
        buf = ctypes.create_unicode_buffer(1024)
        k32.GetModuleFileNameW(ctypes.c_void_p(h), buf, 1024)
        return f"{buf.value} {'.'.join(map(str, dll_version(buf.value)))}"
    except (AttributeError, OSError) as e:
        return f"unknown ({e})"


def load_vulkan_loader(env=os.environ) -> str:
    """Windows: make sure a Vulkan loader is loaded before SlangPy looks for one. Windows' own (installed by every
    GPU driver) wins; with none, the bundled vulkan-loader component's copy (``ORRUNFX_VULKAN_LOADER``) is loaded
    by full path, and SlangPy's later load of "vulkan-1.dll" gets that module. Returns which one, or ""."""
    if sys.platform != "win32":
        return ""
    import ctypes

    try:
        ctypes.WinDLL("vulkan-1")
        return "system"
    except OSError:
        pass
    path = env.get("ORRUNFX_VULKAN_LOADER", "")
    if path and os.path.isfile(path):
        try:
            ctypes.WinDLL(path)
            return path
        except OSError:
            return ""
    return ""


def choose(adapters: list, force: str = "") -> Backend:
    """Pick from ``adapters`` ((name, vendor_id, luid) tuples): hardware first, then lavapipe."""
    if force == "none":
        return Backend("none", reason="turned off (ORRUNFX_RENDERER=none)")
    hw = [a for a in adapters if not is_cpu_adapter(a[0], a[1])]
    cpu = [a for a in adapters if is_cpu_adapter(a[0], a[1])]
    if force != "lavapipe" and hw:
        return Backend("vulkan", hw[0][0], tuple(hw[0][2]), "hardware Vulkan adapter")
    if cpu:
        why = "forced (ORRUNFX_RENDERER=lavapipe)" if force == "lavapipe" else "no hardware Vulkan adapter"
        return Backend("lavapipe", cpu[0][0], tuple(cpu[0][2]), why)
    return Backend("none", reason="no Vulkan adapter (and no lavapipe installed)")


_PICKED: Backend | None = None


def pick(env=os.environ) -> Backend:
    """The backend for this process (decided once): see the module docstring."""
    global _PICKED
    if _PICKED is not None:
        return _PICKED
    force = env.get("ORRUNFX_RENDERER", "").lower()
    if force == "none":
        _PICKED = choose([], "none")
        return _PICKED
    add_lavapipe_driver(env)
    loader = load_vulkan_loader(env)
    try:
        import slangpy as spy

        adapters = [(a.name, int(a.vendor_id), list(a.luid)) for a in spy.Device.enumerate_adapters(spy.DeviceType.vulkan)]
    except Exception as e:  # noqa: BLE001  (no Vulkan loader, no slangpy)
        _PICKED = Backend("none", reason=f"Vulkan unavailable: {type(e).__name__}: {e}")
        return _PICKED
    icd = env.get("ORRUNFX_LAVAPIPE_ICD", "")
    if not adapters and icd and os.path.isfile(icd):
        # a Vulkan loader older than 1.3.234 ignores VK_ADD_DRIVER_FILES (seen on the hosted Windows runner): name
        # lavapipe as the only driver instead. Only when the loader found no adapter at all, so a hardware
        # driver is never hidden.
        for var in ("VK_DRIVER_FILES", "VK_ICD_FILENAMES"):
            env[var] = icd
        try:
            adapters = [(a.name, int(a.vendor_id), list(a.luid))
                         for a in spy.Device.enumerate_adapters(spy.DeviceType.vulkan)]
        except Exception:  # noqa: BLE001
            pass
    _PICKED = choose(adapters, force)
    if not _PICKED.usable:
        _PICKED = Backend("none", reason=f"{_PICKED.reason}; lavapipe ICD {icd or 'not set'}"
                                         f"{'' if not icd or os.path.isfile(icd) else ' (missing)'}"
                                         f"{'; no Vulkan loader' if os.name == 'nt' and not loader else ''}"
                                         f"{'; ' + ELEVATED if icd and is_elevated() else ''}"
                                         f"{'; loader ' + loaded_loader() if os.name == 'nt' else ''}")
    return _PICKED
