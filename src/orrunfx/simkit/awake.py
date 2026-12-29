# SPDX-License-Identifier: GPL-3.0-or-later
"""Keeps an NVIDIA card at its working clock while simulations run.

A solver gives the card thousands of tiny jobs with waits between them. The driver takes that for a card with next to nothing to do and
lets it doze: an RTX 4080 simulated a dressed person at 480 of its 3,105 MHz, 3.5 s a frame, and 0.7 s once it was awake (2026-12-29,
experimental/unified-solver/card_clock.py). What wakes it is a little steady CUDA work beside the simulation. The driver brings CUDA
along: nothing is installed, and without it, or on another maker's card, nothing happens here.

``working()`` is called with every submit (vkreplay). After half a second of steady work a thread clears a small piece of the card's
memory a hundred times a second; it rests a second after the last submit and gives everything back ten seconds later.
``ORRUNFX_CARD_AWAKE=0`` turns it off."""

from __future__ import annotations

import ctypes
import os
import sys
import threading
import time

STEADY = 0.5  # s of work without a longer gap than this before the card is woken: a brush stroke is over sooner
REST, LEAVE = 1.0, 10.0  # s after the last submit: the work beside stops; everything is given back
BUSY, GAP = 0.001, 0.009  # s of work, then of nothing
SIZE = 64 << 20  # bytes cleared at a time

_since = _last = 0.0
_beside: threading.Thread | None = None
_off = os.environ.get("ORRUNFX_CARD_AWAKE", "1") == "0"
_lock = threading.Lock()


def working(adapter: str) -> None:
    """The card named ``adapter`` is given simulation work now."""
    global _since, _last, _beside
    if _off:
        return
    now = time.monotonic()
    if now - _last > STEADY:
        _since = now
    _last = now
    if _beside is None and now - _since > STEADY:
        with _lock:
            if _beside is None:
                _beside = threading.Thread(target=_run, args=(adapter,), name="card-awake", daemon=True)
                _beside.start()


def _run(adapter: str) -> None:
    global _beside, _off
    try:
        card = Card(adapter)
    except (OSError, AttributeError):  # no NVIDIA driver, no memory left, a driver without these calls: the card dozes as before
        _off, _beside = True, None
        return
    try:
        while (idle := time.monotonic() - _last) < LEAVE:
            if idle < REST:
                end = time.monotonic() + BUSY
                while time.monotonic() < end:
                    card.work()
                time.sleep(GAP)
            else:
                time.sleep(0.05)
    except OSError:
        _off = True
    finally:
        card.close()
        _beside = None


class Card:
    """A CUDA context on the card of that name, with a piece of memory to clear."""

    def __init__(self, adapter: str):
        if "nvidia" not in adapter.lower():
            raise OSError(f"{adapter} is no NVIDIA card")
        self.api = ctypes.WinDLL("nvcuda.dll") if sys.platform == "win32" else ctypes.CDLL("libcuda.so.1")
        self.ctx, self.at = ctypes.c_void_p(), ctypes.c_uint64()
        self._do("cuInit", 0)
        blocking = 4  # CU_CTX_SCHED_BLOCKING_SYNC: waits without keeping a processor core busy
        self._do("cuCtxCreate_v2", ctypes.byref(self.ctx), blocking, self._named(adapter))
        try:
            self._do("cuMemAlloc_v2", ctypes.byref(self.at), ctypes.c_size_t(SIZE))
        except OSError:
            self.close()
            raise

    def _do(self, call: str, *args) -> None:
        if got := getattr(self.api, call)(*args):
            raise OSError(f"{call}: CUDA error {got}")

    def _named(self, adapter: str) -> ctypes.c_int:
        count, dev, name = ctypes.c_int(), ctypes.c_int(), ctypes.create_string_buffer(256)
        self._do("cuDeviceGetCount", ctypes.byref(count))
        for i in range(count.value):
            self._do("cuDeviceGet", ctypes.byref(dev), i)
            self._do("cuDeviceGetName", name, len(name), dev)
            if name.value.decode(errors="replace").lower() in adapter.lower():
                return dev
        raise OSError(f"CUDA knows no {adapter}")

    def work(self) -> None:
        self._do("cuMemsetD8_v2", self.at, ctypes.c_ubyte(0), ctypes.c_size_t(SIZE))
        self._do("cuCtxSynchronize")

    def close(self) -> None:
        self.api.cuCtxDestroy_v2(self.ctx)  # with its memory
