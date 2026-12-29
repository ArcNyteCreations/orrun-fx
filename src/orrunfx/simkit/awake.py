# SPDX-License-Identifier: GPL-3.0-or-later
"""Keeps an NVIDIA card at its working clock while simulations run.

A solver gives the card thousands of tiny jobs with waits between them. The driver takes that for a card with next to nothing to do and
lets it doze: an RTX 4080 simulated a dressed person at 480 of its 3,105 MHz, 3.5 s a frame, and 0.7 s once it was awake (2026-12-29,
experimental/unified-solver/card_clock.py). What wakes it is a little steady CUDA work beside the simulation. The driver brings CUDA
along: nothing is installed, and without it, or on another maker's card, nothing happens here.

vkreplay says when a job goes to the card (``begun``) and when it is done (``over``). After half a second of steady work a thread clears a
small piece of the card's memory a hundred times a second; it rests a second after the last job and gives everything back ten seconds later.
``ORRUNFX_CARD_AWAKE=0`` turns it off."""

from __future__ import annotations

import ctypes
import os
import sys
import threading
import time

STEADY = 0.5  # s of work without a longer gap than this before the card is woken: a brush stroke is over sooner
REST, LEAVE = 1.0, 10.0  # s after the last job: the work beside stops; everything is given back
LOST = 60.0  # s after which a job nobody waited for counts as done
BUSY, GAP = 0.001, 0.009  # s of work, then of nothing
SIZE = 64 << 20  # bytes cleared at a time

_since = _last = 0.0  # when this stretch of work began, and when a job last began or ended
_jobs = 0  # on the card now
_beside: threading.Thread | None = None
_off = os.environ.get("ORRUNFX_CARD_AWAKE", "1") == "0"
_lock = threading.Lock()


def begun(card: tuple[str, bytes]) -> None:
    """The card with this name and Vulkan device UUID is given a job now."""
    _seen(card, 1)


def over(card: tuple[str, bytes]) -> None:
    """One of its jobs is done (or lost)."""
    _seen(card, -1)


def _seen(card: tuple[str, bytes], more: int) -> None:
    global _since, _last, _jobs, _beside
    if _off:
        return
    with _lock:
        now = time.monotonic()
        if _idle(now) > STEADY:
            _since = now
        _last, _jobs = now, max(_jobs + more, 0)
        if _beside is None and now - _since > STEADY:
            _beside = threading.Thread(target=_run, args=(card,), name="card-awake", daemon=True)
            _beside.start()


def _idle(now: float) -> float:
    """How long the card has had nothing to do."""
    return 0.0 if _jobs and now - _last < LOST else now - _last


def _run(which: tuple[str, bytes]) -> None:
    global _beside, _off
    try:
        card = Card(*which)
    except (OSError, AttributeError):  # no NVIDIA driver, no memory left, a driver without these calls: the card dozes as before
        _off, _beside = True, None
        return
    try:
        while (idle := _idle(time.monotonic())) < LEAVE:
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
    """A CUDA context on that card, with a piece of memory to clear."""

    def __init__(self, adapter: str, uuid: bytes):
        if "nvidia" not in adapter.lower():
            raise OSError(f"{adapter} is no NVIDIA card")
        self.api = ctypes.WinDLL("nvcuda.dll") if sys.platform == "win32" else ctypes.CDLL("libcuda.so.1")
        self.ctx, self.at = ctypes.c_void_p(), ctypes.c_uint64()
        self._do("cuInit", 0)
        blocking = 4  # CU_CTX_SCHED_BLOCKING_SYNC: waits without keeping a processor core busy
        self._do("cuCtxCreate_v2", ctypes.byref(self.ctx), blocking, self._find(uuid))
        try:
            self._do("cuMemAlloc_v2", ctypes.byref(self.at), ctypes.c_size_t(SIZE))
        except OSError:
            self.close()
            raise

    def _do(self, call: str, *args) -> None:
        if got := getattr(self.api, call)(*args):
            raise OSError(f"{call}: CUDA error {got}")

    def _find(self, uuid: bytes) -> ctypes.c_int:
        """CUDA's number for the card: names don't do, a PC can hold two of a kind."""
        count, dev, its = ctypes.c_int(), ctypes.c_int(), (ctypes.c_uint8 * 16)()
        self._do("cuDeviceGetCount", ctypes.byref(count))
        for i in range(count.value):
            self._do("cuDeviceGet", ctypes.byref(dev), i)
            self._do("cuDeviceGetUuid", its, dev)
            if bytes(its) == uuid:
                return dev
        raise OSError("CUDA doesn't know this card")

    def work(self) -> None:
        self._do("cuMemsetD8_v2", self.at, ctypes.c_ubyte(0), ctypes.c_size_t(SIZE))
        self._do("cuCtxSynchronize")

    def close(self) -> None:
        self.api.cuCtxDestroy_v2(self.ctx)  # with its memory
