# SPDX-License-Identifier: GPL-3.0-or-later
"""Keeps the graphics card at its working clocks while a sim runs.

A sim is many short steps that wait for each other. NVIDIA's driver reads that as light load and drops the card to idle
clocks in the middle of the run, which made the same frame take 1.0 s instead of 0.16 s (docs/plans/flesh-sim.md). A tiny
CUDA task every few milliseconds holds the clocks up; it changes no driver setting and stops with the sim."""

from __future__ import annotations

import threading
from contextlib import contextmanager

import warp as wp

EVERY = 0.004  # [s]
_lock, _users, _stop = threading.Lock(), 0, None


@wp.kernel
def _tick(a: wp.array(dtype=float)):
    i = wp.tid()
    x = a[i]
    for _ in range(200):
        x = wp.sin(x) + 1.0
    a[i] = x


def _run(stop: threading.Event, device: str) -> None:
    try:
        a = wp.zeros(4096, dtype=float, device=device)
        while not stop.wait(EVERY):
            wp.launch(_tick, 4096, [a], device=device)
            wp.synchronize_device(device)
    except Exception:  # noqa: BLE001 - only a helper: the sim goes on without it
        return


@contextmanager
def awake(on: bool = True):
    """The card stays at working clocks inside this block (nothing happens without an NVIDIA card)."""
    global _users, _stop
    if not on or not wp.is_cuda_available():
        yield
        return
    with _lock:
        _users += 1
        if _users == 1:
            _stop = threading.Event()
            threading.Thread(target=_run, args=(_stop, "cuda:0"), name="gpu-awake", daemon=True).start()
    try:
        yield
    finally:
        with _lock:
            _users -= 1
            if _users == 0:
                _stop.set()
