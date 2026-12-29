# SPDX-License-Identifier: GPL-3.0-or-later
"""A whole-object change shown at once: the paint at 8 texels a tile, while the fine one cooks (painter-instant.md).

``picture`` cooks a stack at ``R`` texels on the very tiles the fine samples have, when the fine cook would take the whole
object. It is for the view alone: the Paint Surface node gives it only inside ``asking``, and its value is never kept as the
node's. A fine cook inside ``giving_way`` lets such a cook run between two of its steps (``breathe``); it goes on when the
newer stack is its own but for brush strokes, which are patched in afterwards, and else stops with ``Superseded``."""

from __future__ import annotations

import sys
import threading
import time
from collections.abc import Callable
from contextlib import contextmanager
from contextvars import ContextVar

R = 8  # texels a tile side of the quick picture
WORTH = 1 << 19  # samples: a smaller object's fine cook is as quick


class Superseded(BaseException):
    """A newer change needs another cook than the one running. (Not an Exception: it is no node's error.)"""


class NotNeeded(BaseException):
    """The fine cook is as quick, or nothing was cooked before that this could stand in for."""


class _Way:
    def __init__(self, ask: Callable[[], bool], wants: Callable[[str], bool]):
        self.ask, self.wants = ask, wants
        self.node = ""  # the Paint Surface node that cooks
        self.cooking: tuple | None = None  # (samples, image stamps, stack) of the fine cook
        self.goes_on: bool | None = None  # what the change just let through means for this cook; None: nothing
        self.stale = False  # the newest change needs another cook than this one


_ASKING: ContextVar[str] = ContextVar("paint_quick", default="")
_WAY: ContextVar[_Way | None] = ContextVar("paint_way", default=None)  # of the fine cook running on this thread
_HELD: ContextVar[_Way | None] = ContextVar("paint_held", default=None)  # ... while it lets something else run
_FINE: ContextVar[bool] = ContextVar("paint_fine", default=False)  # a fine cook runs here, and not a quick one inside it
_GOES: ContextVar[bool] = ContextVar("paint_goes", default=False)  # to_the_end
_DONE: list = []  # as node._DONE, of the quick samples

# One fine cook at a time (``_WHOLE``): they share the samples and what is kept per layer. ``_STEP`` is held by whatever
# cooks right now; a fine cook hands it to a quick one of another thread between two of its steps.
_WHOLE = threading.RLock()
_STEP = threading.RLock()
_brisk_lock = threading.Lock()
_brisk_in, _usual = 0, 0.005
_queue: list = []  # the quick cooks that wait for _STEP


@contextmanager
def asking(ready: bool = False):
    """Paint Surface nodes cooked in here give the quick picture, or raise ``NotNeeded``. ``ready``: they give what they
    have, and the ones cooked fine have their quick samples made (``get_ready``)."""
    t = _ASKING.set("ready" if ready else "picture")
    try:
        yield
    finally:
        _ASKING.reset(t)


def wanted() -> str:
    """"picture", "ready" or "" (the fine paint, as ever)."""
    return _ASKING.get()


@contextmanager
def giving_way(ask: Callable[[], bool], wants: Callable[[str], bool] = lambda _node: True):
    """Fine cooks in here call ``ask`` now and then: it runs what waits (a newer change's quick picture) and says
    whether there was anything. ``wants(node)``: whether that node's result as it cooks here is still asked for, for a
    change that made no picture of its own (an undo, another detail)."""
    t = _WAY.set(_Way(ask, wants))
    try:
        yield
    finally:
        _WAY.reset(t)


def at_node(node: str) -> None:
    """The fine cooks that follow in ``giving_way`` are of this node."""
    if (way := _WAY.get()) is not None:
        way.node = node


@contextmanager
def to_the_end():
    """The fine cook's steps in here give way, but always go on: a brush stroke's few tiles."""
    t = _GOES.set(True)
    try:
        yield
    finally:
        _GOES.reset(t)


@contextmanager
def _brisk():
    """Python hands its lock over sooner in here. A cook is hundreds of numpy and GPU calls that each let go of it, and a
    busy window kept it for the usual 5 ms every time: over a second of a quick picture was waiting."""
    global _brisk_in, _usual
    with _brisk_lock:
        if not _brisk_in:
            _usual = sys.getswitchinterval()
            sys.setswitchinterval(min(_usual, 0.0002))
        _brisk_in += 1
    try:
        yield
    finally:
        with _brisk_lock:
            _brisk_in -= 1
            if not _brisk_in:
                sys.setswitchinterval(_usual)


@contextmanager
def alone():
    """A fine cook runs in here."""
    with _brisk(), _WHOLE, _STEP:
        t = _FINE.set(True)
        try:
            yield
        finally:
            _FINE.reset(t)


@contextmanager
def _between():
    """A quick cook runs in here: at once, or when the fine cook of another thread comes to its next ``breathe``."""
    me = object()
    _queue.append(me)
    _STEP.acquire()
    _queue.remove(me)
    t = _FINE.set(False)
    try:
        yield
    finally:
        _FINE.reset(t)
        _STEP.release()


@contextmanager
def cooking(s, images, stack):
    """The fine cook of ``stack`` on the samples ``s`` runs in here."""
    way = _WAY.get()
    if way is None:
        yield
        return
    was, way.cooking, way.stale = way.cooking, (s, images, stack), False
    try:
        yield
    finally:
        way.cooking = was


def breathe(stop: bool = True) -> None:
    """Between two steps of a fine cook: let a newer change's quick picture through. Without ``stop`` the step goes on in
    any case (what it makes serves the next cook too)."""
    if not _FINE.get():
        return
    if _queue:
        _STEP.release()
        while _queue:
            time.sleep(0.0005)
        _STEP.acquire()
    way = _WAY.get()
    if way is None or way.cooking is None:
        return
    a, b = _WAY.set(None), _HELD.set(way)
    way.goes_on = None
    try:
        if way.ask():
            way.stale = not (way.wants(way.node) if way.goes_on is None else way.goes_on)
    finally:
        _WAY.reset(a)
        _HELD.reset(b)
    if stop and way.stale and not _GOES.get():
        raise Superseded


def picture(field, layers: list, resolution: int, detail: int, stack: list):
    """``_picture``, one cook at a time."""
    with _brisk(), _between():
        return _picture(field, layers, resolution, detail, stack)


def _picture(field, layers: list, resolution: int, detail: int, stack: list):
    """The painted store at ``R`` texels a tile; ``NotNeeded`` when the fine cook of ``stack`` only patches some tiles, is
    small, or is the first on this object (what is shown then may have other tiles)."""
    from . import node as PN

    hit = PN._samples_for(field, resolution, detail, layers, make=False)
    if hit is None:
        raise NotNeeded
    inst, s, cell = hit
    images = PN._stamps(stack)
    way = _HELD.get()
    if way is not None and way.cooking is not None:
        on, im, st = way.cooking
        if on is s:
            way.goes_on = im == images and PN.changed_strokes(st, stack) is not None
    was = next((d for d in PN._DONE if d[0] is s), None)
    if was is None or len(s) < WORTH or not s.ours():
        raise NotNeeded
    if was[2] == images and (dirty := PN.changed_strokes(was[1], stack)) is not None and (s.under or not PN.reads_past(stack)):
        tiles = s.tiles_within(s.tiles_near(PN._reach(dirty, PN.dab_mapper(field))), PN._filter_reach(s, layers))
        if len(tiles) <= PN.PARTIAL * len(s.tile_starts()):
            raise NotNeeded
    return PN._placed(PN._cook(field, coarse(inst, s), layers, cell, stack, images, _DONE), inst, cell)


def coarse(inst: list, s):
    """The samples ``s`` was made of, at ``R`` texels on the same tiles. Kept with ``s``."""
    from .surface import BrickSamples

    if s.quick is None:
        if any("aniso" in pt.store.tile_channels or pt.r <= R for pt in s.parts):
            raise NotNeeded  # tiles that stay as they are
        s.quick = BrickSamples(inst, r=R)
    return s.quick


def get_ready(field, layers: list, resolution: int, detail: int, stack: list) -> None:
    """After a fine cook, with nothing else to do: have the quick samples and all the strokes so far laid down on them, so
    that the next whole-object change plays only itself."""
    with _between():
        _ready(field, layers, resolution, detail, stack)


def _ready(field, layers: list, resolution: int, detail: int, stack: list) -> None:
    from . import node as PN
    from .surface import BAKES

    hit = PN._samples_for(field, resolution, detail, layers, make=False)
    if hit is None or len(hit[1]) < WORTH or not hit[1].ours():
        return
    try:
        q = coarse(hit[0], hit[1])
    except NotNeeded:
        return
    PN._cook(field, q, layers, hit[2], stack, PN._stamps(stack), _DONE)
    q.links()
    q.bakes(BAKES)
