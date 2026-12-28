# SPDX-License-Identifier: GPL-3.0-or-later
"""The view's GPU programs are made off the window's thread, ahead of their first use (app/vk/programs.py)."""

import threading
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("slangpy")
pytest.importorskip("orrunrender")
from orrunfx.app.vk import programs as P
from orrunfx_testing import wait_until


@pytest.fixture
def qapp():
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


@pytest.fixture
def dev(qapp):
    from orrunfx.app.vk.surface import render_device

    try:
        return render_device()[1]
    except RuntimeError as e:
        pytest.skip(str(e))


def _until(app, true) -> None:
    wait_until(true, 60, pump=app.processEvents)


def test_a_program_is_made_in_the_background_and_the_view_drawn_again(qapp, dev):
    from PySide6.QtWidgets import QWidget

    drawn = []

    class View(QWidget):
        def update(self):
            drawn.append(1)

    made, view, key = P.Programs(dev, sync=False), View(), P.PANELS[0]
    made.watch(view)
    assert made.get(key) is None  # the window goes on
    _until(qapp, lambda: drawn)
    assert made.get(key) is not None
    with made.waiting():  # a picture that was asked for has everything in it
        assert made.get(P.PANELS[1]) is not None
    made.close()


def test_a_view_mode_waits_until_it_has_everything(qapp, dev, monkeypatch):
    monkeypatch.setattr(P, "make", lambda dev, key, loaded: SimpleNamespace(key=key))
    made = P.Programs(dev, sync=False)
    assert not made.ready("lit")
    _until(qapp, lambda: made.ready("lit"))
    assert all(made.get(k).key == k for k in P.LOOKS["lit"])
    made.close()


def test_what_the_helper_has_not_made_is_not_made_here(qapp, dev, monkeypatch):
    """The device can do nothing else while the driver compiles: this process only reads what the helper compiled."""
    monkeypatch.setattr(P, "make", lambda dev, key, loaded: SimpleNamespace(key=key))
    made, key = P.Programs(dev, sync=False), P.LOOKS["wire"][-1]
    made._cold = {key}
    assert made.get(key) is None
    made.get(P.PANELS[0])
    _until(qapp, lambda: made.get(P.PANELS[0]) is not None)
    assert made.get(key) is None
    monkeypatch.setattr(P, "cold_run", lambda: iter([key]))
    made._help()
    _until(qapp, lambda: made.get(key) is not None)
    made.close()


def test_a_program_that_cannot_be_made_says_so(qapp, dev):
    made = P.Programs(dev, sync=False)
    bad = ("compute", "no_such.slang", "nothing")
    assert made.get(bad) is None
    with pytest.raises(Exception, match="no_such"):
        _until(qapp, lambda: made.get(bad) is not None)
    made.close()


def test_every_program_the_view_modes_draw_with_is_made_ahead(qapp, dev):
    from orrunfx.app.snapshot import snapshot
    from orrunfx.app.vk.viewport import VulkanViewport
    from orrunfx.core.commands import Engine

    v = VulkanViewport()
    v.resize(64, 48)
    used = P.of(dev).used
    before = set(used)
    used.clear()
    try:
        for look in P.LOOKS:
            if look != "debug":
                v.shading = look
                v.render_to_image(64, 48)
        # rain and its haze (lightning is drawn as the drops are)
        e = Engine()
        e.add_shape("field_box")
        e.create_weather(preset="downpour")
        e.step(1)
        v.snapshot = snapshot(e)
        for look in ("solid", "lit"):
            v.shading = look
            v.render_to_image(64, 48)
        # reference pictures, in every place and see-through or not; a camera's view adds one pass
        image, corners = np.full((8, 8, 4), 255, np.uint8), [(0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1)]
        v.pictures = lambda _cam, d: [(k, corners, SimpleNamespace(image=image, opacity=k)) for k in (1.0, 0.5)]
        v.shading = "solid"
        v.render_to_image(64, 48)
        _ = v._glasses().kernel
        assert {k[1] for k in used} >= {"falling", "haze", "picture", "camera_fx.slang"}
        assert used <= set(P.AHEAD)
    finally:
        used |= before


def test_the_order_programs_are_made_in_does_not_matter_to_the_cache(tmp_path):
    """The helper makes them in the order of AHEAD, the app as its view asks: each must find what the other wrote."""
    from orrunrender.slang.renderer import make_device

    a, b = P.LOOKS["solid"][0], next(k for k in P.LOOKS["lit"] if k[1] == "tonemap")  # (they share a file of Slang code)
    missed = []
    for order in ((a, b), (b, a)):
        try:
            device = make_device("vulkan", cache=tmp_path)
        except RuntimeError as e:
            pytest.skip(str(e))
        loaded: dict = {}
        made = [P.make(device, k, loaded) for k in order]
        missed.append(device.shader_cache_stats.miss_count)
        made.clear()
        loaded.clear()
        device.close()
    assert missed[0] > 0 and missed[1] == 0


def test_a_view_that_was_closed_is_not_drawn_again(qapp, dev):
    import shiboken6
    from PySide6.QtWidgets import QWidget

    made, gone, here = P.Programs(dev, sync=False), QWidget(), QWidget()
    made._tell = SimpleNamespace(post=None)
    made.watch(gone)
    made.watch(here)
    shiboken6.delete(gone)
    made._changed()
    made.close()


def test_lit_waits_for_a_new_sky_and_the_window_never_works_it_out(qapp, dev, monkeypatch):
    """The sky's brightness took the window 13.6 s on the owner's PC: Lit comes when it is known, on another thread."""
    from orrunfx.app.vk.viewport import VulkanViewport
    from orrunfx.look import World, sky, studio_look

    on, go, bake = [], threading.Event(), sky.sky_map

    def slow(*args, **kw):
        on.append(threading.current_thread())
        go.wait(60)
        return bake(*args, **kw)

    monkeypatch.setattr(sky, "sky_map", slow)
    v = VulkanViewport()
    v.slow.jobs.sync = False
    v.resize(64, 48)
    look = studio_look()
    look.world = World(kind="sky", sun_elevation=33.3)
    v.set_look(look)
    v.shading = "lit"
    assert v._sky_light() is None  # noqa: SLF001 - (so the pane keeps the look it had)
    _until(qapp, lambda: on)
    go.set()
    _until(qapp, lambda: v._sky_light() is not None)  # noqa: SLF001
    mean, colour = v._sky_light()  # noqa: SLF001
    assert threading.main_thread() not in on and mean > 0 and colour[2] > colour[0]
    v.close()


def test_a_skys_mean_is_that_of_the_full_picture():
    from dataclasses import replace

    from orrunfx.look import lighting, sky

    s = sky.SkySettings(sun_elevation=20.0, strength=0.5)
    m = sky.sky_map(s, 64)[:16].astype(float)
    w = np.cos((0.5 - (np.arange(16) + 0.5) / 32) * np.pi)
    want = (m.mean(1) * w[:, None]).sum(0) / w.sum()
    mean, colour = lighting.sky_light(s)
    assert np.allclose(colour, want, rtol=0.005) and abs(mean / (want @ (0.2126, 0.7152, 0.0722)) - 1) < 0.005
    assert abs(lighting.sky_light(replace(s, strength=1.0))[0] / mean - 2) < 1e-6
