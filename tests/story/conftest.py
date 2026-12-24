# SPDX-License-Identifier: GPL-3.0-or-later
from __future__ import annotations

import numpy as np
import pytest

from orrunfx.audio import wav
from orrunfx.core.commands import Engine
from orrunfx.render import picture as P

W, H = 64, 36


def number(i: int) -> np.ndarray:
    """A picture that says which one it is: its red is ``i``, and it is not the same all over."""
    img = np.zeros((H, W, 3), np.uint8)
    img[..., 0] = i
    img[..., 1] = np.arange(W)
    img[..., 2] = np.arange(H)[:, None] * 3
    return img


def which(img) -> int:
    return int(round(float(img[H // 2, W // 2, 0]) * 255))


@pytest.fixture
def files(tmp_path):
    """A picture, a numbered row of 30, a video of 48 with a tone, a tone and a click."""
    P.write_png(tmp_path / "a.png", number(200))
    P.write_png(tmp_path / "b.png", number(100)[::-1])
    for i in range(30):
        P.write_png(tmp_path / f"row_{i + 10:04d}.png", number(i + 10))
    t = np.arange(96_000) / 48_000
    wav.write(tmp_path / "tone.wav", 0.4 * np.sin(2 * np.pi * 440 * t))
    click = np.zeros(48_000)
    click[0] = 0.9
    wav.write(tmp_path / "click.wav", click)
    P.write_video(tmp_path / "v.mkv", (np.full((H, W, 3), i / 255 * 4, np.float32) for i in range(48)), 24,
                  {"video_codec": "ffv1", "video_sound": str(tmp_path / "tone.wav")})  # fmt: skip
    return tmp_path


@pytest.fixture
def engine(files):
    e = Engine()
    e.story_new(str(files / "film"), width=W, height=H, fps=24)
    return e


@pytest.fixture
def scene(files, monkeypatch):
    """A scene file whose frames are drawn by number, not rendered; ``.calls`` holds what was asked for."""

    e = Engine()
    e.create_node("box_mesh", "b", {})
    e.set_render_settings(width=W, height=H)
    e.save_scene(str(files / "s.orrun"))
    calls = []

    def render_final(self, frames="", output="", spp=0, width=0, height=0, camera=""):
        from orrunfx.core import progress
        from orrunfx.render.orrun import frame_path

        want = [int(f) for f in frames.split(",")]
        calls.append({"frames": want, "size": (width, height), "spp": spp, "camera": camera, "bits": self.get_render_settings()["bits"]})
        for i, f in enumerate(want):
            img = np.zeros((height, width, 3), np.uint8)
            img[..., 0] = f
            P.write_png(frame_path(output, f), img)
            progress.report(i + 1, len(want), "")
        return {"image": ""}

    monkeypatch.setattr(Engine, "render_final", render_final)
    p = files / "s.orrun"
    return type("Scene", (), {"path": p, "calls": calls})
