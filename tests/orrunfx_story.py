# SPDX-License-Identifier: GPL-3.0-or-later
"""Pictures that say which one they are, for tests/story."""

import numpy as np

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
