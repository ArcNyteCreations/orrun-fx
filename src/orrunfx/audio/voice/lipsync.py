# SPDX-License-Identifier: GPL-3.0-or-later
"""Face motion from a voice recording: the 52 ARKit face weights and the lower teeth, tongue and gaze, 60 times a second.

NVIDIA Audio2Face-3D v3.0 (component ``audio2face``; NVIDIA Open Model License) turns speech into the moving skin of a
scanned face. The network is run here with ONNX Runtime on the processor; a 4 s line takes under a minute. What it
returns is that face's points, so each frame is then fitted with that same face's ARKit shapes (its own files), which
any head with those shapes can wear. The fit is a bounded least squares with the regularisation NVIDIA's SDK documents
(MIT, reimplemented): shapes stay in 0..1, left and right agree, and one frame leans on the one before.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

RATE = 16000
WINDOW = 16000  # samples the network sees at once: one second, 60 frames
FPS = 60
SKIP, KEEP = 15, 30  # frames of each window that are dropped before the ones used
SKIN, TONGUE, JAW, EYES = 24002 * 3, 5602 * 3, 15, 4
EMOTIONS = ("amazement", "anger", "cheekiness", "disgust", "fear", "grief", "joy", "outofbreath", "pain", "sadness")
FACES = ("Claire", "James", "Mark")
SEED = 20261224  # the network starts from noise: a fixed seed gives the same face for the same line
FILES = ("network.onnx", "bs_skin_Claire.npz", "bs_skin_config_Claire.json", "model_data_Claire.npz")


class LipSyncError(RuntimeError):
    pass


@dataclass
class FaceTrack:
    """Face weights over time: ``weights`` (T, len(names)) in 0..1 at ``fps``."""

    names: tuple[str, ...]
    weights: np.ndarray
    fps: float = float(FPS)

    @property
    def seconds(self) -> float:
        return len(self.weights) / self.fps

    def at(self, times) -> np.ndarray:
        """The weights at ``times`` (s), blended between frames; the ends hold."""
        x = np.clip(np.asarray(times, float) * self.fps, 0, len(self.weights) - 1)
        i = np.minimum(x.astype(int), max(len(self.weights) - 2, 0))
        j = np.minimum(i + 1, len(self.weights) - 1)
        w = (x - i)[:, None]
        return (1 - w) * self.weights[i] + w * self.weights[j]


def folder() -> Path:
    """Where the model is: ORRUNFX_A2F_DIR, else the installed ``audio2face`` component."""
    env = os.environ.get("ORRUNFX_A2F_DIR")
    if env:
        return Path(env)
    from ...components.store import components_home

    return components_home() / "audio2face"


def available() -> bool:
    d = folder()
    return all((d / f).is_file() for f in FILES)


def _emotion(emotion: dict | None) -> np.ndarray:
    e = np.zeros(len(EMOTIONS), np.float32)
    for k, v in (emotion or {}).items():
        if k not in EMOTIONS:
            raise LipSyncError(f"unknown emotion {k!r}; the voice's face knows {', '.join(EMOTIONS)}")
        e[EMOTIONS.index(k)] = float(np.clip(v, 0.0, 1.0))
    return e


def run_network(speech: np.ndarray, emotion: dict | None = None, face: str = "Claire", root: Path | None = None) -> np.ndarray:
    """(T, 24002, 3) skin offsets in the model's units, 60 frames a second, for 16 kHz mono ``speech`` in -1..1."""
    try:
        import onnxruntime as ort
    except ImportError as e:
        raise LipSyncError("lip sync needs onnxruntime (pip install onnxruntime)") from e
    root = root or folder()
    if not (root / FILES[0]).is_file():
        raise LipSyncError("the lip sync model is not installed: orrunfx-components install audio2face")
    x = np.asarray(speech, np.float32).reshape(-1)
    if len(x) < RATE // 10:
        raise LipSyncError("the recording is shorter than a tenth of a second")
    frames = int(np.ceil(len(x) / RATE * FPS))
    net = ort.InferenceSession(str(root / FILES[0]), providers=["CPUExecutionProvider"])
    who = np.zeros((1, 3), np.float32)
    who[0, FACES.index(face)] = 1.0
    mood = np.broadcast_to(_emotion(emotion), (1, 30, len(EMOTIONS))).copy()
    noise = np.random.default_rng(SEED).standard_normal((1, 3, FPS, SKIN + TONGUE + JAW + EYES), np.float32)
    latents = np.zeros((2, 2, 1, 256), np.float32)
    out = np.zeros((frames, SKIN), np.float32)
    padded = np.concatenate([np.zeros(WINDOW, np.float32), x, np.zeros(2 * WINDOW, np.float32)])
    start = -WINDOW  # the first windows hear silence, so the network's memory settles before the voice starts
    while True:
        first = (start * FPS) // RATE + SKIP
        if first >= frames:
            break
        got, latents = net.run(["prediction", "output_latents"], {
            "window": padded[None, start + WINDOW:start + 2 * WINDOW], "identity": who, "emotion": mood,
            "input_latents": latents, "noise": noise})  # fmt: skip
        a, b = max(first, 0), min(first + KEEP, frames)
        if b > a:
            out[a:b] = np.asarray(got)[0, SKIP + a - first:SKIP + b - first, :SKIN]
        start += KEEP * RATE // FPS
    return out.reshape(frames, -1, 3)


def bounded(A: np.ndarray, B: np.ndarray, follow: float, sweeps: int = 60) -> np.ndarray:
    """Per row b of ``B`` the x in 0..1 that minimises x'Ax/2 - (b + follow * x_before)'x, by coordinate descent
    started from the row before. ``A`` is symmetric positive definite and already holds ``follow`` on its diagonal."""
    n = len(A)
    out = np.zeros_like(B)
    x, d = np.zeros(n), np.diag(A)
    for t, b in enumerate(B):
        r = b + (follow * x if t else 0.0)
        if not t:
            A0 = A - follow * np.eye(n)  # the first frame has nothing before it to lean on
        M = A0 if not t else A
        dd = np.diag(M) if not t else d
        for _ in range(sweeps):
            was = x.copy()
            for i in range(n):
                x[i] = min(1.0, max(0.0, x[i] + (r[i] - M[i] @ x) / dd[i]))
            if np.abs(x - was).max() < 1e-5:
                break
        out[t] = x
    return out


def solve(skin: np.ndarray, face: str = "Claire", root: Path | None = None) -> FaceTrack:
    """The ARKit weights whose shapes, on the model's own face, come closest to ``skin`` ((T, V, 3) offsets)."""
    root = root or folder()
    cfg = json.loads((root / f"bs_skin_config_{face}.json").read_text())["blendshape_params"]
    with np.load(root / f"bs_skin_{face}.npz") as z:
        names = [n.decode() for n in z["poseNames"][1:]]
        mask = z["frontalMask"]
        neutral = z["neutral"]
        D = np.stack([z[n][mask].reshape(-1) - (neutral[mask].reshape(-1) if _absolute(z[n], neutral) else 0.0)
                      for n in names]).astype(np.float64)  # fmt: skip
    with np.load(root / f"model_data_{face}.npz") as z:
        base = z["neutral_skin"][mask] - neutral[mask]
    on = np.array(cfg["bsSolveActivePoses"], bool)
    size = np.linalg.norm(np.ptp(neutral[mask], axis=0))
    k = (size / cfg["templateBBSize"]) ** 2
    pairs = np.array(cfg["bsSolveSymmetryPoses"])
    S = np.zeros((pairs.max() + 1, len(names)))
    for p in range(len(S)):
        i, j = np.nonzero(pairs == p)[0]
        S[p, i], S[p, j] = 1.0, -1.0
    follow = cfg["strengthTemporalSmoothing"] * 100.0 * k
    n = len(names)
    A = D @ D.T + k * (0.25 * cfg["strengthL1regularization"] ** 2 * np.ones((n, n)) + 10.0 * cfg["strengthL2regularization"]
                       * np.eye(n) + 10.0 * cfg["strengthSymmetry"] * S.T @ S) + follow * np.eye(n)  # fmt: skip
    B = (skin[:, mask] + base).reshape(len(skin), -1).astype(np.float64) @ D.T
    w = np.zeros((len(skin), n))
    w[:, on] = bounded(A[np.ix_(on, on)], B[:, on], follow)
    w = w * np.array(cfg["bsWeightMultipliers"]) + np.array(cfg["bsWeightOffsets"])
    return FaceTrack(tuple(names), np.clip(w, 0.0, 1.0).astype(np.float32))


def _absolute(shape: np.ndarray, neutral: np.ndarray) -> bool:
    """Whether a pose is stored as points rather than offsets from the neutral face."""
    return float(np.abs(shape).max()) > 0.5 * float(np.abs(neutral).max())


def track(speech: np.ndarray, rate: int, emotion: dict | None = None, face: str = "Claire") -> FaceTrack:
    """The face of a recording (any rate, mono or channels first)."""
    from math import gcd

    from scipy.signal import resample_poly

    x = np.asarray(speech, np.float64)
    x = x.mean(0) if x.ndim == 2 else x
    g = gcd(int(rate), RATE)
    x = resample_poly(x, RATE // g, int(rate) // g) if rate != RATE else x
    return solve(run_network(x, emotion, face), face)
