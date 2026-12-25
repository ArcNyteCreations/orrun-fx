# SPDX-License-Identifier: GPL-3.0-or-later
"""Face motion from a voice recording: the 52 ARKit face weights and the lower teeth, tongue and gaze, 60 times a second.

NVIDIA Audio2Face-3D v3.0 (component ``audio2face``; NVIDIA Open Model License) turns speech into the moving skin of a
scanned face. The network is run here with ONNX Runtime on the processor; a 4 s line takes under a minute. What it
returns is that face's points and lower teeth. The jaw opens as far as the teeth went down; the rest of each frame is then
fitted with that same face's ARKit shapes (its own files). The fit is a bounded least squares with the regularisation
NVIDIA's SDK documents (MIT, reimplemented): shapes stay in 0..1, left and right agree, and one frame leans on the one before.

A weight says how much of a shape, and every head's shapes have their own size: ``FaceTrack.worn`` turns the weights into
another head's, so that its lips and jaw go as far as the voice's face did, for the size of the head.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .mouth import Mouth, lift, measure

RATE = 16000
WINDOW = 16000  # samples the network sees at once: one second, 60 frames
FPS = 60
SKIP, KEEP = 15, 30  # frames of each window that are dropped before the ones used
SKIN, TONGUE, JAW, EYES = 24002 * 3, 5602 * 3, 15, 4
EMOTIONS = ("amazement", "anger", "cheekiness", "disgust", "fear", "grief", "joy", "outofbreath", "pain", "sadness")
FACES = ("Claire", "James", "Mark")
FRONT = (2, 3, 4)  # of the five points on the lower teeth, the ones in front
SEED = 20261224  # the network starts from noise: a fixed seed gives the same face for the same line
FITTED = ("jaw", "mouth")  # shapes that are fitted to the size of the head that speaks
OPENING = ("jawOpen", "mouthClose", "mouthLowerDownLeft", "mouthLowerDownRight", "mouthUpperUpLeft", "mouthUpperUpRight")
HOLD = 3000.0  # how firmly the mouth's opening is held to the voice's, against leaving the weights as they are
HOLD_EACH = 0.3  # and where each of the two lips is, against the opening between them
CONTACT = 0.012  # eye distances between the points measured on the model's lips when they touch
GAIN = (0.35, 1.25)  # how much less or more of a shape a head may need; a shape that hardly moves stays small
TEETH_OF_CHIN = 0.9  # the lower front teeth sit nearer to the jaw's hinge than the chin, so they go down less
FILES = ("network.onnx", "bs_skin_Claire.npz", "bs_skin_config_Claire.json", "model_data_Claire.npz")


class LipSyncError(RuntimeError):
    pass


@dataclass
class FaceTrack:
    """Face weights over time: ``weights`` (T, len(names)) in 0..1 at ``fps``."""

    names: tuple[str, ...]
    weights: np.ndarray
    fps: float = float(FPS)
    mouth: Mouth | None = None  # of the face the weights were fitted on
    lips: np.ndarray | None = None  # (T, 2) how far its upper and lower lip went up, in eye distances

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

    def worn(self, by: Mouth) -> FaceTrack:
        """This track for the head with that mouth. Shapes are used as much more or less as they are smaller or bigger there; then
        jaw and lips are set so that its mouth opens, and shuts, as the voice's did."""
        if self.mouth is None or self.lips is None:
            return self
        gain = np.array([np.clip(self.mouth.even(n) / by.even(n), *GAIN) if n.startswith(FITTED) and by.even(n) > 1e-4 else 1.0
                         for n in self.names])  # fmt: skip
        jaw, shut = self.names.index("jawOpen"), self.names.index("mouthClose")
        gain[shut] = gain[jaw]  # mouthClose undoes that much of the head's own jawOpen
        w = np.clip(self.weights * gain, 0.0, 1.0)
        own = [self.names.index(n) for n in OPENING if n in by.names]
        if by.lifts is not None:
            each = by.lifts[:, [by.names.index(self.names[j]) for j in own]]
            rows = np.concatenate([each[:1] - each[1:], HOLD_EACH * each])  # the opening first, then where each lip is
            goal = np.c_[self.lips[:, :1] - self.lips[:, 1:], HOLD_EACH * self.lips]
            rest = [(j, by.names.index(n)) for j, n in enumerate(self.names) if j not in own and n in by.names]
            moved = w[:, [j for j, _ in rest]] @ by.lifts[:, [i for _, i in rest]].T  # the other shapes move the lips too
            goal -= np.c_[moved[:, :1] - moved[:, 1:], HOLD_EACH * moved]
            most = np.ones((len(w), len(own)))
            if shut in own:
                most[:, own.index(shut)] = w[:, jaw]
            w[:, own] = bounded(HOLD * rows.T @ rows + np.eye(len(own)), w[:, own] + HOLD * goal @ rows, 0.0, most)
        return FaceTrack(self.names, w, self.fps)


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


def run_network(speech: np.ndarray, emotion: dict | None = None, face: str = "Claire", root: Path | None = None) -> tuple[np.ndarray, np.ndarray]:
    """For 16 kHz mono ``speech`` in -1..1, 60 frames a second, in the model's units: (T, 24002, 3) moves of the skin and (T,)
    how far the lower front teeth went down."""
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
    out, teeth = np.zeros((frames, SKIN), np.float32), np.zeros(frames)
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
            now = np.asarray(got)[0, SKIP + a - first:SKIP + b - first]
            out[a:b] = now[:, :SKIN]
            teeth[a:b] = -now[:, SKIN + TONGUE:SKIN + TONGUE + JAW].reshape(b - a, -1, 3)[:, FRONT, 1].mean(1)
        start += KEEP * RATE // FPS
    return out.reshape(frames, -1, 3), teeth


def bounded(A: np.ndarray, B: np.ndarray, follow: float, most: np.ndarray, sweeps: int = 60) -> np.ndarray:
    """Per row b of ``B`` the x in 0..``most`` that minimises x'Ax/2 - (b + follow * x_before)'x, by coordinate descent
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
                x[i] = min(most[t, i], max(0.0, x[i] + (r[i] - M[i] @ x) / dd[i]))
            if np.abs(x - was).max() < 1e-5:
                break
        out[t] = x
    return out


def solve(skin: np.ndarray, teeth: np.ndarray, face: str = "Claire", root: Path | None = None) -> FaceTrack:
    """The ARKit weights whose shapes, on the model's own face, come closest to ``skin`` ((T, V, 3) moves), with the jaw open as
    far as the ``teeth`` went down. The moves count from the face at rest, so a silent face gets no weights: its own set of the
    mouth is not something another head should wear."""
    root = root or folder()
    cfg = json.loads((root / f"bs_skin_config_{face}.json").read_text())["blendshape_params"]
    with np.load(root / f"bs_skin_{face}.npz") as z:
        names = [n.decode() for n in z["poseNames"][1:]]
        mask = z["frontalMask"]
        neutral = z["neutral"]
        D = np.stack([z[n][mask].reshape(-1) - (neutral[mask].reshape(-1) if _absolute(z[n], neutral) else 0.0)
                      for n in names]).astype(np.float64)  # fmt: skip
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
    B = skin[:, mask].reshape(len(skin), -1).astype(np.float64) @ D.T
    jaw, shut = names.index("jawOpen"), names.index("mouthClose")
    w, most = np.zeros((len(skin), n)), np.ones((len(skin), n))
    chin = -D.reshape(n, -1, 3)[jaw, :, 1].min()
    w[:, jaw] = most[:, shut] = np.clip(np.asarray(teeth) / (TEETH_OF_CHIN * chin), 0.0, 1.0)
    on[jaw] = False
    w[:, on] = bounded(A[np.ix_(on, on)], (B - w[:, [jaw]] * A[jaw])[:, on], follow, most[:, on])
    w = w * np.array(cfg["bsWeightMultipliers"]) + np.array(cfg["bsWeightOffsets"])
    turn = [0, 2, 1]  # the model has Y up and looks along +Z
    rest, shapes, moved = (x[..., turn] * (1, -1, 1) for x in (neutral[mask], D.reshape(n, -1, 3), skin[:, mask]))
    lids = [np.linalg.norm(shapes[names.index(f"eyeBlink{side}")], axis=1) ** 2 for side in ("Left", "Right")]
    eyes = np.stack([q @ rest / q.sum() for q in lids])
    mouth = measure(names, rest, shapes, eyes)
    lips = lift(moved, mouth.spots) / np.linalg.norm(eyes[0] - eyes[1])
    lips[:, 1] = np.minimum(lips[:, 1] + CONTACT, lips[:, 0])  # lips that touch have nothing between them
    return FaceTrack(tuple(names), np.clip(w, 0.0, 1.0).astype(np.float32), float(FPS), mouth, lips)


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
    return solve(*run_network(x, emotion, face), face)
