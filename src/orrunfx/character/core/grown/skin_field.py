"""The hand's skin as a measured field: the mean skin level set of real hands (MRI), stored once in the rest
space of the reference grown skeleton. Nothing here is a mesh: a member's skin is this field read through the
member's own grown bones (each bone carries the space around it, blended smoothly between bones).

The field is built offline by ``tools/grown_hand/mri`` (bones found in each scan, grown bones registered to
them, the scan's skin level set pulled back into the reference rest space, subjects averaged)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parents[1] / "data" / "grown_hand_skin_field.npz"
SIGMA = 0.004  # softness of the hand-over between neighbouring bones (m)
FAR = 0.006  # the field is stored within this distance of the skin (m)
# Finger thickness does not follow hand size alone (women's fingers are slimmer for their length than men's), so
# the fingers' cross-scale is set against measurements: these factors (female, male) make the mean hands' index
# finger breadth at the first knuckle meet the US Army hand survey (Greiner 1991: 19.9 mm women, 23.0 mm men).
# Recalibrate with tools/grown_hand/mri/calibrate_girth.py whenever the field changes.
FINGER_GIRTH = (0.875, 0.954)
GIRTH_SD = 0.056  # one standard deviation of finger breadth (Greiner 1991), moved by the hand_tissue trait
PHALANGES = ("pp_", "mp_", "dp_")


def finger_girth(params, table: tuple[float, float] | None = None) -> float:
    """How thick a member's fingers are against plain size scaling of the field (sex and the tissue trait)."""
    lo, hi = table or FINGER_GIRTH
    sex = float(np.clip(getattr(params, "sex", 0.5), 0.0, 1.0))
    return float((lo + (hi - lo) * sex) * np.exp(GIRTH_SD * float(getattr(params, "tissue", 0.0))))


def bone_segments(hand) -> list[tuple[np.ndarray, np.ndarray, float]]:
    """Each bone as its axis segment and typical radius: what the smooth bone weights measure distance to."""
    out = []
    for b, v in hand.bones.items():
        f = hand.frames[b]
        r = v - f.centre
        rad = float(np.median(np.linalg.norm(r - np.outer(r @ f.axes[0], f.axes[0]), axis=1)))
        half = max(f.length - rad, 0.0)
        out.append((f.centre - f.axes[0] * half, f.centre + f.axes[0] * half, rad))
    return out


def bone_weights(hand, p: np.ndarray, sigma: float = SIGMA) -> np.ndarray:
    """Smooth weights (N, bones) of rest points ``p``: a soft minimum over distances to the bones' axis segments.
    No bone ever takes over abruptly, so nothing carried by these weights shows a seam."""
    p = np.asarray(p, np.float64)
    seg = bone_segments(hand)
    d = np.empty((len(p), len(seg)), np.float32)
    for k, (a, b, rad) in enumerate(seg):
        ab = b - a
        l2 = float(ab @ ab)
        t = np.clip(((p - a) @ ab) / l2, 0.0, 1.0) if l2 > 0 else np.zeros(len(p))
        d[:, k] = np.linalg.norm(p - (a + t[:, None] * ab), axis=1) - rad
    w = np.exp(-(d - d.min(1, keepdims=True)) / sigma)
    return w / w.sum(1, keepdims=True)


POSE_JOINTS = tuple(f"{k}_{f}" for f in ("index", "middle", "ring", "pinky") for k in ("pp", "mp", "dp")) + (
    "mc_thumb",
    "pp_thumb",
    "dp_thumb",
)
TWO_AXES = ("pp_", "mc_")  # joints that also turn sideways (knuckles, the thumb's base); the rest are hinges


def joint_turns(hand, transforms: dict) -> dict:
    """Each bending joint's turn from rest as a rotation vector in the hand's rest frame, relative to its parent
    bone, for per-bone rest -> posed ``transforms`` (``hand.bone_transforms``)."""
    from scipy.spatial.transform import Rotation

    out = {}
    for b in POSE_JOINTS:
        a = hand.joint_bone[hand.parent[hand.joint_bone.index(b)]]
        ra = transforms["capitate" if a == "palm" else a][:3, :3]
        out[b] = Rotation.from_matrix(ra.T @ transforms[b][:3, :3]).as_rotvec()
    return out


def turn_features(hand, turns: dict) -> np.ndarray:
    """What the skin's pose change is a linear function of: per joint of ``POSE_JOINTS``, (1 - cos flexion,
    sin flexion, sideways turn in radians; the last only at knuckles and the thumb's base). Flexion is the turn
    about the joint's own hinge axis; a hinge joint's whole turn counts as flexion."""
    out = np.zeros(3 * len(POSE_JOINTS))
    for i, b in enumerate(POSE_JOINTS):
        r = np.asarray(turns.get(b, np.zeros(3)), np.float64)
        ax = hand.joint_axes[hand.joint_bone.index(b)]
        two = b.startswith(TWO_AXES)
        fl = float(r @ ax[0]) if two else float(np.sign(r @ ax[0]) * np.linalg.norm(r))
        out[3 * i : 3 * i + 3] = (1.0 - np.cos(fl), np.sin(fl), float(r @ ax[1]) if two else 0.0)
    return out


def carry(hand, p: np.ndarray, maps: np.ndarray, chunk: int = 400_000) -> np.ndarray:
    """Rest points carried by per-bone affine maps (bones, 3, 4), blended by :func:`bone_weights`."""
    p = np.asarray(p, np.float64)
    out = np.empty_like(p)
    for i in range(0, len(p), chunk):
        q = p[i : i + chunk]
        m = np.einsum("nk,kij->nij", bone_weights(hand, q), maps)
        out[i : i + chunk] = np.einsum("nij,nj->ni", m[:, :, :3], q) + m[:, :, 3]
    return out


def frame_maps(hand, ref, girth: float | None = None) -> tuple[np.ndarray, float]:
    """Per-bone affine maps (bones, 3, 4) from ``hand``'s rest space to ``ref``'s: each bone's frame onto the
    same bone's frame, stretched along the bone by the length ratio and across it by the hands' size ratio
    (the fingers' also by ``girth``, default :func:`finger_girth` of the hand). Also returns the size ratio
    (ref / hand)."""
    size = float(ref.size_scale() / hand.size_scale())
    girth = finger_girth(hand.params) if girth is None else girth
    maps = np.zeros((len(hand.bones), 3, 4))
    for k, b in enumerate(hand.bones):
        fh, fr = hand.frames[b], ref.frames[b]
        along = fr.length / fh.length if fh.length > 0 else size
        across = size / girth if b.startswith(PHALANGES) else size
        a = fr.axes.T @ np.diag([along, across, across]) @ fh.axes
        maps[k, :, :3] = a
        maps[k, :, 3] = fr.centre - a @ fh.centre
    return maps, size


@dataclass
class SkinField:
    """Signed distance to the mean measured skin on a grid in the reference hand's rest space (m; inside < 0)."""

    sd: np.ndarray
    lo: np.ndarray
    cell: float
    coarse: np.ndarray | None = None  # the same field on a coarse grid, true distances at any range
    coarse_cell: float = 0.002
    pose: np.ndarray | None = None  # (X, Y, Z, 3 * joints) the skin's change with pose: see pose_change
    pose_lo: np.ndarray | None = None
    pose_cell: float = 0.002
    girth: float | None = None  # overrides the fingers' thickness factor (calibration); None: from the hand's traits
    _ref: object = field(default=None, repr=False)

    @classmethod
    def load(cls, path: str | Path = DATA) -> SkinField:
        d = np.load(path)
        return cls.from_arrays(d)

    @classmethod
    def from_arrays(cls, d) -> SkinField:
        coarse = d["coarse"].astype(np.float32) if "coarse" in d else None
        cc = float(d["coarse_cell"]) if "coarse_cell" in d else 0.002
        out = cls(d["sd"].astype(np.float32), np.asarray(d["lo"], np.float64), float(d["cell"]), coarse, cc)
        if "pose" in d:
            out.pose = d["pose"].astype(np.float32) * float(d["pose_unit"])
            out.pose_lo, out.pose_cell = np.asarray(d["pose_lo"], np.float64), float(d["pose_cell"])
        return out

    @property
    def reference(self):
        """The grown hand whose rest space the field is stored in (default traits)."""
        if self._ref is None:
            from .hand import GrownHand

            self._ref = GrownHand.grow()
        return self._ref

    def sample(self, p: np.ndarray) -> np.ndarray:
        """The stored field at reference rest points: the fine grid within ``FAR`` of the skin, the coarse grid's
        true distances beyond it (``FAR`` where there is no coarse grid or the point is outside the grids)."""
        from scipy import ndimage as ndi

        p = np.asarray(p, np.float64)
        q = (p - self.lo) / self.cell
        out = ndi.map_coordinates(self.sd, q.T, order=1, mode="nearest")
        off = ((q < 0) | (q > np.array(self.sd.shape) - 1)).any(1)
        far = off | (np.abs(out) > 0.9 * FAR)
        if self.coarse is None:
            out[off] = FAR
        elif far.any():
            qc = (p[far] - self.lo) / self.coarse_cell
            c = ndi.map_coordinates(self.coarse, qc.T, order=1, mode="nearest")
            # outside the coarse grid too: at least as far as the grid's edge is
            c += np.linalg.norm(np.clip(qc, 0, np.array(self.coarse.shape) - 1) - qc, axis=1) * self.coarse_cell
            use = off[far] | (np.abs(c) > 0.9 * FAR)
            out[far] = np.where(use, c, out[far])
        return out

    def distance(self, hand, p: np.ndarray) -> np.ndarray:
        """Signed distance to ``hand``'s skin at its rest points ``p``: the field read through the hand's bones."""
        maps, size = frame_maps(hand, self.reference, self.girth)
        return self.sample(carry(hand, p, maps)) / size

    def pose_change(self, hand, p: np.ndarray, features: np.ndarray) -> np.ndarray:
        """How far the skin has moved out along its normal (m; negative: in) at ``hand``'s rest points ``p`` when
        its joints are turned as ``features`` (:func:`turn_features`) say: the measured change of bent hands'
        skin against the same people's open hands, per joint. Zero without the pose data or away from it."""
        if self.pose is None or not np.any(features):
            return np.zeros(len(p))
        from scipy import ndimage as ndi

        maps, size = frame_maps(hand, self.reference, self.girth)
        q = ((carry(hand, p, maps) - self.pose_lo) / self.pose_cell).T
        grid = np.tensordot(self.pose, np.asarray(features, np.float32), axes=([3], [0]))
        off = ((q < 0) | (q > np.array(grid.shape)[:, None] - 1)).any(0)
        return np.where(off, 0.0, -ndi.map_coordinates(grid, q, order=1, mode="nearest") / size)

    def project(self, hand, p: np.ndarray, steps: int = 6, h: float = 0.0004) -> np.ndarray:
        """Rest points moved onto ``hand``'s skin along the field's gradient (points beyond ``FAR`` stay)."""
        p = np.array(p, np.float64)
        e = np.eye(3) * h
        for _ in range(steps):
            d = self.distance(hand, p)
            g = np.stack([self.distance(hand, p + e[k]) - self.distance(hand, p - e[k]) for k in range(3)], 1) / (2 * h)
            n2 = (g * g).sum(1)
            ok = (np.abs(d) < 0.03) & (n2 > 0.04)
            p[ok] -= (d[ok] / n2[ok])[:, None] * g[ok]
        return p


def finger_section(skin: SkinField, hand, bone: str, at: float = -1.0, rays: int = 180) -> dict:
    """A finger's cross-section through ``bone`` at ``at`` along it (-1 its near end, the joint; 0 its middle):
    breadth (across the hand), depth (palm to back) and girth, in metres. Measured on the field by walking out
    from the bone's axis in ``rays`` directions to the skin."""
    f = hand.frames[bone]
    c = f.centre + at * f.length * f.axes[0]
    ang = np.linspace(0.0, 2 * np.pi, rays, endpoint=False)
    dirs = np.cos(ang)[:, None] * f.axes[2] + np.sin(ang)[:, None] * f.axes[1]
    r = np.linspace(0.0, 0.02, 161)
    d = skin.distance(hand, (c + r[None, :, None] * dirs[:, None, :]).reshape(-1, 3)).reshape(rays, -1)
    k = np.argmax(d > 0, axis=1)  # the first sample outside along each ray
    k = np.where(k == 0, len(r) - 1, k)
    d0, d1 = d[np.arange(rays), k - 1], d[np.arange(rays), k]
    rad = r[k - 1] + (r[k] - r[k - 1]) * d0 / (d0 - d1)
    pts = rad[:, None] * np.stack([np.cos(ang), np.sin(ang)], 1)
    return {
        "breadth": float(np.ptp(pts[:, 0])),
        "depth": float(np.ptp(pts[:, 1])),
        "girth": float(np.linalg.norm(np.roll(pts, -1, 0) - pts, axis=1).sum()),
    }
