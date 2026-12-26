# SPDX-License-Identifier: GPL-3.0-or-later
"""Going somewhere, turning and stopping, put together from recordings of real people (docs/plans/natural-turns.md).

The takes in ``data/motions/going.npz`` are people walking up and down, round corners, turning on the spot, starting and
stopping. ``go`` looks for the way through them that leads along a path: it plays a take on, or goes over to another
moment where the person's body was nearly the same and moved the same way. So how the head leads a turn, how the weight goes from foot
to foot and how the steps get shorter is what a person did, and only what is left over (a few centimetres, a few degrees)
is spread over the way."""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import spsolve

from . import moves as M

FPS = 30.0
HOP = 3  # frames of the takes between two moments where one can go over to another take
ONE_SIDED = ("limp", "walk_with_stick")  # not the same mirrored
STRANGE = 5  # moments of the other kind of takes (own, or everybody's) looked at from each one
NEXT = 14  # moments to go over to that are looked at from each one
CMU_HIPS = 0.10  # leg lengths: the hip joints of that skeleton are so far too far forward (its people stand with the ankles 15 cm behind them)
SWIVEL = np.radians(8.0)  # a foot flat on the floor turns by about this much at most, either way
APART = 0.21  # leg lengths between the balls of the feet of someone at rest, at the least
TOES = -0.12  # sine of how far they may point in
BEAM = 1500  # ways followed at a time
FADE = 0.17  # seconds before and after such a moment over which one goes over into the other
FADE_KIND = 0.3  # and between everybody's takes and those of a way of walking
AGAIN = 4  # hops between two changes at least
TURNING = 0.9  # seconds a radian of turning takes at the least
TO_TURN = 2.5  # seconds it takes to begin and to end a turn on the spot
LONGER = 0.15  # by how much a walker's strides can grow; a runner's are near what the legs reach
CHANGE = 0.35  # what any change costs, in seconds
WORST = 1.6  # a change that costs more is none
WORST_KIND = 3.0  # and one between everybody's takes and those of a way of walking


@dataclass
class Takes:
    """All moments of the takes a way of walking is made from, in one body's measures (and mirrored)."""

    clips: list[M.Acting]
    fps: float
    clip: np.ndarray  # (N,) which clip a moment is in
    frame: np.ndarray  # (N,) and at which frame of it
    on: np.ndarray  # (N,) the moment after it, -1 at the end of a clip
    move: np.ndarray  # (N, 3) how the hips go until then: to their left, ahead, and the turn
    look: np.ndarray  # (N, C) what a change is judged by
    own: np.ndarray  # (N,) of this way of walking, not of the takes everybody starts and stops with
    still: np.ndarray  # (N,) standing at ease
    stiff: np.ndarray  # (N,) turning with the head no further than the hips: 0 to 1
    quiet: np.ndarray  # (N,) hardly moving, however the feet stand
    to: np.ndarray  # (N, K) moments that are nearly the same
    cost: np.ndarray  # (N, K)
    pace: float  # metres a second they walk at
    to_go: np.ndarray  # (2 N, D) what it costs at the least to come to a stand so far ahead (see _to_go)


def _features(a: M.Acting, fps: float, leg: float) -> np.ndarray:
    """(F, C) pose and movement as seen from the hips, in leg lengths, weighted by how much a jump in it would show."""
    R = M.rz(a.yaw)
    own = lambda v: np.einsum("fba,f...b->f...a", R, v)  # noqa: E731
    ground = a.pel * [1.0, 1.0, 0.0]
    ball = own(a.ball - ground[:, None]) / leg
    ankle = ball - 0.18 * own(a.foot)
    rate = (lambda x: np.gradient(x, axis=0) * fps) if len(a) > 1 else np.zeros_like
    world = own(rate(a.ball)) / leg  # over the ground: a standing foot has none
    hips = own(rate(a.pel)[:, None])[:, 0] / leg
    F = len(a)
    return np.concatenate([
        5.0 * ball.reshape(F, -1), 4.0 * ankle.reshape(F, -1), 0.55 * world.reshape(F, -1), 1.6 * hips[:, :2],
        5.0 * a.pel[:, 2:] / leg, 0.35 * rate(a.yaw)[:, None],
        1.0 * own(a.wide), 1.0 * own(a.up), 0.8 * own(a.head_on), 0.5 * own(a.upper).reshape(F, -1), 0.35 * own(a.fore).reshape(F, -1),
    ], 1)  # fmt: skip


def _head_ahead(a: M.Acting) -> np.ndarray:
    """How far the head is turned from the hips, degrees."""
    return np.degrees((M._heading(a.head_on) - a.yaw + np.pi) % (2 * np.pi) - np.pi)


def takes_of(clips: list[M.Acting], fps: float, leg: float, own_clip: np.ndarray) -> Takes:
    clip, frame, on, move, look, still, stiff, quiet = [], [], [], [], [], [], [], []
    n = 0
    for i, a in enumerate(clips):
        at = np.arange(0, len(a), HOP)
        clip.append(np.full(len(at), i))
        frame.append(at)
        on.append(np.r_[np.arange(n + 1, n + len(at)), -1])
        d = np.diff(a.pel[at], axis=0)
        d = np.einsum("fba,fb->fa", M.rz(a.yaw[at[:-1]]), d)
        move.append(np.r_[np.c_[d[:, 0], -d[:, 1], np.diff(a.yaw[at])], [[0.0, 0.0, 0.0]]])
        f = _features(a, fps, leg)
        look.append(f[at])
        v = np.linalg.norm(np.gradient(a.pel[:, :2], axis=0), axis=1) * fps / leg
        w = np.abs(np.gradient(a.yaw)) * fps
        e = np.linalg.norm(np.gradient(a.ball, axis=0), axis=2).max(1) * fps / leg
        apart = np.abs(np.einsum("fba,fb->fa", M.rz(a.yaw), a.ball[:, 0] - a.ball[:, 1])[:, 1]) / leg
        toes = np.einsum("fba,fkb->fka", M.rz(a.yaw), a.foot)[..., 0] * [1.0, -1.0]  # out is more than 0
        rest = (
            (v < 0.14)
            & (w < 0.35)
            & (e < 0.14)
            & a.down.all(1)
            & (apart < (0.4 if own_clip[i] else 0.2))
            & (toes.min(1) > TOES)
        )
        still.append(rest[at])
        turns = np.gradient(np.unwrap(a.yaw)) * fps
        lead = _head_ahead(a) * np.sign(turns)
        stiff.append(np.where(np.abs(turns) > 0.6, np.clip((8.0 - lead) / 16.0, 0.0, 1.0), 0.0)[at])
        quiet.append(((v < 0.16) & (w < 0.3) & (e < 0.16))[at])
        n += len(at)
    clip, frame, on, move, look, still, stiff, quiet = (
        np.concatenate(x) for x in (clip, frame, on, move, look, still, stiff, quiet)
    )
    N = len(clip)
    own = own_clip[clip]
    far = 0 if own.all() else STRANGE
    to, cost = np.zeros((N, NEXT + far), int), np.zeros((N, NEXT + far))
    sq = (look**2).sum(1)
    ends = on < 0
    for lo in range(0, N, 1024):
        s = slice(lo, min(lo + 1024, N))
        d = np.sqrt(np.maximum(sq[s, None] + sq[None] - 2 * look[s] @ look.T, 0.0))
        d[:, ends] = np.inf
        same = clip[s, None] == clip[None]
        d[same & (np.abs(frame[s, None] - frame[None]) < 0.5 * fps)] = np.inf
        # one of each stretch: the moments beside it are the same change
        less = (d <= np.c_[d[:, 1:], np.full(len(d), np.inf)]) & (d < np.c_[np.full(len(d), np.inf), d[:, :-1]])
        d = np.where(less, d, np.inf)
        kin = own[s, None] == own[None]
        x = np.where(kin, d, np.inf)
        to[s, :NEXT] = np.argpartition(x, NEXT, axis=1)[:, :NEXT]
        cost[s, :NEXT] = np.take_along_axis(x, to[s, :NEXT], 1)
        if far:  # from standing into a crouch there is no moment that is the same in both: the nearest has to do
            x = np.where(kin, np.inf, d)
            to[s, NEXT:] = np.argpartition(x, far, axis=1)[:, :far]
            cost[s, NEXT:] = 0.45 * np.take_along_axis(x, to[s, NEXT:], 1)
    speed = np.hypot(move[:, 0], move[:, 1]) * fps / HOP
    going = own & (speed > 0.5 * np.percentile(speed[own], 90))
    pace = float(np.median(speed[going]))
    return Takes(
        clips,
        fps,
        clip,
        frame,
        on,
        move,
        look,
        own,
        still,
        stiff,
        quiet,
        to,
        cost,
        pace,
        _to_go(on, move, own, still, to, cost, leg, pace, HOP / fps),
    )


def _ahead(pace: float, leg: float) -> np.ndarray:
    """The lengths ahead that _to_go looks at, in leg lengths: as far as the end of the way matters to someone at this pace."""
    return np.arange(-6, int(np.clip(20 * pace / leg, 15, 70)) + 1) * 0.1


def _to_go(on, move, own, still, to, cost, leg: float, pace: float, dt: float) -> np.ndarray:
    """What it costs at the least to come to a stand a way straight ahead, from each moment and for each length of ``_ahead`` (leg lengths). The
    second half is for everybody's takes before one's own way of walking has begun: (2 N, D)."""
    ahead = _ahead(pace, leg)
    N, D = len(on), len(ahead)
    a, b, c = np.repeat(np.arange(N), to.shape[1]), to.ravel(), CHANGE + cost.ravel()
    ok = (on[b] >= 0) & (c < np.where(own[a] == own[b], WORST, WORST_KIND))
    a, b, c = a[ok], b[ok], c[ok]
    # everybody's takes at the end don't lead back into one's own; those at the start only lead on into those
    late, early = own[a] | ~own[b], ~own[a]
    src = np.r_[a[late], a[early] + N]
    dst = np.r_[b[late], np.where(own[b[early]], b[early], b[early] + N)]
    c = np.r_[c[late], c[early]].astype(np.float32)[:, None]
    order = np.argsort(src, kind="stable")
    src, dst, c = src[order], dst[order], c[order]
    first = np.flatnonzero(np.r_[True, src[1:] != src[:-1]])
    plays = np.flatnonzero(on >= 0)
    far = np.hypot(move[plays, 0], move[plays, 1])
    x = np.clip((ahead - far[:, None] / leg - ahead[0]) / (ahead[1] - ahead[0]), 0.0, D - 1.0)
    lo = np.minimum(x.astype(int), D - 2)
    x = (x - lo).astype(np.float32)
    others = np.where(own[plays], 0.0, np.minimum(far / dt / pace, 1.0))[:, None] * (
        0.8 + 2.5 * np.clip(ahead / 0.7, 0.0, 1.0)
    )
    spent = (dt * (1.0 + others)).astype(np.float32)
    end = np.full((2 * N, D), 1e3, np.float32)
    end[np.r_[still, still]] = 0.5 * (ahead / 0.09) ** 2
    best = end.copy()
    row = np.arange(len(plays))[:, None]
    play = np.full((2 * N, D), 1e3, np.float32)
    for _ in range(int(12.0 / dt)):
        for half in (0, N):
            v = best[on[plays] + half]
            play[plays + half] = spent + v[row, lo] * (1 - x) + v[row, lo + 1] * x
        new = np.minimum(best, play)
        new[src[first]] = np.minimum(new[src[first]], np.minimum.reduceat(c + play[dst], first, axis=0))
        done = float((best - new).max()) < 0.01
        best = new
        if done:
            break
    return best


@dataclass
class _Way:
    at: list[int]  # the moments one after another
    new: list[bool]  # and which of them were changed to
    cost: float  # seconds, what is not right with it counted as time


def _wide(pace: float) -> float:
    """How much wider than someone walking a runner takes a corner."""
    return float(np.clip(pace / 1.2, 1.0, 3.0))


def find(
    tk: Takes,
    first: np.ndarray,
    yaw0: float,
    way: M.Path2,
    yaw: float | None,
    leg: float,
    len_: int = 1,
    beam: int = BEAM,
) -> _Way:
    """The moments that lead from standing or going like ``first`` (features) and facing ``yaw0`` along ``way`` to its end, standing there facing
    ``yaw`` (None: as they come)."""
    dt = HOP / tk.fps
    d0 = np.linalg.norm(tk.look - first, axis=1)
    if len_ == 1:  # from standing: so is the person in the take, and hasn't begun to turn or go
        d0 = np.where(tk.quiet, d0, np.inf)
    d0[tk.on < 0] = np.inf
    here = np.argsort(d0)[:BEAM]
    n = len(here)
    node, cost, u = here, 1.2 * d0[here], np.zeros(n)
    pos, face = np.repeat(way.x[:1], n, 0), np.full(n, yaw0)
    since = np.full(n, AGAIN)
    # someone starts with everybody's takes, goes on in their own way, and stops with everybody's: 0, 1, 2
    stage = np.where(tk.own[here], 1, 0)
    back: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = [(node, np.full(n, -1), np.ones(n, bool))]
    best, best_at = np.inf, (0, 0)
    long = way.long
    grid = np.linspace(0.0, 0.7 * leg, 19)
    lengths = _ahead(tk.pace, leg)
    wide = _wide(tk.pace)
    beam = int(beam * min(wide, 2.0))
    aim_end = float(way.angle[-1]) if yaw is None else yaw
    wrap = lambda x: (x + np.pi) % (2 * np.pi) - np.pi  # noqa: E731
    most = int((8.0 + 3.0 * long / tk.pace) / dt)
    for step in range(1, most):
        # play on, or change to a moment that is nearly the same and play on from there
        go_on = np.flatnonzero(tk.on[node] >= 0)
        can = np.flatnonzero(since >= AGAIN)
        src = np.r_[go_on, np.repeat(can, tk.to.shape[1])]
        frm = np.r_[node[go_on], tk.to[node[can]].ravel()]
        extra = np.r_[np.zeros(len(go_on)), (CHANGE + tk.cost[node[can]]).ravel()]
        jumped = np.r_[np.zeros(len(go_on), bool), np.ones(len(can) * tk.to.shape[1], bool)]
        own = tk.own[frm]
        now = np.where(own, 1, np.where(stage[src] == 1, 2, stage[src]))
        ok = (extra < np.where(own == tk.own[node[src]], WORST, WORST_KIND)) & ~(own & (stage[src] == 2))
        src, frm, extra, jumped, now = src[ok], frm[ok], extra[ok], jumped[ok], now[ok]
        if not len(src):
            break
        mv = tk.move[frm]
        f = face[src]
        c, s = np.cos(f), np.sin(f)
        p = pos[src] + np.stack([mv[:, 0] * c + mv[:, 1] * s, mv[:, 0] * s - mv[:, 1] * c], 1)
        f2 = f + mv[:, 2]
        # how far along the way they are, and how far beside it
        cand = np.minimum(u[src][:, None] + grid, long)
        spots = np.stack([np.interp(cand, way.s, way.x[:, i]) for i in (0, 1)], -1)
        off = np.linalg.norm(spots - p[:, None], axis=2)
        # nobody gets further along the way than they went: a corner can't be skipped
        off = np.where(grid > 1.5 * np.hypot(mv[:, 0], mv[:, 1])[:, None] + 0.06 * leg, np.inf, off)
        k = off.argmin(1)
        u2, beside = cand[np.arange(len(k)), k], off[np.arange(len(k)), k] / leg
        left = long - u2
        ahead = np.interp(np.minimum(u2 + 0.25 * leg, long), way.s, way.angle)
        walking = np.clip(left / (0.7 * leg), 0.0, 1.0)
        off_way = np.abs(wrap(f2 - ahead))
        moving = np.hypot(mv[:, 0], mv[:, 1]) / dt / tk.pace
        c2 = (
            cost[src]
            + extra
            + dt
            * (
                1.0
                + 3.0 * np.minimum(beside / 0.3 / wide, 4.0) ** 2
                + walking * moving * 1.6 * np.minimum(off_way / 0.6 / np.sqrt(wide), 1.5) ** 2
            )
        )
        c2 = c2 + np.where(
            tk.own[frm],
            0.0,
            dt
            * (0.8 + 2.5 * walking)
            * np.minimum(moving, 1.0)
            * np.where(now == 0, np.clip(u2 / leg - 0.4, 0.0, 1.0), 1.0),
        )
        c2 = c2 + dt * 1.5 * walking * (moving < 0.1) * (step > 6)  # nobody stands about on the way
        idle = np.clip(1.0 - np.abs(mv[:, 2]) / dt / 1.2, 0.0, 1.0) * np.clip(
            np.abs(wrap(aim_end - f2)) / 0.4 - 1.0, 0.0, 1.0
        )
        c2 = c2 + dt * (
            1.5 * (1 - walking) * idle * (step > 6) + 0.8 * tk.stiff[frm]
        )  # nor half round, and the head goes first
        n2 = tk.on[frm]
        # what is still to come, at the least
        turn = walking * off_way + (1 - walking) * np.abs(wrap(aim_end - f2))
        row = n2 + np.where(now == 0, len(tk.on), 0)
        x = np.clip((left / leg - lengths[0]) / (lengths[1] - lengths[0]), 0.0, len(lengths) - 1.001)
        lo = x.astype(int)
        rest = tk.to_go[row, lo] * (1 + lo - x) + tk.to_go[row, lo + 1] * (x - lo)
        # (standing still is no better than being about to turn, as long as there is something left to turn)
        rest = np.maximum(rest, TO_TURN * np.clip(turn / 0.3 - 0.7, 0.0, 1.0))
        rest = rest + np.maximum(left - lengths[-1] * leg, 0.0) / tk.pace + TURNING * turn
        miss = np.linalg.norm(p - way.x[-1], axis=1) / leg
        done = c2 + (miss / 0.09) ** 2 * 0.5 + (wrap(aim_end - f2) / 0.17) ** 2 * 0.5
        done = np.where(tk.still[n2] & (since[src] + 1 >= 2), done, np.inf)
        i = int(np.argmin(done))
        total = c2 + rest
        # the best of those that are much the same
        key = (
            n2.astype(np.int64) * 4096
            + (np.round(u2 / (0.05 * wide * leg)).astype(np.int64) % 64) * 64
            + np.round(f2 / (0.12 * wide)).astype(np.int64) % 64
        )
        key = key * 3 + now
        order = np.argsort(total, kind="stable")
        _k, one = np.unique(key[order], return_index=True)
        keep = order[np.sort(one)]
        if (
            len(keep) > beam
        ):  # the best, and the best of those that are further on: someone in a corner is slower for a while
            part = (u2[keep] / (0.25 * leg)).astype(np.int64)
            by = np.lexsort((np.arange(len(keep)), part))
            starts = np.flatnonzero(np.r_[True, np.diff(part[by]) != 0])
            rank = np.arange(len(by)) - np.repeat(starts, np.diff(np.r_[starts, len(by)]))
            also = np.zeros(len(keep), bool)
            also[by[rank < max(beam // 2 // len(starts), 1)]] = True
            also[: beam // 2] = True
            keep = keep[also]
        if done[i] < best:
            best = float(done[i])
            if i not in keep:
                keep = np.r_[keep, i]
            best_at = (step, int(np.flatnonzero(keep == i)[0]))
        back.append((frm[keep], src[keep], jumped[keep]))
        node, cost, u, pos, face = n2[keep], c2[keep], u2[keep], p[keep], f2[keep]
        stage = now[keep]
        since = np.where(jumped[keep], 1, since[src[keep]] + 1)
        if best <= float(total[keep].min()):
            break
    if not np.isfinite(best):
        raise M.CantMove("there is no way of walking there")
    step, i = best_at
    at, new = [], []
    while step > 0:
        frm, src, jumped = back[step]
        at.append(int(frm[i]))
        new.append(bool(jumped[i]))
        i = int(src[i])
        step -= 1
    at, new = at[::-1], new[::-1]
    new[0] = True
    at.append(int(tk.on[at[-1]]))
    new.append(False)
    return _Way(at, new, best)


def _fade(tk: Takes, was: int, to: int) -> int:
    return max(1, round((FADE if tk.own[was] == tk.own[to] else FADE_KIND) * tk.fps))


def _joined(tk: Takes, w: _Way) -> M.Acting:
    """The takes along the way, one going over into the next where the person was nearly the same in both."""
    starts = [i for i, x in enumerate(w.new) if x] + [len(w.at)]
    out: M.Acting | None = None
    after_ = 0
    for a, e in zip(starts, starts[1:], strict=False):
        clip = tk.clips[tk.clip[w.at[a]]]
        lo = int(tk.frame[w.at[a]])
        # the moment this take is left at is the moment the next one comes in
        last = e == len(w.at)
        fade = after_ if out is not None else 0  # as agreed when the take before was left
        after_ = 0 if last else _fade(tk, w.at[e - 1], w.at[e])
        hi = lo + (e - a - (1 if last else 0)) * HOP
        hi = min(hi, len(clip) - 1)
        mid = (
            0 if out is None else len(out) - 1 - fade
        )  # the frame of what is there so far that is the same moment as this take's ``lo``
        before = min(fade, lo, mid)
        after = min(after_, len(clip) - 1 - hi)
        idx = np.arange(lo - before, hi + after + 1)
        # a take that ends there stands still for the rest of the change
        idx = np.r_[idx, np.full(max(after_ - after, before + fade + 1 - len(idx), 0), idx[-1])]
        p = clip[idx]
        if out is None:
            p.yaw = p.yaw - 2 * np.pi * np.round(p.yaw[0] / (2 * np.pi))
            out = p
            continue
        p = p.moved(float(out.yaw[mid] - p.yaw[before]), (0.0, 0.0, 0.0))
        p = p.moved(0.0, (*(out.pel[mid, :2] - p.pel[before, :2]), 0.0))
        both = out[np.arange(mid - before, len(out))], p[np.arange(0, before + fade + 1)]
        k = M.smooth(np.arange(before + fade + 1) / (before + fade))
        out = M.cat(
            [out[np.arange(0, mid - before)], M.mix(both[0], both[1], k), p[np.arange(before + fade + 1, len(p))]]
        )
    assert out is not None  # (a way has at least one take)
    return out


def _spread(a: M.Acting, xy: np.ndarray, yaw: float) -> M.Acting:
    """What is left to ``xy`` and ``yaw``, spread over the way: the turn where they turn, the place where they go."""
    yaw0 = a.yaw.copy()
    turned = np.r_[
        0.0, np.cumsum(np.abs(np.diff(a.yaw)) + 0.15 * np.linalg.norm(np.diff(a.pel[:, :2], axis=0), axis=1) + 1e-6)
    ]
    by = (yaw - yaw0[-1]) * turned / turned[-1]
    R = M.rz(by)
    # every step of the hips turned by what has been added until then
    step = np.einsum("fab,fb->fa", R[:-1], np.diff(a.pel * [1.0, 1.0, 0.0], axis=0))
    hips = np.r_[a.pel[:1, :2], a.pel[0, :2] + np.cumsum(step[:, :2], 0)]
    ball = np.einsum("fab,fkb->fka", R, a.ball - a.pel[:, None] * [1.0, 1.0, 0.0])
    for n in M.VECTORS:
        if n not in ("pel", "ball"):
            setattr(a, n, np.einsum("fab,f...b->f...a", R, getattr(a, n)))
    a.yaw = yaw0 + by
    gone = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(hips, axis=0), axis=1) + 1e-6)]
    hips = hips + (gone / gone[-1])[:, None] * (np.asarray(xy, float)[:2] - hips[-1])
    a.pel[:, :2] = hips
    a.ball = ball
    a.ball[..., :2] += hips[:, None]
    return a


def hold(b: M.Body, a: M.Acting, was: M.Acting, fps: float) -> M.Acting:
    """Feet that stay where they stand: each stretch a foot stands gets one place, the one it is at when it starts from
    ``was``, else where it stood on average; what that moves goes over in the air. The same for where it points: a flat foot
    hardly turns on the floor, one with the heel up may."""
    F, leg = len(a), b.leg
    up = np.degrees(np.abs(np.arcsin(np.clip(a.foot[..., 2], -1, 1)) - b.pitch))
    points = np.unwrap(M._heading(a.foot), axis=0)
    side = np.array([np.cos(a.yaw[-1]), np.sin(a.yaw[-1])])
    more = max(
        APART * leg - float((a.ball[-1, 0, :2] - a.ball[-1, 1, :2]) @ side), 0.0
    )  # wider than some people in the takes stop
    came = [not a.down[:, k].all() for k in (0, 1)]
    for k in (0, 1):
        want = a.ball[:, k, :2].copy()
        runs = [
            (lo, hi)
            for lo, hi in M._runs(a.down[:, k])
            if hi - lo + 1 >= max(round(0.09 * fps), 1) or lo == 0 or hi == F - 1
        ]
        a.down[:, k] = False
        if not runs:
            continue
        fix = np.full((F, 3), np.nan)
        for lo, hi in runs:
            a.down[lo : hi + 1, k] = True
            place = was.ball[-1, k, :2] if lo == 0 else np.median(want[lo : hi + 1], axis=0)
            if hi == F - 1 and came[k]:
                place = place + (1 - 2 * k) * more / max(sum(came), 1) * side
            fix[lo : hi + 1, :2] = place - want[lo : hi + 1]
            h = points[lo : hi + 1, k]
            flat = 1.0 - M.smooth((up[lo : hi + 1, k] - 6.0) / 16.0)
            # it starts from how it stands, comes to rest as it will stand, and else keeps how it points on average
            keep = h[0] if lo == 0 else h[-1] if hi == F - 1 else np.average(h, weights=flat + 1e-3)
            fix[lo : hi + 1, 2] = flat * (keep + SWIVEL * np.tanh((h - keep) / SWIVEL) - h)
        if runs[0][0] > 0:
            fix[0] = *(was.ball[-1, k, :2] - want[0]), 0.0
        got = np.flatnonzero(np.isfinite(fix[:, 0])).tolist()
        for x, y in zip(got, got[1:], strict=False):
            if y - x > 1:
                w = M.smooth(np.arange(1, y - x) / (y - x))[:, None]
                fix[x + 1 : y] = (1 - w) * fix[x] + w * fix[y]
        fix[got[-1] :] = fix[got[-1]]
        a.ball[:, k, :2] = want + fix[:, :2]
        a.foot[:, k] = np.einsum("fab,fb->fa", M.rz(fix[:, 2]), a.foot[:, k])
    return a


def go(
    b: M.Body, tk: Takes, was: M.Acting, points: np.ndarray, yaw: float | None, fps: float, speed: float = 1.0,
    spot=None,
) -> M.Acting:  # fmt: skip
    """From how someone stands or goes (``was``: its last frame, and those before it if it moves) along ``points`` to the last of them, there facing ``yaw``.
    ``spot``: where the hips come to rest, if that is a little beside it."""
    here = was.pel[-1, :2]
    pts = np.concatenate([here[None], np.asarray(points, float).reshape(-1, 2)])
    # someone faster takes longer steps too, as far as the legs reach; the rest is more steps
    size = min(np.sqrt(speed), 1.0 + LONGER / max(tk.pace / b.leg, 1.0) ** 2)
    quicker = speed / size
    if np.linalg.norm(np.diff(pts, axis=0), axis=1).sum() < 1e-3:
        pts[-1] += 1e-3 * np.array([np.sin(was.yaw[-1]), -np.cos(was.yaw[-1])])
        if yaw is None:
            yaw = float(was.yaw[-1])
    first = _features(was, fps, b.leg)[-1]
    long = float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum()) / size / b.leg
    tries = []
    # over a few steps nobody in the takes went just as far: they come out of longer or shorter ones
    for x in (1.0, 0.8, 0.62, 0.45, 0.3) if 0.05 < long < 3.0 else (1.0,):
        steps = np.linalg.norm(np.diff(pts, axis=0), axis=1) / size / x
        soft = min(
            0.30 * b.leg * _wide(tk.pace), 0.25 * float(steps[steps > 1e-6].min(initial=np.inf))
        )  # (a corner stays a corner)
        way = M.Path2(here + (pts - here) / size / x, soft)
        got = find(tk, first, float(was.yaw[-1]), way, yaw, b.leg, len(was))
        if got.cost > 14.0 + 2.0 * way.long / tk.pace:  # lost its way: look more widely
            more = find(tk, first, float(was.yaw[-1]), way, yaw, b.leg, len(was), 4 * BEAM)
            got = min(got, more, key=lambda e: e.cost)
        tries.append((got, way, x))
    w, way, x = min(tries, key=lambda e: e[0].cost - 1.2 * np.log(e[2]))
    size *= x
    a = _joined(tk, w)
    a = a.moved(float(was.yaw[-1] - a.yaw[0]), (0.0, 0.0, 0.0))
    a = a.moved(0.0, (*(here - a.pel[0, :2]), 0.0))
    want = float(way.angle[-1]) if yaw is None else yaw
    to = way.x[-1] if spot is None else here + (np.asarray(spot, float)[:2] - here) / size
    a = _spread(a, to, float(a.yaw[-1]) + M.wrap(want - float(a.yaw[-1])))
    if size != 1.0:  # longer or shorter strides, not feet further apart
        side = np.stack([np.cos(a.yaw), np.sin(a.yaw)], -1)
        apart = np.einsum("fka,fa->fk", a.ball[..., :2] - a.pel[:, None, :2], side)
        a.ball[..., :2] = here + size * (a.ball[..., :2] - here) - (size - 1) * apart[..., None] * side[:, None]
        a.pel[:, :2] = here + size * (a.pel[:, :2] - here)
    clock = np.sqrt(b.leg / 0.85) / quicker
    n = max(1, int(np.ceil((len(a) - 1) / tk.fps * clock * fps - 1e-6)))
    a = a.at(np.linspace(0.0, len(a) - 1, n + 1))
    t = np.arange(len(a)) / fps
    left = 1.0 - M.smooth(t / (0.4 if len(was) == 1 else 0.25))
    for n in M.VECTORS:  # what is different at the start goes away while the take plays on (nothing stops for it)
        if n != "ball":
            v = getattr(a, n)
            v = v + left.reshape(-1, *([1] * (v.ndim - 1))) * (getattr(was, n)[-1] - v[0])
            setattr(a, n, v if n == "pel" else M._unit(v))
    a.ball[..., 2] = was.ball[-1, :, 2] + M.smooth(t / 0.3)[:, None] * (a.ball[..., 2] - was.ball[-1, :, 2])
    return hips_follow(b, hold(b, a, was[-1], fps), fps)


def hips_follow(b: M.Body, a: M.Acting, fps: float) -> M.Acting:
    """A hip turns only so far over a foot that stands. Where the person in the take could go further than this body, the hips
    turn a little sooner or later than the chest, a foot is put down turned a little differently, and the foot that is about to leave turns on its
    ball with the heel up. The least of it all, by least squares over the whole way."""
    F = len(a)
    k = [b.dof[f"{s}_upleg", "internal_rotation"] for s in M.SIDES]
    out, into = -b.lim.range_lo[k] * 0.95 + 4.0, b.lim.range_hi[k] * 0.95  # (degrees; the ankle gives a little too)
    rest = np.degrees(M._heading(b.pair("ball") - b.pair("talocrural")))
    angle = np.degrees(np.unwrap(M._heading(a.foot), axis=0) - a.yaw[:, None])
    angle -= 360.0 * np.round(angle / 360.0)
    lo, hi = np.array([rest[0] - into[0], rest[1] - out[1]]), np.array([rest[0] + out[0], rest[1] + into[1]])
    runs = [(i, x, y) for i in (0, 1) for x, y in M._runs(a.down[:, i])]
    if not runs or F < 5:
        return a
    n = F + len(runs)
    of = np.full((F, 2), -1)
    counts = np.zeros((F, 2))
    for r, (i, x, y) in enumerate(runs):
        of[x : y + 1, i] = r
        # a foot that leaves soon, with the other one down for good, may turn on its ball
        after = np.clip((y - np.arange(x, y + 1)) / (0.3 * fps), 0.0, 1.0) if y < F - 1 else np.ones(y - x + 1)
        counts[x : y + 1, i] = np.where(a.down[x : y + 1, 1 - i], 0.05 + 0.95 * after, 1.0)
    f = np.arange(F)
    own = np.full(n, 0.02)
    own[0] = own[F - 1] = 1e4
    bend = diags([1.0, -2.0, 1.0], [0, 1, 2], shape=(F - 2, n))
    base = 6.0 * (fps / 30.0) ** 3 * bend.T @ bend
    for r, (_i, x, y) in enumerate(runs):
        own[F + r] = 1e4 if x == 0 else 0.6 + 0.03 * (y - x)
    # who comes to rest puts the last foot down as people stand, not turned in
    low, high = np.repeat(lo[None], F, 0), np.repeat(hi[None], F, 0)
    for i, x, y in runs:
        if y == F - 1 and x > 0:
            out_ = 1 - 2 * i
            ends = rest[i] - 4.0 * out_, rest[i] + 14.0 * out_
            low[-4:, i], high[-4:, i] = np.maximum(min(ends), lo[i]), np.minimum(max(ends), hi[i])
            counts[-4:, i] = 4.0
    x = np.zeros(n)
    for _ in range(12):
        rhs = np.zeros(n)
        at, to, by = [np.arange(n)], [np.arange(n)], [own]
        for i in (0, 1):
            on = of[:, i] >= 0
            now = angle[:, i] - x[:F] + np.where(on, x[F + of[:, i]], 0.0)
            goal = np.clip(now, low[:, i], high[:, i])
            act = np.flatnonzero(on & (np.abs(goal - now) > 1e-6))
            w, r, d = counts[act, i], F + of[act, i], goal[act] - angle[act, i]  # wanted: turned foot less turned hips
            at += [act, r, act, r]
            to += [act, r, r, act]
            by += [w, w, -w, -w]
            rhs[act] -= w * d
            np.add.at(rhs, r, w * d)
        A = base + coo_matrix((np.concatenate(by), (np.concatenate(at), np.concatenate(to))), shape=(n, n))
        new = spsolve(A.tocsc(), rhs)
        step = float(np.abs(new - x).max())
        x = new
        if step < 0.05:
            break
    a.yaw = a.yaw + np.radians(x[:F])
    turn = np.zeros((F, 2))
    for i in (0, 1):
        on = of[:, i] >= 0
        if not on.any():
            continue
        now = angle[:, i] - x[:F] + np.where(on, x[F + of[:, i]], 0.0)
        by = np.where(on, np.clip(now, lo[i], hi[i]) - now + x[F + of[:, i]], np.nan)
        turn[:, i] = gaussian_filter1d(np.interp(f, f[on], by[on]), 0.06 * fps, mode="nearest")
        pivot = np.where(on, np.abs(by - x[F + of[:, i]]), 0.0)
        heel = np.radians(24.0) * M.smooth(gaussian_filter1d(pivot, 0.05 * fps) / 22.0)
        d = np.einsum("fab,fb->fa", M.rz(np.radians(turn[:, i])), a.foot[:, i])
        p = np.maximum(np.arcsin(np.clip(d[:, 2], -1, 1)) - heel, np.radians(-88.0))
        level = d[:, :2] / np.maximum(np.linalg.norm(d[:, :2], axis=1, keepdims=True), 1e-6)
        a.foot[:, i] = np.c_[np.cos(p)[:, None] * level, np.sin(p)]
    return a


@lru_cache(maxsize=1)
def _store() -> dict[str, list[tuple[np.ndarray, float, dict]]]:
    """Per way of walking its takes: ((F, 23, 3) metres, frames a second, what the fitting needs to know of the person)."""
    out: dict[str, list] = {}
    with np.load(M.DATA / "going.npz") as z:
        about = json.loads(str(z["about"]))
        for k in ("slow", "fast"):
            rel, path, fps = np.cumsum(z[f"{k}_rel"].astype(np.int32), 0) * 1e-4, z[f"{k}_path"], float(z[f"{k}_fps"])
            rel[..., :2] += path[:, None]
            for name, (a, b) in zip(z[f"{k}_names"], z[f"{k}_spans"], strict=True):
                p = rel[a:b]
                if fps < FPS:
                    n = round(FPS / fps)
                    p = CubicSpline(np.arange(len(p)), p, axis=0)(np.arange((len(p) - 1) * n + 1) / n)
                out.setdefault(str(name).split("/")[0], []).append((p, FPS, about[str(name)]))
    return out


def credit(gait: str) -> str:
    """Whom to credit for someone going, starting, turning and stopping like that."""
    got = [M._credit(about["source"]) for way in dict.fromkeys(("", gait)) for _p, _fps, about in _store()[way]]
    return "; ".join(dict.fromkeys(got))


def _pace(p: np.ndarray, fps: float) -> float:
    v = np.linalg.norm(np.gradient(p[:, 0, :2], axis=0), axis=1) * fps
    return float(np.median(v[v > 0.5 * np.percentile(v, 90)]))


_TAKES: dict = {}


def takes(b: M.Body, gait: str) -> Takes:
    """What ``gait`` is put together from, for this body."""
    got = _TAKES.get((id(b), gait))
    if got is None or got[0] is not b:
        if len(_TAKES) > 12:
            _TAKES.clear()
        store = _store()
        own, clips = [], []
        # who goes slowly also starts, turns and stops slowly
        quick = (
            float(np.clip(np.sqrt(np.median([_pace(p, fps) for p, fps, _a in store[gait]]) / 0.85), 0.75, 1.4))
            if gait != "walk"
            else 1.0
        )
        # the head of those people isn't quite straight on their skeleton: straight on is how they carry it going straight on
        bias: dict[str, list] = {}
        for p, fps, about in (*store[""], *store[gait]):
            if about["source"][:1].isdigit():
                a = M.in_measures(b, p, fps, about, False, 0.0)
                on = np.abs(np.gradient(np.unwrap(a.yaw)) * fps) < 0.26
                bias.setdefault(about["source"].split("_")[0], []).append(_head_ahead(a)[on])
        askew = {k: float(np.median(np.concatenate(v))) for k, v in bias.items()}
        for way in ("", gait):
            for p, fps, about in store[way]:
                a = M.in_measures(
                    b, p, fps, about, way in ("run", "jog", "walk_rushed"), M.FISTS.get(way, 0.0), turning=True
                )
                if about["source"][:1].isdigit():
                    R = M.rz(np.radians(-askew[about["source"].split("_")[0]]))
                    a.head_on, a.head_up = a.head_on @ R.T, a.head_up @ R.T
                    a.pel += b.leg * CMU_HIPS * np.stack([-np.sin(a.yaw), np.cos(a.yaw), 0 * a.yaw], -1)
                if way == "" and quick != 1.0:
                    a = a.at(np.arange(0.0, len(a) - 1 + 1e-6, quick))
                sides = [a] if way in ONE_SIDED else [a, a.mirrored()]
                clips += sides
                own += [way != "" or gait == "walk"] * len(sides)
        got = _TAKES[id(b), gait] = b, takes_of(clips, FPS, b.leg, np.array(own))
    return got[1]
