# SPDX-License-Identifier: GPL-3.0-or-later
"""Lay a node graph out again (docs/plans/everyday-interface.md, C4): columns from left to right along the wires, each node
beside what it is wired to, wires crossing as little as a few passes can manage. Plain numbers in and out, no Qt."""

from __future__ import annotations

from collections.abc import Hashable, Iterable, Mapping

Box = tuple[float, float, float, float]  # x, y, w, h
GAP_X, GAP_Y = 70.0, 28.0
PASSES = 12


def tidy(boxes: Mapping[str, Box], links: Iterable[tuple], gap_x: float = GAP_X, gap_y: float = GAP_Y) -> dict[str, tuple[float, float]]:
    """New top-left corners for ``boxes`` wired by ``links`` (from, to and, if known, how far down the inputs of "to" the wire
    ends: 0 the first, under 1 the last). What isn't wired together stays apart, in the order
    it had from the top; loose nodes go in rows below. The whole stays where its top-left corner was."""
    if not boxes:
        return {}
    port: dict[tuple, float] = {}
    for a, b, *at in links:
        if a in boxes and b in boxes and a != b:
            port[a, b] = min(port.get((a, b), 1.0), at[0] if at else 0.0)
    wires = set(port)
    x0, y0 = min(b[0] for b in boxes.values()), min(b[1] for b in boxes.values())
    out: dict[str, tuple[float, float]] = {}
    groups = _parts(boxes, wires)
    y, wide = y0, 0.0
    for part in (g for g in groups if len(g) > 1):
        at = _flow({k: boxes[k] for k in part}, {w for w in wires if w[0] in part}, port, gap_x, gap_y)
        for k, (x, dy) in at.items():
            out[k] = (x0 + x, y + dy)
        wide = max(wide, max(at[k][0] + boxes[k][2] for k in part))
        y = max(out[k][1] + boxes[k][3] for k in part) + 2 * gap_y
    x, tall = 0.0, 0.0
    wide = max(wide, 4 * max(b[2] for b in boxes.values()))
    for (k,) in (g for g in groups if len(g) == 1):
        w, h = boxes[k][2:]
        if x and x + w > wide:
            x, y, tall = 0.0, y + tall + gap_y, 0.0
        out[k] = (x0 + x, y)
        x, tall = x + w + gap_x / 2, max(tall, h)
    return out


def _parts(boxes: Mapping[str, Box], wires: set[tuple[str, str]]) -> list[list[str]]:
    """The nodes wired together, each part and the parts themselves from the top."""
    near: dict[str, set[str]] = {k: set() for k in boxes}
    for a, b in wires:
        near[a].add(b)
        near[b].add(a)
    seen: set[str] = set()
    parts = []
    for k in sorted(boxes, key=lambda k: (boxes[k][1], boxes[k][0], k)):
        if k in seen:
            continue
        part, todo = [], [k]
        seen.add(k)
        while todo:
            n = todo.pop()
            part.append(n)
            new = sorted(near[n] - seen)
            seen.update(new)
            todo += new
        parts.append(part)
    return parts


def _forward(nodes: Iterable[str], wires: set[tuple[str, str]]) -> tuple[list[str], set[tuple[str, str]]]:
    """The nodes in an order that follows the wires, and the wires with any that close a loop turned round."""
    nodes = sorted(nodes)
    out: dict[str, list[str]] = {k: [] for k in nodes}
    for a, b in sorted(wires):
        out[a].append(b)
    state: dict[str, int] = {}
    order: list[str] = []
    back = set()
    for root in nodes:
        if root in state:
            continue
        state[root] = 1
        stack = [(root, iter(out[root]))]
        while stack:
            n, it = stack[-1]
            nxt = next(it, None)
            if nxt is None:
                stack.pop()
                state[n] = 2
                order.append(n)
            elif nxt not in state:
                state[nxt] = 1
                stack.append((nxt, iter(out[nxt])))
            elif state[nxt] == 1:
                back.add((n, nxt))
    return order[::-1], (wires - back) | {(b, a) for a, b in back}


def _flow(boxes: dict[str, Box], wires: set[tuple[str, str]], port: Mapping[tuple, float], gap_x: float,
          gap_y: float) -> dict[str, tuple[float, float]]:
    order, wires = _forward(boxes, wires)
    ins: dict[Hashable, list] = {k: [] for k in boxes}
    outs: dict[Hashable, list] = {k: [] for k in boxes}
    for a, b in sorted(wires):
        outs[a].append(b)
        ins[b].append(a)
    col: dict[Hashable, int] = {}
    for k in order:
        col[k] = max((col[a] + 1 for a in ins[k]), default=0)
    for k in reversed(order):  # a node nothing feeds stands right before the first one it feeds
        if outs[k]:
            col[k] = min(col[b] for b in outs[k]) - 1
    height: dict[Hashable, float] = {k: b[3] for k, b in boxes.items()}
    was: dict[Hashable, float] = {k: b[1] + b[3] / 2 for k, b in boxes.items()}
    # a wire past a column takes a place in it, so no node stands on it
    up: dict[Hashable, list] = {k: [] for k in boxes}
    down: dict[Hashable, list] = {k: [] for k in boxes}
    port = dict(port)
    for a, b in sorted(wires):
        prev: Hashable = a
        for c in range(col[a] + 1, col[b]):
            d = (a, b, c)
            t = (c - col[a]) / (col[b] - col[a])
            col[d], height[d], was[d] = c, 0.0, was[a] * (1 - t) + was[b] * t
            up[d], down[d] = [prev], []
            down[prev].append(d)
            prev = d
        down[prev].append(b)
        up[b].append(prev)
        port[prev, b] = port.get((a, b), 0.0)
    low = min(col.values())
    cols: list[list[Hashable]] = [[] for _ in range(max(col.values()) - low + 1)]
    for k in sorted(col, key=lambda k: (was[k], str(k))):
        cols[col[k] - low].append(k)
    cols = _uncross(cols, up, down, port)
    y = _heights(cols, up, down, height, gap_y)
    xs, x = [], 0.0
    for c in cols:
        xs.append(x)
        x += max((boxes[k][2] for k in c if k in boxes), default=0.0) + gap_x
    top = min(y[k] - height[k] / 2 for k in boxes)
    return {k: (xs[col[k] - low], y[k] - height[k] / 2 - top) for k in boxes}


def crossings(cols: list[list[Hashable]], down: Mapping[Hashable, list], port: Mapping[tuple, float]) -> int:
    n = 0
    for a, b in zip(cols, cols[1:], strict=False):
        at = {k: i for i, k in enumerate(b)}
        ends = [e for k in a for e in sorted(at[x] + port.get((k, x), 0.0) for x in down[k])]
        n += sum(1 for i, e in enumerate(ends) for f in ends[i + 1:] if f < e) if len(ends) < 400 else _inversions(ends)
    return n


def _inversions(v: list[float]) -> int:
    import bisect

    seen: list[float] = []
    n = 0
    for x in v:
        n += len(seen) - bisect.bisect_right(seen, x)
        bisect.insort(seen, x)
    return n


def _uncross(cols, up, down, port):
    """Sort each column by the middle of what it is wired to, forth and back, and keep the best order seen."""
    best, least = [list(c) for c in cols], crossings(cols, down, port)
    cols = [list(c) for c in cols]
    for i in range(PASSES):
        if not least:
            break
        ahead = i % 2 == 0
        for c in (range(1, len(cols)) if ahead else range(len(cols) - 2, -1, -1)):
            side, by = (cols[c - 1], up) if ahead else (cols[c + 1], down)
            at = {k: j for j, k in enumerate(side)}
            here = {k: j for j, k in enumerate(cols[c])}
            cols[c].sort(key=lambda k: (sum(at[x] + port.get((k, x), 0.0) for x in by[k]) / len(by[k]) if by[k] else here[k], here[k]))
        n = crossings(cols, down, port)
        if n < least:
            best, least = [list(c) for c in cols], n
    return best


def _heights(cols, up, down, height, gap: float) -> dict:
    """The middle of every node: as near the middle of its neighbours as the column's order and gaps allow."""
    y: dict = {}
    for c in cols:
        t = 0.0
        for k in c:
            y[k] = t + height[k] / 2
            t += height[k] + gap
    for i in range(PASSES):
        ahead = i % 2 == 0
        for c in (cols if ahead else cols[::-1]):
            want = [_mean([y[x] for x in (up[k] if ahead else down[k])] or [y[x] for x in up[k] + down[k]], y[k]) for k in c]
            for k, v in zip(c, _apart(want, [height[k] for k in c], gap), strict=True):
                y[k] = v
    return y


def _mean(v: list[float], other: float) -> float:
    return sum(v) / len(v) if v else other


def _apart(want: list[float], heights: list[float], gap: float) -> list[float]:
    """Middles in the given order, ``gap`` apart, with the least squared distance from ``want`` (pooled neighbours)."""
    shift, t = [], 0.0
    for i, h in enumerate(heights):
        t += h / 2 + (heights[i - 1] / 2 + gap if i else 0.0)
        shift.append(t)
    pools: list[list[float]] = []  # [sum, count]
    for w, s in zip(want, shift, strict=True):
        pools.append([w - s, 1])
        while len(pools) > 1 and pools[-2][0] / pools[-2][1] > pools[-1][0] / pools[-1][1]:
            b = pools.pop()
            pools[-1][0] += b[0]
            pools[-1][1] += b[1]
    flat = [p[0] / p[1] for p in pools for _ in range(int(p[1]))]
    return [f + s for f, s in zip(flat, shift, strict=True)]


__all__ = ["tidy", "crossings", "Box"]
