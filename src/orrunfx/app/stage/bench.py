# SPDX-License-Identifier: GPL-3.0-or-later
"""Benches: where a pinned panel frame goes and what the shot keeps (UI bible v3, "Stage with benches").

Pure geometry and plain data, no widgets: StageChrome asks it where things go, the tests check the rules here.

The rules (owner 2026-12-20, bible section 2):

- A panel frame may pin to ONE window edge, right or bottom. Never two edges, never tiled splits.
- The shot keeps at least 60 % of the window (right pin about 38 % wide, bottom pin about 36 % high). The camera
  re-frames the subject in what is left; nothing is cropped (the shot still runs under the panels).
- A bottom pin starts right of the verb rail, so the rail is never cut.
- Nothing pins below 1600 px window width: there the frame floats as the old drawers did.
- The right sidebar (stage/sidebar.py) is not a pin: it is always there beside the frame, and each verb remembers which
  of its pages it opens (``page``). The shares below are of the window less the sidebar.
- A pinned frame holds one or more groups side by side (right pin: stacked; bottom pin: in a row); each group shows
  one of its panels at a time, as tabs.
- Each verb is a bench: it remembers which panels are open, which are pinned and where, and the sizes.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field

from PySide6.QtCore import QRect

EDGES = ("right", "bottom")
SIDE = ("Find", "Lens", "Render", "Output", "Agent", "Terrain", "Lighting", "World", "Pose", "Muscles", "Cameras", "Person")  # in the sidebar, never in a frame
PIN_MIN_W = 1600  # below this window width nothing pins (bible: at 1366 x 768 the graph is the floating drawer)
SHOT_FLOOR = 0.60  # the shot's least share of the window with a frame pinned
PIN_DEFAULT = {"right": 0.38, "bottom": 0.36}  # the frame's share of the window width (right) or height (bottom)
PIN_LEAST = {"right": 0.22, "bottom": 0.22}  # dragging the frame's grip stops here
GAP = 8  # px of shot between the frame and the window edge, and between the frame and the shot's own panels
DIVIDER = 1  # px hairline between two groups inside a frame
TAB_H = 32  # the tab row at the top of each group (one 32 px target per tab)


def can_pin(width: int) -> bool:
    return int(width) >= PIN_MIN_W


def pin_most(edge: str, width: int, height: int) -> float:
    """The largest share the frame may take so the shot keeps SHOT_FLOOR of the window (margins included)."""
    if edge == "right":
        return max(0.0, 1.0 - SHOT_FLOOR - 2 * GAP / max(1, width))
    return max(0.0, 1.0 - SHOT_FLOOR - 2 * GAP / max(1, height))


def clamp_share(edge: str, share: float, width: int, height: int) -> float:
    return max(PIN_LEAST[edge], min(float(share), pin_most(edge, width, height)))


@dataclass(frozen=True)
class PinLayout:
    frame: QRect  # the one frame
    shot: QRect  # what the shot keeps: the Ls, floating cards and the camera framing all live in here
    groups: tuple[QRect, ...]  # each group's body (below its tab row)
    tabs: tuple[QRect, ...]  # each group's tab row
    dividers: tuple[QRect, ...]  # hairlines between groups


def pin_layout(width: int, height: int, edge: str, share: float, rail_right: int,
               splits: tuple[float, ...] = ()) -> PinLayout:
    """Where the frame, its groups and the shot go for a window of ``width`` x ``height``.

    ``share``: the frame's part of the width (right) or height (bottom), clamped to the shot floor.
    ``rail_right``: the verb rail's right edge in window px (a bottom frame starts right of it).
    ``splits``: where each group ends inside the frame, as fractions 0..1 along the frame (len = groups - 1); an
    empty tuple means one group."""
    if edge not in EDGES:
        raise ValueError(f"edge must be one of {EDGES}, not {edge!r}")
    W, H = int(width), int(height)
    share = clamp_share(edge, share, W, H)
    if edge == "right":
        fw = int(round(W * share))
        frame = QRect(W - GAP - fw, GAP, fw, H - 2 * GAP)
        shot = QRect(0, 0, frame.left() - GAP, H)
    else:
        fh = int(round(H * share))
        left = max(GAP, int(rail_right) + GAP)
        frame = QRect(left, H - GAP - fh, W - GAP - left, fh)
        shot = QRect(0, 0, W, frame.top() - GAP)
    cuts = [0.0, *sorted(max(0.1, min(0.9, float(s))) for s in splits), 1.0]
    groups, tabs, dividers = [], [], []
    for a, b in zip(cuts, cuts[1:]):
        if edge == "right":  # stacked top to bottom
            y0 = frame.top() + int(round(frame.height() * a))
            y1 = frame.top() + int(round(frame.height() * b))
            cell = QRect(frame.left(), y0, frame.width(), y1 - y0)
        else:  # in a row left to right
            x0 = frame.left() + int(round(frame.width() * a))
            x1 = frame.left() + int(round(frame.width() * b))
            cell = QRect(x0, frame.top(), x1 - x0, frame.height())
        if a > 0.0:  # a hairline where this group starts
            dividers.append(QRect(cell.left(), cell.top(), cell.width(), DIVIDER) if edge == "right"
                            else QRect(cell.left(), cell.top(), DIVIDER, cell.height()))
            cell = cell.adjusted(0, DIVIDER, 0, 0) if edge == "right" else cell.adjusted(DIVIDER, 0, 0, 0)
        tabs.append(QRect(cell.left(), cell.top(), cell.width(), TAB_H))
        groups.append(QRect(cell.left(), cell.top() + TAB_H, cell.width(), max(0, cell.height() - TAB_H)))
    return PinLayout(frame, shot, tuple(groups), tuple(tabs), tuple(dividers))


def shot_share(lay: PinLayout, width: int, height: int) -> float:
    return lay.shot.width() * lay.shot.height() / max(1, width * height)


def view_shift(window: QRect, shot: QRect) -> tuple[int, int]:
    """Screen px to move the framed subject by so it sits in the middle of the shot instead of the window."""
    return (shot.center().x() - window.center().x(), shot.center().y() - window.center().y())


@dataclass
class Bench:
    """One verb's arrangement. ``groups``: the pinned frame's groups, each a list of panel names (tabs); ``active``:
    the shown tab of each group; ``floating``: panels open as floating cards; ``edge`` None: nothing pinned."""

    edge: str | None = None
    share: float = 0.0
    groups: list[list[str]] = field(default_factory=list)
    active: list[str] = field(default_factory=list)
    splits: list[float] = field(default_factory=list)
    floating: list[str] = field(default_factory=list)
    page: str = "Lens"  # the sidebar's page this verb opens ("" = the sidebar hidden)
    map_card: bool = False  # Terrain: the map as a lit inset card top-right of the shot
    # "Send to a window": the frame's groups live in a window of their own (second monitor) until it closes; the
    # edge they came from, and where the window sat (x, y, w, h), so closing puts them back and reopening finds it
    window: list[list[str]] = field(default_factory=list)
    window_edge: str | None = None
    window_geom: list[int] = field(default_factory=list)

    def in_window(self) -> list[str]:
        return [n for g in self.window for n in g]

    def pinned(self) -> list[str]:
        return [n for g in self.groups for n in g]

    def to_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True)

    @staticmethod
    def from_json(text: str) -> Bench | None:
        try:
            d = json.loads(text)
            b = Bench(**{k: d[k] for k in ("edge", "share", "groups", "active", "splits", "floating", "page", "map_card",
                                                   "window", "window_edge", "window_geom")
                         if k in d})
        except (TypeError, ValueError, KeyError):
            return None
        if b.edge not in (None, *EDGES) or not isinstance(b.groups, list):
            return None
        # panels that live in the sidebar now (benches saved before 2026-12-23 pinned them) leave the frame
        b.groups = [[str(n) for n in g if str(n) not in SIDE] for g in b.groups if isinstance(g, list)]
        b.groups = [g for g in b.groups if g]
        if not b.groups:
            b.edge = None
        b.active = [a if a in g else g[0] for a, g in zip([*map(str, b.active), *[""] * len(b.groups)], b.groups)]
        b.splits = [float(s) for s in b.splits][: max(0, len(b.groups) - 1)]
        b.floating = [str(n) for n in b.floating if str(n) not in SIDE]
        b.page = b.page if b.page == "" or b.page in SIDE else "Lens"
        b.window = [w for w in ([str(n) for n in g if str(n) not in SIDE] for g in b.window if isinstance(g, list)) if w] \
            if isinstance(b.window, list) else []
        if b.window_edge not in (None, *EDGES):
            b.window_edge = None
        geom = b.window_geom if isinstance(b.window_geom, list) else []
        b.window_geom = [int(v) for v in geom][:4] if len(geom) == 4 else []
        if b.edge is None:
            b.groups, b.active, b.splits = [], [], []
        return b


# Shipped benches. Verbs not listed are pure Stage: nothing pinned, the object's settings in the sidebar.
DEFAULT_BENCHES: dict[str, Bench] = {
    "Simulate": Bench("bottom", PIN_DEFAULT["bottom"], [["Graph", "Spreadsheet", "Curves"]], ["Graph"], []),
    "Terrain": Bench("bottom", 0.34, [["Graph", "Spreadsheet"]], ["Graph"], [], page="Terrain",
                     map_card=True),
    "Animate": Bench("bottom", PIN_DEFAULT["bottom"], [["Timeline"], ["Curves"]], ["Timeline", "Curves"], [0.58]),
    "Paint": Bench("bottom", 0.34, [["Graph"]], ["Graph"], []),
    "Render": Bench(floating=["Timeline"], page="Render"),
    "Light": Bench(page="Lighting"),
    "Muscles": Bench(page="Muscles"),
    "Pose": Bench(page="Pose"),
}


def default_bench(verb: str) -> Bench:
    b = DEFAULT_BENCHES.get(verb)
    return Bench() if b is None else Bench.from_json(b.to_json()) or Bench()


__all__ = ["DEFAULT_BENCHES", "EDGES", "GAP", "PIN_DEFAULT", "PIN_MIN_W", "SHOT_FLOOR", "TAB_H", "Bench", "PinLayout",
           "can_pin", "clamp_share", "default_bench", "pin_layout", "pin_most", "shot_share", "view_shift"]
