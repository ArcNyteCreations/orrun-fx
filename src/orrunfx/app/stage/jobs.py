"""The Jobs chip's list (bible section 2, "right stack and jobs"): what runs in the background right now.

Cooks, bakes, final renders, wedges, playblasts and agent scripts each show as one row with what it is doing and,
where it can be stopped, a Stop. The chip on the bottom arm is hidden while nothing runs.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass


@dataclass(frozen=True)
class Job:
    kind: str  # "cook", "bake", "render", "wedge", "playblast", "agent"
    text: str  # one line: what it is doing now
    stop: Callable[[], object] | None = None  # None: it cannot be stopped from here


def jobs_now(win) -> list[Job]:
    """The background work of a main window, oldest kind first. Reads only; never starts or stops anything."""
    out: list[Job] = []
    bake = getattr(win, "_baking", None)
    cook = getattr(win, "cooking", None)
    if bake is not None:
        out.append(Job("bake", f"Baking  {bake.get('done', 0)} / {bake.get('end', 0)}", win.cancel_cook))
    elif cook is not None:
        out.append(Job("cook", f"Cooking to frame {cook.get('target')}", win.cancel_cook))
    fr = getattr(win, "_final_render", None)
    if fr is not None and fr.busy():
        n = len(getattr(fr, "jobs", []) or [])
        out.append(Job("render", "Final render" + (f"  ·  {n} frames" if n > 1 else ""), fr.stop))
    wr = getattr(win, "wedge_run", None)
    if wr is not None and not getattr(wr, "cancelled", False):
        total = len(wr.plan.values)
        out.append(Job("wedge", f"Wedge {wr.plan.label}  {min(wr.i, total)} / {total}", wr.cancel))
    pb = getattr(win, "_playblast", None)
    if pb is not None and not getattr(pb, "done", True):
        out.append(Job("playblast", "Playblast", pb.cancel))
    ap = getattr(win, "agent_panel", None)
    if ap is not None and not ap.progress_text.isHidden():
        out.append(Job("agent", ap.progress_text.text()))
    return out


def chip_text(jobs: list[Job]) -> str:
    if not jobs:
        return ""
    return jobs[0].text if len(jobs) == 1 else f"{len(jobs)} jobs"


__all__ = ["Job", "chip_text", "jobs_now"]
