# SPDX-License-Identifier: GPL-3.0-or-later
"""Cooked grooms the hair solver simulates, kept in memory by key (docs/HAIR.md, H7b).

A scene's HairObject holds only settings and the key of its groom: a groom's fibres and its body's distance
field are megabytes, cooked by the graph, and never go into scene files or the undo history. The Hair Object
node puts them here as it cooks; the hair solver takes them from here when it builds. The last few grooms
are kept, so undo and redo between grooms does not cook again.
"""

from __future__ import annotations

from collections import OrderedDict

KEEP = 16  # grooms kept in memory
_GROOMS: OrderedDict[str, tuple] = OrderedDict()


def put(key: str, fibres, body=None) -> None:
    _GROOMS[key] = (fibres, body)
    _GROOMS.move_to_end(key)
    while len(_GROOMS) > KEEP:
        _GROOMS.popitem(last=False)


def get(key: str):
    """(fibres: Strands, body: SdfGrid | None), or None when no cook made this groom in this session."""
    got = _GROOMS.get(key)
    if got is not None:
        _GROOMS.move_to_end(key)
    return got
