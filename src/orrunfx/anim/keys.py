# SPDX-License-Identifier: GPL-3.0-or-later
"""The one key helper: every key reader and writer goes through here (docs/plans/rig-foundation.md D4).

A key is stored in one of two forms, both read everywhere:

* the old list ``[frame, value, interp]`` (scene formats up to 19, and any key without handles or easing), and
* a dict ``{"f": frame, "v": value, "i": interp, "hl": [dx, dy], "hr": [dx, dy], "ht": handle type, "e": easing}``
  for keys that carry Bezier handles or an easing direction (scene format 21 on).

``value`` is a number or a list of numbers (a vector channel). ``interp`` is how the curve goes from this key to
the next one. Handles are offsets from the key in (frames, value) space: ``hl`` points back, ``hr`` forward.
Handle types (Blender's): ``auto`` and ``auto_clamped`` (worked out from the neighbours; clamped never overshoots),
``vector`` (pointing at the neighbour key), ``aligned`` and ``free`` (stored).

In memory a dict key is a :class:`Key`, which also answers ``k[0]``, ``k[1]``, ``k[2]`` like the list form, so code
that reads a key's frame, value or interpolation by index keeps working. Never unpack a key
(``f, v, i = k``); use :func:`parts`.
"""

from __future__ import annotations

import math

INTERPOLATIONS = ("constant", "linear", "smooth", "ease", "bezier")
EASINGS = ("sine", "quad", "cubic", "quart", "quint", "expo", "circ", "back", "elastic", "bounce")
EASE_MODES = ("in", "out", "in_out")
HANDLE_TYPES = ("auto", "auto_clamped", "vector", "aligned", "free")
ALL_INTERPS = INTERPOLATIONS + EASINGS
MAX_KEYS = 100_000
_FIELDS = ("f", "v", "i")
_EXTRA = ("hl", "hr", "ht", "e", "k")
KINDS = ("breakdown",)  # what an animator calls the key: a breakdown rides between the keys on either side of it


class KeyError_(ValueError):
    """A key that cannot work; the message says which and why."""


class Key(dict):
    """A dict key that also reads like ``[frame, value, interp]`` by index (``k[0]``, ``k[1]``, ``k[2]``)."""

    def __getitem__(self, item):
        if isinstance(item, int) and not isinstance(item, bool):
            return dict.__getitem__(self, _FIELDS[item])
        if isinstance(item, slice):  # like the list form: [frame, value, interpolation][item]
            return [dict.__getitem__(self, f) for f in _FIELDS][item]
        return dict.__getitem__(self, item)

    def __setitem__(self, item, value):
        if isinstance(item, int) and not isinstance(item, bool):
            item = _FIELDS[item]
        dict.__setitem__(self, item, value)

    def copy(self) -> Key:
        return Key(dict.items(self))


def _num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _value_ok(v) -> bool:
    if _num(v):
        return True
    return isinstance(v, (list, tuple)) and 0 < len(v) <= 16 and all(_num(x) for x in v)


def _pair(h, what: str) -> list:
    if not isinstance(h, (list, tuple)) or len(h) != 2 or not _num(h[0]) or not _value_ok(h[1]):
        raise KeyError_(f"a key's {what} handle is [frames, value]; got {h!r}")
    return [float(h[0]), [float(x) for x in h[1]] if isinstance(h[1], (list, tuple)) else float(h[1])]


def parts(k) -> tuple[float, object, str]:
    """(frame, value, interp) of a key in either form. A list key without interp (older rig keys) is "smooth"."""
    if isinstance(k, dict):
        return k["f"], k["v"], k.get("i", "smooth")
    return k[0], k[1], (k[2] if len(k) > 2 else "smooth")


def copy(k) -> list | Key:
    """A copy of a key in its own form (a list stays a list, a dict key keeps its handles)."""
    if isinstance(k, dict):
        return Key({n: (list(v) if isinstance(v, list) else v) for n, v in k.items()})
    return list(k)


def frame(k) -> float:
    return k["f"] if isinstance(k, dict) else k[0]


def value(k):
    return k["v"] if isinstance(k, dict) else k[1]


def interp(k) -> str:
    return parts(k)[2]


def extras(k) -> dict:
    """The handle/easing fields of a key ({} for a list key)."""
    return {n: k[n] for n in _EXTRA if isinstance(k, dict) and n in k}


def make(frame_: float, value_, interp_: str = "smooth", **extra) -> list | Key:
    """A checked key: the list form when it has no handles or easing (old files stay byte-identical), else a Key."""
    if not _num(frame_):
        raise KeyError_(f"a key's frame must be a finite number; got {frame_!r}")
    if not _value_ok(value_):
        raise KeyError_(f"a key's value must be a finite number or a list of them; got {value_!r}")
    if interp_ not in ALL_INTERPS:
        raise KeyError_(f"key interpolation must be one of {', '.join(ALL_INTERPS)}; got {interp_!r}")
    val = list(value_) if isinstance(value_, (list, tuple)) else value_
    ex = {n: extra[n] for n in _EXTRA if extra.get(n) is not None}
    unknown = set(extra) - set(_EXTRA)
    if unknown:
        raise KeyError_(f"unknown key fields {sorted(unknown)}; a key has f, v, i, hl, hr, ht, e, k")
    if not ex:
        return [frame_, val, interp_]
    for n in ("hl", "hr"):
        if n in ex:
            ex[n] = _pair(ex[n], "left" if n == "hl" else "right")
            if (n == "hl" and ex[n][0] > 0) or (n == "hr" and ex[n][0] < 0):
                raise KeyError_(f"a key's {'left' if n == 'hl' else 'right'} handle must point "
                                f"{'back' if n == 'hl' else 'forward'} in time; got {ex[n]!r}")  # fmt: skip
    if "ht" in ex and ex["ht"] not in HANDLE_TYPES:
        raise KeyError_(f"handle type must be one of {', '.join(HANDLE_TYPES)}; got {ex['ht']!r}")
    if "e" in ex and ex["e"] not in EASE_MODES:
        raise KeyError_(f"easing direction must be one of {', '.join(EASE_MODES)}; got {ex['e']!r}")
    if "k" in ex and ex["k"] not in KINDS:
        raise KeyError_(f"a key's kind is {', '.join(KINDS)} or left out; got {ex['k']!r}")
    return Key(f=frame_, v=val, i=interp_, **ex)


def mark(k, kind: str | None) -> list | Key:
    """``k`` as a breakdown (``kind`` "breakdown") or an ordinary key (None)."""
    return make(frame(k), value(k), interp(k), **{**extras(k), "k": kind})


def normalize(k) -> list | Key:
    """Any key form -> a checked key (list or Key)."""
    if isinstance(k, dict):
        if "f" not in k or "v" not in k:
            raise KeyError_(f"a key dict has at least f (frame) and v (value); got {k!r}")
        unknown = set(k) - set(_FIELDS) - set(_EXTRA)
        if unknown:
            raise KeyError_(f"unknown key fields {sorted(unknown)}; a key has f, v, i, hl, hr, ht, e, k")
        return make(k["f"], k["v"], k.get("i", "smooth"), **{n: k.get(n) for n in _EXTRA})
    if isinstance(k, (list, tuple)) and len(k) in (2, 3):
        return make(k[0], k[1], k[2] if len(k) > 2 else "smooth")
    raise KeyError_(f"a keyframe is [frame, value, interpolation] or a key dict; got {k!r}")


def check(keys, *, allow_vectors: bool = True) -> list:
    """A checked, frame-sorted copy of ``keys`` (any form). Refuses two keys on one frame."""
    if not isinstance(keys, (list, tuple)) or len(keys) > MAX_KEYS:
        raise KeyError_("keyframes are a list of [frame, value, interpolation] (or key dicts)")
    out, seen = [], set()
    for k in keys:
        n = normalize(k)
        f = frame(n)
        if f in seen:
            raise KeyError_(f"two keyframes at frame {f}")
        if not allow_vectors and not _num(value(n)):
            raise KeyError_(f"keyframe {k!r}: value must be a finite number")
        seen.add(f)
        out.append(n)
    out.sort(key=frame)
    return out


def set_key(keys, frame_: float, value_, interp_: str | None = None, **extra) -> list:
    """``keys`` with a key at ``frame_`` set to ``value_``. A key already there keeps its interpolation, handles
    and easing unless new ones are given (so a value edit never drops handles); ``interp_`` None keeps the old
    one or uses "smooth"."""
    old = next((k for k in keys if frame(k) == frame_), None)
    ex = extras(old) if old is not None else {}
    ex.update({n: v for n, v in extra.items() if v is not None})
    it = interp_ if interp_ is not None else (interp(old) if old is not None else "smooth")
    new = make(frame_, value_, it, **ex)
    out = [k for k in keys if frame(k) != frame_] + [new]
    if len(out) > MAX_KEYS:
        raise KeyError_(f"a channel holds at most {MAX_KEYS} keyframes")
    return sorted(out, key=frame)


CLASSIC = ("constant", "linear", "smooth", "ease")


def legacy_interp(keys, frame_: float, interp_: str | None) -> str | None:
    """The interpolation an old command's default ("smooth") means on ``keys``: None (keep it) where a key already at
    ``frame_`` has a Bezier or easing curve, so re-keying a value from the app never flattens its shape."""
    old = next((k for k in keys if frame(k) == frame_), None)
    if interp_ == "smooth" and old is not None and interp(old) not in CLASSIC:
        return None
    return interp_


def move_key(keys, old_frame: float, new_frame: float) -> list:
    """``keys`` with the key at ``old_frame`` moved to ``new_frame`` (value, interp, handles kept)."""
    k = next((k for k in keys if frame(k) == old_frame), None)
    if k is None:
        raise KeyError_(f"no key at frame {old_frame}")
    if old_frame != new_frame and any(frame(x) == new_frame for x in keys):
        raise KeyError_(f"a key is already at frame {new_frame}")
    _, v, it = parts(k)
    moved = make(new_frame, v, it, **extras(k))
    return sorted([x for x in keys if frame(x) != old_frame] + [moved], key=frame)


def delete_key(keys, frame_: float) -> list:
    return [k for k in keys if frame(k) != frame_]


def component(keys, i: int) -> list:
    """One component of a vector channel as a scalar channel (handles' value offsets are per component when the
    handle's dy is a list; else shared)."""
    out = []
    for k in keys:
        f, v, it = parts(k)
        ex = extras(k)
        for n in ("hl", "hr"):
            if n in ex and isinstance(ex[n][1], (list, tuple)):
                ex[n] = [ex[n][0], ex[n][1][i]]
        out.append(make(f, v[i] if isinstance(v, (list, tuple)) else v, it, **ex))
    return out


def scale_time(keys, factor: float, origin: float = 0.0) -> list:
    """Keys retimed by ``factor`` about ``origin`` (an fps change rescales frames; handle dx scales too)."""
    out = []
    for k in keys:
        f, v, it = parts(k)
        ex = extras(k)
        for n in ("hl", "hr"):
            if n in ex:
                ex[n] = [ex[n][0] * factor, ex[n][1]]
        out.append(make(origin + (f - origin) * factor, v, it, **ex))
    return sorted(out, key=frame)
