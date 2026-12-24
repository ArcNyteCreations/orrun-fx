# SPDX-License-Identifier: GPL-3.0-or-later
"""Where the sun, the Moon and the stars stand for a place and a moment (J. Meeus, *Astronomical Algorithms*, 2nd ed.,
1998: chapters 12, 13, 22, 25, 47 and 48 with the Moon's largest terms). Good to about 0.01 degrees for the sun and 0.1 for
the Moon between 1900 and 2100, far under what a picture shows. Plain math: no data, nothing downloaded."""

from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta

AU, EARTH, MOON_R = 149597870.7, 6378.14, 1737.4  # km

# Meeus table 47.A and 47.B, largest terms: multiples of D, M, M', F; 1e-6 degrees of longitude, 1e-3 km of distance
_LR = ((0, 0, 1, 0, 6288774, -20905355), (2, 0, -1, 0, 1274027, -3699111), (2, 0, 0, 0, 658314, -2955968),
       (0, 0, 2, 0, 213618, -569925), (0, 1, 0, 0, -185116, 48888), (0, 0, 0, 2, -114332, -3149),
       (2, 0, -2, 0, 58793, 246158), (2, -1, -1, 0, 57066, -152138), (2, 0, 1, 0, 53322, -170733),
       (2, -1, 0, 0, 45758, -204586), (0, 1, -1, 0, -40923, -129620), (1, 0, 0, 0, -34720, 108743),
       (0, 1, 1, 0, -30383, 104755), (2, 0, 0, -2, 15327, 10321), (0, 0, 1, 2, -12528, 0), (0, 0, 1, -2, 10980, 79661),
       (4, 0, -1, 0, 10675, -34782), (0, 0, 3, 0, 10034, -23210), (4, 0, -2, 0, 8548, -21636), (2, 1, -1, 0, -7888, 24208),
       (2, 1, 0, 0, -6766, 30824), (1, 0, -1, 0, -5163, -8379), (1, 1, 0, 0, 4987, -16675), (2, -1, 1, 0, 4036, -12831),
       (2, 0, 2, 0, 3994, -10445), (4, 0, 0, 0, 3861, -11650), (2, 0, -3, 0, 3665, 14403))
_B = ((0, 0, 0, 1, 5128122), (0, 0, 1, 1, 280602), (0, 0, 1, -1, 277693), (2, 0, 0, -1, 173237), (2, 0, -1, 1, 55413),
      (2, 0, -1, -1, 46271), (2, 0, 0, 1, 32573), (0, 0, 2, 1, 17198), (2, 0, 1, -1, 9266), (0, 0, 2, -1, 8822),
      (2, -1, 0, -1, 8216), (2, 0, -2, -1, 4324), (2, 0, 1, 1, 4200))


def julian(when: datetime) -> float:
    """The Julian day of a moment (its own time zone; none = UTC)."""
    t = when if when.tzinfo else when.replace(tzinfo=UTC)
    return 2440587.5 + (t - datetime(1970, 1, 1, tzinfo=UTC)).total_seconds() / 86400.0


def moment(date: str, time: str, utc_offset: float) -> datetime:
    """``date`` "2026-06-21" and ``time`` "21:30" by a clock ``utc_offset`` hours ahead of UTC."""
    try:
        t = datetime.fromisoformat(f"{date}T{time}")
    except ValueError:
        raise ValueError(f'date is like "2026-06-21" and time like "21:30", not {date!r} {time!r}') from None
    if t.tzinfo is not None:
        raise ValueError("give the clock's zone as utc_offset (hours), not inside the time")
    return t.replace(tzinfo=UTC) - timedelta(hours=utc_offset)


def sidereal(jd: float, longitude: float) -> float:
    """Local sidereal time in degrees (12.4)."""
    t = (jd - 2451545.0) / 36525.0
    return (280.46061837 + 360.98564736629 * (jd - 2451545.0) + 0.000387933 * t * t + longitude) % 360.0


def _centuries(jd: float) -> float:
    return (jd + 69.0 / 86400.0 - 2451545.0) / 36525.0  # dynamical time is about 69 s ahead of UTC this century


def sun_ecliptic(jd: float) -> tuple[float, float]:
    """The sun's apparent longitude [deg] and distance [km]."""
    t = _centuries(jd)
    m = math.radians(357.52911 + 35999.05029 * t - 0.0001537 * t * t)
    e = 0.016708634 - 0.000042037 * t
    c = (1.914602 - 0.004817 * t) * math.sin(m) + (0.019993 - 0.000101 * t) * math.sin(2 * m) + 0.000289 * math.sin(3 * m)
    r = 1.000001018 * (1 - e * e) / (1 + e * math.cos(m + math.radians(c)))
    om = math.radians(125.04 - 1934.136 * t)
    return (280.46646 + 36000.76983 * t + 0.0003032 * t * t + c - 0.00569 - 0.00478 * math.sin(om)) % 360.0, r * AU


def moon_ecliptic(jd: float) -> tuple[float, float, float]:
    """The Moon's longitude and latitude [deg] and distance [km] from the Earth's centre."""
    t = _centuries(jd)
    lp = 218.3164477 + 481267.88123421 * t - 0.0015786 * t * t
    d = 297.8501921 + 445267.1114034 * t - 0.0018819 * t * t
    m = 357.5291092 + 35999.0502909 * t - 0.0001536 * t * t
    mp = 134.9633964 + 477198.8675055 * t + 0.0087414 * t * t
    f = 93.2720950 + 483202.0175233 * t - 0.0036539 * t * t
    e = 1 - 0.002516 * t - 0.0000074 * t * t
    lon = dist = lat = 0.0
    for a, b, c, g, sl, sr in _LR:
        x = math.radians(a * d + b * m + c * mp + g * f)
        w = e ** abs(b)
        lon += w * sl * math.sin(x)
        dist += w * sr * math.cos(x)
    for a, b, c, g, sb in _B:
        lat += e ** abs(b) * sb * math.sin(math.radians(a * d + b * m + c * mp + g * f))
    a1, a2 = math.radians(119.75 + 131.849 * t), math.radians(53.09 + 479264.290 * t)
    lon += 3958 * math.sin(a1) + 1962 * math.sin(math.radians(lp - f)) + 318 * math.sin(a2)
    lat += -2235 * math.sin(math.radians(lp)) + 127 * math.sin(math.radians(lp - mp))
    nut = -0.00478 * math.sin(math.radians(125.04 - 1934.136 * t))
    return (lp + lon * 1e-6 + nut) % 360.0, lat * 1e-6, 385000.56 + dist / 1000.0


def _horizontal(jd: float, lon: float, lat: float, latitude: float, turn: float) -> tuple[float, float, float]:
    """An ecliptic direction [deg] as (east, north, up)."""
    eps = math.radians(23.4392911 - 0.0130042 * _centuries(jd) + 0.00256 * math.cos(math.radians(125.04 - 1934.136 * _centuries(jd))))
    o, b = math.radians(lon), math.radians(lat)
    x, y, z = math.cos(b) * math.cos(o), math.cos(b) * math.sin(o), math.sin(b)
    y, z = y * math.cos(eps) - z * math.sin(eps), y * math.sin(eps) + z * math.cos(eps)
    s, p = math.radians(turn), math.radians(latitude)
    south = x * math.cos(s) + y * math.sin(s)  # along the equator's highest point
    east = y * math.cos(s) - x * math.sin(s)
    return east, math.cos(p) * z - math.sin(p) * south, math.sin(p) * z + math.cos(p) * south


def _altaz(v) -> tuple[float, float]:
    n = math.sqrt(sum(x * x for x in v))
    return math.degrees(math.asin(v[2] / n)), math.degrees(math.atan2(v[0], v[1])) % 360.0


def refraction(elevation: float) -> float:
    """How much higher [deg] something stands than it would without air (Saemundsson; none well under the horizon)."""
    if elevation < -1.5:
        return 0.0
    return 1.02 / math.tan(math.radians(elevation + 10.3 / (elevation + 5.11))) / 60.0


def sky_at(latitude: float, longitude: float, when: datetime) -> dict:
    """The sun ("sun": azimuth, elevation, size), the Moon ("moon": the same, with phase, tilt and roll as
    ``orrunfx.look.Moon`` has them) and the star map's ``turn`` at a place (north and east positive)."""
    jd = julian(when)
    turn = sidereal(jd, longitude)
    sl, sr = sun_ecliptic(jd)
    sun = _horizontal(jd, sl, 0.0, latitude, turn)
    ml, mb, mr = moon_ecliptic(jd)
    c = _horizontal(jd, ml, mb, latitude, turn)
    moon = (c[0] * mr, c[1] * mr, c[2] * mr - EARTH)  # as seen from the ground, not from the Earth's centre
    dist = math.sqrt(sum(x * x for x in moon))
    u = [x / dist for x in moon]
    to_sun = [sun[i] * sr - moon[i] for i in range(3)]
    r = math.sqrt(sum(x * x for x in to_sun))
    cos_i = -sum(a * b for a, b in zip(u, to_sun, strict=True)) / r  # the phase angle: sun, Moon, us
    a = math.pi - math.acos(max(-1.0, min(1.0, cos_i)))  # 0 new, pi full
    # the disc's right and up
    h = math.hypot(u[0], u[1]) or 1e-12
    right = (u[1] / h, -u[0] / h, 0.0)
    up = (-u[0] * u[2] / h, -u[1] * u[2] / h, h)

    def angle(v) -> float:
        return math.degrees(math.atan2(sum(p * q for p, q in zip(v, up, strict=True)), sum(p * q for p, q in zip(v, right, strict=True))))

    waxing = (ml - sl) % 360.0 < 180.0
    lit = angle(to_sun)
    pole = _horizontal(jd, 0.0, 90.0, latitude, turn)  # the Moon's axis stands within 1.6 degrees of the ecliptic's
    el, az = _altaz(moon)
    sel, saz = _altaz(sun)

    def wrap(x):
        return (x + 180.0) % 360.0 - 180.0

    return {
        "turn": turn,
        "sun": {"azimuth": saz, "elevation": sel + refraction(sel), "size": 2 * math.degrees(math.asin(695700.0 / sr))},
        "moon": {"azimuth": az, "elevation": el + refraction(el), "size": 2 * math.degrees(math.asin(MOON_R / dist)),
                 "phase": a / (2 * math.pi) if waxing else 1.0 - a / (2 * math.pi),
                 "tilt": wrap(lit if waxing else lit - 180.0), "roll": wrap(angle(pole) - 90.0),
                 "lit": (1.0 + cos_i) / 2.0},
    }
