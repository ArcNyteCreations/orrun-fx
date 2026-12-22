# SPDX-License-Identifier: GPL-3.0-or-later
"""The still, layered sky a weather sim starts from (a "sounding"): temperature, moisture, pressure and wind by
height, in hydrostatic balance. The solver keeps only the differences from it (docs/WEATHER.md). No GPU code.

Published profiles: ``storm`` is Weisman and Klemp's 1982 supercell sounding; ``fair`` is BOMEX's trade-wind cumulus
(Siebesma et al. 2003); ``rain`` and ``snow`` are a deep moist layer at a mild and a freezing ground temperature,
which slow large-scale lift turns into a rain or snow cloud; ``clear`` is a dry stable sky.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

G = 9.81
RD = 287.04  # J/(kg K), dry air
RV = 461.5  # water vapour
CP = 1004.0
LV = 2.501e6  # J/kg, condensation at 0 C
LS = 2.834e6  # deposition
P00 = 1.0e5  # Pa
KAPPA = RD / CP
EPS = RD / RV
T_FREEZE = 273.16
T_ICE = 253.16  # cloud is all ice below this, all water above T_FREEZE (Khairoutdinov and Randall 2003)
# falling water is snow below, rain above, a mix between (half and half near 1 C at the ground: Jennings et al. 2018)
T_SNOW, T_RAIN = 273.15, 275.15


def e_water(T):
    """Saturation vapour pressure over water [Pa] (Bolton 1980)."""
    T = np.asarray(T, np.float64)
    return 611.2 * np.exp(17.67 * (T - 273.15) / (T - 29.65))


def e_ice(T):
    """Saturation vapour pressure over ice [Pa] (Magnus form, Murray 1967)."""
    T = np.asarray(T, np.float64)
    return 610.78 * np.exp(21.875 * (T - 273.16) / (T - 7.66))


def liquid_share(T):
    """How much of the cloud is water (the rest is ice)."""
    return np.clip((np.asarray(T, np.float64) - T_ICE) / (T_FREEZE - T_ICE), 0.0, 1.0)


def rain_share(T):
    """How much of what falls is rain (the rest is snow)."""
    return np.clip((np.asarray(T, np.float64) - T_SNOW) / (T_RAIN - T_SNOW), 0.0, 1.0)


def rimed_share(T, water):
    """How much of the frozen water that falls is soft hail, which drops like rain, for ``water`` kg of it in a cubic
    metre (weather.slang ``falling``; the temperature law is Khairoutdinov and Randall 2003's)."""
    t = np.clip((np.asarray(water, np.float64) - 0.5e-3) / 1.5e-3, 0.0, 1.0)
    return np.clip((np.asarray(T, np.float64) - 223.16) / 60.0, 0.0, 1.0) * t * t * (3.0 - 2.0 * t)


def latent(T):
    a = liquid_share(T)
    return a * LV + (1.0 - a) * LS


def q_sat(T, p):
    """Saturation mixing ratio [kg/kg], water and ice blended by temperature."""
    a = liquid_share(T)

    def q(e):
        e = np.minimum(e, 0.5 * np.asarray(p, np.float64))  # thin cold air high up: never past boiling
        return EPS * e / (p - e)

    return a * q(e_water(T)) + (1.0 - a) * q(e_ice(T))


def saturate(theta, qv, qc, p, steps: int = 12):
    """Move water between vapour and cloud until the air is just saturated or the cloud is gone, with the heat it
    takes or gives (the numpy twin of weather.slang ``wx_micro``'s adjustment). Returns (theta, qv, qc)."""
    pi = (p / P00) ** KAPPA
    th0, qv0, qc0 = (np.asarray(x, np.float64) for x in (theta, qv, qc))
    d = np.zeros(np.broadcast(th0, qv0, qc0, p).shape)
    L = latent(th0 * pi)
    for _ in range(steps):
        T = th0 * pi + L / CP * d
        qs = q_sat(T, p)
        h = 0.01
        dqs = (q_sat(T + h, p) - q_sat(T - h, p)) / (2 * h)
        d = np.clip(d + (qv0 - d - qs) / (1.0 + dqs * L / CP), -qc0, qv0)
    return th0 + L / CP / pi * d, qv0 - d, qc0 + d


def ascend(theta: float, qt: float, p):
    """Air lifted through the pressures ``p`` keeping its water: (theta, vapour, cloud) at each. Level by level, as
    the solver moves it, because the latent heat depends on the temperature it is given off at."""
    out = np.zeros((3, len(p)))
    a, b, c = float(theta), float(qt), 0.0
    for k, pk in enumerate(np.asarray(p, np.float64)):
        a, b, c = (float(x) for x in saturate(a, b, c, pk, 4))
        out[:, k] = a, b, c
    return out


@dataclass
class Sounding:
    """Profiles at heights ``z`` [m] above the domain's floor: potential temperature, vapour, cloud water and wind;
    ``p0`` is the pressure at the floor."""

    z: np.ndarray
    theta: np.ndarray
    qv: np.ndarray
    p0: float = 1.0e5
    u: np.ndarray | None = None
    v: np.ndarray | None = None
    qc: np.ndarray | None = None

    def at(self, z) -> dict:
        """Hydrostatic state at heights ``z`` (sorted, from the floor up)."""
        z = np.asarray(z, np.float64)
        top = float(max(z.max(), 0.0)) + 1.0
        n = max(2, int(math.ceil(top / 10.0)))
        zf = np.linspace(0.0, top, n + 1)  # Exner pressure integrated on a fine column
        th, qv = np.interp(zf, self.z, self.theta), np.interp(zf, self.z, self.qv)
        qc = np.zeros_like(th) if self.qc is None else np.interp(zf, self.z, self.qc)
        thv = th * (1.0 + qv / EPS) / (1.0 + qv + qc)
        f = -G / (CP * thv)
        pi = (self.p0 / P00) ** KAPPA + np.concatenate([[0.0], np.cumsum(0.5 * (f[1:] + f[:-1]) * np.diff(zf))])
        zc = np.clip(z, 0.0, None)
        P = np.interp(zc, zf, pi)
        out = {"z": z, "theta": np.interp(zc, zf, th), "qv": np.interp(zc, zf, qv), "qc": np.interp(zc, zf, qc),
               "pi": P, "p": P00 * P ** (1.0 / KAPPA)}
        out["T"] = out["theta"] * P
        out["rho"] = out["p"] / (RD * np.interp(zc, zf, thv) * P)
        zero = np.zeros_like(self.z)
        out["u"] = np.interp(zc, self.z, zero if self.u is None else self.u)
        out["v"] = np.interp(zc, self.z, zero if self.v is None else self.v)
        return out

    # -- what the air can do --------------------------------------------------------------------------------------
    def parcel(self, dz: float = 20.0, mixed: float = 500.0, warm: float = 0.0, moist: float = 0.0) -> dict:
        """Lift air from the lowest ``mixed`` metres (well mixed; ``warm`` K and ``moist`` kg/kg on top): cloud base
        ``lcl``, free rise from ``lfc`` to ``el`` [m], ``cape`` and ``cin`` [J/kg] (cloud water stays aboard),
        and ``cape_free``, the usual quoted one, without the weight of that water."""
        z = np.arange(0.0, float(self.z[-1]), dz)
        s = self.at(z)
        low = z <= mixed
        th, qt = float(s["theta"][low].mean()) + warm, float(s["qv"][low].mean()) + moist
        t, qv, qc = ascend(th, qt, s["p"])
        b = G * ((t - s["theta"]) / s["theta"] + (1.0 / EPS - 1.0) * (qv - s["qv"]) - qc)
        cloudy = np.flatnonzero(qc > 1e-7)
        out = {"lcl": float(z[cloudy[0]]) if len(cloudy) else math.inf, "lfc": math.inf, "el": 0.0, "cape": 0.0,
               "cin": 0.0, "cape_free": 0.0}
        if not len(cloudy):
            return out
        up = np.flatnonzero((b > 0) & (np.arange(len(z)) >= cloudy[0]))
        if not len(up):
            return out
        out["cape_free"] = float(np.clip((b + G * qc)[up[0]:], 0.0, None).sum() * dz)
        out["lfc"], out["el"] = float(z[up[0]]), float(z[up[-1]])
        k0, k1 = up[0], up[-1] + 1
        out["cape"] = float(np.clip(b[k0:k1], 0.0, None).sum() * dz)
        out["cin"] = float(-np.clip(b[:k0], None, 0.0).sum() * dz)
        return out


def _wind(z, speed: float, direction: float, shear: float, depth: float):
    """Wind at the ground (``speed`` m/s towards ``direction`` degrees from +x) growing by ``shear`` m/s over ``depth``."""
    s = speed + shear * np.clip(z / max(depth, 1.0), 0.0, 1.0)
    a = math.radians(direction)
    return s * math.cos(a), s * math.sin(a)


def from_humidity(z, theta, rh, p0, qv_max=1.0) -> np.ndarray:
    """Vapour of a relative humidity profile (pressure depends on the vapour, so iterate)."""
    qv = np.zeros_like(z)
    for _ in range(6):
        s = Sounding(z, theta, qv, p0).at(z)
        qv = np.minimum(rh * q_sat(s["T"], s["p"]), qv_max)
    return qv


KINDS = ("fair", "storm", "rain", "snow", "clear")


def build(kind: str, *, temperature: float | None = None, humidity: float = 1.0, wind: float = 0.0,
          wind_direction: float = 0.0, shear: float = 0.0, shear_depth: float = 6000.0, altitude: float = 0.0,
          top: float = 25000.0) -> Sounding:
    """A sounding by name. ``temperature`` [C] moves the whole profile to that ground temperature (None: its own);
    ``humidity`` scales its vapour (never past saturation); ``altitude`` [m] of the floor above the sea."""
    z = np.arange(0.0, top + 1.0, 50.0)
    p0 = P00 * (1.0 - 2.25577e-5 * altitude) ** 5.25588
    if kind == "storm":  # Weisman and Klemp 1982, eqs. 1-2, 14 g/kg in the mixed layer
        ztr, th0, thtr, Ttr = 12000.0, 300.0, 343.0, 213.0
        th = np.where(z <= ztr, th0 + (thtr - th0) * (np.minimum(z, ztr) / ztr) ** 1.25,
                      thtr * np.exp(G * (z - ztr) / (CP * Ttr)))
        rh = np.where(z <= ztr, 1.0 - 0.75 * (np.minimum(z, ztr) / ztr) ** 1.25, 0.25)
        cap = 0.014
    elif kind == "fair":  # BOMEX initial profiles to 3 km, stable and dry above so the clouds stay small
        th = np.interp(z, [0, 520, 1480, 2000, 3000], [298.7, 298.7, 302.4, 308.2, 311.85])
        th = np.where(z > 3000.0, 311.85 + 0.007 * (z - 3000.0), th)
        qt = np.interp(z, [0, 520, 1480, 2000, 3000], [0.0170, 0.0163, 0.0107, 0.0042, 0.0030])
        qt = np.where(z > 3000.0, 0.003 * np.exp(-(z - 3000.0) / 2500.0), qt)
        p0 *= 1015.0 / 1000.0
        rh, cap = None, None
    elif kind in ("rain", "snow"):  # moist, slightly stable layer to 6 km (4 km), dry above
        ground, depth = (283.0, 6000.0) if kind == "rain" else (268.0, 4000.0)
        th = ground + 0.0042 * z + np.where(z > 9000.0, 0.012 * (z - 9000.0), 0.0)
        rh = np.interp(z, [0, 300, depth, depth + 1500, 25000], [0.86, 0.95, 0.95, 0.35, 0.05])
        cap = 1.0
    elif kind == "clear":
        th = 290.0 + 0.004 * z + np.where(z > 11000.0, 0.012 * (z - 11000.0), 0.0)
        rh, cap = np.interp(z, [0, 2000, 10000, 25000], [0.55, 0.35, 0.15, 0.02]), 1.0
    else:
        raise ValueError(f"sounding must be one of {', '.join(KINDS)}, got {kind!r}")
    if rh is None:
        qv = qt
    else:
        qv = from_humidity(z, th, rh, p0, cap)
    if temperature is not None:  # the same relative humidity in warmer or colder air
        s = Sounding(z, th, qv, p0).at(z)
        r = qv / np.maximum(q_sat(s["T"], s["p"]), 1e-12)
        th = th + (temperature + 273.15 - float(s["T"][0]))
        qv = from_humidity(z, th, np.minimum(r, 1.0), p0)
    s = Sounding(z, th, qv, p0).at(z)
    qv = np.minimum(qv * humidity, 0.995 * q_sat(s["T"], s["p"]))
    u, v = _wind(z, wind, wind_direction, shear, shear_depth)
    return Sounding(z, th, qv, p0, u, v)


def neutral_moist(theta0: float = 289.85, qt: float = 0.020, p0: float = P00, top: float = 12000.0) -> Sounding:
    """Saturated air with cloud everywhere in which a lifted parcel is always as light as its surroundings (Bryan and
    Fritsch 2002's moist benchmark, for this solver's thermodynamics): heat and total water the same at every level."""
    z = np.arange(0.0, top + 1.0, 50.0)
    th, qv, qc = np.full_like(z, theta0), np.full_like(z, qt), np.zeros_like(z)
    for _ in range(12):
        s = Sounding(z, th, qv, p0, qc=qc).at(z)
        th, qv, qc = ascend(theta0, qt, s["p"])
    return Sounding(z, th, qv, p0, qc=qc)
