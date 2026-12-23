# SPDX-License-Identifier: GPL-3.0-or-later
# From Cycles' kernel/svm/radial_tiling_shared.h, SPDX-FileCopyrightText: 2024-2025 Blender Authors, Apache-2.0.
"""Blender's Radial Tiling (a rounded polygon and its slices) in point code, run by NumPy and on the graphics card alike.

``out_`` is: how far out in polygons, how far along the side, the side's half width, and the angle of the slice's middle.
``$round`` 0 is a polygon, 1 a circle; ``$sides`` may be a fraction, then the last slice is narrower."""

CODE = """
a_ = 0
abis = 0
ax = 0
bevel = 0
cb = 0
eff = 0
flat = 0
half_ = 0
ibevel = 0
iflat = 0
l_ = 0
lc = 0
len_ = 0
lhalf = 0
ll = 0
lr = 0
lrl = 0
lstep = 0
mid = vec(0, 0)
n1 = 0
n2 = 0
n3 = 0
near = 0
obevel = 0
oflat = 0
osp = 0
out_ = vec(0, 0, 0, 0)
outer = vec(0, 0)
par = 0
rad = 0
ratio = 0
seg = 0
sp = 0
step_ = 0
unit = 0
len_ = sqrt(($at.x) ** 2 + ($at.y) ** 2)
if fract($sides) == 0.0:
  ax = atan2($at.y, $at.x) + ($at.y < 0.0) * tau
  half_ = pi / $sides
  step_ = 2.0 * half_
  seg = floor(ax / step_)
  a_ = ax - seg * step_
  if $round == 0.0:
    l_ = len_ * cos(half_ - a_)
    par = l_ * tan(abs(half_ - a_))
    if a_ < half_:
      par *= -1.0
    if $normal and ($sides != 2.0):
      par /= l_ * tan(half_)
    unit = where($sides != 2.0, tan(half_), 0.0)
    out_ = vec(l_, par, unit, seg * step_ + half_)
  elif $round == 1.0:
    par = abs(half_ - a_)
    if a_ < half_:
      par *= -1.0
    if $normal:
      par /= half_
    out_ = vec(len_, par, half_, seg * step_ + half_)
  else:
    bevel = half_ - atan((1.0 - $round) * tan(half_))
    flat = half_ - bevel
    if (a_ >= step_ - bevel) or (a_ < bevel):
      near = a_ - (a_ > half_) * step_
      lc = (1.0 - $round) / cos(half_)
      lr = cos(near) * lc + sqrt((cos(near) * lc) ** 2 + ($round) ** 2 - (lc) ** 2)
      l_ = len_ / lr
      sp = (1.0 - $round) * bevel
      cb = bevel - abs(near)
      par = len_ * sin(flat)
      if cb < sp:
        par += len_ * cos(flat) * cb + 0.5 * (1.0 - len_ * cos(flat)) * (cb) ** 2 / sp
      else:
        par += sp * (0.5 * len_ * cos(flat) - 0.5) + cb
      if a_ < half_:
        par *= -1.0
      if $normal:
        n1 = l_ * tan(flat) + sp * (0.5 * l_ + 0.5) + $round * bevel
        n2 = len_ * sin(flat) + sp * (0.5 * len_ * cos(flat) + 0.5) + $round * bevel
        par /= mix(n1, n2, cb / bevel)
      unit = tan(flat) + sp + $round * bevel
      out_ = vec(l_, par, unit, seg * step_ + half_)
    else:
      l_ = len_ * cos(half_ - a_)
      sp = (1.0 - $round) * bevel
      par = l_ * tan(abs(half_ - a_))
      if a_ < half_:
        par *= -1.0
      if $normal:
        n1 = l_ * tan(flat) + sp * (0.5 * l_ + 0.5) + $round * bevel
        par /= n1
      unit = tan(flat) + sp + $round * bevel
      out_ = vec(l_, par, unit, seg * step_ + half_)
else:
  if $round == 0.0:
    ax = atan2($at.y, $at.x) + ($at.y < 0.0) * tau
    half_ = pi / $sides
    step_ = 2.0 * half_
    seg = floor(ax / step_)
    a_ = ax - seg * step_
    lhalf = pi - floor($sides) * half_
    lstep = 2.0 * lhalf
    if ax < tau - lstep:
      l_ = len_ * cos(half_ - a_)
      par = l_ * tan(abs(half_ - a_))
      if a_ < half_:
        par *= -1.0
      if $normal:
        par /= l_ * tan(half_)
      unit = tan(half_)
      out_ = vec(l_, par, unit, seg * step_ + half_)
    else:
      ratio = cos(half_) / cos(lhalf)
      ll = len_ * cos(lhalf - a_)
      l_ = ratio * ll
      par = ratio * ll * tan(abs(lhalf - a_))
      if a_ < lhalf:
        par *= -1.0
      if $normal:
        par /= ratio * ll * tan(lhalf)
      unit = tan(lhalf)
      out_ = vec(l_, par, unit, seg * step_ + lhalf)
  elif $round == 1.0:
    ax = atan2($at.y, $at.x) + ($at.y < 0.0) * tau
    half_ = pi / $sides
    step_ = 2.0 * half_
    seg = floor(ax / step_)
    a_ = ax - seg * step_
    lhalf = pi - floor($sides) * half_
    lstep = 2.0 * lhalf
    rad = tan(lhalf) / tan(0.5 * (half_ + lhalf))
    mid = vec(cos(lhalf) - rad * cos(lhalf), rad * sin(lhalf) - sin(lhalf))
    outer = mid + rad * vec(cos(half_), sin(half_))
    obevel = atan(outer.y / outer.x)
    oflat = half_ - obevel
    if (ax >= obevel) and (ax < tau - lstep - obevel):
      if (ax >= tau - lstep - half_) or (ax < half_):
        l_ = len_ * cos(half_ - a_)
        eff = 1.0 - tan(half_ - obevel) / tan(half_)
        osp = (1.0 - eff) * obevel
        par = l_ * tan(abs(half_ - a_))
        if a_ < half_:
          par *= -1.0
        if $normal:
          n1 = l_ * tan(oflat) + osp * (0.5 * l_ + 0.5) + eff * obevel
          par /= n1
        out_ = vec(l_, par, half_, seg * step_ + half_)
      else:
        par = abs(half_ - a_)
        if a_ < half_:
          par *= -1.0
        if $normal:
          par /= half_
        out_ = vec(len_, par, half_, seg * step_ + half_)
    else:
      near = atan2($at.y, $at.x)
      if (ax >= tau - lstep - obevel) and (ax < tau - lhalf):
        near += lstep
        near *= -1.0
      abis = 0.0
      lrl = sin(near) * mid.y + cos(near) * mid.x + sqrt((sin(near) * mid.y + cos(near) * mid.x) ** 2 + (rad) ** 2 - (mid.x) ** 2 - (mid.y) ** 2)
      ratio = cos(half_) / cos(lhalf)
      l_ = ratio * len_ / lrl
      if near < 0.0:
        par = ratio * (lhalf + near)
        if a_ < lhalf:
          par *= -1.0
        if $normal:
          par /= ratio * lhalf
        unit = ratio * lhalf
        abis = seg * step_ + lhalf
      else:
        eff = 1.0 - tan(half_ - obevel) / tan(half_)
        osp = (1.0 - eff) * obevel
        cb = obevel - abs(near)
        par = len_ * sin(oflat)
        if cb < osp:
          par += len_ * cos(oflat) * cb + 0.5 * (1.0 - len_ * cos(oflat)) * (cb) ** 2 / osp
        else:
          par += osp * (0.5 * len_ * cos(oflat) - 0.5) + cb
        if a_ < half_:
          par *= -1.0
        if $normal:
          n1 = l_ * tan(oflat) + osp * (0.5 * l_ + 0.5) + eff * obevel
          n2 = len_ * sin(oflat) + osp * (0.5 * len_ * cos(oflat) + 0.5) + eff * obevel
          par /= mix(n1, n2, cb / obevel)
        unit = half_
        abis = seg * step_ + half_
      out_ = vec(l_, par, unit, abis)
  else:
    ax = atan2($at.y, $at.x) + ($at.y < 0.0) * tau
    half_ = pi / $sides
    step_ = 2.0 * half_
    seg = floor(ax / step_)
    a_ = ax - seg * step_
    bevel = half_ - atan((1.0 - $round) * tan(half_))
    lhalf = pi - floor($sides) * half_
    lstep = 2.0 * lhalf
    ibevel = lhalf - atan((1.0 - $round) * tan(lhalf))
    rad = $round * tan(lhalf) / tan(0.5 * (half_ + lhalf))
    mid = vec((cos(ibevel) / cos(lhalf - ibevel)) - rad * cos(lhalf), rad * sin(lhalf) - (sin(ibevel) / cos(lhalf - ibevel)))
    outer = mid + rad * vec(cos(half_), sin(half_))
    obevel = atan(outer.y / outer.x)
    oflat = half_ - obevel
    if (ax >= obevel) and (ax < tau - lstep - obevel):
      flat = half_ - bevel
      if ((a_ >= bevel) and (a_ < step_ - bevel)) or (ax >= tau - lstep - bevel) or (ax < bevel):
        l_ = len_ * cos(half_ - a_)
        sp = (1.0 - $round) * bevel
        if (ax >= tau - lstep - half_) or (ax < half_):
          eff = 1.0 - tan(half_ - obevel) / tan(half_)
          osp = (1.0 - eff) * obevel
          par = l_ * tan(abs(half_ - a_))
          if a_ < half_:
            par *= -1.0
          if $normal:
            n1 = l_ * tan(oflat) + osp * (0.5 * l_ + 0.5) + eff * obevel
            par /= n1
        else:
          sp = (1.0 - $round) * bevel
          par = l_ * tan(abs(half_ - a_))
          if a_ < half_:
            par *= -1.0
          if $normal:
            n1 = l_ * tan(flat) + sp * (0.5 * l_ + 0.5) + $round * bevel
            par /= n1
        par = l_ * tan(abs(half_ - a_))
        if a_ < half_:
          par *= -1.0
        if $normal:
          if (ax >= tau - lstep - half_) or (ax < half_):
            eff = 1.0 - tan(half_ - obevel) / tan(half_)
            osp = (1.0 - eff) * obevel
            n1 = l_ * tan(oflat) + osp * (0.5 * l_ + 0.5) + eff * obevel
            par /= n1
          else:
            sp = (1.0 - $round) * bevel
            n1 = l_ * tan(flat) + sp * (0.5 * l_ + 0.5) + $round * bevel
            par /= n1
        unit = tan(flat) + sp + $round * bevel
        out_ = vec(l_, par, unit, seg * step_ + half_)
      else:
        near = a_ - (a_ > half_) * step_
        lc = (1.0 - $round) / cos(half_)
        lr = cos(near) * lc + sqrt((cos(near) * lc) ** 2 + ($round) ** 2 - (lc) ** 2)
        l_ = len_ / lr
        sp = (1.0 - $round) * bevel
        cb = bevel - abs(near)
        par = len_ * sin(flat)
        if cb < sp:
          par += len_ * cos(flat) * cb + 0.5 * (1.0 - len_ * cos(flat)) * (cb) ** 2 / sp
        else:
          par += sp * (0.5 * len_ * cos(flat) - 0.5) + cb
        if a_ < half_:
          par *= -1.0
        if $normal:
          n1 = l_ * tan(flat) + sp * (0.5 * l_ + 0.5) + $round * bevel
          n2 = len_ * sin(flat) + sp * (0.5 * len_ * cos(flat) + 0.5) + $round * bevel
          par /= mix(n1, n2, cb / bevel)
        unit = tan(flat) + sp + $round * bevel
        out_ = vec(l_, par, unit, seg * step_ + half_)
    else:
      iflat = lhalf - ibevel
      if (ax >= tau - lstep + ibevel) and (ax < tau - ibevel):
        ratio = cos(half_) / cos(lhalf)
        ll = len_ * cos(lhalf - a_)
        l_ = ratio * ll
        sp = (1.0 - $round) * ibevel
        par = ratio * ll * tan(abs(lhalf - a_))
        if a_ < lhalf:
          par *= -1.0
        if $normal:
          n3 = ratio * (ll * tan(iflat) + sp * (0.5 * ll + 0.5) + $round * ibevel)
          par /= n3
        unit = tan(iflat) + ratio * (sp * ((0.5 / ratio) + 0.5) + $round * ibevel)
        out_ = vec(l_, par, unit, seg * step_ + lhalf)
      else:
        near = atan2($at.y, $at.x)
        if (ax >= tau - lstep - obevel) and (ax < tau - lhalf):
          near += lstep
          near *= -1.0
        abis = 0.0
        lrl = sin(near) * mid.y + cos(near) * mid.x + sqrt((sin(near) * mid.y + cos(near) * mid.x) ** 2 + (rad) ** 2 - (mid.x) ** 2 - (mid.y) ** 2)
        ratio = cos(half_) / cos(lhalf)
        ll = len_ / lrl
        l_ = ratio * ll
        if near < 0.0:
          sp = (1.0 - $round) * ibevel
          cb = ibevel - abs(near)
          par = ratio * len_ * sin(iflat)
          if cb < sp:
            par += ratio * (len_ * cos(iflat) * cb + 0.5 * (1.0 - len_ * cos(iflat)) * (cb) ** 2 / sp)
          else:
            par += ratio * (sp * (0.5 * len_ * cos(iflat) - 0.5) + cb)
          if a_ < lhalf:
            par *= -1.0
          if $normal:
            n3 = ll * tan(iflat) + sp * (0.5 * ll + 0.5) + $round * ibevel
            n2 = len_ * sin(iflat) + sp * (0.5 * len_ * cos(iflat) + 0.5) + $round * ibevel
            par /= ratio * mix(n3, n2, cb / ibevel)
          unit = tan(iflat) + ratio * (sp * ((0.5 / ratio) + 0.5) + $round * ibevel)
          abis = seg * step_ + lhalf
        else:
          eff = 1.0 - tan(half_ - obevel) / tan(half_)
          osp = (1.0 - eff) * obevel
          cb = obevel - abs(near)
          par = len_ * sin(oflat)
          if cb < osp:
            par += len_ * cos(oflat) * cb + 0.5 * (1.0 - len_ * cos(oflat)) * (cb) ** 2 / osp
          else:
            par += osp * (0.5 * len_ * cos(oflat) - 0.5) + cb
          if a_ < half_:
            par *= -1.0
          if $normal:
            n1 = l_ * tan(oflat) + osp * (0.5 * l_ + 0.5) + eff * obevel
            n2 = len_ * sin(oflat) + osp * (0.5 * len_ * cos(oflat) + 0.5) + eff * obevel
            par /= mix(n1, n2, cb / obevel)
          flat = half_ - bevel
          sp = (1.0 - $round) * bevel
          unit = tan(flat) + sp + $round * bevel
          abis = seg * step_ + half_
        out_ = vec(l_, par, unit, abis)
if ($at.x == 0.0) and ($at.y == 0.0):
  out_.y = 0.0
if $normal:
  out_.y = 0.5 * out_.y + 0.5
else:
  out_.x -= 1.0
"""
