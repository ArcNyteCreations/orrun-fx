# SPDX-License-Identifier: GPL-3.0-or-later
"""Mechanical rigs on field models (hands-on modelling R1, docs/RIG_MODE.md).

A rig groups a field's owner shapes into rigid bodies and joins them with joints: fixed, hinge, ball, slider,
spring, screw (bodies in a tree), piston and pin (closing loops), gear, rack and belt (one joint turns another),
aim and IK (a joint solved to reach a target) and driver (an expression on a joint). The same joints pose the
model (``solve``: kinematic) and simulate it (``physical``: PD motors with force limits, stall and break), so a
keyed dig cycle and a drop under falling rocks run on one rig.

- ``spec``: the rig as data (what a Rig node holds) and its checks.
- ``solve``: forward kinematics, couplings, drivers and the closed-loop linkage solver.
- ``deform``: the posed field (each owner shape moved with its body), bodies' mass and shape.
- ``snap``: click a pin, get a hinge: joint placement from a named feature.
- ``physical``: the articulated rigid-body sim (XPBD) on the same joints.
- ``export``: the skeleton out (BVH and JSON).
- ``commands``: the ``rig`` command group (Stage's Rig mode and agents).
"""
