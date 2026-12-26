# SPDX-License-Identifier: GPL-3.0-or-later
"""Vehicles: any field model with wheels that drives, rolls or is pulled (docs/VEHICLES.md).

- ``model``: what a vehicle is: its wheels, body, springs, tires and hitch, read from a field and a Vehicle node.
- ``parts``: which parts of a field are wheels, how large they are, and the field moved the way the vehicle stands.
- ``ground``: the ground under it: flat, the path's own height, or any field (a terrain tile, a street, a ramp).
- ``solve``: the motion: a solid body, one spring leg per wheel and a tire that grips, slips and rolls.
- ``drive``: where it goes: exactly along a path, or steered along it by its own wheels.
- ``nodes``: the Vehicle and Drive nodes; ``commands``: the ``vehicle`` command group.

In a vehicle's own frame X is forward, Y is to its left and Z is up. Metres, seconds, kilograms, radians."""
