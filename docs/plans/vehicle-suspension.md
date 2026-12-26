# Real mechanical suspension for vehicles

Arc, 2026-12-25: "less cartoony rigs and more a real mechanical suspension where we have to have axles or even shocks or springs",
then "We dont need to 3d model the parts now, just have a system for rigging them" and "though you could make some samples".

## Goal

Name the parts of a model (axle, arms, springs, shocks) and they work as the real thing does: the axle or arm carries the wheel along
its own arc, the wheel tips as the linkage makes it, the spring gets shorter and pushes where it is mounted, the shock slides.

## What was read first

- **Project Chrono** (open vehicle engine), its suspension templates: double wishbone, MacPherson strut, multi-link, (semi-)trailing
  arm, solid axle on links with coils, on leaf springs, three-link, *rigid* (farm tractors: axle fast on the frame) and *rigid
  pinned* (the axle swings round one pin). https://api.projectchrono.org/wheeled_suspension.html
- **Unreal**, double wishbone guide: the lower arm looks at the wheel, the hub sits on the arm's end, the upper arm looks at the
  hub, the upper half of the shock looks at the lower mount and the lower half sits on it. The order matters.
- **Houdini**, Car Rig: travel, stiffness and damping for all, per axle or per wheel. No moving suspension parts.
- **Blender** has none; the paid MechRigger rigs beam axles, wishbones, links and springs, by hand-set travel, without physics.
- **Old wagons** (US patent 1647047 and others): no springs; the front axle rocks round the king bolt under the bolster, so
  all four wheels stay down on rough ground.

## Scope

1. **Suspension** node (before Vehicle, one per axle or one for all): Type and the parts by role, found by name when left empty.

| Type | What carries the wheel | Its wheel moves |
| --- | --- | --- |
| fixed | nothing gives: the axle sits fast on the body | with the body |
| straight | nothing drawn; as before | straight up |
| solid axle | one beam for both wheels | both tip together |
| pivot axle | a beam that rocks round one pin | one up, one down |
| arm | one arm on a hinge: trailing, swing axle, semi-trailing | round the hinge |
| double wishbone | two arms and an upright | as the four-bar gives |
| strut | a lower arm and a sliding strut | as the strut gives |
| fork | slides along its own line (motorcycle) | along the fork |

2. **Springs and shocks**: coil (gets shorter), leaf (bends), shock with a sliding rod. Force acts along the part between its real ends,
   so its leverage is the linkage's own. Links (tie rods, drive shafts, Panhard rods) keep their ends.
3. The solver uses the way the **tire's contact** moves with the linkage (virtual work), which gives camber, track change, leverage and
   jacking for every type from one rule.
4. Commands `vehicle_suspension` and `vehicle_sample`; the settings in the side panel; samples from plain boxes and cylinders.

Out: flexing arms, bushings, chains, gears, breaking parts, building detailed parts.

## Gates

| # | Check | Pass |
|---|---|---|
| 1 | Every type stands with its weight on the wheels and comes to rest where it was modelled | 1 %; 2 mm |
| 2 | Swing arm: wheel on its circle round the hinge; double wishbone: both arms and the upright keep their length over the whole travel | 0.1 mm |
| 3 | Solid axle: both wheels tip by atan(difference / track); a bump under one wheel tips the other; independent ones don't | 0.1° |
| 4 | Spring rate at the wheel is the spring's own times its leverage squared (measured by pushing) | 3 % |
| 5 | Work: what the springs, tires and gravity give and take balances when undamped, against the solver without a linkage | 8 % of what the springs trade, as without |
| 6 | Pivot axle: on twisted ground all four wheels carry; fixed axles lift one | as said |
| 7 | Drawn parts stay joined: spring, shock, arm and axle ends on their mounts, at any frame | within the part's own thickness |
| 8 | Vehicles without a Suspension node move exactly as before | same numbers |
| 9 | Time per frame against the same car without it | under twice |
| 10 | Undo, save and open, wrong names say what is wrong, pictures of the samples from the real app | as said |

## Results (2026-12-25)

Tests: `tests/vehicle/test_suspension.py`, `test_vehicle_commands.py`, `tests/app/test_vehicle_ui.py`.

| # | Measured |
|---|---|
| 1 | All 7 samples: load 1.000 ± 0.001 of the weight, less than 0.2 mm from where they were modelled |
| 2, 3, 4, 6, 7, 8 | Pass, as tests |
| 5 | Pass at 8 times the usual steps. This holds the linkage to the solver's own drift; it is not an exact balance |
| 9 | Independent types 1.35 to 1.64 times, leaf springs 1.8. **Missed, just**: solid axle 2.02 (10 ms a frame), wagon 2.14 (40 ms a frame; hard wheels take 61 steps) |
| 10 | Undo, wrong names and the menu pass as tests |

A code review then found 11 faults, all fixed: knuckles, tie rods, drive shafts and control arms on real layouts, body parts with look-alike
names, a steering damper, and settings lost when a Suspension was changed. Nine have a test of their own or an assertion in one.
Known: a solid axle rises straight up, not on the arc of its arms (docs/VEHICLES.md, Limits).
