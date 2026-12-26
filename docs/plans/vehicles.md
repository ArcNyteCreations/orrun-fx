# Vehicles and reusable rig parts

Arc, 2026-12-25: "I dont need you tomake wagons now or birds, just the mechanisms that houdini uses in things like cars and
feathers etc". This is the vehicle part, "Build 8" of the Houdini overview. Tools only: no wagon or car is made, tests and
pictures use plain shapes.

## Goal

Turn any model with wheels into something that drives: it stands on springs, its tires grip, slip and roll on flat ground or
terrain, it follows a drawn path leaning and drifting, or it is pulled on a hitch. Then: save a set of joints from one rig and
fit it to another model.

## Which solver

| Candidate | Verdict |
|---|---|
| Rig Physical (XPBD, `rig/physical.py`) | Holds joints, has no ground. Wheels as stiff hinges with friction need many passes, and tire slip (drift, a tire's slip angle) is not in it. |
| Destruction joints (`rigid/`, graphics card) | Has hinges, springs, motors and contact, for breaking solids. Needs the card, box and hull shapes, and gives a faceted wheel that bumps along. |
| **Own small solver, `src/orrunfx/vehicle/`** | **Picked.** What car simulators do: a solid body, one strut per wheel, and a tire model (relaxation length with a friction limit), read against the ground's own field. Processor only, a few ms a frame, the same on every machine. |

The first two are not changed. A posed rig can be the vehicle's body, so an excavator can dig while it drives.

## Scope

1. **Path reader** `anim/curve_path.py`, shared with Follow Path.
2. **Vehicle** node (after a field): finds the wheels or takes named ones; any number and layout; which steer, drive and brake;
   mass and its middle; springs, damping, travel, anti-roll; largest steering angle, Ackermann, camber, caster; tire grip,
   softness, bounce, rolling resistance; wobble; differential; strongest pull, braking and top speed; hitch and drawbar. A
   second input takes a trailer (itself a Vehicle, so trains work).
3. **Drive** node (after Vehicle), with a path and a ground:
   - *Follow path*: exactly along the curve by speed or by a keyed Offset Factor; ground, springs and lean are still worked out;
     drift, overshoot, banking, offsets, wheel spin scale.
   - *Simulate*: its own motor, brakes and steering take it along the path, or by keyed steering and speed; without a motor it
     rolls free or is pulled by its hitch.
   - Slows for corners it can't take, or says where it is too fast.
4. **Tire squash**: a flat foot on the ground and a bulge beside it, by the load on each wheel.
5. **Commands and app**: `vehicle_*` commands, menu entry, report, docs/VEHICLES.md.
6. **Rig parts** (last; dropped if Arc says no): `rig_part_*`: save joints with their bodies, fit them to another model at its
   size, or mirrored. First ready part: a wheel set.

## Settings next to the others

- Blender has no vehicle tool. Its rigid body constraints give limits, springs (stiffness, damping), motors: all covered above.
  Follow Path gives Offset, Fixed Position (Offset Factor), Follow Curve, Forward and Up axis: same words here.
- Houdini's Car Rig and Car Follow Path (docs read 2026-12-25): every setting has a counterpart, except the ones left out below.

## Out of scope

Driving with keys or a gamepad (Arc dropped it), breaking the vehicle apart (Houdini's Car Fracture), propellers, tracks,
vehicles hitting each other or pushing loose solids, ruts pressed into the terrain, painted friction, ground that moves.

## Gates

| # | Check | Pass |
|---|---|---|
| 1 | Stands still: load on the wheels against the weight; no creep on a 15 degree slope with brakes on, 5 s | 1 %; 5 mm |
| 2 | Free roll down a slope against g sin(a), rolling resistance off (wheel inertia counted) | 2 % |
| 3 | Bounce rate on its springs against sqrt(k/m) | 5 % |
| 4 | Steady turn at low speed against the wheelbase / tan(steer) circle | 3 % |
| 5 | Grip limit: the fastest steady turn against sqrt(grip g r); braking distance against v²/(2 grip g) | 10 %; 5 % |
| 6 | Load moves to the outer wheels in a turn as m a h / track | 5 % |
| 7 | Follow path: the body's middle stays on the curve with no drift; each wheel turns by the distance it covers | 1 mm; 1 % |
| 8 | Simulate along a curvy path at a speed it can take: distance from the path | under a quarter of the wheelbase |
| 9 | Terrain with bumps: no tire as drawn goes into the ground; no wheel floats while loaded | 5 mm on 99 % of frames (10 mm where three slopes or a kerb meet under one tire); 5 mm |
| 10 | Cart on a hitch: the joint holds; it follows inside the leader's line as a pulled axle does (exact tractrix on a circle) | 2 mm; 3 % |
| 11 | Twice the steps | places within 1 % of the distance driven |
| 12 | Toy (5 cm) and giant (20 m) of the same shape stand and drive; 1, 2 (upright), 3, 4, 6, 8 wheels | stable |
| 13 | Squash: flat foot within 1 mm of the ground, wheel width at the bulge grows, rim untouched | as said |
| 14 | Same frame asked in any order, half frames for motion blur | same result; between its neighbours |
| 15 | Speed of a four-wheeler on terrain, processor | under 40 ms a frame |
| 16 | Commands, undo, save and open, monkey presses the new entries, pictures from the real app | no error |
| 18 | Hard wheels stay round and touch the ground; dropped 10 cm with no springs they knock at least 1.8 times as hard as tires, which knock twice as hard as springs | 2 mm |
| 17 | Rig part saved from one model, fitted to another twice its size: joints land on the parts, moves the same angles | 1e-6 |

## Fresh check, 2026-12-25

A second reader measured every gate with other shapes, sizes and paths, and a code review went over the change. What they found and
what came of it: a led car could turn over in a corner (corners now count its stand as well as its grip, and it can't be led on
its roof), was thrown up by steep paths and ledges, and its wheels turned too fast on slopes; rear steering, bicycles and quick
drives left the path; tires went up to 46 mm into creases and kerbs (each now has two flats, fitted to the ground); models standing
at an angle were measured wrongly; Substeps, Top Speed and Wheel Spin had gaps; saved rig parts mixed up names and versions.
All have tests now.

Gate 15 is met on simple ground (13 to 20 ms a frame in a shared 4-core container) and **not met on a built terrain the first time
it plays**: 54 ms there (it was 190), since reading a brick terrain takes most of it. Once played, a frame takes about 1 ms.
