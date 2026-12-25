# Vehicles: anything on wheels

Make any model with wheels drive: along a drawn path, over terrain, with springs, steering, tires that press flat, and trailers.
There is no ready car or wagon here, only the mechanism; it works on a toy, a cart, a bicycle or an eight-wheeler. Plan and
checks: [plans/vehicles.md](plans/vehicles.md). Code: `src/orrunfx/vehicle/`.

## In a minute

1. Select a model whose wheels are parts of their own. Parts called *wheel* or *tire* are found by name, else round shapes that
   lie on their side and touch the ground.
2. **Simulate > Make Vehicle**. It gets a **Vehicle** node (how it is built), a **Drive** node (where it goes) and a straight path.
3. Bend the path in Curve mode, press play. The path stays out of renders.
4. For terrain or a street, wire it into the Drive node's **Ground**.

For agents: `vehicle_add`, `vehicle_wheels`, `vehicle_hitch`, `vehicle_report`; every setting is a node parameter.

## Two ways to drive

| Mode | What it does | Use it for |
| --- | --- | --- |
| **Follow path** | Its middle is exactly on the curve. Height, lean, springs, steering and rolling wheels follow from the way it moves | Shots where the place must be right |
| **Simulate** | It steers itself along the curve by its wheels. It can slide, spin, lift a wheel or tip over. Without a curve it goes by its weight, its motor and keyed Steering, Brake and Hand Brake | A cart let go on a hill, a skid, a crash |

A cart without a motor (one axle, or Steering **drawbar**) is pulled along the curve by its hitch point in both modes.

**Drift**, **Overshoot** and **Banking** shape a led drive; each builds up with how hard the corner is and dies away after it.
**Move By** offset lets you key the place on the curve yourself. **Slow for Corners** keeps it to what its tires hold and to what it
takes without tipping over; turn it off and `vehicle_report` says where it is too fast (a corner share above 1). Any setting with keys is read on every frame.
**Location Offset** and **Rotation Offset** come last, for a jolt by hand.

## The vehicle

- **Sizes**: 0 in Mass, Wheel Mass, Stiffness or Travel means "from the model": a body at rest sinks by a few percent of a wheel.
- **Hard wheels**: Wheel Type **hard** is for wood, iron and solid plastic. The wheel always stays round, and every bump goes on.
- **No suspension**: turn **Suspension** off and the wheels sit fast in the body. Over quick bumps springs pass on about a third of
  the bump; a cart with neither springs nor tires hops several times its height. Lower Tire Grip to about 0.5 for iron on stone.
- **Wheels one by one**: `vehicle_wheels` gives each its share of steering, motor and brake, the part of it that squashes, and
  whether it is `hard` and `sprung` (a tractor has springs in front only).
- **Hitch**: wire another Vehicle into **Trailer** (or `vehicle_hitch`), as many behind each other as you like. *Hitch* is where it
  pulls, *Pulled At* where it is pulled, in its own directions: forward, left, up.
- **Two wheels in a line** (Balance auto) stay up and lean into turns.
- A driven vehicle is an ordinary field: other simulations meet it as a collider. They don't push back on it.

## How it works

Its own small solver on the processor (`solve.py`): one solid body, a sprung leg per wheel, and tires that hold, creep, slip and
lock by one law, the relaxation-length tread model of Pacejka's *Tire and Vehicle Dynamics*. The rig's Physical mode and the
rigid body solver are untouched. The shot is worked out from its start frame and kept, so frames can be asked for in any order.

## Next to Blender

Blender has no vehicle tool of its own: people use Follow Path plus drivers for the wheels, or rigid body hinges, motors and
springs set up wheel by wheel. Its Follow Path settings all have a counterpart: Offset Factor and Fixed Position (Move By
offset), Follow Curve (always), Curve Radius (not used: a vehicle keeps its size), Forward and Up axes (Forward; up is Z).

## Limits

- Wheels must be parts of their own: a mirrored or repeated wheel says so, with what to do.
- The ground is read as it is on the start frame; ground that moves later is not followed. A built terrain is read while the shot
  plays the first time, which makes that first time slower.
- A tire is drawn with at most two flats: over a sharp kerb it can go in by up to 1 cm for a frame.
- Wheels leave no ruts, and nothing breaks off.
