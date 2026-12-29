# Vehicles: anything on wheels

Make any model with wheels drive: along a drawn path, over terrain, with springs, steering, tires that press flat, and trailers.
There is no ready car or wagon here, only the mechanism; it works on a toy, a cart, a bicycle or an eight-wheeler. Plan and
checks: [plans/vehicles.md](plans/vehicles.md) and [plans/vehicle-suspension.md](plans/vehicle-suspension.md). Code: `src/orrunfx/vehicle/`.

## In a minute

1. Select the wheels, two or more, and the body (Shift+click, in any order). The largest is the body and the rest are its wheels;
   they become one object. Or select one model that has its wheels in it: parts called *wheel* or *tire* are found by name, else
   round shapes that lie on their side and touch the ground.
2. **Simulate > Make Vehicle**. It gets a **Vehicle** node (how it is built), a **Drive** node (where it goes) and a straight path.
3. Bend the path in Curve mode, press play. The path stays out of renders.
4. For terrain or a street, wire it into the Drive node's **Ground**.

For agents: `vehicle_add`, `vehicle_wheels`, `vehicle_suspension`, `vehicle_sample`, `vehicle_hitch`, `vehicle_report`; every setting is a node parameter.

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

## Real suspension: axles, arms, springs and shocks

Without it each wheel slides straight up and down on a spring nobody sees. With it the model's own parts carry the wheels.

- **See it first**: Simulate > Example Suspensions has seven plain frames of boxes, rods and coils that drive over humps.
- **On your model**: give the parts names that say what they are, select the vehicle, and choose **Simulate > Add Suspension**. That
  puts a **Suspension** node before the Vehicle node. The last word that fits decides, so *strut_arm* is an arm; a *mount*,
  *hanger* or *bracket* stays on the body. Or name the parts by hand
  in the node's settings; what you leave empty is still found by name, and *none* says there are none.
- **Type** auto reads it from the parts; or choose:

| Type | On | Parts it wants |
| --- | --- | --- |
| **fixed** | farm carts | axle |
| **solid axle** | trucks, off-road cars | axle, springs (coil or leaf), shocks |
| **pivot axle** | the front of a wagon or tractor: rocks round one pin, so all wheels stay down | axle |
| **arm** | trailing arm, swing axle, a motorcycle's rear | arms, springs, shocks |
| **double wishbone** | sports cars, buggies | arms, upper arms, uprights, spring or shock |
| **strut** | most small cars | arms, shock (the strut), spring |
| **fork** | a motorcycle's front | shocks (the fork) and rods (its lower halves) |
| **straight** | anything with none of these | none |

- **Springs** push along the line they are mounted on. One mounted halfway along an arm must be four times as stiff for the same ride;
  Stiffness 0 works that out from the weight. A flat spring is a leaf spring and bends.
- **Shocks** slide when their lower half is a part of its own (*rod*, *piston*). **Links** (tie rods, drive shafts, the
  arms of a solid axle) keep their length, and a tie rod follows both its wheels.
- **Ends in the wrong place?** They are taken from the shape: the ends of its long side, the one by the wheel is the lower one. **Points**
  sets them by hand.
- **Axles built differently**: add one Suspension node for each and set its **Axle**. The last one that speaks of an axle counts.
  They go right before the Vehicle node, with nothing between.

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
- Suspension parts are stiff: arms don't flex, there are no rubber bushings, and leaf springs don't rub.
- A solid axle goes straight up and tips; its arms point at it but don't pull it round on their arc, so a steep arm slides in its
  mount (about 2 cm when the axle rises 5 cm).
- On a wagon steered by its drawbar the wheels turn where they are; they don't swing round the front axle's pin with it.
- Wheels leave no ruts, and nothing breaks off.
