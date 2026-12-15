# Rig mode: mechanical rigs on fields (R1)

Hands-on rigging without the agent: hinges, pistons, gears and the rest on the parts of a field model, posed by
dragging, keyed on the Timeline, and dropped into physics with the same joints. Plan: the hands-on modelling
design doc (Decisions section wins) and `judges/2026-12-14/hands-on-modeling/` in the project files. Code:
`src/orrunfx/rig/` (engine), `app/rig_mode.py` and `app/rig_panel.py` (Stage).

## Nodes

- **Rig** (`rig`) holds the rig as JSON: bodies (groups of a field's parts, by owner name, e.g. `boom`) and
  joints between them or to `world`. It passes its field through unchanged and carries the rig downstream.
- **Rig Pose** (`rig_pose`) poses the field: every bound part's transform is composed with its body's, so the
  field itself moves (cutters owned by a body ride with it). Channels are values or keys
  (`{"boom": {"keys": [[1, 0, "smooth"], [48, 40, "smooth"]]}}`); mode is `kinematic` or `physical`.

## Joints

| Kind | Moves | Notes |
| --- | --- | --- |
| hinge, ball, slider, screw, spring | tree joints | value in degrees or metres; limits default ±180°, ±90° |
| spring | tree joint | a slider with a coil: stiffness (N/m), damping (N s/m), rest (travel with no pull) and preload (N) |
| piston | loop | barrel and rod between two pins; value = length (default limits 0.7–1.4 × rest) |
| pin, aim, IK | loops | close a linkage (the bucket link), point a part, reach a goal |
| gear, rack, belt | couplings | gear ratio from the two parts' radii (opposite turn); rack turns into travel |
| driver | coupling | an expression, `ch("boom") * 0.5` |

Loops (rams and links) are solved together by Levenberg–Marquardt to 1e-6 m, clamped to limits and walked from
rest. A joint row's state is ok, near limit, at limit, open or out of reach.

## In Stage

**Rig** in the mode row (or the Ctrl+Tab pie) enters Rig mode on the displayed field. The frame turns violet,
each body gets a labelled tint tag, and each joint shows its gizmo: a dark halo, the limit wedge filled faintly,
a white needle at the value, amber only at a limit; cyan only on live values in the Rig box.

| Do | Keys |
| --- | --- |
| Pick a part (Shift adds) or a joint | click |
| Bind the picked parts into a body | B |
| Add a joint: hover a pin, seam or face, click, pick the kind from the pie | J |
| Pose | drag the needle (turning joints sweep, sliding joints follow the axis) |
| Key the joint (or all joints) | I |
| Clear rotation / location | Alt+R / Alt+G |
| Kinematic / Physical | P |
| Remove the joint | X, Del |
| Part tags on/off | L |
| Back to Object mode | Tab |

Click-a-pin snapping: a cylinder or cone gives a hinge on its axis (at the seam when you point at an edge), a
straight seam gives a hinge along it, a flat face a slider along its normal, a sphere a ball. The axis sign is
normalised so its first nonzero component is positive (a lid hinged on +y opens with negative angles).

The Rig box shows the picked joint's value, limits, motor and break limits as scrub fields, Key, the
Kinematic/Physical switch, Rocks, and the joint list (once a joint is picked, only the joints that need a look).

## Physical

Physical runs the same joints as an XPBD solver: free joints become PD motors to the keyed values, with a force or
torque limit. A motor held at its limit for 0.1 s reads **stalled**; a joint whose `break` force is passed
**breaks**, and its child body flies free along the owner seam (that is the fracture). Each frame ends with a
joint-space projection, so kinematic and physical agree at rest to under 1 mm. A **spring** pushes and pulls: XPBD compliance
1/stiffness makes it an exact linear spring, damping takes its speed out, and its live **tension**
(preload + stiffness × (travel − rest) + damping × speed, positive when stretched) shows in cyan in the Rig box and
in `rig_report`. Under a block it stretches m g / k and reads m g. In Physical a keyed spring value moves its seat (the rest travel) unless `rest` is set; in
Kinematic the spring is posed at the keyed travel and reads its static tension against `rest` (default 0, as modelled). **Rocks** drops spheres that hit
each body's own field (pockets included), the floor and each other.

## Agent and export

Agent group `rig` (AGENTS.md): `rig_add`, `rig_body`, `rig_snap`, `rig_joint`, `rig_joint_set`,
`rig_joint_remove`, `rig_pose_set`, `rig_key`, `rig_clear`, `rig_mode`, `rig_rocks`, `rig_report` (the rig's
story, "7 hinges, 3 pistons, 1 pin, 1 gear pair", and each joint's state) and `rig_export` (a skeleton as `.bvh`
or `orrunfx.skeleton/1` `.json`, one bone per body, baked over a frame range).

The excavator in `rig/examples.py` (boom, stick, bucket, three rams, bucket links, slew gear) and its 96-frame
dig cycle are the exit tests: `tests/core/test_rig.py` and `tests/app/test_rig_mode.py`.
