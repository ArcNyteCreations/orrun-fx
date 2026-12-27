# The full control rig

Status: started 2026-12-26 on the owner's go. One pull request, on top of PR 741. The review behind it (measured faults, Blender's settings
side by side) is linked from the project; this is what gets built and how it is judged.

The owner's conditions: muscles, bones and fat work as intended and the control rig takes them into account; it works on imported CC4
characters, who are the film's heroes, and not only on people made in the app. Nothing worse than Blender, and Blender's settings are there.
Nobody uses the tool yet, so what a step replaces is taken out in the same step.

## How it fits together

One path from a control to the skin, for a person, an imported body and a creature:

    controls -> joint angles -> constraints and drivers -> joint matrices -> bones, muscle and fat (tier "tissue") -> skin
                                                                         \-> plain skin (while dragging, and bodies without tissue)

- Controls only ever write joint angles, the body's place, or goals. The simulation reads the joint matrices, so every control, constraint and
  driver moves the bones and through them the muscle and fat. No control writes the skin.
- The limits are a reader of the same pose: they colour and warn. They do not change a pose unless the person asks for that.
- Bending is judged with the simulation on. Plain skin is what is seen while dragging and has its own, lower marks.

## Steps and marks

| # | Step | Done when |
| --- | --- | --- |
| 1 | The rig does what you ask. `limits` on a character: `warn` (default: shows red, changes nothing), `stop` (a pose is kept inside), `off`. Typed, keyed, blended, imported and saved poses all go through one reader | A typed pose comes back within 0.01 degrees for every joint, in `warn` and `off`; the arm at 60 degrees with a fist stays at 60; a drag never turns a joint outside the dragged chain or the held body |
| 2 | Motions match their recordings: folded arms, yawn, cheer, hands | Each ready motion: median segment error at most 5 degrees, or the miss is explained by the body's size in the test's table |
| 3 | Bending. The four poses (squat, elbow at 125, arms raised, fist) and the flesh check's seven, with the simulation on; plain skin keeps its volume at elbow, knee, hip, shoulder and knuckles; clothes stay attached | The flesh check's marks on Kestrel, a man and a woman made in the app; plain skin: crossed skin under 1 % and the joint's girth within 10 % of the simulated one; pictures the owner has seen |
| 4 | Posing controls. Turn rings and typed angles for every joint, per-axis locks and order, move and turn hands, feet, hips, chest and head by shaped controls, a hand panel (curl, spread, each finger), arms and legs that switch between dragged and turned without a jump, foot roll, groups to show, hide and solo, plain names | Every control by command and by click in tests; the switch moves nothing (under 0.1 mm); each control moves the simulated bones |
| 5 | Creatures. Templates (person, four legs, horse, cat, wolf, bird, fish, tail, tentacle) laid in a mesh, joints moved to fit, one press for skin weights; imported rigs keep their bones; spline and bendy chains | Each template on a free or generated mesh: no torn edges in its test poses; an imported rigged file poses by its own bones and plays its own motion |
| 6 | Props and Blender's rig tools. Parent part to part, joints between separate objects, bone constraints, bone groups, drivers, bone-driven shapes, weight painting on people | Each constraint against Blender's own result (bpy) on the same bones, within 0.01 degrees and 0.1 mm |
| 7 | Muscle, bone and fat setup for someone who isn't a rigger (owner, 2026-12-26). One place on the character: turn it on, see the layers from skin to bone, click a muscle or bone to change it, whole-body sliders, test poses with what is wrong in plain words and a button that shows it, and one click back to posing | From a new or imported person to simulated flesh in at most three clicks, with no words from rigging in the way; every fault a check reports can be shown in the view; pictures the owner has seen |

## Blender's settings

The table in the review is the list. Each row ends as built, or is named under "Not built" with the reason. Left out from the start: Camera
Solver, Follow Track, Object Solver (video tracking) and Transform Cache (caches).

## Rules

- Kestrel's files and pictures stay on the owner's PC and in the project's files. GitHub's logs and downloads are public.
- Tests on the compiled core and the new simulation only.
- Pictures of bare bodies: chest and groin painted over before the file is written.

## Out of scope

How people turn (its own thread), ragdoll, face rig beyond what is there, making the simulation run live.

## Results

| # | What came out |
| --- | --- |
| 1 | `limits` on a character: `warn`, `stop`, `off`. Typed poses come back as typed; a pose no longer pulls on joints nobody touched. A fist closes, thumb over the fingers |
| 2 | Ready motions fit through one reader; feet stand within 10 mm on a girl, a man and a broad old person |
| 3 | See "Where the leg bends" below. Kestrel's numbers: still to come |
| 4 | Pose page: rings, boxes, aims, hand or joints, head and hand windows, breathing, groups, joint list ([POSING.md](../POSING.md)) |
| 5 | Make It Posable: templates laid in a mesh, joints moved, skin in one press; rigged files keep their bones (0.0 mm on a horse, a wolf and a cat). Bones bent along a curve, bendy bones. Long fur still tears in hard poses: 3,879 edges on the cat and 653 on the wolf stretch over 3 times |
| 6 | Joints between objects, parts parented to parts, every bone constraint, drivers, shapes, groups, weight painting. Constraints, bendy bones and inherited size and turn are checked against Blender's own numbers (`tests/data/bone_*.json.gz`): bendy within 0.1 mm and 0.05 degrees, inherited within 0.0001 |
| 7 | Muscles screen: one press, layers, click a part, sliders, test poses with the fault shown |

**Where the leg bends (2026-12-26).** A new check (`flesh.check.BonesSeen`) counts bones that come out of the skin or into each other. In a
squat it found the kneecap 62 mm out on the app-made woman and 54 mm on an imported body, and the ankle bone 13 to 15 mm inside the shin. The rig's
knee sat under the kneecap, 35 mm ahead of the round the shin really rolls on, and its hip 20 mm too far in. Import now moves hips and knees to the fitted
bones, as it already did for shoulders and elbows. Bones and rig then agree within 0.3 mm to 110 degrees, and the ankle bone stays within 0.5 mm.
Bodies made before this have to be made or imported again.

Not built: Blender's Camera Solver, Follow Track, Object Solver, Transform Cache and Geometry Attribute constraints. Not checked on a mesh: the
six-legged, snake, winged and centaur templates.
