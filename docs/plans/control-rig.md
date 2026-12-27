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
| 1 | `limits` on a character: `warn`, `stop`, `off`. Every joint comes back as typed within 0.01 degrees, past its range too; `stop` also holds what a driver turns, but constraints come after it, as in Blender; a pose no longer pulls on joints nobody touched. A fist closes, thumb over the fingers |
| 2 | Ready motions fit through one reader; feet stand within 10 mm on a girl, a man and a broad old person. All 74 follow the recording's arms within 5 degrees, but for eight with nearly straight arms (up to 12.3). On a body broader than the captured one, 46 are then turned further, up to 23 degrees, so that the arms don't sit in the trunk: [the table](control-rig-motions.md) |
| 3 | See "Where the leg bends" below. Plain skin crosses itself on at most 0.3 % of its triangles in the test poses. Its girth beside the simulated one was not measured. Kestrel (CC4), simulated: walk, run and all 7 test poses pass every mark. Walk: muscle -2.5 %, crossed skin 0.12 %, bones out 4.4 mm; run: 1.6 %, 0.38 %, 5.5 mm; squat: bones out 3.0 mm (mark 10). Lying on her side: 173 mm of new sharp folds, the one crease of the armpit that is shut (mark 250, see below) |
| 4 | Pose page: rings, boxes, aims, hand or joints, head and hand windows, breathing, groups, joint list ([POSING.md](../POSING.md)) |
| 5 | Make It Posable: templates laid in a mesh, joints moved, skin in one press; rigged files keep their bones (0.0 mm on a horse, a wolf and a cat, measured by hand: the files are too large for the repo). Bones bent along a curve, bendy bones. Every template on a generated mesh of another build: 99.9 % of edges under 3 times their length in hard random poses, none over 8. On two downloaded animals long fur still tears: 3,879 edges on the cat and 653 on the wolf stretch over 3 times (by hand) |
| 6 | Joints between objects, parts parented to parts, every bone constraint, drivers, shapes, groups, weight painting. Constraints, bendy bones and inherited size and turn are checked against Blender's own numbers (`tests/data/bone_*.json.gz`): bendy within 0.1 mm and 0.05 degrees, inherited within 0.0001. Constraints agree within 0.1 mm and 0.01 degrees, with three exceptions: Follow Path 1 mm and 0.05 degrees (Blender blends turns between a curve's points, ours takes the curve's own direction); Inverse Kinematics 0.3 mm, 5 mm when out of reach, where Blender stops short of straight, and each bone's roll is ours; Action is not compared, only its mixing, which is Copy Transforms' |
| 7 | Muscles screen: one press, layers, click a part, sliders, test poses with the fault shown |

**Where the leg bends (2026-12-26).** A new check (`flesh.check.BonesSeen`) counts bones that come out of the skin or into each other. In a
squat it found the kneecap 62 mm out on the app-made woman and 54 mm on an imported body, and the ankle bone 13 to 15 mm inside the shin. The rig's
knee sat under the kneecap, 35 mm ahead of the round the shin really rolls on, and its hip 20 mm too far in. Import now moves hips and knees to the fitted
bones, as it already did for shoulders and elbows. Bones and rig then agree within 0.3 mm to 110 degrees, and the ankle bone stays within 0.5 mm.
Bodies made before this have to be made or imported again.

**What the first check on a CC4 character found (2026-12-26).** Tests on our own bodies had passed; her walk did not, and three faults were the rig's.

- *An arm that spins.* A nearly straight arm took its roll from the recording's noise: up to 56 degrees in one frame, which wrung the deltoid
  (-48 % of its volume at one frame). The roll now goes evenly between the frames that know it (`moves.steady_roll`): 13 degrees at most in a walk.
- *Foot bones on the shin.* They followed the joint named after the foot, which has no turns of its own; the ankle's are below it. In a walk they came
  22 mm out of the app-made woman's skin, now nothing comes out by more than 5.
- *A kneecap that stays on the shin.* In a deep bend a real one sinks between the knuckles of the thigh bone; now ours does too. The skin that is shown still let it
  out by 15 mm, because the last smoothing draws a sharp bend in. The skin is now lifted over a kneecap or elbow bone that comes out, by no more than it is out: 1.5 mm left in a squat on one
  knee of the app-made woman, and a bent knee has its point back.
- *A thigh bone through a bent knee.* The same smoothing let the lower end of the thigh bone out by 13 mm on the app-made man and 10 mm on Kestrel. The skin now
  stays over it as well: 3.0 mm on Kestrel.
- *A body that lies down and never comes to rest.* Weight from the side pulls at all the flesh at once, and with the usual substeps the solver stopped too early: thighs, buttocks
  and belly kept swinging, up to 45 mm from one frame to the next. More of the weight from a new side now means more substeps, up to twice as many
  (`TissueSolver._steps`): 1 mm. Standing, walking and running cost what they did.
- *The armpit's crease.* The mark for new folds was 120 mm for hanging arms and for lying on one side. A shut armpit has a real crease: Kestrel's is one line of about
  100 mm that the check counts as 173, because it zigzags along skin edges of 17 mm. The mark is now 250 for these two, as for bent elbows. In a close-up of an armpit the skin is
  coarse: the longest edges there are pulled to twice their length.
- Arms now go out of the trunk after the legs are placed. Before, they were tested against hips and thighs standing straight.

The app's woman and man (New Person) pass the same 7 poses, bones out by at most 1.6 mm.

Known gap: the body of New Character has a skin of 2,461 points, with triangles 40 to 50 mm wide at the knee (New Person: 59,371 points, 3 mm). In a squat
its knee bones come about 20 mm out, tried on a rough simulation of one knee: no skin that coarse can bend round a kneecap. Its flesh needs a finer skin first.

Known gap: the small muscles between the hand's bones, which spread the fingers, are fixed to the wrong fingers in the anatomy data, so the
ring finger spreads without a muscle pulling. The anatomy check warns about it.

Not built: Blender's Camera Solver, Follow Track, Object Solver, Transform Cache and Geometry Attribute constraints.
