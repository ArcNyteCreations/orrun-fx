# Posing a person: the controls on the body

Select a person or a creature, then the Pose tool (or right-click, Pose Mode). Everything here works on people made in the app and on imported ones
(Character Creator's, say), and every control has a command, named in brackets. Keys, in-betweens, layers and pins are in
[ANIMATION.md](ANIMATION.md#animating-a-character).

## Controls on the body

Every joint that turns has a ring around the body where it bends: blue on the left, orange on the right, green in the middle. Drag a ring
to pull that joint along, or pick it and use the coloured turn rings. The Pose page has the same joint by numbers: a slider for each way it
turns, with what each end means, typed X, Y and Z in any order (`pose_joint`), a lock per way it turns, and the control's shape, size and
colour. Groups (Body, Head, Left arm...) are shown, hidden or shown alone with their buttons (`rig_setup`).

- **Limits.** "Warn" (the usual) shows in red what a body can't do and changes nothing. "Stop" keeps every pose inside, also what drivers turn; a bone
  constraint works after that and can still pull a joint past its range. "Off" says nothing.
  Turning one joint never moves another.
- **The ring on the ground** carries the whole person, its arc turns them, its arrow lifts them.
- **Feet** roll from heel to toe with one slider; toes stay where they stand (`pose_foot`).

## Hand or joints

Each arm and leg is led either by its joints or by its hand or foot. The one that leads is drawn bold, the other thin.

- **Its joints (FK):** you turn shoulder, elbow and wrist. From key to key the hand swings in an arc, and it moves with the body. Right for
  walking, waving, throwing.
- **Its hand or foot (IK):** you place the box around the hand. It stays there while the body moves and goes straight from key to key.
  Right for a hand on a table or a foot on a pedal. The diamond in front of the elbow or knee is its aim: drag it to turn the elbow without
  moving the hand (`limb_aim`).

Switch on the Pose page ("What leads the left arm"), or right-click the arm (`limb_ik`). Nothing moves at the frame you switch at. The slider
gives a bit of both; "Ease in" goes there from the key before. **Goes along with** says what a leading hand stays with: the world, the
hips, chest or head, the other hand, or an object of the scene, so a hand on a steering wheel follows the car.

**May stretch** lets an arm or leg become longer than it is when its hand is led out of reach, or as long as you key it. It is off, because real
arms don't; it is there for cartoons and creatures.

## Bone constraints

What a bone does on top of its keys: a hand that stays on a cup, a head that looks at someone, a knee that turns only so far. Pick the bone,
then Pose page > Constraints > Add constraint, or right-click the bone. They have Blender's settings and give Blender's results (how closely: docs/plans/control-rig.md): Copy
Location, Rotation, Scale and Transforms, Limit Location, Rotation, Scale and Distance, Maintain Volume, Transformation, Inverse Kinematics,
Spline IK, Damped, Locked and plain Track To, Stretch To, Clamp To, Child Of, Armature, Floor, Follow Path, Pivot, Shrinkwrap and Action
(`add_bone_constraint`, `set_bone_constraint`, `remove_bone_constraint`, `bone_constraints`).

- The **target** is an object, a bone of the same body, or another person, or one of their bones. Moving targets are followed frame by frame.
- They work from top to bottom. The arrow moves one up; the box switches it off for now; the diamond keys its influence.
- A bone's **Y runs along it, X is the axis it bends about**, whatever program the skeleton came from. A head and a chest face along Z.
- **Apply** keys the pose it makes at this frame and removes it. A move off the joint or a stretch can't be kept in joint angles, so that part goes.
- The body, clothes, armor and things held in the hand all follow the constrained bones. Two people can't both follow each other.
- Curves and surfaces count as they are at the start of the shot; they move and turn with their object, but a curve whose points are animated
  is not followed.

Not built: Blender's Geometry Attribute constraint, and those for camera tracking (Camera Solver, Follow Track, Object Solver) and Alembic
caches (Transform Cache).

## What a bone is made of

*Bone*, under the constraints on the Pose page, unfolds what the picked bone takes and gives (`bone_settings`, `set_bone`):

- **Turns with the bone before** (Blender: Inherit Rotation). Off: it goes along but keeps facing the way it does, like a head that stays level.
- **Takes size** (Inherit Scale): all of the size of the bone before, all without skew, along its own axes, evenly, or none.
- **Moves the skin** (Deform). Off: the skin there goes with the bones beside it.
- **Bendy**: in how many pieces its skin bends (Bendy Bones). Over 1 it follows a smooth curve from the bone before to the one after, and can be
  bowed, twisted and eased; the diamonds key those numbers. A drawn-out cartoon arm, a soft spine or a rubber hose needs no extra bones.

## Tails, tentacles and backs

Pick any bone of a tail, tentacle, neck or back, then *Bone > Bend along a curve*. A few points appear on it: drag one and the whole run bends
smoothly, on top of the pose it has. Letting go keys the point at this frame. The bones keep their lengths, so a tail doesn't grow, unless
*Stretches to the last point* is on. By command: `add_bone_curve`, `pull_bone_curve`, `list_bone_curves`, `remove_bone_curve`. To lie along a
curve object of the scene instead, use the Spline IK constraint.

## Skin weights

**Skin Weights** on the Pose page (also under *Rig* in the right-click menu of a body being posed, and in the command search) shows which skin
follows which bone: blue follows the picked bone not at all, green half, red all the way. Pick a bone in the list, or point at the body
and press **I**. The line under the list says which bones carry the skin under the mouse. A limb's joint stands for all the small
twist bones along it.

Drag on the body to paint. The skin moves with the pose as you paint it, so bend the joint first and brush the fold away.

| Do | Mouse and keys |
| --- | --- |
| More, less of this bone | drag, Ctrl+drag (or **Add**, **Take away**) |
| Bring it to an exact share | **Set**, with **Share** |
| Even out all the bones there | Shift+drag (or **Smooth**) |
| Size, strength | F, Shift+F and move, click to keep; [ and ] |
| Both sides at once | X |
| Call a stroke off, leave | Esc |

The shares of a point always add up to one. A stroke stays on the skin it is joined to, so a finger's stroke never lands on the next
finger; **Through** lifts that. **Lock this bone** keeps what a bone carries whatever is painted beside it.

**This bone**: *Smooth*, *Levels* (nothing below, all above), *By distance* (the skin within reach of the bone, Blender's envelope),
*Invert*, *Carry nothing* (Blender's Deform off: the bone it hangs from takes its skin), *As it came*. **The whole body**: *Mirror*,
*Limit* (the strongest few bones, for games), *Clean*, *Undo all painting*.

By command: `skin_weights` (what follows what), `weight_paint` (one stroke), `weight_tool` (the buttons, and `gradient` between two
places), `rig_setup(weight_locks=...)`. Only the points that were changed are kept, in the scene, not in the person's file; the same
person in another scene is as they came. With muscles and fat on, the flesh moves most of the skin itself and the weights carry the
head, the hands and the feet. Clothes keep the weights they were made with.

## Shapes and drivers

Pose page, **Shapes and Drivers...** (also under *Rig* in the right-click menu of a body being posed). A shape is Blender's shape key on a body: skin that
stands somewhere else. A driver lets one thing move another by itself on every frame, such as a bent elbow that swells the biceps.

**Make a shape.** Pick a bone, a side, how far the skin comes out and how far it reaches, and press *Add Shape*. Or press *Save Body to
Model On...*, move its points in Blender or any other program, and read it back with *Shape from File...*: the body goes out in the pose it
stands in, so a crease is modelled where it shows. Add and remove no points. A slider says how much shows; *Key* keys it.

**Make a driver.** Pick a joint and press *Add a Driver*. The card reads as a sentence: *when* the elbow bends, *it moves* the shape; *at* 0° *it
is* 0, *at* 90° *it is* 1. Pose the body and press *Here* to take the number as it is now. Between two points it goes straight, through more
it goes softly, and past the ends it holds. *More* has several things at once, a formula (`a * 0.5 + sin(F / 10)`), and whether it replaces what
is keyed, adds to it or multiplies it.

| It goes by | It moves |
| --- | --- |
| how far a joint turns | a shape of the skin, of the face |
| how far apart two joints or things are | another joint |
| how differently two are turned | breathing |
| where something is | how much a hand leads its arm, how long a limb is |
| another setting of the body | a bone constraint, a muscle |
| the frame number | any number of a shape in the scene (its keys are kept up to date with the pose) |

A driver reads the pose as it is without drivers, so none can go round in a circle; one that reads what an earlier one moves gets the new
number. By command: `list_drivers`, `add_driver`, `set_driver`, `remove_driver`, `skin_shapes`, `add_skin_shape`, `key_skin_shape`,
`remove_skin_shape`, `save_body_mesh`. Clothes lie over a shape, and it sits on top of the simulated muscles and fat.

## Groups of your own

*My Groups* on the Pose page: make a group from the picked control, tick others into it, hide it with its button, or *Work on Only* that one.

## The joint list

All joints as a list that opens and closes, each under the one it hangs from, in the colours of the controls. Type to search. A click picks
the joint, a right click has the same menu as on the body. The mark at the end says IK, FK, locked or constrained.

## The head window

Pose page, "Head...". Dots on brows, lids, eyes, nose, cheeks, lips and jaw, on a picture of the person's own face; drag one and both sides
move, or one side only. Below: sliders for every face shape the person has, ready expressions with a strength, mouth shapes for talking, and
your own saved ones. It keys the frame you are on (`face_expression`, `face_shapes`, `face_mouth`).
A body imported with Character Creator's moving wrinkles has a Wrinkles tab too: how strongly its skin creases, all over and by region
(`character_wrinkles`). Hard breathing creases it as well.

## The hand window

Pose page, "Hands...". A picture of the hand with a dot on every knuckle, sliders for curl per finger, spread and thumb, and ready shapes
(Relaxed, Flat, Fist, Point, Grip...), on one hand or both (`pose_hand`).

## Breathing

Pose page, "Breathing...". On top of any pose or motion: ribs, belly, collarbones and back move, muscles, fat and clothes with them, and hard
breathing opens the mouth and nostrils. One slider, Effort, goes from asleep through calm, working and winded to gasping; it can be keyed, so
somebody can run out of breath and calm down again. "From how hard they have been running" does that by itself. Speed, depth, chest or
belly, held breaths and sighs are there too. Breathing gives way to speech: in before a line, out while it is said (`character_breathing`,
`breathing_at`). The numbers behind it and their sources are at the top of `src/orrunfx/character/breath.py`.

## Creatures of your own

File, "Make It Posable…" (or right-click a shape) turns any mesh into something with bones to pose: a shape in the scene, an animal from the
Library, or an OBJ, glTF, FBX, USD or Alembic file (`make_creature`).

1. Pick the mesh and a ready skeleton: a person, four legs, horse, cat, wolf, bird, fish, tail, tentacle, six legs, serpent, a winged
   person or a centaur (`list_creatures`). "Four legs" does for animals that aren't on the list.
2. The mesh must stand as the skeleton does: feet on the ground and apart, arms or wings away from the body. Say which side the front view
   shows if it faces another way.
3. "Make It Posable" sizes the skeleton to the mesh, puts each joint in the middle of the flesh and gives the skin its shares of every
   bone, up to a minute for a detailed animal. Colours and textures stay. "Grow muscles on the bones" adds muscles too.
4. Look at the bones. "Move Joints" shows the body at rest with a dot on every joint: drag one that sits wrong, or type its place; "Both
   sides" moves its twin along (`move_creature_joint`). Then "Work Out the Skin" (`fit_creature`). Poses you made stay. "Start Over with
   This" lays another skeleton in the same mesh.

Then everything on this page works on it: rings, limits, groups, constraints, drivers, painting the shares. Hooves and paws lead a leg as a
foot does ("Hand or joints"), and what lies between knee and paw bends along so that the paw stays flat.

## Files that are rigged already

A glTF or FBX with a skeleton, and the Library's animals, keep the bones, the skin and the motions they were made with: pick "The bones it
came with" (`import_rigged`). Its motions are listed under "Its own motions"; "Play from Here" keys one from the playhead on, as often
over as you say, going on from where the last round ended (`play_own_motion`). The keys are ordinary keys. Left and right are read from the
bones' names however the maker wrote them, and an animal's legs are found by where they stand.
