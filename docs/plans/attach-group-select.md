# Attach, group and select several things

Owner 2026-12-23, 9:44 PM Pacific: "lets do it!" to "Attach and group: a cup follows a hand, and you can select several
things at once". One PR. It closes gap 8 of the feature judges' list. Built on the two-Ls UI branch (its objects list,
sidebar and transform commands); the PR opens after that one has merged.

## Goal

1. Pick a cup, press Attach, click a hand: from then on the cup goes where the hand goes, in the view, in renders and
   for what it collides with. It can be let go, or handed on, at any frame.
2. Shift+click and box select pick several objects; move, turn, scale, duplicate, delete, hide, key, attach and group
   work on all of them, as one undo step.
3. Groups in the list: name, show and hide, pick everything in one, move it as one.

## How it works

**One system.** "Parent" and "Sets" are already stored with every object and nothing reads them (scene/object_props.py).
They become what acts; no second store.

**Attach.** A child is drawn at `F(frame) @ own place`, with `F = place of the parent(frame) @ inverse`. `inverse` is taken
when it is attached, so the child stays where it is (or it is left out, and the child jumps onto the parent). Parents
can have parents; a loop is refused. The child's own keys go on working on top.
- *Stages:* an object has any number of "from this frame on" changes: attach to the left hand at 12, to the right at 40, let
  go at 60. Each takes over without a jump. Blender needs several Child Of constraints with keyed influence for this.
- *Where it happens:* the graph that is cooked for a picture gets one more transform under the object's own end
  (`core/attach.py`, called from `scene_view.for_picture`). View, renders, picking, bounds and motion blur all read that,
  so none of them needs to know. A scene that attaches nothing cooks the same graph as before.
- *Moving an attached object* turns the mouse's world step into the parent's space first.

| Parent | Followed by | From |
|---|---|---|
| shape, empty | place, turn, scale | its transform and its own parents |
| character: whole, or any joint | place, turn | the animated skeleton (the pose the body is drawn in) |
| animated box | place, turn | its keys |
| rigid box | place, turn | the cooked frames; its start before that |
| cloth, liquid, sand, broken things | place (their middle) | the cooked frames |
| 1 or 3 points of a shape's mesh | place; with 3 also the turn | the cooked mesh |

| Child | How |
|---|---|
| shape, mesh, empty | the extra transform |
| camera, lamp | its place and direction are carried at each frame |
| animated box, force object, gas source, a shape with Collides on | the simulation gets its path as keys. Such a child can't hang on something simulated, except a force or source on a rigid box |
| rigid box, cloth, liquid, breakable, character | refused, with what to do instead: the simulation moves them |

**Groups.** Membership is `sets` (an object can be in several). `graph["sets"]` holds what a group itself has: its parent
group, shown in the view, shown in renders, can be picked, colour. An object is hidden when every group it is in is
hidden, as in Blender.

**Empty.** A new node that draws nothing in a render: something to attach to and to key, so that a group moves as one.

**Several at once.** Commands take a list. Turning and scaling go about the shared middle, each object's own middle, the
active one, or a point. When a parent and its child are both picked only the parent is moved.

## Blender's settings for this area

From Blender's Object > Parent, Relations, Collections, Select and pivot menus. "Gap" rows are left out on purpose and
said in the PR.

| Blender | Here |
|---|---|
| Set Parent: Object, Object (Keep Transform) | Attach, keeps its place |
| Set Parent: Object (Without Inverse) | Attach, jump onto it |
| Bone, Bone Relative | a joint (a joint's own frame; there is no other kind) |
| Vertex, Vertex (Triangle) | 1 or 3 points of a shape's mesh. Gap: points of cloth and of a character's skin |
| Clear Parent; Clear and Keep Transformation; Clear Parent Inverse | Detach (stays); Detach (back to its own place); Attach, jump |
| Child Of with keyed influence | stages. Gap: a partial influence between 0 and 1 |
| Child Of: location, rotation, scale axes on and off | which of place, turn and scale it takes |
| Armature Deform, Curve Deform, Follow Path, Lattice | have their own tools here (rig, curves, lattice) |
| Make Vertex Parent on simulated meshes | Gap |
| Delta transform, transform locks | stay stored without effect. Gap |
| Collections: new, link, move, unlink, nested, colour | groups: the same |
| Hide in viewport, disable in renders, disable selection | the same |
| Exclude from view layer, indirect only, holdout per collection | Gap: view layers do not exist here |
| Instance a collection | Gap: village builder's work |
| Select: all, none, invert, box, extend, toggle | the same. Gap: circle and lasso |
| Select grouped: children, immediate children, parent, siblings, collection, type | the same |
| Select mirror, pattern, linked data | by name pattern. Gap: mirror, linked |
| Pivot: bounding box centre, individual origins, active, 3D cursor, median | shared middle, own middle, active, point. Gap: the 3D cursor |
| Snap to and proportional edit across objects | out of scope |

## Out of scope

Constraints other than attaching. A thing held by a hand and then thrown (switching from attached to simulated): named as the
next step in the PR.

## Steps

| Step | What | Check |
|---|---|---|
| 1 | `core/attach.py`, props, format step, old file | F against Blender's own matrices (parent, bone-like chain, uneven scale), stages without a jump, loops refused, a scene without attachments cooks byte-equal keys |
| 2 | Commands: attach, detach, groups, empty, several at once | one undo step each; both picked parent and child move once |
| 3 | Simulation side: Collides, animated boxes, forces, gas | a carried plate pushes a box; the collider is where the picture is |
| 4 | Cameras and lamps | a lamp in a hand lights from the hand at every rendered frame |
| 5 | Selection, clicks, keys, list rows, sidebar | scripted clicks in the real window; monkey test entries |
| 6 | Fresh check against this plan, code review, pictures for Arc | |
