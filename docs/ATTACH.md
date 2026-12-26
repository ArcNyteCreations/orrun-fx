# Attach, group and select several things

A cup follows a hand, a lamp rides on a car, and ten chairs move as one. Plan: [plans/attach-group-select.md](plans/attach-group-select.md),
with every Blender setting for this beside ours.

## Select several

| What | How |
| --- | --- |
| One more, or one less | Shift+click in the view, Ctrl+click in the list |
| A run in the list | Shift+click |
| What a box touches | B, then drag; or drag with the Select tool. Shift adds, Ctrl takes away |
| Everything, nothing | A, Alt+A |
| The rest instead | Select > Invert Selection |
| Children, parent, siblings, same group, same kind | Shift+G |

The object picked last is the active one: the sidebar shows its settings, and the others are attached to it. Move, rotate, scale, duplicate,
delete, hide and key (G, R, S, Shift+D, X, H, I) work on all of them, each as one undo step. Object > Transform Pivot Point sets the point:
Bounding Box Center (their shared middle), Individual Origins (each one's own middle), or Active Element (the active object).

## Attach

Pick what should follow, Shift+click what it should follow, and press Ctrl+P. With one object picked, Ctrl+P lists everything it can be attached
to. A character offers its joints (hands, head and the rest). The object stays where it is and moves along from then on. "From Frame N On" is for
picking something up in the middle of a shot, and Alt+P, "Clear Parent from Frame N On", for putting it down.

- The sidebar's Relations has the same settings: what it is on, which joint or points of a mesh, and whether it takes the location, the rotation and the scale.
- Shapes, empties, cameras, lamps, forces, smoke sources and keyed boxes can be attached. A rigid box, cloth, a liquid or a character cannot:
  the simulation moves those, and the message says what to do instead. Everything can be attached *to*.
- With the Light tools open and a lamp picked, Ctrl+P and Alt+P are about that lamp. What is on a camera moves and turns with it.
- A change in the sidebar's Relations is for the stretch of the shot on show, up to the next pick-up or put-down.
- A force or smoke source on a tumbling rigid box follows both its place and its turn. Taps can only ride on a box, by their own Ride On setting.
- An empty (Add > Empty) is a point no render shows. With objects picked, it is put in their middle and they are attached to it.
- A shape on something simulated is where that thing was simulated to be, so simulate the shot first.
- While an attached object is edited, sculpted or painted, it is shown at its own place. Its drag handles are hidden while what it is on is
  turned or scaled; G, R and S always work.
- Fields scale evenly with what they are on; a mesh also takes an uneven scale.

To aim at something, travel along a curve, or trail behind what an object is on, add a constraint: [CONSTRAINTS.md](CONSTRAINTS.md).

## Groups

Groups are Blender's collections: they keep the object list tidy. They come first in the list, and an object's row is inside its
group; what is in none stays under its kind (Shapes, Fluids ...).

| What | How |
| --- | --- |
| A new group | Ctrl+G, or the button beside "Find an object": of what is picked, or an empty one |
| Put something in, move it to another | drag its row onto the group, or onto anything in it |
| Have it in both | hold Ctrl while dropping |
| Take it out | drag it outside every group |
| A group in a group | drag the group's row onto the other one |
| Hide it, leave it out of renders | its eye and its picture icon |
| Select all of it | click its row |
| Rename, color, lock against clicks, delete | double click, or right click |

An object in several groups has its row in the first one and a dimmed one in the others.

## In a file and in commands

`graph.props[name]` holds `parent`, `parent_type`, `parent_part`, `parent_takes`, `parent_inverse`, `parent_later` (the changes in the shot) and `sets`;
`graph.sets` holds what a group has itself. An object is drawn at `F @ own`, where `F` is the place of what it is on times `parent_inverse`
(`core/attach.py`). The commands are the `objects` group of the API: `attach_object`, `detach_object`, `group_objects`, `transform_objects`
and the rest. `tests/data/blender/parenting.json` holds Blender's own matrices, which the tests compare with.
