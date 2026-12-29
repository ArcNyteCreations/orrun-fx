# Aim, follow a path, trail behind

A constraint moves or turns a whole object without keys: a spotlight keeps on a walking person, a cart runs along a road, a lantern sways
after its cart stops. Shapes, empties, lamps, cameras, forces, smoke sources and keyed boxes can have them. What the simulation moves can't.
Plan, with Blender's settings beside ours: [plans/motion-cleanup.md](plans/motion-cleanup.md).

## In the app

Pick what should aim or follow, Shift+click its target, and choose Object > Constraints. A character as the target offers its joints. The
sidebar's Constraints lists what an object has. They work from top to bottom, after what the object is attached to.

| Constraint | What it does |
| --- | --- |
| Copy Location | sits where the target is, on the axes picked; Offset adds its own place |
| Copy Rotation | turns as the target does, on the axes picked |
| Copy Scale | is as large as the target; Power squares or turns it round, Offset multiplies its own size |
| Copy Transforms | sits, turns and grows as the target does |
| Limit Distance | stays within a distance of the target, outside it, or always that far |
| Limit Location, Limit Rotation | goes and turns no further than its limits, in world space |
| Limit Scale | grows and shrinks no further than its limits |
| Floor | stays on one side of the target's level |
| Track To | points an axis at the target and stays upright |
| Damped Track | the shortest turn to the target |
| Locked Track | turns only about one axis, as a turret does |
| Follow Path | travels along a curve in a number of frames, at even speed, facing along it (Follow Curve) |
| Lag | follows its own movement late and softly |
| Spring | swings past where it should be and settles |
| Joint | turns or slides on what it is attached to: hinge, slider, piston or ball |

- Lamps and cameras aim along their view; other things along -Y, their front. Track Axis changes that.
- Influence, and Follow Path's Offset and Offset Factor, can be keyed: the diamond beside the number. Their keys show in Curves.
- Apply leaves the object where the constraint put it at this frame and takes the constraint off.
- Things that aim at each other in a circle are refused, with the reason.

## Joints between objects

For a lid on a box or a drawer in a cabinet that stay separate objects: Object > Constraints > Joint > To (the other one) > Hinge, Slider,
Piston or Ball. The object is attached to the other one, with the joint where the two meet. Drag the ring to turn it, the dot to slide it,
or type the value in the sidebar; the diamond beside it sets a key. Limits stops it where it should stop. Joint At and Axis move the joint. Rig mode's
joints (docs/RIG_MODE.md) are for the parts of one model, with gears, rams and a physical mode.

## In commands and in a file

```
add_constraint("spot", "track_to", target="hero", part="c_head")
add_constraint("cart", "follow_path", target="road", values={"frames": 120}, frame=1)
add_constraint("lantern", "spring", values={"frames": 14, "damping": 0.15})
joint_objects("lid", "box", "hinge", limits=[0, 110])
set_constraint("spot", "track_to", values={"influence": 0.0}, frame=48)
```

`object_constraints` lists what an object has and every setting it could change. They are stored in `graph.props[name].constraints` and
worked out in `core/constraints.py`; keyed numbers are channels `constraint:<object>/<id>.<setting>`. Lag and Spring give a frame the same
place whether it was played to or jumped to.
