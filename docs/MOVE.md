# Move from here to there

`animate_move` moves something from one place to another without setting keys:

```python
animate_move("ship", to=[40, 0, 25], seconds=6)                     # its middle goes there
animate_move("ship", bend=[0, 0, 12], face="turn and tilt", front="+X")  # same move, now an arc, nose first
animate_move("lantern", by=[0, 0, 0], bob=0.05, bob_seconds=4)      # floats on the spot
```

In the app: pick the thing, choose **Object > Move from Here to There** (F3 finds it too), then click where it should go. The
path shows in the view with three dots to drag (start, bend, end), and the sidebar has the time, the easing and the rest.
With several things picked they all go the same way together (`animate_objects(["ship", "boat"], by=[5, 0, 0])`), and what is attached to one of
them rides along. Dragging the thing itself later carries its whole path along. **Take the Move Away** in that section puts it back as it was (`stop_moving("ship")`).

Call it again on something that nodes make to change only what you give. A camera, box or character has keys instead: a new call
takes the place of what it did from its start frame on. Each call is one undo step.

| What moves | How |
|---|---|
| A mesh, points, an effect | a **Move from Here to There** node after everything that shapes it |
| A field model | a **Move Field from Here to There** node; renders bake the field once and place it at every frame, with motion blur |
| A camera | position keys on its Camera Body; it keeps looking at its target |
| An animated box | keys of its own |
| A character | root keys; it slides, its legs do not walk |
| A simulated body | refused: push it with a force (docs/FORCES.md) |

Something attached to another object (docs/ATTACH.md) goes to the same point in the world as anything else: `to` is where it is when
it arrives, also when what it is attached to moves or is turned. The node keeps its Start and End as seen from what it is attached to,
so when that is moved later, the end goes along. Turn, Face The Way and Bob go by it too.

Settings: Start, End and Bend (dots to drag in the view), Start Frame, Seconds, Ease and Ease At, Repeat (once, there and
back, again and again), Turn, Face The Way with Front, Bob and Bob Every, and Its Point (which point of the thing travels).
Along a bent way it keeps the speed the easing asks for. All of them are ordinary node settings, so they take keys and
expressions too. The maths is in `core/move_nodes.py`, the command in `core/move_commands.py`.

Blender does this with two keys and a graph editor, or a Follow Path constraint with a curve object; the same can still be
done here (docs/ANIMATION.md, docs/EFFECTS.md).
