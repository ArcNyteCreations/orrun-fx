# Keyframes and expressions

Any number parameter of any node can change over time, with **keyframes**, an **expression**, or both, the way Houdini channels and Blender F-curves work (from their public docs).

![Curves editor with two keyed channels and an expression, keyed fields in Properties](screenshots/houdini-core/p2-curves.png)

Code: `orrunfx/core/animation.py` (curves and the expression language), `Graph.params_at` / `channel_value` in `nodegraph.py`, `app/curve_editor.py` (Curves editor). Commands (MCP group `animation`): `set_keyframe`, `delete_keyframe`, `set_keyframes`, `set_expression`, `clear_animation`, `get_animation`, `evaluate_param`, `sample_channel`.

## Channels

A number parameter is one channel (`density`); a vector parameter has one channel per component (`position.x`, `position.y`, `position.z`), so you can animate height without touching x and y. Lists (drop-downs), text and on/off parameters are not animated.

## Keyframes

`[frame, value, interpolation]`. The interpolation says how the curve leaves the key:

| Interpolation | Curve to the next key |
| --- | --- |
| `constant` | holds, then jumps |
| `linear` | straight line |
| `smooth` (default) | smooth, never overshooting either key (clamped Catmull-Rom tangents) |
| `ease` | flat at both keys (slow in, slow out) |

Before the first key and after the last, the value holds. Whole-number parameters round.

### Keys with handles and easing (format 21)

A key can also be a dict: `{"f": frame, "v": value, "i": interpolation, "hl": [dx, dy], "hr": [dx, dy],
"ht": handle type, "e": easing mode}`. Lists stay lists when a key has no extras, so old files save byte-identical,
and old commands that edit a key keep its handles. More interpolations:

| Interpolation | Curve to the next key |
| --- | --- |
| `bezier` | cubic Bezier through the key's right handle and the next key's left handle; handle types `auto`, `auto_clamped`, `vector`, `aligned`, `free` (Blender's rules) |
| `sine` `quad` `cubic` `quart` `quint` `expo` `circ` `back` `elastic` `bounce` | Penner easings; `e` is `in`, `out`, `in_out` or `auto` (out for back, elastic, bounce) |

A channel can also be a dict `{"keys": [...], "extrapolation": "hold" | "linear" | "cycle" | "cycle_offset" |
"bounce", "modifiers": [...]}`; see [Modifiers](#modifiers). A node's channels keep their keys in `anim` and the rest beside them in `curves`.

## One store, evaluated at any time (`orrunfx.anim`)

Every animated thing reads through one store `{"channels": {"<owner>/<target>": channel}, "layers": [...]}`:
node parameters (`crate/position.z`), Rig Pose channels, character joints (`hero/upperarm.L.rx`,
`hero/root.yaw`, `hero/muscle:biceps_brachii.L`) and scene-level channels. Frames are the unit everywhere.

- `anim.evaluate(store, t)` and `anim.velocity(store, t)`: pure, sub-frame exact; the velocity is the analytic
  derivative (per frame) of the same curve.
- `anim.owner_pose(store, owner, t, skel)`: an owner's pose: joint values, world matrices, linear and angular
  velocity of every joint.
- `anim.dirty_range(before, after)`: the frames whose value can differ between two versions of a store (infinite
  ends mean "from the start" / "to the end"). Simulation caches drop only those frames.
- Layers: `{"name", "mode": "replace" | "add", "weight", "mute", "channels"}`, applied in order over the base.

The skeleton every rig shares is `orrunfx.skeleton` (joints with DOFs and limits, bones, muscles, ligaments and
organs attached to joints, correctives); `attach_to_body` binds it to an imported mesh without touching its rest
points ([plans/rig-foundation.md](plans/rig-foundation.md)).

## Animating a character

Select a character, turn on **Pose** (Animate workspace) and drag any joint: the whole body follows inside its
anatomical limits, the feet that stand stay put and the weight stays over them. Click a joint to pin it (filled green).
`Whole body` off goes back to bending one limb.

- **Fill in-betweens:** keying a pose makes the frames to the keys on either side *live*: worked out from the two keys
  every time they are asked for, so they follow every change. Feet that stand at both keys stay put, feet that move take
  a step. Bake turns them into ordinary keys.
- **In-between slider:** puts this frame part of the way between its neighbours and keys it as a *breakdown* (hollow
  diamond), which keeps its place between them when they are retimed.
- **Physics ghost:** a purple figure and a path for the centre of mass: in the air the arc gravity gives between
  take-off and landing, on the ground a path the feet can carry. Orange is off, green is fine, grey can't be judged (no
  take-off or landing in range). It never changes a key; Accept writes a layer `physics` with a strength. The root turns
  about the vertical only, so flips keep their spin.
- **Layers** play over the keys (`add` or `replace`, with a weight and mute) and can be baked into them.
- **Dope Sheet** (Timeline): objects and characters in one sheet; a character opens into limbs, joints and channels.
  Search, only selected, breakdowns, the physics bar, planted feet as a line. The wheel scrolls when the drawer is low.
- **Curves:** the picked joint's channels, with handles to drag (Shift: one side alone).

From code, each is one command and one undo step:

```
pose_key("hero", 0, pose={}, root=[0, 0, 0, 0])
pose_drag("hero", "pelvis", [0, 0, -0.16], frame=8, relative=True, live=True)   # a crouch, feet planted
pose_key("hero", 14, pose={}, root=[0, 0, 0, 0], live=True)
pose_key("hero", 20, pose={}, root=[0, -0.2, 0.13, 0])                          # a hop
pose_key("hero", 26, pose={}, root=[0, -0.4, 0, 0])
pose_key("hero", 40, pose={}, root=[0, -0.4, 0, 0])
anim_tween("hero", 4, 0.7)                                                      # most of the way down by frame 4
physics_ghost("hero")["spans"]                                                  # what is off, where and by how much
physics_accept("hero", weight=0.8)
anim_score("hero")                                                              # foot slide, balance, flight, limits
```

## Clean up captured motion

Pick a character, right-click a key in Curves or the Dope Sheet and choose **Clean Up > Clean Up Motion**. In one undo step it repairs
flips, takes the shake out, keeps the feet where they stand, and leaves few keys, each a whole pose. More *Allowed Change* gives fewer keys.
It cleans the keys; layers stay on top as they are.

The same menu works on any chosen keys, of characters and of everything else:

| Tool | What it does |
| --- | --- |
| Smooth (Gaussian), Butterworth Smooth | the same keys, evened out |
| Decimate (Ratio), Decimate (Allowed Change), Clean Keyframes | fewer keys, the same motion, and the rest untouched when only some keys are chosen |
| Discontinuity (Euler) Filter | turns that jump by 360 degrees between keys no longer spin round |
| Bake Channels | a key on every frame, modifiers worked in |

```
anim_clean_up("hero", shake=1.0, allowed=2.0)                  # or keys=20 for at most 20
anim_smooth("hero/upperarm.L.rx", method="butterworth", cutoff=3.0)
anim_decimate("crate/position.z", mode="error", allowed=0.01)
anim_fix_flips("hero")
```

## Modifiers

A modifier changes what a curve plays and leaves its keys alone. The **Modifiers** button of the Curves panel lists those of the chosen
curve, worked from top to bottom. Blender's are all there (Generator, Built-in Function, Envelope, Cycles, Noise, Limits, Stepped
Interpolation, Smooth), and two more: **Lag** trails behind the keys, and **Spring** swings past them and settles. Each can be muted, mixed
in by Influence, and limited to a range of frames that it blends into and out of.

A frame plays the same whether you jump to it or play up to it. On a node, an expression works on the keys first and the modifiers on
what it gives. For a whole object that trails or wobbles, see [CONSTRAINTS.md](CONSTRAINTS.md).

## Many keys at once in Curves

| What | How |
| --- | --- |
| One more key, or one less | Shift+click |
| What a box touches; everything; nothing | drag over empty space; A; Alt+A |
| Move, scale from the playhead | G, S, or drag a chosen key; X or Y for one direction; type a number; Esc puts it back |
| Copy, paste at the playhead, duplicate | Ctrl+C, Ctrl+V, Shift+D |
| Delete | X or Delete |
| Interpolation, easing, handle type | right-click |
| Slider tools: Scale Average, Push Pull, Blend to Neighbor, Shear, Time Offset | right-click |

They work on every chosen channel, and one drag is one undo step.

## Expressions

A small, safe subset of Python, evaluated every frame. Only numbers, arithmetic, comparisons, `a if c else b` and these names work, so a scene file can never run code:

| Name | Meaning |
| --- | --- |
| `F`, `T`, `FPS` | frame, time in seconds, frames per second |
| `value` | the channel's keyed value at this frame (or its plain value) |
| `ch("node.param")`, `ch("node.param.z")` | another parameter at the same frame (a channel reference) |
| `pi`, `e` | constants |
| `sin cos tan asin acos atan atan2 sqrt exp log pow abs min max floor ceil round sign radians degrees` | maths |
| `clamp(x, lo, hi)`, `lerp(a, b, t)`, `fit(x, a, b, c, d)`, `smoothstep(a, b, x)` | shaping |
| `noise(x, seed)`, `rand(x, seed)` | smooth noise in [-1, 1], repeatable random in [0, 1) |

Examples: `800 + 200 * sin(F / 8)`, `value + noise(T * 4) * 0.05`, `ch("crate.position.z") + 0.2`, `fit(F, 0, 48, 0, 2)`.

An expression is checked when it is set: a typo, an unknown name, a reference to a missing node, a loop of references (`a` reads `b` reads `a`) or a value past the parameter's limits is refused with the reason, and nothing changes. A value that leaves the limits only at a later frame is reported with that frame when the node cooks there.

## How time reaches the nodes

- Cooking takes a frame. A node's cache key hashes its values **at that frame**, so a node recooks only when its values actually change between frames, and unanimated nodes never recook.
- Geometry nodes cook at the timeline frame: the Spreadsheet (and `get_geometry(frame=...)`) follow the playhead.
- **Simulations start from the scene cooked at frame 0.** An animated rigid box's position sets where it starts. Solvers that read animated values on every step (wind, emission rate, stiffness over time) come with the force and emitter nodes.

## In the app

- **Properties:** every number field has a keyframe button. A hollow diamond adds a key on the current frame; a filled one (a key on this frame) removes it; a dot inside means the channel is animated; an *f* means an expression. Animated fields have a coloured left edge (yellow on a key, green when animated, teal for an expression). Editing an animated field keys the current frame. Right-click a field for Insert/Delete keyframe, Add/Edit expression and Clear animation.
- **Curves editor** (tabbed with the Node Editor and Spreadsheet): the selected node's channels as curves. Drag keys (Shift: value only, Ctrl: frame only), double-click a curve to add a key, right-click a key for its interpolation or Delete, X deletes the selected key. Several channels are each scaled to fit (N, or the header button, toggles this). Expression channels draw dashed.
- **Timeline:** the selected node's keys show as diamonds on the ruler.
- **Handles:** a selected key's handles drag in the Curves editor (Shift: one side alone).

## For agents

```
set_keyframe(node="crate", param="position", component="z", frame=0, value=1.0)
set_keyframe(node="crate", param="position", component="z", frame=24, value=0.2, interpolation="ease")
set_expression(node="crate", param="density", expression="800 + 200 * sin(F / 8)")
get_animation(node="crate")
anim_channels("hero")                                   # every channel of a character, node or the scene
anim_evaluate(36.0, owner="hero", velocity=True)        # values (and per-frame rates) at a sub-frame time
anim_set_key("hero/upperarm.L.rx", 24, 40.0, interpolation="bezier", handle_right=[4, 2], handle_type="free")
anim_set_channel("hero/upperarm.L.rx", extrapolation="cycle")
skel_info("hero")                                       # the shared skeleton: joints, DOFs, limits, attachments
sample_channel(node="crate", param="position", component="z", start=0, end=24, step=6)
```
