# No freezes in the app

Approved by the owner on 2026-12-28 as one pull request ("Build all of it"). The measurements behind it were made with
`packaging/freezes` on a Windows PC with a 4090: 246 steps, half of them stopped the window for over 0.1 s.

## Goal

The window never stands still. No stop over 0.1 s in everyday use and none over 0.25 s in very large scenes. Pictures look the
same as before.

## Scope

1. **Graphics library.** Our own SlangPy build (`packaging/slangpy`) lets go of Python's lock in long calls and gives every
   device a lock of its own. `sculpt_correction_stats` and `sculpt_changed` in the compiled core let go of it too.
2. **Programs before they are needed.** A helper process builds the programs of every view mode when the app starts, as
   `orrunrender/slang/warm.py` does for Rendered. Until a mode is ready the view keeps the look it has. The window's thread
   never makes a program.
3. **The window only draws finished things.** Skin colours, joint limits, wall cracks, sea and sheet normals and the packing of
   shapes are worked out on another thread, in compiled code where they are heavy. Pose handles go to the card once, not every
   frame. A new person is plain gray until its skin colours are in.
4. **Only what changed.** An edit updates the outliner, the settings, the node cards and the log where they changed, and a
   burst of edits is one update.
5. **Progress card.** Any job over about 2 s (importing a body or a prop, starting Rendered, opening a large scene, starting the
   app) shows its step, n of m, the time so far and Cancel. It shows real progress only, stays until the job ends, and ends
   with a clear line. An imported body shows in gray as soon as its shape and skeleton are there. Cancel leaves nothing behind.
6. **Guard.** The nightly runs `packaging/freezes` and fails on long stops. The app's log notes every stop from 0.5 s with its
   cause (it was 20 s).

## Out of scope

Shorter imports, a shorter wait for Rendered, a shorter app start. Making a shape's first drawing ready with a hidden cube (its
own change).

## Acceptance

- The same steps on the same PC, Kestrel's import included, meet the goal. Every miss is listed in the pull request with its
  time and cause.
- Pictures of Rendered and of each view mode match the ones from before.
- `packaging/slangpy/stress.py` runs clean: five threads on one device, every number checked.
- Cancel is tested at every step of an import: the scene and the files on disk are as they were.
- The nightly check fails when a stop is put in on purpose.

## Very large sets (2026-12-29)

A film set of 2,400 objects, 5,800 nodes and 36 lamps stopped the window for 46 s while it opened and for up to 89 s after.
Each cause was work done once per object that looked through the whole scene:

- **Lists.** Which object a node belongs to, what its chain starts from and what uses it are worked out once per graph
  (`scene_objects.Owners`, `attach.starts`), and the view asks for the look of all objects once per frame.
- **Node cards.** Only the cards on screen are laid out, once, after the view has come to rest on them. After an edit the editor
  is told only about the nodes that changed (`Engine.graph_shown`).
- **Shapes after an edit.** `Engine.one_pass` lets all objects share the look through the wires.
- **Lit.** A traced shape counts towards what one frame may spend on lamp shadows, so the shadows of a big set follow over some
  frames. Shapes out of sight of a camera or a lamp are not drawn.

Measured with `FZ_SCENE=<file> python packaging/freezes/fz.py <out> scene`.

Left: every shape is still made once in the background after opening, and nothing shows until all of them are there in their quick form.
