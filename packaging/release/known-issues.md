# Known limitations for the next release (packaging/release/notes.py reads this; docs/RELEASES.md)
#
# One line each: "- [#<issue> [fixed-by #<PR>]:] what users should know". Lines starting with # are notes.
# This is the only list: docs/handoff/PRE_RELEASE.md points here.
# An entry whose fixed-by PR is among the PRs merged for the release is left out of the notes on its own,
# so a fix that lands before the tag needs no edit here. Delete entries once a release ships their fix.

- Windows with an NVIDIA RTX card is the supported setup. Without a graphics card the app runs, but simulations and renders are slow.
- The installer is not code-signed, so Windows asks once before running it (More info > Run anyway).
- Coming from a test build: install this release by hand. Test builds have the same version number, so Check for Updates does not offer it.
- The first simulation, and the first Rendered view, prepare the graphics card and can take a few minutes.
- If the graphics card driver resets (Windows says so), simulations can keep failing until you restart Orrastra. Your scene can still be saved.
- Changing the settings of a baked simulation drops the bake without asking. The scene is safe; bake again.
- Cancel can't stop the very first build of a simulation.
- "Ready" can show while work is still waiting.
- Open doesn't go back to the frame and view the scene was saved with.
- The default wind (6 m/s) blows a small fire away. Lower its speed.
- Not there yet: Clear Bake, an Active or Passive choice for rigid bodies, Fracture for plain objects, a self collision switch for cloth, and Invert and loops in Edit Mode's Select menu.
- Node editor: new nodes can land on top of old ones, and a subnet loses its preview when it is animated.
- Metal sheets tear only with Tear above 0, and they don't hit each other or themselves.
- Debris chunks meet only the ground. Shards meet the pieces and each other too.
- Cloth meets the pieces that were there at the start, not parts that break off later.
- Sand, snow and mud don't rest on a loose sheet of cloth yet: from one side they fall through it, from the other they bounce off.
- Small, very fast bodies can pass through thin parts.
- Outfits hold one of each garment. Open jackets, cuffs, pockets and pleats aren't there yet.
- Glass Samples (a render setting, off by default) doesn't reach glass that is built as a node look, such as the village windows.
- #684: Hair under a hood can come out slightly different each time it is simulated on a graphics card.
- #554: Skin looks a little darker in the moving Rendered view than in the finished render.
- Rig: bending a knee far (past about 95 degrees) may twist the back of the thigh and the calf.
- Gaussian splats are for import and export only.
