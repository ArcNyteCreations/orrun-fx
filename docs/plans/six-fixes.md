# Six places where the app says something untrue

From the third bot and judge round (2026-12-24, project files `orrun-fx/judges/2026-12-24/round-3/VERDICT.md`): 6.0 of 10, 20 of 27 bot runs done first try. All ten
judges keep the layout and ask for these, in one PR.

| Step | What | Check |
|---|---|---|
| F1 | One true frame number: every readout shows the playhead; Jump to End goes to End when nothing needs simulating; a rendered animation takes each frame's own pose, also the first | A keyed box, End 54: Jump to End, every readout says 54. Rendered with the playhead at 0 and at 45, frame 0 is the same |
| F2 | One position per object: a click in the view opens the same Object panel as the list, with the arrows on the object | For every Add shape: moved by Location, clicked in the view; panel values unchanged, arrows on its middle |
| F3 | Keys go to the area under the pointer. Scrolling a panel focuses nothing; Return and Escape give the keyboard back; letters typed after F2 wait for the box; Home frames the view | Type a value, point at the view, Shift+D makes one copy; scroll, point, Shift+D again; Home keeps the simulated frames |
| F4 | A refusal stays beside its button until its cause is gone (rig, paint in a view that doesn't show it, a shape cloth falls through). Rig mode offers "Join Parts", which makes one model of the picked objects that can be jointed | Three boxes, Rig mode: the reason is still there after 30 s; Join Parts, a joint, a turn: the part bends. One undo takes the join back |
| F5 | New shapes come in at the 3D cursor's place, the origin, standing on the ground; Size right under Transform | Location and Size both in sight at 1920x1080 for every Add shape |
| F6 | Never "Ready" while the picture is older than the scene | After each edit in a slow scene, no Ready until the view has drawn it |

## Out of scope
Joints between separate objects (the next feature), paint in the ordinary views, copy node names, Stiffness's range, sculpt Health, new layout.
