# Painting you can see, and everyday interface gaps

Build 2 of the gap overview (2026-12-25), after three faults the bots and the Houdini judge found on the raised bottom bar
(project files `orrun-fx/judges/2026-12-25/raised-l/`). One piece of work, handed over as commits (command API 1.39, scene
format 46). Rule: never worse than Blender, with Blender's words.

## Part A: painting and playback

| Step | What | Check |
|---|---|---|
| A1 | Paint shows in Solid and Material as well as Rendered: colour in Solid; colour, roughness, metal and glow in Material. Painting no longer forces Rendered | A stroke, a fill and a smart material each change the pixels they cover in both views, to the colour painted; unpainted objects draw as before |
| A2 | In Rendered, new paint appears without leaving the view | Paint in Rendered, with a second change before the first is ready: the last one shows, every time |
| A3 | The app doesn't close on a light preset in Rendered while painting | The cause is found and reproduced, or the report says what was tried; lights and paint changed together 50 times in Rendered, no crash |
| A4 | An edit never moves the playhead, also with auto-cook on, also with a second edit while the first is still cooking | Cloth over a box, frame 80, key then colour: the frame field says 80 all the way through, and the cook ends at 80 |
| A5 | Every paint click is answered at once: the layer list and the status say what was laid down, in any view. Two quick strokes share a layer | A fill in Material lists its layer; two strokes sent before the first returns make one layer |

## Part B: settings

| Step | What | Check |
|---|---|---|
| B1 | Right-click any number, choice or switch: Reset to Default Value, Reset All to Default Values, Copy, Paste. Backspace over a field resets it (Blender's keys) | Every field the sidebar, Lighting and Night make has a default or says why it has none; a reset is one undo step |
| B2 | A changed setting has a mark (the white bar the camera and object settings already use) | The mark follows the value through set, reset and undo |
| B3 | Presets: save a panel's settings under a name, pick them later in any scene, for node and object settings and for the lighting as a whole ("my evening light") | Save, new scene, apply: the same values; one undo step; a preset from a newer or broken file is refused in words |
| B4 | A ladder: hold the mouse on a number, pick a step (0.001 to 100), then drag | The value moves by the step picked; a plain drag and a click work as before |

## Part C: the view and the graph

| Step | What | Check |
|---|---|---|
| C1 | Orbit around the point under the mouse (Blender's Auto Depth), zoom towards it; both can be turned off in Preferences | The point under the mouse stays put on screen through an orbit; over empty space the view turns as before |
| C2 | Saved views: name a view, jump to it from the View menu or a key; kept with the scene | Save two, move, press the key: the same picture; they survive save and open, and undo |
| C3 | Find a node by name, label, type or setting: in the graph (Ctrl+F) and in Search (Ctrl+K), also inside groups | "snow" in the village graph lands on that node, framed and selected |
| C4 | Tidy the whole graph or the selected nodes: laid out left to right, wires short, no overlaps | No two cards overlap, every wire runs left to right, groups and notes keep their nodes; one undo step |
| C5 | Typed lengths in Edit mode are metres, as in the sidebar; "5mm" and "5cm" also work | E, 0.5, Return on a 1 m cube makes 0.5 m |

## Out of scope
Curve editor, timeline and rulers, keys for a whole rig pose (the motion build); masks and painted areas (painted snow);
scatter in one step (placing); the render window and lamp controls (light and render); new bot or judge rounds.

## Risks
- The paint tiles can be large (32 texels a tile): uploads must be of changed tiles only, decoded off the window's thread.
- Ordinary views run on machines without a graphics card: the paint read must stay cheap in the shader.
