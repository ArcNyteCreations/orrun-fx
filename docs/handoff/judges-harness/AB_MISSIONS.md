# A/B missions (Dec 13): same mission, two arms

## Arm rules
- SCREENSHOT arm: start with `bash drive.sh N start`; use `shot` as you like (as in BRIEF).
- TEXT arm: start with `JUDGE_TEXT=1 bash drive.sh N start`. After EVERY action run `bash drive.sh N dump`: it prints the
  visible UI as text, each widget with its centre `@x,y` (click there), open menus with their items, and the focused
  widget. Take a picture ONLY with `bash drive.sh N shot1k <name>` (1024 px) at checkpoints: at most one per task,
  plus one per suspected visual bug. Never use `shot`. Read a picture with the Read tool only when you need the look.
- Both arms: about 35 actions, max 45. Wait 4-6 s after an action before reading (software GL is slow).

## Mission G (graph and simulate) — for Theo
1. Simulate verb; open the Graph drawer.
2. Tab, type "merge", Return. Where did it land, is it wired?
3. Tab, type "zzqx": what shows? Press Return: what happens?
4. Select a node, press F: does the view frame it? Press Home.
5. Toggle a flag with W on a selected node.
6. Load template Floating boxes (title-pill menu > File > New from Template or start screen). Press Play on the
   status pill, wait ~10 s, Pause. Read the status pill and the title pill.
7. Open Timeline; click a frame far past the cache. What does the status say?
8. Click Bake; then press Esc. What does the app say?
9. Change a Lens value of a box; undo with Ctrl+Z. What does the notice say?

## Mission P (polish and panels) — for Priya
1. Start card: describe layout; choose Empty scene.
2. Add a Rigid Box (Add button or Shift+A over the shot). Open Find and Lens.
3. Find: footer count vs rows; selected row state.
4. Lens: label/value alignment, units, focus when you click into a value (Tab into a field).
5. Title pill and status pill: do they keep their width when state changes (press Play briefly, then Pause)?
6. Window menu: names, ticks, shortcuts. View menu: shortcut column alignment.
7. Graph drawer: node titles vs header band; flag strip size.
8. Dress verb: Pattern drawer controls; first dropdown.
9. Ctrl+Space twice; Ctrl+K open/close.

## Report (both arms)
/tmp/judges/dN/report.md: usability scores per BRIEF + one overall; for each step: what you saw (quote the dump text or
name the picture); BUGS list (each: steps, evidence = dump lines or picture name, confirmed by a 2nd try or "unconfirmed");
count of `dump` calls and pictures taken.
