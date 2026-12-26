# Remaining interface fixes

Goal: what the 2026-12-24 and 12-25 bot runs and judge papers still listed as wrong in the interface, most disruptive first. The
owner's two worries lead: it takes more clicks than Blender, and people will not enjoy it. The layout stays as approved.

## Scope
1. Fewer clicks: a right click in the view opens the Object menu for what is under the mouse (the Add menu on nothing); a letter typed in
   the Add, Object or Select menu searches all of it; the Add menu is one screen of about 20 rows; menus show the keys.
2. Blender's missing keys in Object mode: number pad views (also with Num Lock off), Frame Selected (F, Numpad .), Local View (Numpad /; the view's own: no undo step, nothing in the file),
   Alt+G / Alt+R / Alt+S, Shift+H.
3. The saved mark says what the file holds: "saving…" until it is written, "saved" again after undo and redo come back to it, nothing on a
   new scene. The tabs beside it do not move.
4. Recovery names the file, and offers that file first when it was saved after the autosave. A save
   is noted in the autosave, so a first save counts too.
5. Names, never ids like `field_box1_cut`, in the status, notices, Undo, menus and tips; also for what the menus simulate (Box, Cloth 2, Crate Water),
   and two objects never read the same.
6. Ctrl+Z and redo reach the scene while a number box has the keys and nothing is half typed.
7. Blender's words: Transform Pivot Point, Select Grouped. Paint detail: Same as Shape, Low, Medium, High, each with a tip.
8. No sidebar page wider than the sidebar (Lighting and Flesh were cut off on the right); Edit mode's text wraps and counts right.

## Out of scope
The rigging panels and the app's name (other threads), an orthographic camera for the axis views, new features.

## Acceptance
- `tests/app/test_quick_menus.py` covers 1, 2 and 8; `test_stage.py` and `test_recovery.py` cover 3 and 4; `test_names_on_screen.py` covers 5;
  `test_keys_follow_mouse.py` covers 6. `tests/core/test_attach.py` covers `clear_transforms`.
- Before and after pictures from the running app.
