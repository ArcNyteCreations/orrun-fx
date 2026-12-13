# Handoff: Stage judge fixes r13, Dec 13 ~4 AM PT

## State
- PR 260 (branch claude/project-thread-eqfe9h, auto-merge on): the 10 fixes from ui-stage-2026-12-13.md plus
  the two folded commits (dump_ui @x,y click points; ☰ templates top level). Tests: tests/app/test_stage_r13.py.
- Fix 1 (☰ submenu clicks lost under Xvfb) did NOT reproduce on current main: File > Save, nested New from
  Template, diagonal mouse paths all worked under xcb. Treat as closed unless a judge repros it with @x,y.
- dump_ui now lists QTreeWidget/QListWidget rows ("rows ... row 'heavy' [selected] @339,178"), so text-first
  judges can read and click Find; Lens numbers carry accessible names ("position X").
- New: app/names.py (RIG words), app/quick_start.py (in-app Help > Quick start), Shelf.set_tab_visible,
  MainWindow.cycle_area (F6), open_menus (F10), _grab_moved/_grab_ended (Lens live in G), viewport.nudge_grab,
  glass.mute (greys/dims the blurred shot; MUTE_SATURATION 0.3, MUTE_CEILING 0.3), GlassFrame.trim_shown
  (drawer trim only when focused; drawers now get set_focused from app focusChanged).
- Judge brief updated: posing a character is judged now (Character workspace).

## Not done / next
- Judge round: only a deep round after a big UI change (Tora, Dec 13); text-first for function judges,
  screenshots for look judges (decided). Screenshots after the merge (Tora rule).
- Seen while testing, not fixed: Ctrl+K "dam" ran "Add campfire" (letter ranking, r12 #15); Graph frames at the
  0.75 minimum so node text is small; undo toast internal key (r12 #10); solver nodes show no Lens params (#16).
- Local env: a Warp CPU kernel build aborts in some cloth tests here (main too); CI unaffected.
