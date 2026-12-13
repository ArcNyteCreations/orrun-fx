# Handoff: UI Stage thread, Dec 13 ~2:30 AM PT

## State
- Stage is the only UI (PR 223) and Bake + judge fixes r7-r12 are merged (PR 255).
- PUSHED branch claude/project-thread-njn963 (head 21bff86) = main 1ead8dc + 4666460 (dump_ui `at` click points) + 21bff86 (☰ templates at
  the top level). No PR yet on purpose (one PR per phase): build the next phase on it, or branch from it, and open one PR. (If the container was reset, redo both from this note:
  ui_dump.dump(root, max_lines, coords) adds " @x,y"; MainWindow.dump_ui(max_lines, at); _fill_stage_menu adds a
  "New from template" section with the enabled preset actions.)
- Judge harness: docs/handoff/judges-harness/ (drive.sh: `JUDGE_TEXT=1 ... start`, `dump`, `shot1k`;
  personas.md incl. 112 Sola Venn the opportunity scout (SCOUT.md); AB_MISSIONS.md).
- Memory: stage-judge-loop.md (scores, builds, rules), stage-migration.md, ui-polish.md.

## Numbers
- r12 deep (5 judges x 2 missions, 1.31M tok): Rafe 6.2, Priya 6.25, Theo 6.1, Ingrid 6.55, Sola 6.75 (headroom 4).
- A/B: text-first 142k vs screenshots 227k (-37%), scores 6.4 vs 6.25.

## Next fixes (from r12 + A/B; verify each first)
1. ☰ submenus lose mouse clicks under Xvfb (keyboard works; plain Qt fine). Find the cause (File > Save etc.).
2. "Step… N s" status keeps counting after Pause (busy text outranks Ready/Not cooked).
3. Esc on a bake: one judge saw no notice; Cancel needed two clicks; "cached to 1" vs "21 frames safe".
4. Stale Lens footer / viewport tag (merge1) after loading another scene; "1 NODES" grammar.
5. Graph: node titles overflow the header band; flags 3-5 px, colour only (add letters, 24 px targets); re-fit on resize.
6. Find: selected row fill; footer count includes lights?; empty states.
7. Blue sim glow bleeding over drawers / Ctrl+K backdrop; Ctrl+K doesn't toggle closed.
8. Start card in Stage language ("Empty scene" white on cyan 1.98:1); Simulate/Cloth shelf restyle; cyan rationing.
9. F10/Alt menu key, F6 area cycle, G arrow-key nudge, Lens live during G; Help quick start leaves the app.
10. Rig PR 249 landed: gate Rig tab with STAGE_SHELF_IN (Animate + character), move rig_controls.NAMES to names.py,
    drop Animate posing from BRIEF "Not ready yet".

## Open decisions for Tora
- Judge format going forward: text-first for function judges, screenshots for look judges (proposed, not decided).
- Nightly judge trigger (trig_01HsXz6B8RbDnwxBRrzZuoS3) still on; skipped tonight; offered to pause until Thursday.
11. (Feature critic, Dec 13) File menu has no Export: the Bake toast says "File > Export Cache" but no such item exists.
    Add File > Export Cache… (engine.export_cache, USD .usda) and say what formats are missing (Alembic, VDB).
