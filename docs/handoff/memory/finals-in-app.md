---
name: finals-in-app
description: Read for how final renders (Orrun Render) are wired into the app
---
Status: merged (PR 503, 2026-12-17)
- Code: render/orrun.py (Shot -> orrunrender Scene, Settings, render_scene, worker_main); app/final_render.py (FinalRender worker `-m orrunfx.app --render`, RenderSettingsDialog); core/render_commands.py (get/set_render_settings, render_final; agent group "render"). Render settings in scene format 12 (later formats bumped by others). Scene.sky gradient.
- Decision (owner): characters without brick stores = posed skin mesh + skin shading.
- Rendered view: film preview gets the whole shot (RenderedView._whole), core gets core_scene(shot).
- Known gaps: sand grains need a grain primitive; agent render_final in the live app runs on the UI thread (blocks window).
- Screenshots via vk-viewport.yml dispatch script=finals (tests/app/finals_shots.py).
- Local test env: PYTHONPATH=src:packages/splatchar/src:experimental/orrun-render/src; lavapipe works.
