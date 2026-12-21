---
name: grown-hand-film-look
description: Read for hand film-look findings (skin colour, nails, render pitfalls)
---
Status: superseded; parked by owner 2026-12-19 ("stop with the finger")
- "Orange skin" root cause: scripts wrote linear sRGB straight to PNG without the display transform (AgX). Always go through orrunrender.display.to_display.
- Skin colour: old optics could not reach b* < 20; a Kubelka-Munk scattering epidermis layer fixed it (NIST 100 dE 0.76). Shipped as "layered" skin model; old scenes load "absorbing".
- Nails: clear plate renders black if shadow rays treat transmissive as opaque; thin sheets under ~2 cells cannot be sampled; owner wanted a frosted plate (transmission ~0.35, rough 0.3).
- Judges drift +-0.5, so one-tweak rounds are noise. Owner rule: one GPU run per round; pin renders to the owner's PC.
- Lesson: trace a store alone before spending a GPU round.
