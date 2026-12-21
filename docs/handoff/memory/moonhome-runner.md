---
name: moonhome-runner
description: MoonHome (RTX 4080) GPU runner: labels, setup, pinning rules
---
Status: merged (PRs 516, 518, 519; 2026-12-17)
- Labels: `local-gpu` = the 4090 only (gpu-tests, speed gates, FR7); `gpu-render` = any PC GPU (Obelisk + moonhome); slang-render `cmd` runs use gpu-render; input `gpu=4090` forces the 4090; `target=moonhome` exists (PR 548). Always pin the target or a run can land on the wrong GPU/RunPod.
- MoonHome runner is NOT a service: a logon scheduled task (interactive; the owner has no account password, never ask). Job guard is a bash wrapper (PowerShell execution policy blocks .ps1). Do NOT run `setup-runner-services.ps1` there (it refuses). The machine also hosts the owner's other repo's runner: never touch it. Details in `docs/CLOUD_GPU.md`.
- Long film dispatches hit VK_ERROR_DEVICE_LOST (Windows TDR) on both GPU PCs: a film-tool issue, not hardware.
- Owner rules: use MoonHome only when the owner says it is free; cloth + lighting GPU work on MoonHome, 4090 kept for renderer speed tests.
