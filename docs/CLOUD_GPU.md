# Cloud GPU (RunPod)

**Rule: the local RTX 4090 comes first.** RunPod is used only when the local
GPU is busy or offline, or when a job needs more than one GPU (for example a
render split across several pods).

- GPU CI: Tora's PC is a self-hosted GitHub runner labelled `local-gpu`. If it
  is online and idle, GPU tests run there for free; otherwise a RunPod pod.
  To keep the PC free (gaming, heavy Blender work), stop the runner services;
  tests then fall back to RunPod. Manual runs have a `force_cloud` switch.
- Renders: render locally in Blender; `orrunfx-render` is for multi-GPU
  overflow when a deadline needs it.

## Cost guide (December 2026 list prices, per GPU-hour, billed per second)

| GPU | RunPod | Use |
|---|---|---|
| RTX 4090 (24 GB) | $0.89 | GPU tests, most renders |
| L40S (48 GB) | $1.09 | big sim caches that need VRAM |
| H100 PCIe (80 GB) | $2.89 | rarely needed |

A GPU test run takes about 10 minutes on a 4090, so roughly $0.15 per run.

## One-time setup

1. Create a RunPod account and add credit (set a low auto-top-up or none).
2. RunPod console -> Settings -> API Keys -> create a key with **pods: write**
   (read/write). Save it as the repository secret `RUNPOD_API_KEY`
   (GitHub -> Settings -> Secrets and variables -> Actions).
3. GitHub -> Settings -> Developer settings -> Fine-grained tokens -> new token,
   repository access **only orrun-fx**, permission **Administration: Read and
   write** (needed to register a self-hosted runner). Save it as `GH_RUNNER_PAT`.

`GH_RUNNER_PAT` is needed for both paths (it checks whether the local runner is
free). Without `RUNPOD_API_KEY` there is no cloud fallback.

## Pod job guard

A pod's runner label is `runpod-<run id>-<attempt>`, and run ids are public, so a fork's workflow could ask for
the label. Before any step of a job, the pod's job-started hook (`RUNNER_BOOTSTRAP` in `orrunfx/cloud/runpod.py`)
fails every job that is not from the run that started the pod. A pod started by hand therefore needs a label of
that form, with the id of the run that will use it. A refused job still uses up the pod (its runner is
ephemeral), so the run's own job then waits until its `timeout-minutes`: a stranger can waste one pod start,
but never run code on it.

## Prebuilt pod image (fast boot)

A plain CUDA pod spends ~14 paid minutes before a job starts (about 8 to boot, install system
packages and register the runner, about 6 to pip-install Warp, Newton and Qt). The prebuilt images
have the GitHub runner, all Python dependencies (in `/opt/venv`) and Blender already inside, so a
job only checks out the code and installs Orrastra itself (`pip install --no-deps -e .`, seconds).

One recipe, `docker/gpu-runner/Dockerfile`, builds two images on a shared base (CUDA runtime,
system packages, runner, Blender):

| Image | Target | Adds | Used by |
| --- | --- | --- | --- |
| `ghcr.io/arcnytecreations/orrun-fx-gpu-runner` | `orrunfx` | Orrastra's runtime and dev dependencies, plus the character core's (numpy, Warp, USD) | `gpu-tests`, renders |
| `ghcr.io/arcnytecreations/splatchar-gpu-runner` | `splatchar` | everything above, plus PyTorch (CUDA 12.8), gsplat with kernels compiled ahead of time, Meta's MHR assets, every `splatchar` extra | `char-gpu-*` |

The character image is built `FROM` the Orrastra one, so their layers match up to that point and a
pod host that already has one image pulls only the difference. They stay two images (Tora, 12
December 2026) so Orrastra jobs never pull the character extras. gsplat compiles in a separate
CUDA devel stage; only its wheel reaches the image, so neither image carries nvcc.

- Built by the `gpu-image` workflow (both images, one job) whenever `pyproject.toml`,
  `packages/splatchar/pyproject.toml` or `docker/gpu-runner/` changes on main, and weekly (keeps
  the runner version current; GitHub rejects runners that fall too far behind). Only main pushes
  `:latest`.
- A pull request that touches the recipe pushes both images as `:pr-<number>`. To try the character
  image on a pod before merging, run `char-gpu-tests` by hand on the PR branch with
  `image: ghcr.io/arcnytecreations/splatchar-gpu-runner:pr-<number>`.
- Pods use an image automatically when it can be pulled without a login (`python -m orrunfx.cloud.runpod
  pick-image`); otherwise they fall back to the plain CUDA image, so nothing breaks.
- **One-time step:** a package starts private and RunPod can't pull it. After the move to the
  ArcNyteCreations org (2026-12-14) both images are new org packages, so this is needed again for each.
  Make it public once: GitHub, the ArcNyteCreations org, Packages, the package, Package settings,
  Change visibility, Public. They only hold open-source third-party software (and MHR's Apache-2.0
  assets), no Orrastra code.

## Local runners (Tora's PCs, Windows)

Needs Git for Windows (for bash), gh signed in for the setup, and an NVIDIA driver. Obelisk (RTX 4090) has two
runners and MoonHome (RTX 4080, online only when Tora uses it) has one:

| Runner | PC | Folder | Extra labels | Used for |
| --- | --- | --- | --- | --- |
| `obelisk` | Obelisk | `C:\actions-runner` | `local-gpu`, `gpu-render` | GPU tests, timing gates and renders (one at a time on the 4090) |
| `obelisk-2` | Obelisk | `C:\actions-runner-2` | `pc-ci` | CPU CI jobs when the hosted runners are full; vk-viewport (desktop) |
| `moonhome` | MoonHome | `C:\actions-runner` | `gpu-render`, `moonhome` | renders on the 4080 |

Only `obelisk` carries `local-gpu`, so the GPU routing never sees two free 4090s, and everything with a 4090
budget or 24 GB (gpu-tests, slang-render's bench.py gates and FR7, vk-viewport) stays on it. `gpu-render` means
any of Tora's GPUs: `slang-render` runs with a `cmd` script (a thread's renders and look shots) ask for it, so
GitHub hands each one to whichever PC is free (`target: obelisk` always means Obelisk: `local-gpu`; `target: moonhome` pins to MoonHome's `moonhome` label, waits while that PC is off and never uses a pod. Add the label once: `setup-runner-services.ps1 -LabelsOnly` on MoonHome). Dispatch with `gpu: 4090` when a script measures time or needs
24 GB. On the same PC setup, `Set up PC runners.cmd` picks the runners by computer name (`-Machine`), and adds
missing labels to runners that are already registered (`-LabelsOnly`: just that, no admin).

**MoonHome** (set up 2026-12-17) is not a service: Tora signs in there with a PIN only, so there is no password
for a service account. The runner starts at sign-in in Tora's own session (full GPU access) and so takes renders
whenever Tora is signed in. MoonHome also runs a runner for another repo (`C:\Windows\System32\actions-runner`,
started by hand): never stop, change or re-register it, and never stop runner processes outside
`C:\actions-runner`. What was set up (re-create it the same way if needed):
- `C:\actions-runner`: runner `moonhome` (v2.338.2), labels `gpu-render`, registered with `config.cmd --unattended
  --name moonhome --labels gpu-render --work _work` (no `--runasservice`).
- Task `GitHubRunner-moonhome`: at logon of `MOONHOME\wyjit`, LogonType Interactive (no password stored), RunLevel
  Limited; action `conhost.exe --headless cmd.exe /c C:\actions-runner\run.cmd` in `C:\actions-runner`; no time
  limit, restart every 1 min (999 times), allowed on battery, MultipleInstances IgnoreNew.
- Job guard: `C:\Program Files\orrun-fx-runners\job-guard.ps1` (admin-only folder), set only in
  `C:\actions-runner\.env` (`ACTIONS_RUNNER_HOOK_JOB_STARTED`). No watchdog.

`tests.yml` runs its Windows test jobs on GitHub's `windows-latest`. `obelisk-2` takes none unless the repository
variable `CI_PC_TESTS` is `on` (default off since 2026-12-23: tests timed out there while the PC was in use). Then it is
a last resort (`runpod.py pick-ci`, Tora 2026-12-13): it takes a Windows test job only when hosted jobs have already
waited over 2 minutes for a slot and the PC runner is idle with nothing queued. GPU jobs still use the local 4090 first. On the PC, Python comes from uv (no MSI installer, no admin). These jobs hide the
4090 from CUDA and from Vulkan: with only CUDA hidden, NVIDIA's driver crashes any process that opens a Vulkan device
(issue 665).

**Security (public repo).** A job on these runners runs as Tora's Windows account. Fork pull
requests never route to them (`gpu-tests` checks the PR's head repo), but a fork PR can edit the
workflow itself, so the real guard is the repo setting Actions -> General -> "Require approval for
all external contributors": read a fork PR's changes before approving its run. The SYSTEM watchdog
script lives in `C:\Program Files\orrun-fx-runners`, which only administrators can change.

Both run as Windows services (`packaging/runners/setup-runner-services.ps1`, started by
double-clicking `Set up PC runners.cmd` and accepting the admin prompt). They:

**Fork pull requests never run on the PC.** Orrastra is public, and a fork's pull request brings its own
workflow files, so it could ask for the PC's runner labels. Three layers stop it: the repository requires
approval before any outside contributor's workflow runs; workflows only route same-repo work to the PC; and,
the one no pull request can change, each runner's job hook (`packaging/runners/job-guard.ps1`, installed in
the admin-only `C:\Program Files\orrun-fx-runners` and set in each runner's `.env`) fails any job that is not a
push, schedule, manual run or same-repo pull request of ArcNyteCreations/orrun-fx, before its first step.

- start at boot, before anyone signs in;
- restart after a crash (service recovery: 30 s, 1 min, 2 min);
- are restarted by the `GitHubRunners-watchdog` task (SYSTEM, every 5 minutes) if they stop cleanly.

The script asks once for the Windows password, so the services run under Tora's account with
the same Python, caches and drivers as before. It is safe to run again. Logs:
`C:\Users\Public\orrunfx-runner-setup.log` and `orrunfx-runner-watchdog.log`.
To free the PC for a while, stop the services in services.msc (`actions.runner.ToraEch-orrun-fx.*`);
set them to Disabled to keep the watchdog from starting them again.

## When GPU tests run

- every push to `main`
- pull requests with the `gpu` label
- by hand: Actions -> gpu-tests -> Run workflow (GPU type and deadline are inputs)

**What a run tests, and on how many GPUs** (owner 2026-12-16; `src/orrunfx/cloud/gpu_plan.py`). A pull request
runs only the GPU tests its change can reach, with the CPU jobs' test impact selection (`orrunfx.cloud.impact`,
the map main's nightly writes); a change that reaches none starts no GPU at all, and shared files, unmapped files
or the GPU job's own wiring run everything. Pushes to main, the nightly and hand-started runs run everything. A
run is then split over parallel 4090 pods, whole test modules per pod balanced by main's measured times
(`ORRUNFX_SHARD`): 3 pods for the whole suite or 120+ test files, 2 for 25-119, 1 below that. A full run that took
40-50 min on one 4090 takes about a third of that per pod plus a few minutes' start-up, for about the same money
(pods bill by the minute and each stops when its part ends). The Phase-1 gate and NeDO run on part 1, ZOZO on the
last part (on a PR only when cloth or solver tests are selected). Each part posts its own `gpu / gpu-tests part k/n`
status. The local 4090 is one machine, so a run there is never split; a PR run worth splitting goes to pods even
when it is free (a thread waits on it), while pushes to main still use the free 4090 first. **No RunPod credit** (2026-12-17): when RunPod reports a prepaid balance under $1 (`runpod funded`, `GET /v2/billing/balance`; a key without `billing:read` counts as funded), every GPU run waits for the local 4090 instead, unsplit, rather than starting pods RunPod refuses with HTTP 402. The nightly stays one
job (its extreme tests, repeats and look stills run in order). The pod guard waits until all of a run's pods fit
under RunPod's 8-GPU account limit before starting them.

## Which GPU a job gets

Tora's rules (December 2026): only big renders, expected to run longer than 30 minutes, wait for the
free local 4090. Nothing else waits for it.

| Job | Kind | Where it runs |
| --- | --- | --- |
| Checks, nightly, soak, big sims (`gpu-tests`), renders up to 30 min (`pyro-look`) | short | the local 4090 if it is idle with no job queued for it; otherwise its own 4090 pod at once |
| Renders over 30 min (`pod-crash-gate` with render_minutes > 30) | long | the local 4090, waiting for it if busy; a pod only if it is offline or force_cloud is set |

- No cap on pods running at once: each short run starts its own. A newer commit cancels the
  older run of the same PR or of main (the cleanup job still stops its pod), so back-to-back merges
  don't stack up GPU runs; hand-started runs never cancel each other.
- Pod card: an RTX 4090. A faster card (`FAST_GPU`, an RTX 5090; H100 or B200 only by hand and never for renders) only for a job estimated at over an hour on
  a 4090 (`est_minutes` input, `runpod.py pick-gpu`). If it would still run over 30 minutes on the
  faster card, ask Tora first and go ahead if there is no reply within 10 minutes (`approved` input);
  without approval the job stays on a 4090.
- No free 4090 (RunPod answers "no longer any instances available"): `start-runner` tries a 4090 in the
  secure cloud, then a community-cloud 4090, then an L40S ($1.09/h, about 5 cents more per 30-minute run)
  only when no 4090 is free anywhere (Tora, 2026-12-12). A card chosen by hand or by `pick-gpu` is never
  swapped. If nothing starts, the CI doctor re-runs the run once (docs/TESTING.md "Self-healing CI").
- One 4090 (owner 2026-12-17: "anything that honestly doesn't need it should not need a gpu run"): pull requests
  get `gpu-tests`, `slang-render` and `vk-viewport` runs only with the `gpu` label, and a merge to main runs only
  the GPU tests its change reaches (`orrunfx.cloud.impact`, as on PRs). The nightly runs everything.
- `slang-render` follows the same rule (target `auto`, the default and every push / PR run): Obelisk when
  idle, else its own Linux 4090 pod, which skips the Windows-only parts (Qt surface, D3D12, frozen app). Use
  target `obelisk` for those; it waits for the PC. `vk-viewport` always runs on Obelisk (real Windows window).
- A job queued for Obelisk while it runs nothing for 25 minutes (switched off, paused, power cut) is moved to a
  pod by the CI doctor (docs/TESTING.md "Self-healing CI").
- Why not cheaper or older cards (2026-12-16): the speed limits (renderer 13 ms at 1080p, sim ms/frame) were set
  on a 4090, big-scene tests need its 24 GB, and a `gpu-tests` run takes 40-50 min on a 4090, so a card half as
  fast runs past the 60-minute pod deadline and the 75-minute job limit. RunPod lists no 4080 or 5080; an RTX
  A5000 ($0.27/h) or 3090 ($0.50/h) would cost about the same per run as a 4090 ($0.89/h) and finish later.
- Routing code: `pick_target` and `pick_gpu` in `src/orrunfx/cloud/runpod.py`.

## Safety rails

- The runner is **ephemeral**: it takes exactly one job, then the pod terminates
  itself (`restarts.terminateOnExit`).
- Every pod has a hard `stopAt` deadline (default 60 minutes).
- A cleanup job terminates the pod again whatever happened.
- The runner registration token is passed as an environment variable, masked in
  logs and unset before the runner starts.

## Rendering Blender frames on pods

Frames are split across several RTX 4090 pods that share a RunPod network
volume. Each pod renders its chunk with Cycles (OptiX), writes the frames to the
volume and terminates itself. Blender is downloaded once and cached on the volume.

One-time setup:

1. RunPod console -> Storage -> New Network Volume (e.g. 200 GB, about $14/month)
   in a data center that has RTX 4090s and supports the S3 API (for example
   `US-IL-1` or `EU-RO-1`).
2. Settings -> S3 API Keys -> create a key. Note the secret (`rps_...`) and your
   user id (`user_...`, shown in the key's description).
3. `pip install -e ".[cloud]"` and set these environment variables
   (PowerShell: `setx NAME value`, then open a new terminal):
   `RUNPOD_API_KEY`, `RUNPOD_VOLUME_ID`, `RUNPOD_DATACENTER`,
   `RUNPOD_S3_ACCESS_KEY` (the user id), `RUNPOD_S3_SECRET_KEY`.

Per shot (pack textures first: File -> External Data -> Pack Resources):

```sh
orrunfx-render submit shot010.blend --frames 1-240 --pods 4   # prints the job name
orrunfx-render status shot010-20261211-101500
orrunfx-render fetch  shot010-20261211-101500 --out renders/shot010
orrunfx-render cancel shot010-20261211-101500                 # stop early
```

`--blender 5.2` picks the newest 5.2.x; pass a full version to pin one.
Each pod has a hard deadline (`--minutes`, default 240). Render logs are on the
volume under `jobs/<job>/logs/`.

## Manual use

```sh
export RUNPOD_API_KEY=...
python -m orrunfx.cloud.runpod terminate POD_ID
```
