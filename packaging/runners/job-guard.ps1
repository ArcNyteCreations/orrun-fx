# Runs on Tora's PC before every job (the runner's ACTIONS_RUNNER_HOOK_JOB_STARTED hook), before any step
# of the job. orrun-fx is public, and a pull request from a fork brings its own workflow files, so it could
# ask for these runners by label. This check lives on the PC, not in the repository, so no pull request can
# change it. A job runs here only if someone with write access to orrun-fx started it:
#   push, schedule, workflow_dispatch, or a pull request whose branch is in orrun-fx itself (not a fork).
# Everything else (forks, pull_request_target, comments, other repositories) fails before it starts.
param([string]$EventName = $env:GITHUB_EVENT_NAME, [string]$EventPath = $env:GITHUB_EVENT_PATH,
      [string]$Repository = $env:GITHUB_REPOSITORY, [switch]$ClearLeftovers)
$AllowedRepository = "ArcNyteCreations/orrun-fx"
$AsHook = $PSBoundParameters.Count -eq 0
# Leftovers are stopped only by the real hook, or when a caller asks with -ClearLeftovers. A test that calls this
# with -EventName etc. runs inside a live CI job whose own python.exe sits in _work: on the 4090 the guard tests
# stopped the whole pytest run, every worker at once (2026-12-19, docs/plans/ci-main-green.md).
$DoClear = $AsHook -or $ClearLeftovers

# A job cancelled while its test hung (a GPU timeout) can leave processes behind in the runner's work folder; they
# lock files there (python.exe in .svenv) and the next job fails at checkout. This runner runs one job at a time,
# so at job start anything still running from its own _work folder is a leftover: stop it. Only that folder.
function Clear-Leftovers {
    if (-not $script:DoClear) { return }
    $ws = $env:RUNNER_WORKSPACE
    if (-not $ws) { return }
    $sep = [IO.Path]::DirectorySeparatorChar
    $work = [IO.Path]::GetFullPath((Split-Path -Parent $ws)).TrimEnd($sep) + $sep
    if ((Split-Path -Leaf $work.TrimEnd($sep)) -ne "_work") { return }  # only a runner's own _work folder
    Get-Process -ErrorAction SilentlyContinue |
        Where-Object { $_.Id -ne $PID -and $_.Path -and $_.Path.StartsWith($work, [StringComparison]::OrdinalIgnoreCase) } |
        ForEach-Object {
            Write-Host "Stopping leftover process $($_.Id) $($_.Path) (started $($_.StartTime)) from an earlier job"
            Stop-Process -Id $_.Id -Force -ErrorAction SilentlyContinue
        }
}

function Find-Worker {
    # the job's Runner.Worker process (this hook's parent chain); Windows only (the PCs)
    if ($IsLinux -or $IsMacOS) { return 0 }
    $p = $PID
    for ($i = 0; $i -lt 16 -and $p; $i++) {
        $proc = Get-Process -Id $p -ErrorAction SilentlyContinue
        if ($proc -and $proc.ProcessName -eq "Runner.Worker") { return $p }
        $p = (Get-CimInstance Win32_Process -Filter "ProcessId=$p" -ErrorAction SilentlyContinue).ParentProcessId
    }
    return 0
}

function Refuse($why) {
    Write-Host "::error::This PC runner only runs orrun-fx's own jobs. Refused: $why"
    # A failed hook only skips the normal steps: steps marked always() (which a fork's workflow can add) would
    # still run here. End the whole job by stopping its worker; the runner itself keeps listening.
    # Only as the real hook (the runner passes no arguments): a test that calls this with -EventName etc. runs
    # under its own CI job's Runner.Worker and must not end that job.
    $worker = if ($script:AsHook) { Find-Worker } else { 0 }
    if ($worker) { Stop-Process -Id $worker -Force -ErrorAction SilentlyContinue }
    exit 1
}

if ($Repository -ne $AllowedRepository) { Refuse "repository '$Repository'" }
if ($EventName -in @("push", "schedule", "workflow_dispatch")) { Clear-Leftovers; exit 0 }
if ($EventName -ne "pull_request") { Refuse "event '$EventName'" }
try {
    $payload = Get-Content -Raw -LiteralPath $EventPath | ConvertFrom-Json
    $head = [string]$payload.pull_request.head.repo.full_name
} catch {
    Refuse "unreadable event file"
}
if ($head -ne $AllowedRepository) { Refuse "pull request from '$head' (a fork)" }
Clear-Leftovers
exit 0
