# One GPU job at a time on Tora's PC. "obelisk" (local-gpu) and "obelisk-2" (pc-ci, the desktop session) are two
# runners on ONE RTX 4090, so a viewport timing gate on obelisk-2 used to run beside a film render on obelisk and
# miss its budget (glass 1.2 ms vs 0.6, 2026-12-17). A GPU job calls this once, after its installs and before its
# first GPU step; it then holds the PC's GPU lock until the job ends, whatever way it ends.
#
#   -Acquire   start a holder process for this job and wait until it holds the lock (prints who has it meanwhile)
#   -Hold      (the holder) open the lock file exclusively, retrying; keep it open while the job's Runner.Worker
#              lives. Windows closes the file when the holder exits, so a crashed or cancelled job frees the GPU,
#              and the runner stops the holder with the job's other processes at the end of the job anyway.
#
# The lock is a plain file opened with FileShare.None (no mutex: the two runners run in different Windows sessions).
# It does not change any setting on the PC, and a job that never calls this is not held up by it.
param(
    [switch]$Acquire,
    [switch]$Hold,
    [string]$LockPath = $(if ($env:ORRUN_GPU_LOCK) { $env:ORRUN_GPU_LOCK } else {
        Join-Path $(if ($env:ProgramData) { $env:ProgramData } else { [IO.Path]::GetTempPath() }) "orrun-fx\gpu-job.lock" }),
    [string]$Ready = "",
    [int]$OwnerPid = 0,
    [string]$Who = "",
    [double]$TimeoutMin = 180
)
$ErrorActionPreference = "Stop"

function Find-Worker {
    # the job's Runner.Worker process: alive exactly as long as the job
    $p = $PID
    for ($i = 0; $i -lt 16 -and $p; $i++) {
        $proc = Get-Process -Id $p -ErrorAction SilentlyContinue
        if ($proc -and $proc.ProcessName -eq "Runner.Worker") { return $p }
        if ($IsLinux -or $IsMacOS) { $p = [int](Get-Content "/proc/$p/stat" -ErrorAction SilentlyContinue).Split(" ")[3] }
        else { $p = (Get-CimInstance Win32_Process -Filter "ProcessId=$p" -ErrorAction SilentlyContinue).ParentProcessId }
    }
    return 0
}

if ($Hold) {
    New-Item -ItemType Directory -Force -Path (Split-Path -Parent $LockPath) | Out-Null
    $fs = $null
    while (-not $fs) {
        if ($OwnerPid -and -not (Get-Process -Id $OwnerPid -ErrorAction SilentlyContinue)) { exit 0 }  # job gone
        try { $fs = [IO.File]::Open($LockPath, "OpenOrCreate", "ReadWrite", "None") }
        catch { Start-Sleep -Seconds 2 }
    }
    try { Set-Content -LiteralPath "$LockPath.owner" -Value "$Who (since $((Get-Date).ToUniversalTime().ToString('HH:mm')) UTC)" } catch {}
    if ($Ready) { Set-Content -LiteralPath $Ready -Value "$PID" }
    while ($OwnerPid -and (Get-Process -Id $OwnerPid -ErrorAction SilentlyContinue)) { Start-Sleep -Seconds 3 }
    $fs.Dispose()
    exit 0
}

if ($Acquire) {
    if (-not $OwnerPid) { $OwnerPid = Find-Worker }
    if (-not $OwnerPid) { Write-Host "::warning::GPU lock: no Runner.Worker above this step; running without the lock"; exit 0 }
    if (-not $Ready) { $Ready = Join-Path $(if ($env:RUNNER_TEMP) { $env:RUNNER_TEMP } else { [IO.Path]::GetTempPath() }) "gpu-lock-$OwnerPid.ready" }
    Remove-Item -LiteralPath $Ready -ErrorAction SilentlyContinue
    if (-not $Who) { $Who = "$env:RUNNER_NAME $env:GITHUB_WORKFLOW #$env:GITHUB_RUN_ID ($env:GITHUB_JOB)" }
    $exe = (Get-Process -Id $PID).Path
    $holdArgs = @("-NoProfile", "-ExecutionPolicy", "Bypass", "-File", "`"$PSCommandPath`"", "-Hold",
              "-LockPath", "`"$LockPath`"", "-Ready", "`"$Ready`"", "-OwnerPid", "$OwnerPid", "-Who", "`"$Who`"")
    # its own window (none on a service): no inherited stdout, so the step does not wait for the holder
    if ($IsLinux -or $IsMacOS) { Start-Process -FilePath $exe -ArgumentList $holdArgs | Out-Null }
    else { Start-Process -FilePath $exe -ArgumentList $holdArgs -WindowStyle Hidden | Out-Null }
    $t0 = Get-Date
    $said = $t0
    while (-not (Test-Path -LiteralPath $Ready)) {
        if (-not (Get-Process -Id $OwnerPid -ErrorAction SilentlyContinue)) { Write-Host "GPU lock: the job ended while waiting"; exit 0 }
        $waited = ((Get-Date) - $t0).TotalMinutes
        if ($waited -ge $TimeoutMin) {
            Write-Host "::warning::GPU lock: still busy after $TimeoutMin min; going ahead (timings may be off)"
            exit 0
        }
        if (((Get-Date) - $said).TotalSeconds -ge 60) {
            $owner = Get-Content -LiteralPath "$LockPath.owner" -ErrorAction SilentlyContinue
            Write-Host ("GPU lock: waiting {0:N0} min for {1}" -f $waited, $(if ($owner) { $owner } else { "another job" }))
            $said = Get-Date
        }
        Start-Sleep -Seconds 2
    }
    Write-Host ("GPU lock: held for this job (waited {0:N1} min)" -f ((Get-Date) - $t0).TotalMinutes)
    exit 0
}
Write-Host "usage: gpu-lock.ps1 -Acquire | -Hold"
exit 2
