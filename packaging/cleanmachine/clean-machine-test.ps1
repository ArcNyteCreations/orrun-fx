# SPDX-License-Identifier: GPL-3.0-or-later
<#
The clean-machine install test (PRE_RELEASE 2.5, docs/handoff/CLEAN_MACHINE_TEST.md), fully automatic.

Installs the installer the way a user would, then checks: the machine really has no Python, nvcc or Blender
to lean on; the app's self-test passes (CPU simulation of a starter scene for -Frames frames, the window,
voice FX in its own process, every module loaded from the app folder); the start screen explains a missing
GPU; the notices and licence files and the "Third-party notices" Start menu shortcut are there and the
shortcut opens the notices; the Components downloader installs a component and the app finds it; paused components
are not offered; uninstall leaves nothing behind. Writes RESULT.md (PASS/FAIL per line) and the JSON reports
into -Out, and exits 1 if anything failed.

CI (windows-app.yml, job clean-machine) runs it on a fresh runner with Python hidden. Start-CleanMachineTest.ps1
runs it inside Windows Sandbox.
#>
param(
    [Parameter(Mandatory = $true)][string]$Installer,
    [Parameter(Mandatory = $true)][string]$Out,
    [int]$Frames = 60
)
$ErrorActionPreference = "Continue"
New-Item -ItemType Directory -Force $Out | Out-Null
$script:failed = 0
$script:lines = @("# Orrastra clean-machine test", "",
    "Machine: $((Get-CimInstance Win32_OperatingSystem).Caption) $([Environment]::OSVersion.Version)",
    "Installer: $(Split-Path $Installer -Leaf)", "")
function Row([string]$name, [bool]$ok, [string]$detail = "") {
    $mark = if ($ok) { "PASS" } else { "FAIL"; $script:failed++ }
    $script:lines += "- **$mark** $name$(if ($detail) { ": $detail" })"
    Write-Host "$mark $name $detail"
}
function Report([string]$path) {
    if (Test-Path $path) { return Get-Content $path -Raw | ConvertFrom-Json }
    return $null
}
function Finish {
    $script:lines += "", "$(if ($script:failed) { "**$($script:failed) check(s) failed.**" } else { "**All checks passed.**" })"
    $script:lines | Set-Content -Encoding UTF8 (Join-Path $Out "RESULT.md")
    Write-Host "DONE: $Out\RESULT.md ($($script:failed) failed)"
    exit ([int]($script:failed -gt 0))
}

# 1. Really clean: nothing the app could lean on
foreach ($tool in "python", "python3", "py", "nvcc", "blender") {
    $found = Get-Command $tool -ErrorAction SilentlyContinue
    Row "no $tool on PATH" (-not $found) "$(if ($found) { $found.Source })"
}
foreach ($v in "PYTHONHOME", "PYTHONPATH", "CUDA_PATH") { Row "no $v" (-not [Environment]::GetEnvironmentVariable($v)) "" }

# 2. Install like a user (silent, per user, default folder, shortcuts and file association)
$t = Get-Date
Start-Process -Wait -FilePath $Installer -ArgumentList "/VERYSILENT", "/SUPPRESSMSGBOXES", "/CURRENTUSER", "/TASKS=desktopicon,assoc"
$app = Join-Path $env:LOCALAPPDATA "Programs\Orrastra\orrunfx.exe"
Row "installed to the default per-user folder" (Test-Path $app) "$app in $([int]((Get-Date) - $t).TotalSeconds) s"
if (-not (Test-Path $app)) { Finish }
$dir = Split-Path $app
$assoc = (Get-ItemProperty "HKCU:\Software\Classes\.orrun" -ErrorAction SilentlyContinue)."(default)"
Row ".orrun scenes open with Orrastra" ($assoc -eq "orrunfx.scene") "$assoc"
foreach ($f in "THIRD_PARTY_NOTICES.txt", "LICENSE.txt", "LICENSE-CUDA-EXCEPTION.txt") { Row "$f installed" (Test-Path "$dir\$f") }

# 3. The Start menu shortcut to the notices exists and opens them
$lnk = Join-Path $env:APPDATA "Microsoft\Windows\Start Menu\Programs\Orrastra\Third-party notices.lnk"
Row "Start menu has 'Third-party notices'" (Test-Path $lnk) $lnk
if (Test-Path $lnk) {
    $target = (New-Object -ComObject WScript.Shell).CreateShortcut($lnk).TargetPath
    $head = if (Test-Path $target) { (Get-Content $target -TotalCount 1) } else { "" }
    Row "the shortcut opens the notices" ($head -match "third-party notices") "$target"
}

# 4. Self-test: starter scene on the CPU, window, voice FX process, self-contained, no-GPU message
$env:ORRUNFX_SELFTEST_FRAMES = "$Frames"
Start-Process -Wait -FilePath $app -ArgumentList "--self-test", "$Out\selftest.json"
$r = Report "$Out\selftest.json"
if ($r.checks.simulate.result.skipped) {
    # An elevated process's Vulkan loader ignores the bundled lavapipe (a security rule; this runner and Windows Sandbox
    # are elevated, users are not). Name the installed one in the registry and play the starter scene alone.
    Write-Host "starter scene skipped: $($r.checks.simulate.result.skipped)"
    $key = "HKLM:\SOFTWARE\Khronos\Vulkan\Drivers"
    $icd = (Get-ChildItem "$dir\components\lavapipe" -Recurse -Filter "lvp_icd*.json" | Select-Object -First 1).FullName
    if (-not (Test-Path $key)) { New-Item -Path $key -Force | Out-Null }
    New-ItemProperty -Path $key -Name $icd -Value 0 -PropertyType DWord -Force | Out-Null
    $env:ORRUNFX_SELFTEST_ONLY = "simulate"
    Start-Process -Wait -FilePath $app -ArgumentList "--self-test", "$Out\selftest-simulate.json"
    Remove-Item Env:ORRUNFX_SELFTEST_ONLY
    Remove-ItemProperty -Path $key -Name $icd -ErrorAction SilentlyContinue
    $s = Report "$Out\selftest-simulate.json"
    if ($s) { $r.checks.simulate = $s.checks.simulate }
}
Remove-Item Env:ORRUNFX_SELFTEST_FRAMES
Row "self-test passed" ([bool]$r.ok) "version $($r.version)"
$bundled = @("steam-audio", "uv") | Where-Object { $r.checks.components.result.$_.where -ne "bundled" }
Row "installer shipped Steam Audio and uv" ($bundled.Count -eq 0) "$($bundled -join ', ')"
foreach ($c in "components", "simulate", "render", "window", "voice_fx", "self_contained") { Row "check $c" ([bool]$r.checks.$c.ok) "" }
Row "starter scene played $Frames frames on the CPU" ([int]$r.checks.simulate.result.frame -ge $Frames) "frame $($r.checks.simulate.result.frame) $($r.checks.simulate.result.skipped) $($r.checks.simulate.error)"
Row "voice FX ran in its own process" ([bool]$r.checks.voice_fx.result.isolated) "engine $($r.checks.voice_fx.result.engine)"
$pc = ($r.checks.window.result.pc_checks | ForEach-Object { $_ -join ": " }) -join " / "
if ($r.checks.window.result.graphics.kind -eq "vulkan") {
    Row "start screen names the GPU" ($pc -match "Graphics: ") $pc
} else {
    Row "start screen explains the missing GPU" ($pc -match "No Vulkan (GPU|graphics)\. You can carry on") $pc
}
$offered = @($r.checks.components.result.PSObject.Properties.Name)
$shown = @($r.hidden_components | Where-Object { $offered -contains $_ })
Row "paused components are not offered" ($shown.Count -eq 0) "hidden: $($r.hidden_components -join ', ')"

# 5. The Components downloader installs a component that is not in the installer, and the app finds it
$t = Get-Date
$p = Start-Process -PassThru -FilePath $app -ArgumentList "--install-components", "hdri-set", "--report", "$Out\component.json"
$p | Wait-Process -Timeout 1500 -ErrorAction SilentlyContinue
if (-not $p.HasExited) { $p | Stop-Process -Force }
$z = Report "$Out\component.json"
Row "component downloaded and installed" ([bool]$z.ok) "$([int]((Get-Date) - $t).TotalSeconds) s"
Start-Process -Wait -FilePath $app -ArgumentList "--self-test", "$Out\selftest-component.json"
$r2 = Report "$Out\selftest-component.json"
Row "the app finds the component it downloaded" ([bool]$r2.checks.components.result.'hdri-set'.installed) ""
Row "still self-contained with it installed" ([bool]$r2.checks.self_contained.ok) ""

# 6. Uninstall leaves nothing behind
Start-Process -Wait -FilePath "$dir\unins000.exe" -ArgumentList "/VERYSILENT", "/SUPPRESSMSGBOXES"
Row "uninstall removed the app" (-not (Test-Path $app)) ""
Row "uninstall removed downloaded components" (-not (Test-Path "$env:LOCALAPPDATA\Orrastra\components\hdri")) ""
Row "uninstall removed the Start menu shortcuts" (-not (Test-Path $lnk)) ""
Finish
