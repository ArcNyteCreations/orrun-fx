# SPDX-License-Identifier: GPL-3.0-or-later
# Runs inside Windows Sandbox (Start-CleanMachineTest.ps1). Writes C:\clean\RESULT.md and the self-test reports.
$ErrorActionPreference = "Continue"
$out = "C:\clean"
$lines = @("# Orrun FX clean-machine test", "", "Machine: $((Get-CimInstance Win32_OperatingSystem).Caption) $([Environment]::OSVersion.Version)", "")
function Row($name, $ok, $detail) {
    $mark = if ($ok) { "PASS" } else { "FAIL" }
    $script:lines += "- **$mark** $name$(if ($detail) { ": $detail" })"
    Write-Host "$mark $name $detail"
}

# 1. Really clean: nothing the app could lean on
foreach ($tool in "python", "py", "nvcc", "blender") {
    Row "no $tool on this machine" (-not (Get-Command $tool -ErrorAction SilentlyContinue)) ""
}
Row "no CUDA_PATH" (-not $env:CUDA_PATH) ""

# 2. Install like a user would (silent, per-user, default folder)
$t = Get-Date
Start-Process -Wait -FilePath "$out\setup.exe" -ArgumentList "/VERYSILENT", "/SUPPRESSMSGBOXES", "/CURRENTUSER", "/TASKS=desktopicon,assoc"
$app = Join-Path $env:LOCALAPPDATA "Programs\orrun-fx\orrunfx.exe"
if (-not (Test-Path $app)) { $app = (Get-ChildItem "$env:LOCALAPPDATA\Programs", "$env:ProgramFiles" -Recurse -Filter orrunfx.exe -ErrorAction SilentlyContinue | Select-Object -First 1).FullName }
Row "installer ran" ([bool]$app) "$app in $([int]((Get-Date) - $t).TotalSeconds) s"
if (-not $app) { $lines | Set-Content "$out\RESULT.md"; Write-Host "DONE (install failed)"; return }
$dir = Split-Path $app
foreach ($f in "THIRD_PARTY_NOTICES.txt", "LICENSE.txt", "LICENSE-CUDA-EXCEPTION.txt") { Row "$f installed" (Test-Path "$dir\$f") "" }

# 3. Self-test: app starts, CPU fallback simulates, no-GPU message, nothing loaded from outside the app
Start-Process -Wait -FilePath $app -ArgumentList "--self-test", "$out\selftest.json"
$r = Get-Content "$out\selftest.json" -Raw | ConvertFrom-Json
Row "self-test passed" $r.ok "version $($r.version)"
foreach ($c in "simulate", "window", "voice_fx", "self_contained", "components") { Row "check $c" $r.checks.$c.ok "" }
Row "no GPU seen (expected here)" (-not $r.checks.warp.result.cuda) ""
$pc = ($r.checks.window.result.pc_checks | ForEach-Object { $_ -join ": " }) -join " / "
Row "start screen explains the missing GPU" ($pc -match "No CUDA GPU. You can carry on") $pc

# 4. The Components downloader installs ZOZO, and the app loads it
$t = Get-Date
$p = Start-Process -PassThru -FilePath $app -ArgumentList "--install-components", "zozo", "--report", "$out\zozo.json"
$p | Wait-Process -Timeout 1800 -ErrorAction SilentlyContinue
$z = Get-Content "$out\zozo.json" -Raw -ErrorAction SilentlyContinue | ConvertFrom-Json
Row "ZOZO downloaded and installed" ([bool]$z.ok) "$([int]((Get-Date) - $t).TotalSeconds) s"
Start-Process -Wait -FilePath $app -ArgumentList "--self-test", "$out\selftest-zozo.json"
$r2 = Get-Content "$out\selftest-zozo.json" -Raw | ConvertFrom-Json
Row "app loads the ZOZO it downloaded" ([bool]$r2.checks.components.result.zozo.loads) ""

$lines += "", "## Hand checks (fill in)", "",
  "- [ ] Start screen: the 'This PC' card shows the no-GPU line, readable, and nothing else looks broken",
  "- [ ] Help > Components: ZOZO shows as installed; the paused audio models are not listed",
  "- [ ] New scene from the start card (Dam Break or the gate), play 60 frames on the CPU: it moves, no error box",
  "- [ ] Start menu > orrun-fx > Third-party notices opens the notices",
  "- [ ] Settings > Apps > orrun-fx > Uninstall: the app folder and %LOCALAPPDATA%\orrun-fx\components are gone",
  "", "Notes:"
$lines | Set-Content "$out\RESULT.md"
Write-Host "DONE. Now the hand checks in C:\clean\RESULT.md. Opening Orrun FX..."
Start-Process -FilePath $app
