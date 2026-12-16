# Moves runner "obelisk-2" (C:\actions-runner-2, label pc-ci) from a Windows service into Tora's signed-in desktop
# session, so jobs there can use the real screen and real input (the Vulkan viewport gate's swapchain + click test).
# Services run in session 0, which has no interactive desktop, so a click test can never pass there.
#
# What it does (admin; safe to run again):
#   1. sets service actions.runner.<owner>-<repo>.obelisk-2 to Disabled and stops it (the watchdog skips Disabled);
#   2. registers task "GitHubRunner-obelisk-2-desktop": at Tora's logon, run.cmd in C:\actions-runner-2, in the
#      interactive session, restarted if it exits; starts it now.
# The job guard still runs (run.cmd reads the same .env hook). The runner is offline while Tora is signed out.
#
# Undo (admin):
#   Unregister-ScheduledTask GitHubRunner-obelisk-2-desktop -Confirm:$false
#   sc.exe config <service> start= delayed-auto; Start-Service <service>
param(
    [string]$Dir = "C:\actions-runner-2",
    [string]$User = "$env:USERDOMAIN\$env:USERNAME"
)
$ErrorActionPreference = "Stop"
$task = "GitHubRunner-obelisk-2-desktop"
$svc = Get-Service "actions.runner.*.obelisk-2" -ErrorAction SilentlyContinue | Select-Object -First 1
if ($svc) {
    Set-Service $svc.Name -StartupType Disabled
    if ($svc.Status -ne "Stopped") { Stop-Service $svc.Name -Force }
    Write-Host "$($svc.Name): Disabled, $((Get-Service $svc.Name).Status)"
}
$action = New-ScheduledTaskAction -Execute "cmd.exe" -Argument "/c `"$Dir\run.cmd`"" -WorkingDirectory $Dir
$trigger = New-ScheduledTaskTrigger -AtLogOn -User $User
$principal = New-ScheduledTaskPrincipal -UserId $User -LogonType Interactive -RunLevel Limited
$settings = New-ScheduledTaskSettingsSet -ExecutionTimeLimit ([TimeSpan]::Zero) -RestartCount 999 `
    -RestartInterval (New-TimeSpan -Minutes 1) -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
Register-ScheduledTask -TaskName $task -Action $action -Trigger $trigger -Principal $principal `
    -Settings $settings -Force | Out-Null
Start-ScheduledTask -TaskName $task
Write-Host "$task registered for $User and started"
