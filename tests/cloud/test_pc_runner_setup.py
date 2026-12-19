"""Checks on packaging/runners: the script that makes the PC's runners Windows services."""

from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "packaging" / "runners" / "setup-runner-services.ps1"
LAUNCHER = ROOT / "packaging" / "runners" / "Set up PC runners.cmd"


def _text():
    return SCRIPT.read_text(encoding="utf-8")


def _runners():
    return re.findall(r'Name = "([^"]+)";\s*Dir = "([^"]+)";\s*Labels = "([^"]+)"', _text())


def test_runners_per_pc_with_distinct_names_and_folders():
    runners = _runners()
    assert [n for n, _, _ in runners] == ["obelisk", "obelisk-2", "moonhome"]
    obelisk = [d for n, d, _ in runners if n.startswith("obelisk")]
    assert len(set(obelisk)) == 2  # one PC: each runner its own folder


def test_only_the_4090_runner_carries_local_gpu():
    # gpu-tests and timing gates route by the local-gpu label: a second runner with it would look like a
    # free 4090 and two GPU jobs would share one card (or a 4080 would miss a 4090 budget).
    labels = {n: lb.split(",") for n, _, lb in _runners()}
    assert labels["obelisk"] == ["local-gpu", "gpu-render"]
    assert "local-gpu" not in labels["obelisk-2"] and "gpu-render" not in labels["obelisk-2"]
    assert labels["moonhome"] == ["gpu-render", "moonhome"]


def test_existing_runners_get_new_labels_without_admin():
    text = _text()
    sync = text.index("actions/runners/$($gr.id)/labels")
    assert text.index("if (-not $admin) {") < sync < text.index('Say "Getting runner tokens')
    assert "$LabelsOnly" in text and '"-Machine", $Machine' in text


def test_services_restart_themselves():
    text = _text()
    assert "--runasservice" in text
    assert re.search(r"sc\.exe failure .*restart/", text)
    assert "GitHubRunners-watchdog" in text and 'New-ScheduledTaskPrincipal -UserId "SYSTEM"' in text
    # schtasks /tr loses the quotes around "Program Files" under PowerShell 5.1; the cmdlets don't.
    assert "schtasks /create" not in text
    assert 'throw "The watchdog task was not created."' in text
    assert "start= delayed-auto" in text


def test_requires_admin_and_never_hardcodes_a_secret():
    text = _text()
    assert "IsInRole" in text and "-Verb RunAs" in text
    assert "Read-Host -AsSecureString" in text
    assert not re.search(r"--token\s+[A-Z0-9]{20,}", text)
    assert not re.search(r"ghp_|github_pat_", text)


def test_old_logon_task_removed_only_after_services_run():
    text = _text()
    delete = text.index("Unregister-ScheduledTask -TaskName $oldTask")
    assert text.rfind("$allUp", 0, delete) > text.index("# 7.")


def test_launcher_elevates_and_runs_the_script_beside_it():
    raw = LAUNCHER.read_bytes()
    assert b"\r\n" in raw  # cmd.exe wants CRLF
    text = raw.decode()
    assert "%~dp0setup-runner-services.ps1" in text
    assert "RunAs" not in text  # the script elevates itself after fetching tokens


def test_tokens_fetched_before_elevation():
    # An elevated shell can't see the user's gh sign-in, so gh runs only in the non-admin step.
    text = _text()
    pre, post = text.split("if (-not $admin) {", 1)[1].split("\n}\n", 1)
    assert "registration-token" in pre and "remove-token" in pre and "-Verb RunAs" in pre
    assert "& $Gh" not in post
    assert "Remove-Item $TokenFile" in post


def test_watchdog_lives_where_only_admins_can_write():
    # It runs as SYSTEM: a file a runner job could edit would hand that job the whole PC.
    text = _text()
    assert "C:\\actions-runner\\watchdog" not in text
    assert '$env:ProgramFiles "orrun-fx-runners"' in text
    assert "/inheritance:r" in text and "S-1-5-32-545:(OI)(CI)RX" in text


def test_safe_to_run_again():
    # Under PowerShell 5.1 with ErrorActionPreference Stop, a native command writing to stderr
    # (schtasks on a task that is already gone) stops the script, so no schtasks calls at all.
    text = _text()
    code = "\n".join(l for l in text.splitlines() if not l.lstrip().startswith("#"))
    assert "schtasks" not in code
    assert "Unregister-ScheduledTask -TaskName $oldTask -Confirm:$false -ErrorAction SilentlyContinue" in code


def test_pins_a_runner_that_can_install_services():
    # v2.339.0's stub ServiceController crashes "config.cmd --runasservice" (actions/runner#4929).
    text = _text()
    assert '$RunnerVersion = "2.338.2"' in text
    assert "a1f17aa987fc8158bc7521d284912267a0d01b7c2c4684b33c86783b5e8221cc" in text
    assert "releases/latest" not in text
    assert "Get-FileHash" in text


def test_failure_puts_the_gpu_runner_back():
    text = _text()
    assert "RestartOldRunner" in text.split("} catch {", 1)[1].split("throw", 1)[0]


def test_waits_for_runner_processes_before_replacing_files():
    text = _text()
    assert '"Runner.Listener", "Runner.Worker", "Runner.PluginHost"' in text
    assert "A runner process would not stop." in text
    assert "a file is still in use" in text


def test_only_our_runner_processes_are_stopped():
    # MoonHome also runs another repo's runner (2026-12-17): a bare Get-Process Runner.* | Stop-Process took it
    # offline. Processes are stopped only when they were started from one of our runner folders.
    text = _text()
    stop = text.index("Stop-Process")
    assert "OurRunnerProcs" in text[text.rfind("for (", 0, stop):stop]
    assert ".StartsWith($_, [StringComparison]::OrdinalIgnoreCase)" in text
    assert "$procs = Get-Process $names" not in text


def test_labels_are_sent_as_fields_and_moonhome_is_no_service():
    text = _text()
    assert '"labels[]=$_"' in text and "ConvertTo-Json -Compress |" not in text
    # PIN-only sign-in there: no password for a service; it runs at logon (docs/CLOUD_GPU.md)
    refuse = text.index("MoonHome's runner is not a service")
    assert text.index("if ($LabelsOnly)") < refuse < text.index('Say "Getting runner tokens')
