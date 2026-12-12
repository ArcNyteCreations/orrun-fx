"""Test workers are sized by the container's own CPUs and RAM, not the host's (issue 140)."""

from orrunfx.cloud import workers as w

GB = 1024**3


def _cg(tmp_path, **files):
    for name, text in files.items():
        p = tmp_path / name.replace("__", "/")
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
    return tmp_path


def test_a_pod_with_many_host_cores_but_little_ram_gets_few_workers(tmp_path, monkeypatch):
    monkeypatch.setattr(w, "affinity_cpus", lambda: 64)  # what a pod container reports
    root = _cg(tmp_path, **{"cpu.max": "1600000 100000", "memory.max": str(23 * GB)})
    n, info = w.size(8, 5.0, root=root, meminfo=tmp_path / "none")
    assert n == 4 and info["by_memory"] == 4 and info["by_cpu"] == 15


def test_cgroup_v1_and_unlimited(tmp_path, monkeypatch):
    monkeypatch.setattr(w, "affinity_cpus", lambda: 6)
    root = _cg(tmp_path, **{"cpu__cpu.cfs_quota_us": "-1", "cpu__cpu.cfs_period_us": "100000",
                            "memory__memory.limit_in_bytes": str(1 << 62)})
    meminfo = _cg(tmp_path / "m", meminfo=f"MemTotal:       {64 * 1024 * 1024} kB\n") / "meminfo"
    n, info = w.size(8, 5.0, root=root, meminfo=meminfo)
    assert n == 5 and info["memory_gb"] == 64.0  # unlimited cgroup: host RAM; CPUs from affinity


def test_never_zero_workers(tmp_path, monkeypatch):
    monkeypatch.setattr(w, "affinity_cpus", lambda: 1)
    root = _cg(tmp_path, **{"memory.max": str(2 * GB)})
    assert w.size(8, 5.0, root=root)[0] == 1


def test_oom_report_names_kills_and_peak(tmp_path):
    root = _cg(tmp_path, **{"memory.events": "low 0\nhigh 0\nmax 3\noom 1\noom_kill 2\n",
                            "memory.peak": str(22 * GB), "memory.max": str(23 * GB)})
    text = w.oom_report(root)
    assert "OOM kills in this container: 2" in text and "22.0 GB of 23.0 GB" in text
