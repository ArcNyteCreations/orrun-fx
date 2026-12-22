"""Where the compiled GPU programs are kept (renderer.shader_cache_dir): a folder that never fills up, because
SlangPy's eviction drops what was just compiled once the computer has restarted."""

import pytest

pytest.importorskip("slangpy")

from orrunrender.slang import renderer as R  # noqa: E402


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.delenv("ORRUN_SHADER_CACHE", raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    monkeypatch.setattr(R, "_CACHE_DIRS", {})
    monkeypatch.setattr(R, "CACHE_FULL", 1000)
    return tmp_path / "orrunrender"


def test_a_filling_cache_makes_room_for_a_new_one(home, monkeypatch):
    first = R.shader_cache_dir()
    assert first == home / "programs-1"
    (first / "rhi").mkdir(parents=True)
    (first / "rhi" / "data.mdb").write_bytes(b"x" * 900)
    (home / "shaders").mkdir()  # an older version's: not ours to remove
    monkeypatch.setattr(R, "_CACHE_DIRS", {})  # the next start
    assert R.shader_cache_dir() == first, "room left: everything compiled before is used again"
    (first / "rhi" / "data.mdb").write_bytes(b"x" * 1001)
    assert R.shader_cache_dir() == first, "the folder this process opened stays its folder"
    assert R.worker_env()["ORRUN_SHADER_CACHE"] == str(first), "and its workers'"
    monkeypatch.setattr(R, "_CACHE_DIRS", {})
    assert R.shader_cache_dir() == home / "programs-2"
    assert not first.exists() and (home / "shaders").exists()


def test_the_folder_can_be_named_or_switched_off(home, monkeypatch, tmp_path):
    monkeypatch.setenv("ORRUN_SHADER_CACHE", str(tmp_path / "mine"))
    assert R.shader_cache_dir() == tmp_path / "mine"
    monkeypatch.setenv("ORRUN_SHADER_CACHE", "0")
    assert R.shader_cache_dir() is None


def test_the_window_finds_the_helpers_programs_in_its_own_order(tmp_path):
    """SlangPy's key for a program depends on the files loaded before it; the helper and the view make their kernels
    in different orders (the view its path tracer first)."""
    order = [("rt.slang", "cache_samples"), ("pt.slang", "restir_spatial"), ("post.slang", "blend")]
    missed = []
    for programs in (order, [order[1], order[2], order[0]]):
        dev = R.make_device("vulkan", cache=tmp_path, salt=1)
        try:
            for file, entry in programs:
                R.shared_kernel(dev, file, [entry])[1].pipeline  # noqa: B018 - made on first use
            missed.append(dev.shader_cache_stats.miss_count)
        finally:
            dev.close()
    assert missed[0] >= len(order) and missed[1] == 0


def test_a_still_pictures_program_leaves_the_views_in_the_cache(tmp_path):
    """A thumbnail drawn before the view opens (its own cut-down program, shared_kernel's switches) must not change
    the key the helper kept the view's programs under."""
    missed = []
    for still_first in (False, True):
        dev = R.make_device("vulkan", cache=tmp_path, salt=2)
        try:
            if still_first:
                off = {k: False for k in ("PT_LIVE", "PT_STRANDS", "PT_PRINCIPLED", "PT_SSS", "PT_THIN")}
                R.shared_kernel(dev, "pt.slang", ["pt_main"], 0, off)
            before = dev.shader_cache_stats.miss_count
            R.shared_kernel(dev, "pt.slang", ["restir_spatial"])[1].pipeline  # noqa: B018 - made on first use
            missed.append(dev.shader_cache_stats.miss_count - before)
        finally:
            dev.close()
    assert missed[0] >= 1 and missed[1] == 0


def test_the_view_files_are_the_helpers():
    from orrunrender.slang import warm

    assert tuple(dict.fromkeys(f for f, _, _ in warm.PROGRAMS)) == R.VIEW_FILES


def test_slangpy_starts_to_evict_well_after_we_move_on():
    assert R.CACHE_SIZE * 0.7 > R.CACHE_FULL + 128 * 2**20  # a session's compiles still fit in between
