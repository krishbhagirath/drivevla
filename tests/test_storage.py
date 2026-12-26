from pathlib import Path

import pytest

from drivevla.utils.storage import GB, StorageGuard, StorageLimitError, directory_size


def _guard(root: Path, budget: int = 1000, min_free: int = 0, free: int = 10**12) -> StorageGuard:
    return StorageGuard(root, budget, min_free, free_bytes=lambda _: free)


def test_directory_size_counts_nested_files(tmp_path: Path) -> None:
    (tmp_path / "sub").mkdir()
    (tmp_path / "a").write_bytes(b"x" * 10)
    (tmp_path / "sub" / "b").write_bytes(b"x" * 5)
    assert directory_size(tmp_path) == 15
    assert directory_size(tmp_path / "does-not-exist") == 0


def test_write_over_budget_is_blocked(tmp_path: Path) -> None:
    (tmp_path / "existing").write_bytes(b"x" * 900)
    guard = _guard(tmp_path)
    guard.check(100)
    with pytest.raises(StorageLimitError, match="budget"):
        guard.check(101)


def test_write_that_leaves_too_little_free_space_is_blocked(tmp_path: Path) -> None:
    guard = _guard(tmp_path, budget=10**9, min_free=500, free=600)
    guard.check(100)
    with pytest.raises(StorageLimitError, match="free"):
        guard.check(101)


def test_free_space_is_measured_when_the_root_does_not_exist_yet(tmp_path: Path) -> None:
    StorageGuard(tmp_path / "new" / "dir", 10**9, 0).check(1)


def test_from_config_reads_gigabytes(tmp_path: Path) -> None:
    guard = StorageGuard.from_config({"storage": {"budget_gb": 15, "min_free_gb": 60}}, tmp_path)
    assert (guard.budget_bytes, guard.min_free_bytes) == (15 * GB, 60 * GB)


@pytest.mark.parametrize(
    "config",
    [{}, {"storage": {}}, {"storage": {"budget_gb": "TBD", "min_free_gb": 1}},
     {"storage": {"budget_gb": 15}}, {"storage": {"budget_gb": 0, "min_free_gb": 1}}],
)  # fmt: skip
def test_unset_budget_fails_loudly(tmp_path: Path, config: dict) -> None:
    with pytest.raises(ValueError, match="storage"):
        StorageGuard.from_config(config, tmp_path)
