"""The transfer scripts end to end: pack -> copy -> verify -> archive -> clean up."""

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts" / "data"


def _run(script: str, *args: object) -> subprocess.CompletedProcess:
    command = [sys.executable, str(SCRIPTS / script), *map(str, args)]
    return subprocess.run(command, capture_output=True, text=True)


@pytest.fixture
def work(tmp_path: Path) -> Path:
    work = tmp_path / "work"
    (work / "raw").mkdir(parents=True)
    (work / "raw" / "data.bin").write_bytes(b"x" * 5000)
    (tmp_path / "hw.yaml").write_text("storage: {budget_gb: 1, min_free_gb: 0.001}\n")
    result = _run(
        "pack.py", "raw", "--root", work, "--out", work / "ship.tar",
        "--manifest", work / "manifest.json", "--split", "train", "--source", "carla",
        "--hardware-config", tmp_path / "hw.yaml", "--storage-root", work,
    )  # fmt: skip
    assert result.returncode == 0, result.stderr
    return work


def _clean(work: Path, *extra: object) -> subprocess.CompletedProcess:
    return _run(
        "safe_cleanup.py", "ship.tar", "--manifest", work / "manifest.json", "--root", work, *extra
    )


def test_full_cycle(work: Path, tmp_path: Path) -> None:
    archive = tmp_path / "archive"
    archive.mkdir()
    for name in ("ship.tar", "manifest.json"):
        shutil.copy(work / name, archive / name)

    refused = _clean(work, "--delete")
    assert refused.returncode != 0 and (work / "ship.tar").exists()

    verified = _run(
        "verify_manifest.py", "--manifest", archive / "manifest.json", "--root", archive,
        "--record", "laptop", "--archive",
    )  # fmt: skip
    assert verified.returncode == 0, verified.stderr

    before = (work / "manifest.json").read_text()
    dry_run = _clean(work, "--archive-manifest", archive / "manifest.json")
    assert (work / "manifest.json").read_text() == before
    assert dry_run.returncode == 0, dry_run.stderr
    assert "dry run" in dry_run.stdout.lower() and (work / "ship.tar").exists()

    done = _clean(work, "--archive-manifest", archive / "manifest.json", "--delete")
    assert done.returncode == 0, done.stderr
    assert not (work / "ship.tar").exists() and (archive / "ship.tar").exists()


def test_verify_exits_non_zero_and_records_nothing_on_corruption(work: Path) -> None:
    with (work / "ship.tar").open("r+b") as f:
        f.seek(600)
        f.write(b"\x01")
    before = (work / "manifest.json").read_text()
    result = _run(
        "verify_manifest.py", "--manifest", work / "manifest.json", "--root", work,
        "--record", "laptop", "--archive",
    )  # fmt: skip
    assert result.returncode == 1
    assert "corrupt" in result.stdout.lower() and "ship.tar" in result.stdout
    assert (work / "manifest.json").read_text() == before


def test_pack_over_budget_fails(work: Path, tmp_path: Path) -> None:
    (tmp_path / "tiny.yaml").write_text("storage: {budget_gb: 0.000001, min_free_gb: 0.001}\n")
    result = _run(
        "pack.py", "raw", "--root", work, "--out", work / "second.tar",
        "--manifest", work / "manifest.json",
        "--hardware-config", tmp_path / "tiny.yaml", "--storage-root", work,
    )  # fmt: skip
    assert result.returncode != 0 and "budget" in result.stderr
    assert not (work / "second.tar").exists()
