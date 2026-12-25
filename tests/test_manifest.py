import json
from pathlib import Path

import pytest

from drivevla.utils.manifest import (
    FileEntry,
    Manifest,
    ManifestError,
    mark_archive_root,
    plan_cleanup,
    verify_files,
)


@pytest.fixture
def root(tmp_path: Path) -> Path:
    root = tmp_path / "work"
    (root / "shards").mkdir(parents=True)
    (root / "shards" / "a.tar").write_bytes(b"a" * 1000)
    (root / "shards" / "b.tar").write_bytes(b"b" * 500)
    return root


@pytest.fixture
def manifest(root: Path) -> Manifest:
    manifest = Manifest()
    manifest.add_file(root, "shards/a.tar", n_samples=10, split="train", source="carla")
    manifest.add_file(root, "shards/b.tar", n_samples=5, split="val", source="carla")
    return manifest


def _flip_one_byte(path: Path) -> None:
    data = bytearray(path.read_bytes())
    data[len(data) // 2] ^= 1
    path.write_bytes(data)


def test_save_load_round_trip(manifest: Manifest, tmp_path: Path) -> None:
    manifest.record_location("shards/a.tar", "laptop", archive=True)
    manifest.save(tmp_path / "manifest.json")
    loaded = Manifest.load(tmp_path / "manifest.json")
    assert loaded == manifest
    assert loaded.entries["shards/a.tar"].bytes == 1000
    assert [p.name for p in tmp_path.glob("manifest*")] == ["manifest.json"]


def test_clean_files_verify(manifest: Manifest, root: Path) -> None:
    report = verify_files(manifest, root)
    assert report.ok
    assert report.verified == ["shards/a.tar", "shards/b.tar"]


def test_one_changed_byte_is_reported_as_corrupt(manifest: Manifest, root: Path) -> None:
    _flip_one_byte(root / "shards/a.tar")
    report = verify_files(manifest, root)
    assert not report.ok
    assert report.corrupt == ["shards/a.tar"] and report.verified == ["shards/b.tar"]


def test_missing_and_truncated_files_are_reported(manifest: Manifest, root: Path) -> None:
    (root / "shards/a.tar").unlink()
    (root / "shards/b.tar").write_bytes(b"b" * 499)
    report = verify_files(manifest, root)
    assert report.missing == ["shards/a.tar"] and report.corrupt == ["shards/b.tar"]


@pytest.mark.parametrize("path", ["../x.tar", "/etc/passwd", "a/../../x", "C:/x.tar", "a\\b", ""])
def test_paths_that_leave_the_root_are_rejected(path: str) -> None:
    with pytest.raises(ManifestError):
        FileEntry(path=path, sha256="0" * 64, bytes=1)


def test_unreadable_manifest_raises_a_clear_error(tmp_path: Path) -> None:
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps({"manifest_version": 99, "files": []}))
    with pytest.raises(ManifestError, match="99"):
        Manifest.load(path)


def test_replacing_a_file_forgets_old_archive_copies(manifest: Manifest, root: Path) -> None:
    manifest.record_location("shards/a.tar", "laptop", archive=True)
    assert manifest.is_archived("shards/a.tar")
    manifest.add_file(root, "shards/a.tar")
    assert manifest.is_archived("shards/a.tar"), "same bytes: the archive copy still counts"
    (root / "shards/a.tar").write_bytes(b"new")
    manifest.add_file(root, "shards/a.tar")
    assert not manifest.is_archived("shards/a.tar")


def test_merge_unions_locations_and_refuses_conflicts(manifest: Manifest, root: Path) -> None:
    other = Manifest.from_dict(manifest.to_dict())
    other.record_location("shards/a.tar", "laptop", archive=True)
    manifest.merge(other)
    assert manifest.is_archived("shards/a.tar")

    (root / "shards/b.tar").write_bytes(b"different")
    other.add_file(root, "shards/b.tar")
    with pytest.raises(ManifestError, match=r"shards/b\.tar"):
        manifest.merge(other)


def test_content_hash_tracks_data_not_locations(manifest: Manifest, root: Path) -> None:
    before = manifest.content_hash()
    manifest.record_location("shards/a.tar", "laptop", archive=True)
    assert manifest.content_hash() == before
    (root / "shards/a.tar").write_bytes(b"new")
    manifest.add_file(root, "shards/a.tar")
    assert manifest.content_hash() != before


def _reasons(manifest: Manifest, root: Path, paths: list[str]) -> dict[str, str | None]:
    return {item.path: item.refusal for item in plan_cleanup(manifest, root, paths)}


def test_cleanup_refuses_unarchived_files(manifest: Manifest, root: Path) -> None:
    manifest.record_location("shards/a.tar", "sim", archive=False)
    assert "archive" in _reasons(manifest, root, ["shards/a.tar"])["shards/a.tar"]


def test_cleanup_allows_verified_archived_files(manifest: Manifest, root: Path) -> None:
    manifest.record_location("shards/a.tar", "laptop", archive=True)
    assert _reasons(manifest, root, ["shards/a.tar"]) == {"shards/a.tar": None}


def test_cleanup_refuses_when_the_local_file_is_not_what_was_archived(
    manifest: Manifest, root: Path
) -> None:
    manifest.record_location("shards/a.tar", "laptop", archive=True)
    _flip_one_byte(root / "shards/a.tar")
    assert "differs" in _reasons(manifest, root, ["shards/a.tar"])["shards/a.tar"]


def test_cleanup_refuses_unknown_and_missing_files(manifest: Manifest, root: Path) -> None:
    manifest.record_location("shards/a.tar", "laptop", archive=True)
    (root / "shards/a.tar").unlink()
    reasons = _reasons(manifest, root, ["shards/a.tar", "shards/other.tar"])
    assert "not found" in reasons["shards/a.tar"]
    assert "not in the manifest" in reasons["shards/other.tar"]


def test_cleanup_refuses_inside_an_archive(manifest: Manifest, root: Path) -> None:
    manifest.record_location("shards/a.tar", "laptop", archive=True)
    mark_archive_root(root)
    assert "inside an archive" in _reasons(manifest, root, ["shards/a.tar"])["shards/a.tar"]


def test_cleanup_refuses_a_symlink_into_an_archive_subfolder(root: Path, tmp_path: Path) -> None:
    mark_archive_root(root)
    link = tmp_path / "link"
    try:
        link.symlink_to(root / "shards", target_is_directory=True)
    except OSError:
        pytest.skip("symlinks unavailable")
    manifest = Manifest()
    manifest.add_file(link, "a.tar")
    manifest.record_location("a.tar", "laptop", archive=True)
    assert "inside an archive" in _reasons(manifest, link, ["a.tar"])["a.tar"]
