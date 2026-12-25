import tarfile
from pathlib import Path

import pytest

from drivevla.utils.bundle import BundleError, pack_checkpoint, pack_files, unpack_checkpoint
from drivevla.utils.manifest import Manifest
from drivevla.utils.storage import StorageGuard, StorageLimitError


@pytest.fixture
def files(tmp_path: Path) -> Path:
    src = tmp_path / "src"
    (src / "sub").mkdir(parents=True)
    (src / "one.txt").write_text("one")
    (src / "sub" / "two.txt").write_text("two")
    return src


def test_pack_is_deterministic_and_keeps_relative_names(files: Path, tmp_path: Path) -> None:
    first = pack_files(files, ["one.txt", "sub"], tmp_path / "1.tar")
    (files / "one.txt").touch()
    second = pack_files(files, ["sub", "one.txt"], tmp_path / "2.tar")
    assert first.read_bytes() == second.read_bytes()
    with tarfile.open(first) as tar:
        assert tar.getnames() == ["one.txt", "sub/two.txt"]


def test_pack_never_overwrites(files: Path, tmp_path: Path) -> None:
    out = tmp_path / "x.tar"
    out.write_bytes(b"precious")
    with pytest.raises(BundleError, match="exists"):
        pack_files(files, ["one.txt"], out)
    assert out.read_bytes() == b"precious"


def test_pack_respects_the_storage_guard_and_leaves_nothing_behind(
    files: Path, tmp_path: Path
) -> None:
    out_dir = tmp_path / "out"
    guard = StorageGuard(out_dir, 100, 0, free_bytes=lambda _: 10**12)
    with pytest.raises(StorageLimitError):
        pack_files(files, ["one.txt"], out_dir / "x.tar", guard=guard)
    assert not out_dir.exists() or not list(out_dir.iterdir())


def test_pack_rejects_missing_files_and_paths_outside_the_root(files: Path, tmp_path: Path) -> None:
    for bad in ("nope.txt", "../secret"):
        with pytest.raises(BundleError):
            pack_files(files, [bad], tmp_path / "x.tar")


def _checkpoint(tmp_path: Path) -> Path:
    head = tmp_path / "head.safetensors"
    head.write_bytes(b"head")
    adapter = tmp_path / "adapter.safetensors"
    adapter.write_bytes(b"adapter")
    return pack_checkpoint(
        tmp_path / "run1.tar",
        weights={"head": head, "adapter": adapter},
        config={"model": {"name": "cnn"}},
        metrics={"ade": 1.5},
        git_sha="a" * 40,
    )


def test_checkpoint_bundle_round_trip(tmp_path: Path) -> None:
    bundle = unpack_checkpoint(_checkpoint(tmp_path), tmp_path / "deployed")
    assert bundle.config == {"model": {"name": "cnn"}}
    assert bundle.metrics == {"ade": 1.5}
    assert bundle.git_sha == "a" * 40
    assert bundle.weights["head"].read_bytes() == b"head"
    assert bundle.weights["adapter"].read_bytes() == b"adapter"


def test_checkpoint_needs_head_weights_and_a_real_sha(tmp_path: Path) -> None:
    weights = tmp_path / "w.safetensors"
    weights.write_bytes(b"w")
    with pytest.raises(BundleError, match="head"):
        pack_checkpoint(tmp_path / "a.tar", {"adapter": weights}, {}, {}, "a" * 40)
    with pytest.raises(BundleError, match="SHA"):
        pack_checkpoint(tmp_path / "a.tar", {"head": weights}, {}, {}, "unknown")


def test_unpack_rejects_tars_that_are_not_checkpoints(files: Path, tmp_path: Path) -> None:
    tar = pack_files(files, ["one.txt"], tmp_path / "x.tar")
    with pytest.raises(BundleError, match=r"bundle\.json"):
        unpack_checkpoint(tar, tmp_path / "out")


def test_unpack_refuses_path_traversal(tmp_path: Path) -> None:
    evil = tmp_path / "evil.tar"
    payload = tmp_path / "payload"
    payload.write_text("x")
    with tarfile.open(evil, "w") as tar:
        tar.add(payload, arcname="../escaped")
    with pytest.raises((BundleError, tarfile.TarError)):
        unpack_checkpoint(evil, tmp_path / "out")
    assert not (tmp_path / "escaped").exists()


def test_packed_bundle_can_go_in_a_manifest(tmp_path: Path) -> None:
    bundle = _checkpoint(tmp_path)
    manifest = Manifest()
    assert manifest.add_file(tmp_path, bundle.name).bytes == bundle.stat().st_size
