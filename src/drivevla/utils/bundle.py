"""Tar bundles for moving files between machines, including the checkpoint bundle layout.

A checkpoint bundle holds only what cannot be downloaded again::

    bundle.json     format version, git SHA, weight file names
    config.yaml     fully resolved config
    metrics.json    offline metrics at export time
    weights/<name><suffix>    one file per part; "head" is required, "adapter" is for LoRA

Backbone weights do not belong here. The config names the backbone.
"""

from __future__ import annotations

import io
import json
import os
import re
import tarfile
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from drivevla.utils.storage import StorageGuard

BUNDLE_VERSION = 1


class BundleError(ValueError):
    """The bundle cannot be written or is not valid."""


def tar_member_size(content_bytes: int) -> int:
    """Bytes one member takes in a tar: a 512-byte header plus content padded to 512."""
    return tarfile.BLOCKSIZE + -(-content_bytes // tarfile.BLOCKSIZE) * tarfile.BLOCKSIZE


def tar_size(member_bytes: int) -> int:
    """Size of a tar whose members add up to ``member_bytes``, with its end padding."""
    end = member_bytes + 2 * tarfile.BLOCKSIZE
    return -(-end // tarfile.RECORDSIZE) * tarfile.RECORDSIZE


def write_tar(
    out: Path,
    members: Iterable[tuple[str, Path | bytes]],
    guard: StorageGuard | None = None,
    expected_bytes: int | None = None,
) -> Path:
    """Write an uncompressed tar (JPEGs and weights barely compress).

    The same members always give the same bytes, so a rebuilt tar keeps its checksum. An existing
    file is never overwritten, because it may be the only copy. ``members`` may be a generator if
    ``expected_bytes`` says how much space to check for.
    """
    out = Path(out)
    if out.exists():
        raise BundleError(f"{out} already exists")
    if guard is not None:
        if expected_bytes is None:
            members = list(members)
            sizes = [len(m) if isinstance(m, bytes) else m.stat().st_size for _, m in members]
            expected_bytes = tar_size(sum(map(tar_member_size, sizes)))
        guard.check(expected_bytes)
    out.parent.mkdir(parents=True, exist_ok=True)
    partial = out.with_name(f".{out.name}.{os.getpid()}.partial")
    try:
        with tarfile.open(partial, "w", format=tarfile.PAX_FORMAT) as tar:
            for name, content in members:
                info = tarfile.TarInfo(name)
                info.mode = 0o644
                if isinstance(content, bytes):
                    info.size = len(content)
                    tar.addfile(info, io.BytesIO(content))
                else:
                    info.size = content.stat().st_size
                    with content.open("rb") as f:
                        tar.addfile(info, f)
        os.replace(partial, out)
    finally:
        partial.unlink(missing_ok=True)
    return out


def pack_files(
    root: Path, paths: Iterable[str], out: Path, guard: StorageGuard | None = None
) -> Path:
    """Bundle files and folders below ``root`` into one tar, named relative to ``root``."""
    root = Path(root).resolve()
    files: set[Path] = set()
    for path in paths:
        target = (root / path).resolve()
        if not target.is_relative_to(root):
            raise BundleError(f"{path} is outside {root}")
        if target.is_dir():
            files.update(p for p in target.rglob("*") if p.is_file())
        elif target.is_file():
            files.add(target)
        else:
            raise BundleError(f"{path} does not exist under {root}")
    if not files:
        raise BundleError("nothing to pack")
    members = sorted((f.relative_to(root).as_posix(), f) for f in files)
    return write_tar(out, members, guard)


# --- Checkpoints ------------------------------------------------------------------------------


@dataclass(frozen=True)
class CheckpointBundle:
    root: Path
    config: dict[str, Any]
    metrics: dict[str, Any]
    git_sha: str
    weights: dict[str, Path]


def pack_checkpoint(
    out: Path,
    weights: Mapping[str, Path],
    config: Mapping[str, Any],
    metrics: Mapping[str, Any],
    git_sha: str,
    guard: StorageGuard | None = None,
) -> Path:
    if "head" not in weights:
        raise BundleError("a checkpoint bundle needs 'head' weights")
    if not re.fullmatch(r"[0-9a-f]{40}", git_sha):
        raise BundleError(f"expected a full git SHA, got {git_sha!r}")
    names = {key: f"weights/{key}{Path(path).suffix}" for key, path in weights.items()}
    header = {"bundle_version": BUNDLE_VERSION, "git_sha": git_sha, "weights": names}
    members: list[tuple[str, Path | bytes]] = [
        ("bundle.json", json.dumps(header, indent=2).encode()),
        ("config.yaml", yaml.safe_dump(dict(config), sort_keys=False).encode()),
        ("metrics.json", json.dumps(dict(metrics), indent=2).encode()),
        *((names[key], Path(weights[key])) for key in sorted(weights)),
    ]
    return write_tar(out, members, guard)


def unpack_checkpoint(tar_path: Path, out_dir: Path) -> CheckpointBundle:
    """Extract into ``out_dir``, which must be empty or not exist, and load the metadata."""
    out_dir = Path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise BundleError(f"{out_dir} is not empty")
    with tarfile.open(tar_path) as tar:
        names = tar.getnames()
        for name in names:
            if not (out_dir / name).resolve().is_relative_to(out_dir.resolve()):
                raise BundleError(f"{tar_path}: unsafe member name {name!r}")
        if not all(member.isfile() for member in tar.getmembers()):
            raise BundleError(f"{tar_path}: only regular files are allowed")
        for required in ("bundle.json", "config.yaml", "metrics.json"):
            if required not in names:
                raise BundleError(f"{tar_path} is not a checkpoint bundle: no {required}")
        header = json.loads(tar.extractfile("bundle.json").read())
        if header.get("bundle_version") != BUNDLE_VERSION:
            raise BundleError(f"unsupported bundle version {header.get('bundle_version')!r}")
        absent = [name for name in header["weights"].values() if name not in names]
        if absent:
            raise BundleError(f"{tar_path} is missing {absent}")
        out_dir.mkdir(parents=True, exist_ok=True)
        for member in tar.getmembers():
            target = out_dir / member.name
            target.parent.mkdir(parents=True, exist_ok=True)
            with tar.extractfile(member) as source, target.open("wb") as sink:
                while chunk := source.read(1 << 20):
                    sink.write(chunk)
    return CheckpointBundle(
        root=out_dir,
        config=yaml.safe_load((out_dir / "config.yaml").read_text(encoding="utf-8")),
        metrics=json.loads((out_dir / "metrics.json").read_text(encoding="utf-8")),
        git_sha=header["git_sha"],
        weights={key: out_dir / name for key, name in header["weights"].items()},
    )
