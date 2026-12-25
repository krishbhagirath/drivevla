"""File manifest: what every shard and checkpoint bundle should contain and where copies exist.

The machines are not connected, so the manifest travels with the files. A file may only be
deleted from a work machine once its manifest entry lists a verified copy in a permanent archive
with the same SHA-256 (:func:`plan_cleanup`).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

MANIFEST_VERSION = 1
ARCHIVE_MARKER = ".drivevla-archive"
_SHA256 = re.compile(r"[0-9a-f]{64}")


class ManifestError(ValueError):
    """The manifest is malformed or two manifests disagree."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        while chunk := f.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def write_text_atomic(path: Path, text: str) -> None:
    """Write so that a crash leaves either the old file or the new one, never half of one."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(text, encoding="utf-8")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _check_relative(path: str) -> None:
    parts = path.split("/") if isinstance(path, str) else []
    if not parts or "\\" in path or ":" in path or any(p in ("", ".", "..") for p in parts):
        raise ManifestError(f"{path!r} is not a plain relative path with forward slashes")


@dataclass(frozen=True)
class Location:
    """A copy of the file whose hash was checked at ``verified_at``."""

    sha256: str
    verified_at: str
    archive: bool = False


@dataclass(frozen=True)
class FileEntry:
    path: str
    sha256: str
    bytes: int
    n_samples: int | None = None
    split: str | None = None
    source: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)
    locations: dict[str, Location] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _check_relative(self.path)
        if not isinstance(self.sha256, str) or not _SHA256.fullmatch(self.sha256):
            raise ManifestError(f"{self.path}: bad sha256 {self.sha256!r}")
        if not isinstance(self.bytes, int) or self.bytes < 0:
            raise ManifestError(f"{self.path}: bad size {self.bytes!r}")

    @classmethod
    def from_dict(cls, record: dict[str, Any]) -> FileEntry:
        try:
            record = dict(record)
            locations = {k: Location(**v) for k, v in record.pop("locations", {}).items()}
            return cls(**record, locations=locations)
        except (TypeError, AttributeError) as err:
            raise ManifestError(f"bad manifest entry {record!r}: {err}") from None


@dataclass
class Manifest:
    entries: dict[str, FileEntry] = field(default_factory=dict)

    # --- Persistence ---

    def to_dict(self) -> dict[str, Any]:
        files = [asdict(self.entries[path]) for path in sorted(self.entries)]
        return {"manifest_version": MANIFEST_VERSION, "files": files}

    @classmethod
    def from_dict(cls, record: Any) -> Manifest:
        version = record.get("manifest_version") if isinstance(record, dict) else None
        if version != MANIFEST_VERSION:
            raise ManifestError(f"manifest version must be {MANIFEST_VERSION}, got {version!r}")
        manifest = cls()
        for item in record.get("files", []):
            entry = FileEntry.from_dict(item)
            if entry.path in manifest.entries:
                raise ManifestError(f"{entry.path} is listed twice")
            manifest.entries[entry.path] = entry
        return manifest

    def save(self, path: Path) -> None:
        write_text_atomic(path, json.dumps(self.to_dict(), indent=2) + "\n")

    @classmethod
    def load(cls, path: Path) -> Manifest:
        try:
            return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
        except json.JSONDecodeError as err:
            raise ManifestError(f"{path} is not valid JSON: {err}") from None

    # --- Contents ---

    def add_file(
        self,
        root: Path,
        path: str,
        *,
        n_samples: int | None = None,
        split: str | None = None,
        source: str | None = None,
        meta: dict[str, Any] | None = None,
    ) -> FileEntry:
        """Hash ``root/path`` and add or replace its entry. Copies of different bytes are dropped."""
        _check_relative(path)
        file = Path(root) / path
        digest = sha256_file(file)
        old = self.entries.get(path)
        entry = FileEntry(
            path=path,
            sha256=digest,
            bytes=file.stat().st_size,
            n_samples=n_samples,
            split=split,
            source=source,
            meta=meta or {},
            locations=dict(old.locations) if old and old.sha256 == digest else {},
        )
        self.entries[path] = entry
        return entry

    def record_location(self, path: str, name: str, *, archive: bool = False) -> None:
        """Note a copy at ``name``. Only call this right after hashing that copy."""
        entry = self.entries[path]
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        entry.locations[name] = Location(entry.sha256, now, archive)

    def is_archived(self, path: str) -> bool:
        entry = self.entries[path]
        return any(c.archive and c.sha256 == entry.sha256 for c in entry.locations.values())

    def merge(self, other: Manifest) -> None:
        """Add entries and known locations from ``other``. The same path must mean the same bytes."""
        conflicts = [
            path
            for path, entry in other.entries.items()
            if path in self.entries and self.entries[path].sha256 != entry.sha256
        ]
        if conflicts:
            raise ManifestError(f"manifests disagree about the contents of {conflicts}")
        for path, entry in other.entries.items():
            mine = self.entries.setdefault(path, FileEntry.from_dict(asdict(entry)))
            for name, theirs in entry.locations.items():
                known = mine.locations.get(name)
                if known is None or known.verified_at < theirs.verified_at:
                    mine.locations[name] = theirs

    def content_hash(self) -> str:
        """Identifies the data itself. Log it with every training run."""
        lines = [f"{self.entries[p].sha256}  {p}\n" for p in sorted(self.entries)]
        return hashlib.sha256("".join(lines).encode()).hexdigest()


@dataclass
class VerifyReport:
    verified: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    corrupt: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.missing and not self.corrupt


def _matches(file: Path, entry: FileEntry) -> bool:
    return file.stat().st_size == entry.bytes and sha256_file(file) == entry.sha256


def verify_files(
    manifest: Manifest, root: Path, paths: Iterable[str] | None = None
) -> VerifyReport:
    """Re-hash files under ``root`` (all of them, or just ``paths``) against the manifest."""
    report = VerifyReport()
    for path in sorted(manifest.entries if paths is None else paths):
        if path not in manifest.entries:
            raise ManifestError(f"{path} is not in the manifest")
        file = Path(root) / path
        if not file.is_file():
            report.missing.append(path)
        elif _matches(file, manifest.entries[path]):
            report.verified.append(path)
        else:
            report.corrupt.append(path)
    return report


# --- Deletion ---------------------------------------------------------------------------------


def mark_archive_root(root: Path) -> None:
    """Flag a directory as a permanent archive. Cleanup refuses to delete anything under it."""
    (Path(root) / ARCHIVE_MARKER).write_text(
        "Permanent DriveVLA archive. safe_cleanup.py never deletes files below this directory.\n"
    )


@dataclass(frozen=True)
class CleanupItem:
    path: str
    refusal: str | None  # None means it is safe to delete


def plan_cleanup(manifest: Manifest, root: Path, paths: Iterable[str]) -> list[CleanupItem]:
    """Decide which files may be deleted from ``root``. Deletes nothing itself."""
    return [CleanupItem(path, _refusal(manifest, Path(root), path)) for path in paths]


def _refusal(manifest: Manifest, root: Path, path: str) -> str | None:
    entry = manifest.entries.get(path)
    if entry is None:
        return "not in the manifest"
    file = root / path
    if not file.is_file():
        return "file not found"
    if any((parent / ARCHIVE_MARKER).exists() for parent in file.resolve().parents):
        return "inside an archive"
    if not manifest.is_archived(path):
        return "no verified copy in a permanent archive"
    if not _matches(file, entry):
        return "local file differs from the archived copy"
    return None
