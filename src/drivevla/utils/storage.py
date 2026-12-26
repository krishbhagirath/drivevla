"""Refuse writes that would break a machine's storage budget."""

from __future__ import annotations

import os
import shutil
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

GB = 10**9


class StorageLimitError(RuntimeError):
    """A write would go over the budget or leave too little free space."""


def directory_size(root: Path) -> int:
    """Total bytes of regular files under ``root``. Symlinks are not followed."""
    total = 0
    for folder, _, names in os.walk(root):
        for name in names:
            try:
                info = os.lstat(os.path.join(folder, name))
            except FileNotFoundError:
                continue  # deleted by another process while we were walking
            total += info.st_size
    return total


def free_bytes(path: Path) -> int:
    """Free space on the drive holding ``path``, which does not have to exist yet."""
    path = Path(path).absolute()
    while not path.exists():
        path = path.parent
    return shutil.disk_usage(path).free


class StorageGuard:
    """Call :meth:`check` with the size of every large write before making it."""

    def __init__(
        self,
        root: Path,
        budget_bytes: int,
        min_free_bytes: int,
        free_bytes: Callable[[Path], int] = free_bytes,
    ) -> None:
        self.root = Path(root)
        self.budget_bytes = budget_bytes
        self.min_free_bytes = min_free_bytes
        self._free_bytes = free_bytes

    @classmethod
    def from_config(cls, hardware: Mapping[str, Any], root: Path) -> StorageGuard:
        """Read ``storage.budget_gb`` and ``storage.min_free_gb`` from a hardware config."""
        storage = hardware.get("storage") or {}
        limits = []
        for key in ("budget_gb", "min_free_gb"):
            value = storage.get(key)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not value > 0:
                raise ValueError(f"storage.{key} must be a positive number, got {value!r}")
            limits.append(int(value * GB))
        return cls(root, *limits)

    def check(self, incoming_bytes: int) -> None:
        used = directory_size(self.root)
        if used + incoming_bytes > self.budget_bytes:
            raise StorageLimitError(
                f"writing {incoming_bytes / GB:.3f} GB would put {self.root} over its budget: "
                f"{used / GB:.3f} GB used of {self.budget_bytes / GB:.3f} GB"
            )
        free = self._free_bytes(self.root)
        if free - incoming_bytes < self.min_free_bytes:
            raise StorageLimitError(
                f"writing {incoming_bytes / GB:.3f} GB would leave less than "
                f"{self.min_free_bytes / GB:.3f} GB free on the drive ({free / GB:.3f} GB free now)"
            )
