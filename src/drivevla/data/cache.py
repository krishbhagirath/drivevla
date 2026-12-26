"""Size-capped local cache of shards, for machines that cannot hold the whole dataset."""

from __future__ import annotations

import os
import shutil
import subprocess
import threading
import time
import urllib.request
from collections import Counter, OrderedDict
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from contextlib import contextmanager
from pathlib import Path
from typing import IO

from drivevla.utils.manifest import Manifest, sha256_file
from drivevla.utils.storage import StorageGuard, directory_size

Fetcher = Callable[[str, Path], None]
"""Copies the named shard to a path. May find a partial file there from an earlier attempt."""


class FetchError(RuntimeError):
    """A shard could not be fetched, or arrived damaged every time."""


class CacheFullError(RuntimeError):
    """No room, and nothing in the cache may be evicted."""


# --- Fetchers ---------------------------------------------------------------------------------


class LocalFetcher:
    """Copy from a mounted folder."""

    def __init__(self, source: Path) -> None:
        self.source = Path(source)

    def __call__(self, name: str, destination: Path) -> None:
        shutil.copyfile(self.source / name, destination)


class CommandFetcher:
    """Run a copy command such as rsync or scp.

    ``arguments`` is a list, run without a shell, in which ``{name}`` and ``{destination}`` are
    replaced: ``["rsync", "--partial", "--append-verify", "archive:/shards/{name}",
    "{destination}"]``.
    """

    def __init__(self, arguments: Sequence[str]) -> None:
        self.arguments = list(arguments)

    def __call__(self, name: str, destination: Path) -> None:
        command = [
            a.replace("{name}", name).replace("{destination}", str(destination))
            for a in self.arguments
        ]
        result = subprocess.run(command, capture_output=True, text=True)
        if result.returncode != 0:
            raise FetchError(f"{command[0]} exited {result.returncode}: {result.stderr.strip()}")


class HttpFetcher:
    """Download ``<base_url>/<name>``, continuing a partial file when the server allows it.

    For a Hugging Face dataset repo, use its ``.../resolve/<revision>`` URL. ``token_env`` names
    an environment variable that holds an access token.
    """

    def __init__(self, base_url: str, token_env: str | None = None, timeout_s: float = 60) -> None:
        self.base_url = base_url.rstrip("/")
        self.token_env = token_env
        self.timeout_s = timeout_s

    def __call__(self, name: str, destination: Path) -> None:
        request = urllib.request.Request(f"{self.base_url}/{name}")
        if self.token_env:
            # Unredirected: the token must not follow a redirect to some other host.
            request.add_unredirected_header("Authorization", f"Bearer {os.environ[self.token_env]}")
        start = destination.stat().st_size if destination.exists() else 0
        if start:
            request.add_header("Range", f"bytes={start}-")
        with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
            resumed = response.status == 206
            expected = int(response.headers.get("Content-Length", -1))
            received = 0
            with destination.open("ab" if resumed else "wb") as f:
                while chunk := response.read(1 << 20):
                    f.write(chunk)
                    received += len(chunk)
        if 0 <= expected != received:
            raise OSError(f"connection closed after {received} of {expected} bytes")


# --- Cache ------------------------------------------------------------------------------------


def _lock_exclusively(file: IO[bytes]) -> None:
    """Raises OSError if another process has the lock. The OS drops it when we exit."""
    if os.name == "nt":
        import msvcrt

        msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
    else:
        import fcntl

        fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)


class ShardCache:
    """Keeps recently used shards on disk without ever going over ``limit_bytes``.

    Use :meth:`lease` around reading. A shard is only evicted if nobody leases it, it is not
    pinned, and the manifest says the archive has a verified copy. Downloads count toward the
    limit from the moment they start.

    One process owns the folder. DataLoader workers should only read the paths they are given.
    Close readers before releasing a lease: Windows cannot delete an open file.
    """

    def __init__(
        self,
        root: Path,
        limit_bytes: int,
        manifest: Manifest,
        fetcher: Fetcher,
        *,
        pinned: Iterable[str] = (),
        guard: StorageGuard | None = None,
        attempts: int = 3,
        retry_delay_s: float = 2.0,
    ) -> None:
        self.root = Path(root)
        self.limit_bytes = limit_bytes
        self.manifest = manifest
        self.pinned = frozenset(pinned)
        self._fetcher = fetcher
        self._guard = guard
        self._attempts = attempts
        self._retry_delay_s = retry_delay_s
        self._lock = threading.RLock()
        self._present: OrderedDict[str, None] = OrderedDict()  # least recently used first
        self._leases: Counter[str] = Counter()
        self._fetching: dict[str, Future[None]] = {}

        self.root.mkdir(parents=True, exist_ok=True)
        self._lock_file = (self.root / ".lock").open("ab")
        try:
            _lock_exclusively(self._lock_file)
        except OSError:
            self._lock_file.close()
            raise RuntimeError(f"{self.root} is in use by another process") from None
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="shard-fetch")
        try:
            self._adopt_existing_files()
            self.acquire(self.pinned)
        except BaseException:
            self.close()
            raise

    def _adopt_existing_files(self) -> None:
        for partial in self.root.rglob("*.partial"):
            partial.unlink()
        found = [name for name in self.manifest.entries if (self.root / name).is_file()]
        for name in sorted(found, key=lambda n: (self.root / n).stat().st_mtime):
            path, entry = self.root / name, self.manifest.entries[name]
            if path.stat().st_size == entry.bytes and sha256_file(path) == entry.sha256:
                self._present[name] = None
            elif self.manifest.is_archived(name):
                path.unlink()
            else:
                raise RuntimeError(f"{path} is damaged and has no archived copy, check it by hand")
        # Anything we do not recognise still takes up space, but is not ours to delete.
        self._foreign_bytes = directory_size(self.root) - self._total(self._present)

    # --- Space ---

    @property
    def pinned_bytes(self) -> int:
        return self._total(self.pinned)

    def _total(self, names: Iterable[str]) -> int:
        return sum(self.manifest.entries[name].bytes for name in names)

    def _make_room(self, needed: int, keep: Iterable[str]) -> bool:
        def used() -> int:
            return self._foreign_bytes + self._total(self._present) + self._total(self._fetching)

        evictable = [
            name
            for name in self._present
            if not self._leases[name]
            and name not in self.pinned
            and name not in keep
            and self.manifest.is_archived(name)
        ]
        if used() - self._total(evictable) + needed > self.limit_bytes:
            return False
        for name in evictable:
            if used() + needed <= self.limit_bytes:
                break
            (self.root / name).unlink()
            del self._present[name]
        return True

    # --- Fetching ---

    def _start_fetch(self, name: str, keep: Iterable[str] = ()) -> Future[None] | None:
        """Reserve space and queue a download. None if there is no room right now."""
        size = self.manifest.entries[name].bytes
        if not self._make_room(size, keep):
            return None
        if self._guard is not None:
            self._guard.check(size)
        future = self._fetching[name] = self._pool.submit(self._fetch, name)
        return future

    def _fetch(self, name: str) -> None:
        entry, path = self.manifest.entries[name], self.root / name
        partial = path.with_name(f"{path.name}.partial")
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            problem: Exception | str = ""
            for attempt in range(self._attempts):
                if attempt:
                    time.sleep(self._retry_delay_s)
                try:
                    self._fetcher(name, partial)
                except (OSError, FetchError) as err:
                    problem = err  # keep the partial file so the next attempt can continue it
                    continue
                if partial.stat().st_size == entry.bytes and sha256_file(partial) == entry.sha256:
                    with self._lock:
                        os.replace(partial, path)
                        self._present[name] = None
                        del self._fetching[name]  # together, so its size is never counted twice
                    return
                problem = "the checksum does not match the manifest"
                partial.unlink()
            raise FetchError(f"could not fetch {name}: {problem}")
        finally:
            with self._lock:
                partial.unlink(missing_ok=True)
                self._fetching.pop(name, None)

    # --- Public API ---

    def acquire(self, names: Iterable[str]) -> dict[str, Path]:
        """Make shards available and protect them from eviction until :meth:`release`."""
        names = list(dict.fromkeys(names))
        unknown = [name for name in names if name not in self.manifest.entries]
        if unknown:
            raise KeyError(f"not in the manifest: {unknown}")
        with self._lock:
            self._leases.update(names)
        try:
            for name in names:
                self._wait_until_present(name)
        except BaseException:
            self.release(names)
            raise
        return {name: self.root / name for name in names}

    def _wait_until_present(self, name: str) -> None:
        while True:
            with self._lock:
                if name in self._present:
                    self._present.move_to_end(name)
                    os.utime(self.root / name)  # so the order survives a restart
                    return
                future = self._fetching.get(name) or self._start_fetch(name)
                others = list(self._fetching.values())
            if future is not None:
                future.result()
            elif others:
                wait(others, return_when=FIRST_COMPLETED)  # may turn into something evictable
            else:
                raise CacheFullError(self._why_full(name))

    def _why_full(self, name: str) -> str:
        with self._lock:
            unarchived = [n for n in self._present if not self.manifest.is_archived(n)]
            in_use = [n for n in self._present if self._leases[n] or n in self.pinned]
        return (
            f"no room for {name} within {self.limit_bytes} bytes. "
            f"In use or pinned: {in_use}. Not archived, so never evicted: {unarchived}"
        )

    def release(self, names: Iterable[str]) -> None:
        with self._lock:
            self._leases.subtract(dict.fromkeys(names, 1))

    @contextmanager
    def lease(self, names: Iterable[str]) -> Iterator[dict[str, Path]]:
        names = list(names)
        paths = self.acquire(names)
        try:
            yield paths
        finally:
            self.release(names)

    def prefetch(self, names: Iterable[str]) -> None:
        """Start downloading in the background whatever fits. Never waits and never overfills."""
        names = list(names)
        with self._lock:
            for name in names:
                if name not in self._present and name not in self._fetching:
                    self._start_fetch(name, keep=names)

    def close(self) -> None:
        self._pool.shutdown(wait=True, cancel_futures=True)
        self._lock_file.close()

    def __enter__(self) -> ShardCache:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
