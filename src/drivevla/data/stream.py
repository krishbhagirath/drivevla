"""Stream a dataset larger than the disk: sampler order + shard cache."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from drivevla.data.cache import ShardCache
from drivevla.data.sampler import SampleRef, SamplerState, ShardInfo, WindowedSampler
from drivevla.data.schema import Sample
from drivevla.data.sharding import ShardReader
from drivevla.data.splits import require_single_split_id
from drivevla.utils.manifest import Manifest


def select_shards(manifest: Manifest, split: str, source: str | None = None) -> list[ShardInfo]:
    """Shards of one split, after checking the whole manifest is safe to train and test on.

    ``source`` limits the result to one dataset, for mixing sources at a fixed ratio.
    """
    entries = list(manifest.entries.values())
    require_single_split_id(str(entry.meta.get("split_id")) for entry in entries)
    if any(entry.meta["labels"] != entries[0].meta["labels"] for entry in entries):
        raise ValueError("shards were built with different label settings")
    shard_of: dict[str, str] = {}
    for entry in entries:
        for episode in entry.meta["episodes"]:
            if episode in shard_of:
                raise ValueError(
                    f"episode {episode} is in two shards: {shard_of[episode]} and {entry.path}"
                )
            shard_of[episode] = entry.path
    shards = [
        ShardInfo(entry.path, tuple((c, n) for c, n in entry.meta["commands"]))
        for entry in entries
        if entry.split == split and source in (None, entry.source)
    ]
    if not shards:
        raise ValueError(f"no shards for split {split!r} and source {source or 'any'!r}")
    return shards


@dataclass(frozen=True)
class Window:
    """Shards that are on disk right now, and the samples still to visit in them."""

    state: SamplerState  # position of refs[0]
    refs: list[SampleRef]
    paths: dict[str, Path]


class ShardStream:
    """Walks the sampler's windows while the cache rotates shards underneath.

    For multi-worker loading, loop over :meth:`windows` in the main process and give workers
    slices of ``window.refs``. Finish a window before asking for the next one: its shards may be
    deleted after that.
    """

    def __init__(self, sampler: WindowedSampler, cache: ShardCache) -> None:
        self.sampler = sampler
        self.cache = cache
        entries = cache.manifest.entries
        largest = sorted((entries[s.name].bytes for s in sampler.shards), reverse=True)
        self.window_bytes = sum(largest[: sampler.window])  # at most
        needed = self.window_bytes + cache.pinned_bytes
        if needed > cache.limit_bytes:
            raise ValueError(
                f"a window of {sampler.window} shards plus pinned shards can take {needed} bytes, "
                f"but the cache limit is {cache.limit_bytes}. Use a smaller window or shards."
            )

    def windows(self, state: SamplerState) -> Iterator[Window]:
        """Endless windows from ``state`` on. The next one is prefetched if there is room."""
        state = self.sampler.check(state)
        while True:
            refs = self.sampler.order(state.epoch, state.window)
            last = SamplerState(state.epoch, state.window, len(refs) - 1)
            following = self.sampler.advance(last, len(refs))
            with self.cache.lease(self.sampler.windows(state.epoch)[state.window]) as paths:
                self.cache.prefetch(self.sampler.windows(following.epoch)[following.window])
                yield Window(state, refs[state.offset :], paths)
            state = following

    def samples(self, state: SamplerState) -> Iterator[tuple[Sample, bytes, SamplerState]]:
        """Endless (sample, JPEG bytes, position after it), in this process."""
        for window in self.windows(state):
            position = window.state
            length = position.offset + len(window.refs)
            readers = {name: ShardReader(path) for name, path in window.paths.items()}
            try:
                for ref in window.refs:
                    position = self.sampler.advance(position, length)
                    yield *readers[ref.shard].read(ref.index), position
            finally:
                for reader in readers.values():
                    reader.close()
