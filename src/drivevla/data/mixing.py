"""Combine CARLA and real-world data at a fixed ratio, with per-source telemetry statistics."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np

from drivevla.data.sampler import SamplerState
from drivevla.data.schema import Sample
from drivevla.data.sharding import ShardReader
from drivevla.data.stream import ShardStream
from drivevla.utils.manifest import Manifest


@dataclass(frozen=True)
class MixState:
    """How many samples each source has given, and where each one continues."""

    counts: Mapping[str, int] = field(default_factory=dict)
    positions: Mapping[str, SamplerState] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        positions = {name: position.to_dict() for name, position in self.positions.items()}
        return {"counts": dict(self.counts), "positions": positions}

    @classmethod
    def from_dict(cls, record: Mapping[str, Any]) -> MixState:
        positions = {name: SamplerState(**p) for name, p in record["positions"].items()}
        return cls(dict(record["counts"]), positions)


class SourceMixer:
    """Picks which source gives the next sample.

    Always picks the source that is furthest behind its share, so with two sources any run of
    samples, and so every batch, is within one sample of the exact ratio.
    """

    def __init__(self, weights: Mapping[str, float]) -> None:
        if not weights or any(not weight > 0 for weight in weights.values()):
            raise ValueError("every source needs a positive weight")
        total = sum(weights.values())
        self.shares = {name: weight / total for name, weight in weights.items()}

    def pick(self, state: MixState) -> tuple[str, MixState]:
        drawn = sum(state.counts.values()) + 1

        def behind(name: str) -> float:
            # Rounded so that ties are broken by order and not by float noise.
            return round(self.shares[name] * drawn - state.counts.get(name, 0), 9)

        name = max(self.shares, key=behind)
        counts = {**state.counts, name: state.counts.get(name, 0) + 1}
        return name, replace(state, counts=counts)


class MixedStream:
    """Interleaves one :class:`ShardStream` per source. The streams may share a cache."""

    def __init__(self, streams: Mapping[str, ShardStream], weights: Mapping[str, float]) -> None:
        if set(streams) != set(weights):
            raise ValueError(f"streams {sorted(streams)} and weights {sorted(weights)} differ")
        self.streams = dict(streams)
        self.mixer = SourceMixer(weights)
        for cache in {id(s.cache): s.cache for s in streams.values()}.values():
            needed = cache.pinned_bytes + sum(
                s.window_bytes for s in streams.values() if s.cache is cache
            )
            if needed > cache.limit_bytes:
                raise ValueError(
                    f"one window of every source takes up to {needed} bytes, "
                    f"but their shared cache is limited to {cache.limit_bytes}"
                )

    def samples(self, state: MixState) -> Iterator[tuple[Sample, bytes, MixState]]:
        """Endless (sample, JPEG bytes, position after it)."""
        running = {
            name: stream.samples(state.positions.get(name, SamplerState()))
            for name, stream in self.streams.items()
        }
        while True:
            name, state = self.mixer.pick(state)
            sample, jpeg, position = next(running[name])
            state = replace(state, positions={**state.positions, name: position})
            yield sample, jpeg, state


def telemetry_stats(manifest: Manifest, root: Path) -> dict[str, dict[str, Any]]:
    """Mean and std of each telemetry channel per source, over the train split only.

    A channel is ``None`` for a source that never recorded it.
    """
    values: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for entry in manifest.entries.values():
        if entry.split != "train":
            continue
        with ShardReader(Path(root) / entry.path) as reader:
            for i in range(len(reader)):
                ego = reader.sample(i).ego
                forward, left = ego.accel or (None, None)
                for name, value in {
                    "speed": ego.speed,
                    "accel_forward": forward,
                    "accel_left": left,
                    "yaw_rate": ego.yaw_rate,
                }.items():
                    known = values[entry.source][name]
                    if value is not None:
                        known.append(value)
    return {
        source: {
            name: {"mean": float(np.mean(v)), "std": float(np.std(v)), "count": len(v)}
            if v
            else None
            for name, v in channels.items()
        }
        for source, channels in values.items()
    }
