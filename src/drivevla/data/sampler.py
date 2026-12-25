"""Decides the order samples are visited in when only a few shards fit on disk.

An epoch is cut into windows of at most W shards. Samples are shuffled inside a window, and the
windows change every epoch. The order is a pure function of (shards, window, seed, epoch), so
resuming only needs three integers.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass
from functools import lru_cache
from typing import Any, NamedTuple

import numpy as np
from numpy.typing import NDArray


class SampleRef(NamedTuple):
    shard: str
    index: int


@dataclass(frozen=True)
class ShardInfo:
    """A shard and the command of each of its samples, as (command, count) runs in order."""

    name: str
    commands: tuple[tuple[int | None, int], ...]

    @property
    def n_samples(self) -> int:
        return sum(count for _, count in self.commands)


@dataclass(frozen=True)
class SamplerState:
    """Position of the next sample. Save it in the checkpoint."""

    epoch: int = 0
    window: int = 0
    offset: int = 0
    fingerprint: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class WindowedSampler:
    """
    Args:
        shards: everything one epoch covers. The listing order does not matter.
        window: how many shards are on disk at once.
        balance: spread every maneuver evenly over the windows and within each window. Each
            sample is still seen exactly once per epoch.
        max_repeat: with ``balance``, show samples of rare maneuvers up to this many times per
            epoch. Above 1, an epoch is no longer one pass over the data.
    """

    def __init__(
        self,
        shards: Sequence[ShardInfo],
        window: int,
        seed: int,
        balance: bool = False,
        max_repeat: int = 1,
    ) -> None:
        if not shards or any(shard.n_samples == 0 for shard in shards):
            raise ValueError("need at least one shard, and no empty ones")
        if len({shard.name for shard in shards}) != len(shards):
            raise ValueError("shard names must be unique")
        if window < 1 or max_repeat < 1:
            raise ValueError("window and max_repeat must be at least 1")
        if max_repeat > 1 and not balance:
            raise ValueError("max_repeat only works together with balance")
        self.shards = sorted(shards, key=lambda shard: shard.name)
        self.window = window
        self.seed = seed
        self.balance = balance
        self.n_windows = -(-len(self.shards) // window)

        # Class 0..C-1 of every sample of every shard. Without balancing there is one class.
        commands = sorted(
            {c for s in self.shards for c, _ in s.commands}, key=lambda c: -1 if c is None else c
        )
        self._classes = [
            np.repeat(
                [commands.index(c) if balance else 0 for c, _ in shard.commands],
                [count for _, count in shard.commands],
            )
            for shard in self.shards
        ]
        n_classes = len(commands) if balance else 1
        self._counts = np.stack([np.bincount(c, minlength=n_classes) for c in self._classes])
        totals = self._counts.sum(axis=0)
        self._totals = totals
        self._repeats = np.clip(np.rint(totals.max() / totals), 1, max_repeat).astype(int)
        self.epoch_length = int((totals * self._repeats).sum())

        setup = [[s.name, s.commands] for s in self.shards], window, seed, balance, max_repeat
        self.fingerprint = hashlib.sha256(json.dumps(setup).encode()).hexdigest()[:16]
        self._plan = lru_cache(maxsize=2)(self._make_plan)
        self._order = lru_cache(maxsize=2)(self._make_order)

    def _rng(self, *key: int) -> np.random.Generator:
        return np.random.default_rng([self.seed, *key])

    def _make_plan(self, epoch: int) -> list[list[int]]:
        order = self._rng(epoch).permutation(len(self.shards)).tolist()
        if not self.balance:
            return [order[i : i + self.window] for i in range(0, len(order), self.window)]
        # Put each shard in the open window that has least of what this shard brings. Dividing
        # by the class totals stops the common maneuver from drowning out the rare ones.
        plan: list[list[int]] = [[] for _ in range(self.n_windows)]
        have = np.zeros((self.n_windows, len(self._totals)))
        share = self._counts / self._totals
        for shard in order:
            open_windows = [w for w in range(self.n_windows) if len(plan[w]) < self.window]
            best = min(open_windows, key=lambda w: (float(have[w] @ share[shard]), len(plan[w])))
            plan[best].append(shard)
            have[best] += share[shard]
        return plan

    def windows(self, epoch: int) -> list[tuple[str, ...]]:
        """Shard names per window, in visiting order."""
        return [tuple(self.shards[s].name for s in shards) for shards in self._plan(epoch)]

    def _make_order(self, epoch: int, window: int) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
        shards = self._plan(epoch)[window]
        rng = self._rng(epoch, window)
        shard_of = np.repeat(shards, [len(self._classes[s]) for s in shards])
        index_of = np.concatenate([np.arange(len(self._classes[s])) for s in shards])
        class_of = np.concatenate([self._classes[s] for s in shards])
        picked, position = [], []
        for c in np.unique(class_of):
            members = np.flatnonzero(class_of == c)
            members = np.concatenate([rng.permutation(members) for _ in range(self._repeats[c])])
            # One member per equal slice of the window, at a random point in its slice.
            position.append((np.arange(len(members)) + rng.random(len(members))) / len(members))
            picked.append(members)
        chosen = np.concatenate(picked)[np.argsort(np.concatenate(position), kind="stable")]
        return shard_of[chosen], index_of[chosen]

    def order(self, epoch: int, window: int) -> list[SampleRef]:
        """Samples of one window, in visiting order."""
        shard_of, index_of = self._order(epoch, window)
        names = [shard.name for shard in self.shards]
        return [
            SampleRef(names[s], i)
            for s, i in zip(shard_of.tolist(), index_of.tolist(), strict=True)
        ]

    def check(self, state: SamplerState) -> SamplerState:
        """Refuse a saved position that belongs to other data or settings."""
        if state.fingerprint not in (None, self.fingerprint):
            raise ValueError(
                "this sampler state was saved with different shards, window, seed or balancing"
            )
        return SamplerState(state.epoch, state.window, state.offset, self.fingerprint)

    def advance(self, state: SamplerState, length: int) -> SamplerState:
        """The position one sample later, in a window with ``length`` samples."""
        epoch, window, offset = state.epoch, state.window, state.offset + 1
        if offset >= length:
            window, offset = window + 1, 0
        if window >= self.n_windows:
            epoch, window = epoch + 1, 0
        return SamplerState(epoch, window, offset, self.fingerprint)

    def iterate(self, state: SamplerState) -> Iterator[tuple[SampleRef, SamplerState]]:
        """Endless (sample, position after it) pairs, starting at ``state``."""
        state = self.check(state)
        while True:
            refs = self.order(state.epoch, state.window)
            for ref in refs[state.offset :]:
                state = self.advance(state, len(refs))
                yield ref, state
