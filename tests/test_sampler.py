from collections import Counter

import numpy as np
import pytest

from drivevla.data.sampler import SamplerState, ShardInfo, WindowedSampler
from drivevla.data.schema import NavCommand

FOLLOW, LEFT, RIGHT = NavCommand.FOLLOW_LANE, NavCommand.LEFT, NavCommand.RIGHT


def _shards(n: int = 7) -> list[ShardInfo]:
    return [
        ShardInfo(f"s{i}", ((FOLLOW, 20 + i), (LEFT, 3 if i % 2 else 0), (RIGHT, 2)))
        for i in range(n)
    ]


def _epoch(sampler: WindowedSampler, epoch: int) -> list:
    return [ref for w in range(sampler.n_windows) for ref in sampler.order(epoch, w)]


@pytest.mark.parametrize("window", [1, 3, 7, 50])
@pytest.mark.parametrize("balance", [False, True])
def test_every_sample_is_seen_exactly_once_per_epoch(window: int, balance: bool) -> None:
    shards = _shards()
    sampler = WindowedSampler(shards, window, seed=0, balance=balance)
    expected = Counter((s.name, i) for s in shards for i in range(s.n_samples))
    counts: Counter = Counter()
    epochs = 4
    for epoch in range(epochs):
        order = _epoch(sampler, epoch)
        assert Counter(order) == expected
        assert len(order) == sampler.epoch_length
        counts.update(order)
    assert set(counts.values()) == {epochs}


def test_windows_never_hold_more_than_the_limit_and_match_their_samples() -> None:
    sampler = WindowedSampler(_shards(), 3, seed=0, balance=True)
    for w, names in enumerate(sampler.windows(0)):
        assert 1 <= len(names) <= 3
        assert {ref.shard for ref in sampler.order(0, w)} == set(names)


def test_order_depends_on_seed_and_epoch_but_not_on_listing_order() -> None:
    base = _epoch(WindowedSampler(_shards(), 3, seed=0), 0)
    assert base == _epoch(WindowedSampler(_shards()[::-1], 3, seed=0), 0)
    assert base != _epoch(WindowedSampler(_shards(), 3, seed=1), 0)
    assert base != _epoch(WindowedSampler(_shards(), 3, seed=0), 1)


def test_samples_from_a_window_are_mixed() -> None:
    order = WindowedSampler(_shards(), 3, seed=0).order(0, 0)
    changes = sum(a.shard != b.shard for a, b in zip(order, order[1:], strict=False))
    assert changes > len(order) / 3


def test_balance_spreads_rare_maneuvers_evenly_through_a_window() -> None:
    shards = [ShardInfo("a", ((FOLLOW, 900),)), ShardInfo("b", ((LEFT, 100),))]
    order = WindowedSampler(shards, 2, seed=0, balance=True).order(0, 0)
    lefts = np.array([ref.shard == "b" for ref in order]).reshape(10, 100).sum(axis=1)
    assert lefts.min() >= 8 and lefts.max() <= 12


def test_balance_spreads_rare_maneuvers_across_windows() -> None:
    shards = [
        ShardInfo(f"s{i:02}", ((LEFT, 50), (FOLLOW, 50)) if i < 4 else ((FOLLOW, 100),))
        for i in range(12)
    ]
    for epoch in range(5):
        windows = WindowedSampler(shards, 3, seed=0, balance=True).windows(epoch)
        assert all(sum(name < "s04" for name in w) == 1 for w in windows)


def test_max_repeat_oversamples_rare_maneuvers_only() -> None:
    shards = [ShardInfo("a", ((FOLLOW, 100), (LEFT, 10), (RIGHT, 45)))]
    sampler = WindowedSampler(shards, 1, seed=0, balance=True, max_repeat=4)
    counts = Counter(sampler.order(0, 0))
    repeats = {i: counts[("a", i)] for i in range(155)}
    assert set(list(repeats.values())[:100]) == {1}
    assert set(list(repeats.values())[100:110]) == {4}
    assert set(list(repeats.values())[110:]) == {2}
    assert sampler.epoch_length == 100 + 40 + 90


def test_samples_without_a_command_are_still_covered() -> None:
    sampler = WindowedSampler([ShardInfo("a", ((None, 5), (LEFT, 5)))], 1, seed=0, balance=True)
    assert len(set(sampler.order(0, 0))) == 10


def test_resume_mid_epoch_continues_the_same_sequence() -> None:
    sampler = WindowedSampler(_shards(), 3, seed=5, balance=True)

    def take(sampler: WindowedSampler, state: SamplerState, n: int):
        refs, stream = [], sampler.iterate(state)
        for _ in range(n):
            ref, state = next(stream)
            refs.append(ref)
        return refs, state

    everything, _ = take(sampler, SamplerState(), 400)  # crosses two epoch boundaries
    for cut in (0, 1, 60, sampler.epoch_length, 333):
        _, state = take(sampler, SamplerState(), cut)
        restored = SamplerState(**state.to_dict())
        fresh = WindowedSampler(_shards(), 3, seed=5, balance=True)
        rest, _ = take(fresh, restored, 400 - cut)
        assert rest == everything[cut:]


def test_state_from_a_different_setup_is_refused() -> None:
    _, state = next(WindowedSampler(_shards(), 3, seed=5).iterate(SamplerState()))
    with pytest.raises(ValueError, match="different"):
        next(WindowedSampler(_shards(), 3, seed=6).iterate(state))


@pytest.mark.parametrize(
    "kwargs", [{"window": 0}, {"shards": []}, {"max_repeat": 0}, {"max_repeat": 2}]
)
def test_bad_arguments_are_rejected(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        WindowedSampler(**{"shards": _shards(), "window": 3, "seed": 0, **kwargs})
