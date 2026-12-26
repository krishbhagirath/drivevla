"""Train/val/test assignment by route, town and weather. Never by frame.

The rules live in a small versioned file (``configs/data/splits/v1.json``). To change them, add
a new version. Editing a file in place changes its ``split_id``, and loaders refuse to mix ids.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from dataclasses import asdict, dataclass, fields
from enum import Enum
from pathlib import Path

DEFAULT_SPEC_PATH = Path(__file__).resolve().parents[3] / "configs" / "data" / "splits" / "v1.json"


class Split(str, Enum):
    TRAIN = "train"
    VAL = "val"  # same towns, unseen routes
    TEST_TOWN = "test_town"
    TEST_WEATHER = "test_weather"


class SplitVersionError(ValueError):
    """Data built with different split files was about to be combined."""


@dataclass(frozen=True)
class EpisodeInfo:
    episode_id: str
    source: str
    town: str | None
    weather: str | None
    route_id: str | None


def _map_name(town: str) -> str:
    """'/Game/Carla/Maps/Town05_Opt' -> 'Town05', so a held-out town cannot slip into train."""
    return town.rsplit("/", 1)[-1].removesuffix("_Opt")


@dataclass(frozen=True)
class SplitSpec:
    version: str
    salt: str
    val_fraction: float
    test_towns: tuple[str, ...]
    test_weathers: tuple[str, ...]

    def __post_init__(self) -> None:
        for name in ("version", "salt"):
            if not isinstance(getattr(self, name), str) or not getattr(self, name):
                raise ValueError(f"split file: {name} must be a non-empty string")
        if not isinstance(self.val_fraction, float) or not 0.0 < self.val_fraction < 1.0:
            raise ValueError(f"split file: val_fraction must be in (0, 1), got {self.val_fraction}")
        for name in ("test_towns", "test_weathers"):
            value = getattr(self, name)
            if not isinstance(value, (list, tuple)) or not all(isinstance(v, str) for v in value):
                raise ValueError(f"split file: {name} must be a list of strings")
            object.__setattr__(self, name, tuple(value))

    @classmethod
    def load(cls, path: Path) -> SplitSpec:
        record = json.loads(Path(path).read_text(encoding="utf-8"))
        expected = {f.name for f in fields(cls)}
        if set(record) != expected:
            raise ValueError(f"split file {path}: expected exactly the keys {sorted(expected)}")
        return cls(**record)

    def to_dict(self) -> dict:
        return json.loads(json.dumps(asdict(self)))

    @property
    def split_id(self) -> str:
        """Version plus a hash of the rules, stored with every shard."""
        digest = hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True).encode()).hexdigest()
        return f"{self.version}-{digest[:8]}"

    def assign(self, episode: EpisodeInfo) -> Split:
        town = _map_name(episode.town or "")
        if town in self.test_towns:
            return Split.TEST_TOWN
        if episode.weather in self.test_weathers:
            return Split.TEST_WEATHER
        # Hash the route, not the episode: re-runs of a val route must not end up in train.
        group = episode.route_id or episode.episode_id
        key = "\x1f".join([self.salt, episode.source, town, group])
        bucket = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big") / 2**64
        return Split.VAL if bucket < self.val_fraction else Split.TRAIN


def default_spec() -> SplitSpec:
    return SplitSpec.load(DEFAULT_SPEC_PATH)


def assign_splits(episodes: Iterable[EpisodeInfo], spec: SplitSpec) -> dict[str, Split]:
    assignment: dict[str, Split] = {}
    for episode in episodes:
        if episode.episode_id in assignment:
            raise ValueError(f"duplicate episode id {episode.episode_id!r}")
        assignment[episode.episode_id] = spec.assign(episode)
    return assignment


def require_single_split_id(split_ids: Iterable[str]) -> str:
    """Return the one split id everything was built with, or refuse."""
    unique = sorted(set(split_ids))
    if len(unique) != 1:
        raise SplitVersionError(f"expected data from exactly one split version, got {unique}")
    return unique[0]
