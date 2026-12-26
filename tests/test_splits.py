import json
from pathlib import Path

import pytest

from drivevla.data.splits import (
    EpisodeInfo,
    Split,
    SplitSpec,
    SplitVersionError,
    assign_splits,
    default_spec,
    require_single_split_id,
)

SPEC = SplitSpec(
    version="t1",
    salt="salt",
    val_fraction=0.2,
    test_towns=("Town05",),
    test_weathers=("WetSunset",),
)


def _episodes(n_routes: int = 300, seeds: int = 3) -> list[EpisodeInfo]:
    return [
        EpisodeInfo(f"town03_r{r}_s{s}", "carla", "Town03", "ClearNoon", f"r{r}")
        for r in range(n_routes)
        for s in range(seeds)
    ]


def test_every_episode_gets_exactly_one_split_regardless_of_order() -> None:
    episodes = _episodes()
    forward = assign_splits(episodes, SPEC)
    assert forward == assign_splits(episodes[::-1], SPEC)
    assert set(forward) == {e.episode_id for e in episodes}


def test_all_episodes_of_a_route_share_a_split() -> None:
    assignment = assign_splits(_episodes(), SPEC)
    for r in range(300):
        assert len({assignment[f"town03_r{r}_s{s}"] for s in range(3)}) == 1


def test_val_fraction_is_roughly_respected() -> None:
    assignment = assign_splits(_episodes(2000, 1), SPEC)
    val = sum(split is Split.VAL for split in assignment.values()) / 2000
    assert val == pytest.approx(0.2, abs=0.03)


def test_adding_episodes_does_not_move_existing_ones() -> None:
    small, large = assign_splits(_episodes(50), SPEC), assign_splits(_episodes(300), SPEC)
    assert small == {k: large[k] for k in small}


@pytest.mark.parametrize("town", ["Town05", "Town05_Opt", "/Game/Carla/Maps/Town05"])
def test_held_out_town_is_recognised_under_any_map_name(town: str) -> None:
    assert SPEC.assign(EpisodeInfo("e", "carla", town, "ClearNoon", "r1")) is Split.TEST_TOWN


def test_similar_town_names_are_not_confused() -> None:
    assert SPEC.assign(EpisodeInfo("e", "carla", "Town050", "ClearNoon", "r1")) in (
        Split.TRAIN,
        Split.VAL,
    )


def test_held_out_weather_and_precedence_of_town() -> None:
    assert SPEC.assign(EpisodeInfo("e", "carla", "Town03", "WetSunset", "r")) is Split.TEST_WEATHER
    assert SPEC.assign(EpisodeInfo("e", "carla", "Town05", "WetSunset", "r")) is Split.TEST_TOWN


def test_missing_route_falls_back_to_the_episode() -> None:
    infos = [EpisodeInfo(f"scene-{i}", "nuscenes", "boston", None, None) for i in range(200)]
    assert set(assign_splits(infos, SPEC).values()) == {Split.TRAIN, Split.VAL}


def test_duplicate_episode_ids_are_rejected() -> None:
    episode = _episodes(1, 1)[0]
    with pytest.raises(ValueError, match="duplicate"):
        assign_splits([episode, episode], SPEC)


def test_split_id_changes_when_the_file_is_edited_in_place(tmp_path: Path) -> None:
    path = tmp_path / "t1.json"
    path.write_text(json.dumps(SPEC.to_dict()))
    before = SplitSpec.load(path)
    assert before == SPEC
    path.write_text(json.dumps({**SPEC.to_dict(), "val_fraction": 0.3}))
    assert SplitSpec.load(path).split_id != before.split_id


@pytest.mark.parametrize(
    "bad", [{"val_fraction": 1.0}, {"val_fraction": "0.1"}, {"unknown": 1}, {"test_towns": "T5"}]
)
def test_bad_split_files_are_rejected(tmp_path: Path, bad: dict) -> None:
    path = tmp_path / "bad.json"
    path.write_text(json.dumps({**SPEC.to_dict(), **bad}))
    with pytest.raises(ValueError):
        SplitSpec.load(path)


def test_mixing_split_versions_is_refused() -> None:
    assert require_single_split_id(["v1-aa", "v1-aa"]) == "v1-aa"
    with pytest.raises(SplitVersionError, match="v1-aa.*v2-bb"):
        require_single_split_id(["v1-aa", "v2-bb"])
    with pytest.raises(SplitVersionError):
        require_single_split_id([])


def test_committed_split_file_is_frozen() -> None:
    """Editing v1.json in place invalidates every shard built from it: add v2.json instead."""
    assert default_spec().split_id == "v1-325c5cb0"
