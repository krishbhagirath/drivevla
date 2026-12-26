import copy
import json
import math

import pytest

from drivevla.data.schema import (
    SCHEMA_VERSION,
    Controls,
    EgoState,
    Events,
    Instruction,
    InstructionSource,
    InstructionType,
    Labels,
    NavCommand,
    Sample,
    ScenarioMeta,
    SchemaError,
)


def _sample() -> Sample:
    return Sample(
        source="carla",
        episode_id="town03_r0012_s7",
        frame=412,
        timestamp=82.4,
        ego=EgoState(
            x=101.123456789012,
            y=-3.3,
            z=0.1,
            yaw=1.0 / 3.0,
            speed=7.9,
            accel=(0.3, -0.1),
            yaw_rate=0.02,
        ),
        last_controls=Controls(steer=0.05, throttle=0.4, brake=0.0),
        controls=Controls(steer=0.04, throttle=0.41, brake=0.0),
        command=NavCommand.LEFT,
        instruction=Instruction(
            text="In 25 metres, turn left at the intersection.",
            type=InstructionType.NAVIGATION,
            source=InstructionSource.TEMPLATE,
            template_id="nav_left_03",
        ),
        labels=Labels(
            waypoints=((4.0, 0.1), (8.0, 0.5), (12.0, 1.1), None),
            target_speed=6.5,
            stop=False,
            spacing_s=0.5,
        ),
        scenario=ScenarioMeta(
            town="Town03",
            weather="WetCloudyNoon",
            time_of_day="noon",
            n_vehicles=40,
            n_pedestrians=30,
            route_id="r0012",
        ),
        events=Events(collision=False, red_light=False, lane_invasion=True),
    )


def test_json_round_trip_is_lossless() -> None:
    sample = _sample()
    assert Sample.from_json(sample.to_json()) == sample


def test_json_has_the_documented_shape() -> None:
    record = json.loads(_sample().to_json())
    assert record["schema_version"] == SCHEMA_VERSION
    assert record["command"] == 1
    assert record["instruction"]["type"] == "navigation"
    assert record["labels"]["waypoints"][3] is None
    assert record["labels"]["horizon_s"] == 2.0


def test_real_world_sample_with_unavailable_fields_round_trips() -> None:
    sample = Sample(
        source="nuscenes",
        episode_id="scene-0001",
        frame=0,
        timestamp=0.0,
        ego=EgoState(x=0, y=0, z=0, yaw=0, speed=1.0),
        labels=Labels(waypoints=(None,) * 4, target_speed=None, stop=None, spacing_s=0.5),
        scenario=ScenarioMeta(town="boston-seaport"),
    )
    loaded = Sample.from_json(sample.to_json())
    assert loaded == sample
    assert loaded.command is None and loaded.controls is None and loaded.instruction is None


def _set(record: dict, path: str, value: object) -> dict:
    record = copy.deepcopy(record)
    *parents, last = path.split(".")
    node = record
    for key in parents:
        node = node[key]
    node[last] = value
    return record


@pytest.mark.parametrize(
    ("path", "value"),
    [
        ("schema_version", 999),
        ("source", ""),
        ("episode_id", "../escape"),
        ("frame", -1),
        ("frame", 1.5),
        ("frame", True),
        ("timestamp", "82.4"),
        ("ego.speed", None),
        ("ego.speed", math.nan),
        ("ego.x", math.inf),
        ("ego.yaw", 90.0),
        ("ego.accel", [0.1]),
        ("controls.steer", 1.5),
        ("controls.brake", -0.1),
        ("command", 42),
        ("command", True),
        ("instruction.text", "  "),
        ("instruction.type", "poetry"),
        ("instruction.source", "guess"),
        ("labels.waypoints", []),
        ("labels.waypoints", [[1.0, 2.0, 3.0]]),
        ("labels.target_speed", -1.0),
        ("labels.horizon_s", 9.0),
        ("labels.spacing_s", 0.0),
        ("labels.stop", "no"),
        ("scenario.n_vehicles", -4),
        ("events.collision", 1),
        ("events", [1]),
        ("ego.typo", 1.0),
        ("extra", 1.0),
    ],
)
def test_bad_records_raise_an_error_naming_the_field(path: str, value: object) -> None:
    record = _set(_sample().to_dict(), path, value)
    with pytest.raises(SchemaError, match=path.replace(".", r"\.")):
        Sample.from_dict(record)


@pytest.mark.parametrize("field", ["schema_version", "ego", "labels", "episode_id"])
def test_missing_required_fields_are_named(field: str) -> None:
    record = _sample().to_dict()
    del record[field]
    with pytest.raises(SchemaError, match=field):
        Sample.from_dict(record)


@pytest.mark.parametrize("text", ["{not json", "[1, 2]", "null"])
def test_text_that_is_not_a_json_object_is_rejected(text: str) -> None:
    with pytest.raises(SchemaError):
        Sample.from_json(text)


def test_inputs_expose_only_what_inference_has() -> None:
    inputs = _sample().inputs()
    assert set(inputs) == {
        "command",
        "instruction",
        "speed",
        "accel",
        "yaw_rate",
        "last_controls",
        "timestamp",
    }
    assert inputs["last_controls"] == _sample().last_controls
    assert _sample().controls not in inputs.values()


def test_inputs_do_not_change_when_everything_else_does() -> None:
    record = _sample().to_dict()
    for path, value in [
        ("labels.waypoints", [[0.0, 9.0]] * 4),
        ("labels.target_speed", 0.0),
        ("controls", {"steer": -1.0, "throttle": 0.0, "brake": 1.0}),
        ("events.collision", True),
        ("ego.x", 5.0),
        ("scenario.town", "Town01"),
    ]:
        record = _set(record, path, value)
    assert Sample.from_dict(record).inputs() == _sample().inputs()


def test_command_one_hot_index_is_dense() -> None:
    assert sorted(c.index for c in NavCommand) == list(range(len(NavCommand)))
