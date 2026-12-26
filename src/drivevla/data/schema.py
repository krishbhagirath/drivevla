"""The per-sample record shared by CARLA and real-world data (docs/data-format.md).

Records are validated when they are built, so a ``Sample`` that exists is a valid one. Anything
wrong raises :class:`SchemaError` naming the offending field.

``Sample.inputs()`` is the only thing a model may see. It leaves out the world pose, the
expert's controls at time t and the events, because none of them exist at inference time or
they give the answer away.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping
from dataclasses import MISSING, dataclass, fields
from enum import Enum, IntEnum
from numbers import Integral, Real
from typing import Any

import numpy as np
from numpy.typing import NDArray

SCHEMA_VERSION = 1

# Episode ids become directory names and tar keys. A dot would split a WebDataset key.
_EPISODE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*")


class SchemaError(ValueError):
    """A record does not follow the schema. ``path`` is the dotted name of the bad field."""

    def __init__(self, path: str, problem: str) -> None:
        super().__init__(f"{path}: {problem}")
        self.path = path
        self.problem = problem


class NavCommand(IntEnum):
    """Route-planner command. Values match CARLA's ``RoadOption``."""

    LEFT = 1
    RIGHT = 2
    STRAIGHT = 3
    FOLLOW_LANE = 4
    CHANGE_LANE_LEFT = 5
    CHANGE_LANE_RIGHT = 6

    @property
    def index(self) -> int:
        """Position in a one-hot vector of length ``len(NavCommand)``."""
        return self.value - 1


class InstructionType(str, Enum):
    NAVIGATION = "navigation"
    BEHAVIOR = "behavior"  # reserved for the roadmap (#25)


class InstructionSource(str, Enum):
    TEMPLATE = "template"
    HUMAN = "human"
    LLM_PARAPHRASE = "llm_paraphrase"
    # Worked out from where the car later went. Leaks the label: report these separately.
    DERIVED_FROM_FUTURE = "derived_from_future"


# --- Field validators -------------------------------------------------------------------------


def _number(
    path: str, value: Any, low: float = -math.inf, high: float = math.inf, optional: bool = False
) -> float | None:
    if value is None and optional:
        return None
    if isinstance(value, bool) or not isinstance(value, Real):
        raise SchemaError(path, f"expected a number, got {value!r}")
    value = float(value)
    if not math.isfinite(value):
        raise SchemaError(path, f"must be finite, got {value}")
    if not low <= value <= high:
        raise SchemaError(path, f"{value} is outside [{low}, {high}]")
    return value


def _count(path: str, value: Any, optional: bool = False) -> int | None:
    if value is None and optional:
        return None
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
        raise SchemaError(path, f"expected a non-negative integer, got {value!r}")
    return int(value)


def _text(path: str, value: Any, optional: bool = False) -> str | None:
    if value is None and optional:
        return None
    if not isinstance(value, str) or not value.strip():
        raise SchemaError(path, f"expected a non-empty string, got {value!r}")
    return value


def _flag(path: str, value: Any) -> bool | None:
    if value is not None and not isinstance(value, bool):
        raise SchemaError(path, f"expected true, false or null, got {value!r}")
    return value


def _choice(path: str, value: Any, enum: type[Enum]) -> Any:
    try:
        if isinstance(value, bool):
            raise ValueError
        return enum(value)
    except ValueError:
        allowed = [member.value for member in enum]
        raise SchemaError(path, f"{value!r} is not one of {allowed}") from None


def _pair(path: str, value: Any) -> tuple[float, float]:
    if not isinstance(value, (list, tuple, np.ndarray)) or len(value) != 2:
        raise SchemaError(path, f"expected two numbers, got {value!r}")
    return (_number(path, value[0]), _number(path, value[1]))


class _Record:
    """Shared validation plumbing for the frozen dataclasses below."""

    def _set(self, **values: Any) -> None:
        for name, value in values.items():
            object.__setattr__(self, name, value)

    @classmethod
    def from_dict(cls, record: Any, path: str = "") -> Any:
        _check_keys(cls, record, path)
        try:
            return cls(**record)
        except SchemaError as err:
            raise SchemaError(_join(path, err.path), err.problem) from None


def _join(path: str, name: str) -> str:
    return f"{path}.{name}" if path else name


def _check_keys(cls: type, record: Any, path: str, extra: tuple[str, ...] = ()) -> None:
    if not isinstance(record, Mapping):
        raise SchemaError(path or "record", f"expected an object, got {record!r}")
    known = {f.name for f in fields(cls)} | set(extra)
    for name in record:
        if name not in known:
            raise SchemaError(_join(path, str(name)), "unknown field")
    required = [f.name for f in fields(cls) if f.default is MISSING]
    for name in (*extra, *required):
        if name not in record:
            raise SchemaError(_join(path, name), "missing required field")


# --- Records ----------------------------------------------------------------------------------


@dataclass(frozen=True)
class EgoState(_Record):
    """World pose (ENU) and ego-frame motion at the sample time."""

    x: float
    y: float
    z: float
    yaw: float
    speed: float  # signed, along ego x
    accel: tuple[float, float] | None = None  # ego frame: forward, left
    yaw_rate: float | None = None

    def __post_init__(self) -> None:
        limit = math.pi + 1e-6  # anything larger is unwrapped or in degrees
        self._set(
            x=_number("x", self.x),
            y=_number("y", self.y),
            z=_number("z", self.z),
            yaw=_number("yaw", self.yaw, -limit, limit),
            speed=_number("speed", self.speed),
            accel=None if self.accel is None else _pair("accel", self.accel),
            yaw_rate=_number("yaw_rate", self.yaw_rate, optional=True),
        )


@dataclass(frozen=True)
class Controls(_Record):
    """Actuation. ``steer`` is positive to the LEFT, so flip it at the CARLA boundary."""

    steer: float
    throttle: float
    brake: float

    def __post_init__(self) -> None:
        self._set(
            steer=_number("steer", self.steer, -1.0, 1.0),
            throttle=_number("throttle", self.throttle, 0.0, 1.0),
            brake=_number("brake", self.brake, 0.0, 1.0),
        )


@dataclass(frozen=True)
class Instruction(_Record):
    text: str
    type: InstructionType
    source: InstructionSource
    template_id: str | None = None

    def __post_init__(self) -> None:
        self._set(
            text=_text("text", self.text),
            type=_choice("type", self.type, InstructionType),
            source=_choice("source", self.source, InstructionSource),
            template_id=_text("template_id", self.template_id, optional=True),
        )


@dataclass(frozen=True)
class Labels:
    """Training targets. A waypoint is ``None`` where the future is unknown; it is never padded."""

    waypoints: tuple[tuple[float, float] | None, ...]
    target_speed: float | None
    stop: bool | None
    spacing_s: float

    def __post_init__(self) -> None:
        if not isinstance(self.waypoints, (list, tuple, np.ndarray)) or len(self.waypoints) == 0:
            raise SchemaError("waypoints", "expected a non-empty list")
        waypoints = tuple(None if p is None else _pair("waypoints", p) for p in self.waypoints)
        spacing = _number("spacing_s", self.spacing_s, 0.0)
        if spacing == 0.0:
            raise SchemaError("spacing_s", "must be positive")
        target_speed = _number("target_speed", self.target_speed, 0.0, optional=True)
        for name, value in [
            ("waypoints", waypoints),
            ("target_speed", target_speed),
            ("stop", _flag("stop", self.stop)),
            ("spacing_s", spacing),
        ]:
            object.__setattr__(self, name, value)

    @property
    def horizon_s(self) -> float:
        return len(self.waypoints) * self.spacing_s

    @property
    def mask(self) -> tuple[bool, ...]:
        return tuple(p is not None for p in self.waypoints)

    def to_arrays(self) -> tuple[NDArray[np.float32], NDArray[np.bool_]]:
        """Waypoints (H, 2) with zeros where unknown, plus the mask (H,) that must be applied."""
        points = np.array([p or (0.0, 0.0) for p in self.waypoints], dtype=np.float32)
        return points, np.array(self.mask, dtype=bool)

    def to_dict(self) -> dict[str, Any]:
        return {**_plain(self), "horizon_s": self.horizon_s}

    @classmethod
    def from_dict(cls, record: Any, path: str = "labels") -> Labels:
        _check_keys(cls, record, path, extra=("horizon_s",))
        record = dict(record)
        horizon = record.pop("horizon_s")
        try:
            labels = cls(**record)
            if abs(_number("horizon_s", horizon) - labels.horizon_s) > 1e-6:
                raise SchemaError(
                    "horizon_s",
                    f"{horizon} does not match waypoints x spacing_s = {labels.horizon_s}",
                )
        except SchemaError as err:
            raise SchemaError(_join(path, err.path), err.problem) from None
        return labels


@dataclass(frozen=True)
class ScenarioMeta(_Record):
    town: str | None = None  # city or map area for real-world data
    weather: str | None = None
    time_of_day: str | None = None
    n_vehicles: int | None = None
    n_pedestrians: int | None = None
    route_id: str | None = None

    def __post_init__(self) -> None:
        for name in ("town", "weather", "time_of_day", "route_id"):
            _text(name, getattr(self, name), optional=True)
        for name in ("n_vehicles", "n_pedestrians"):
            self._set(**{name: _count(name, getattr(self, name), optional=True)})


@dataclass(frozen=True)
class Events(_Record):
    """What happened since the previous sample. ``None`` means the source cannot tell."""

    collision: bool | None = None
    red_light: bool | None = None
    lane_invasion: bool | None = None

    def __post_init__(self) -> None:
        for f in fields(self):
            _flag(f.name, getattr(self, f.name))


_NESTED: dict[str, type] = {
    "ego": EgoState,
    "labels": Labels,
    "scenario": ScenarioMeta,
    "events": Events,
    "controls": Controls,
    "last_controls": Controls,
    "instruction": Instruction,
}
_NESTED_REQUIRED = ("ego", "labels", "scenario", "events")


@dataclass(frozen=True)
class Sample:
    source: str
    episode_id: str
    frame: int
    timestamp: float
    ego: EgoState
    labels: Labels
    scenario: ScenarioMeta = ScenarioMeta()
    events: Events = Events()
    command: NavCommand | None = None
    instruction: Instruction | None = None
    last_controls: Controls | None = None  # applied on the tick before this frame: a valid input
    controls: Controls | None = None  # expert's action AT this frame: analysis only, never an input

    def __post_init__(self) -> None:
        _text("source", self.source)
        if not isinstance(self.episode_id, str) or not _EPISODE_ID.fullmatch(self.episode_id):
            raise SchemaError(
                "episode_id", f"{self.episode_id!r} may only use letters, digits, '-' and '_'"
            )
        command = None if self.command is None else _choice("command", self.command, NavCommand)
        for name, value in [
            ("frame", _count("frame", self.frame)),
            ("timestamp", _number("timestamp", self.timestamp)),
            ("command", command),
        ]:
            object.__setattr__(self, name, value)
        for name, cls in _NESTED.items():
            value = getattr(self, name)
            if value is None and name not in _NESTED_REQUIRED:
                continue
            if not isinstance(value, cls):
                raise SchemaError(name, f"expected {cls.__name__}, got {value!r}")

    def inputs(self) -> dict[str, Any]:
        """Everything a model may use, and nothing else. Labels live in ``self.labels``."""
        return {
            "command": self.command,
            "instruction": None if self.instruction is None else self.instruction.text,
            "speed": self.ego.speed,
            "accel": self.ego.accel,
            "yaw_rate": self.ego.yaw_rate,
            "last_controls": self.last_controls,
            "timestamp": self.timestamp,
        }

    def to_dict(self) -> dict[str, Any]:
        record: dict[str, Any] = {"schema_version": SCHEMA_VERSION}
        for f in fields(self):
            record[f.name] = _plain(getattr(self, f.name))
        record["labels"] = self.labels.to_dict()
        return record

    @classmethod
    def from_dict(cls, record: Any) -> Sample:
        if not isinstance(record, Mapping):
            raise SchemaError("record", f"expected an object, got {record!r}")
        version = record.get("schema_version", "missing")
        if version != SCHEMA_VERSION:
            raise SchemaError("schema_version", f"expected {SCHEMA_VERSION}, got {version!r}")
        record = {k: v for k, v in record.items() if k != "schema_version"}
        _check_keys(cls, record, "")
        for name, nested in _NESTED.items():
            value = record.get(name)
            if value is not None:
                record[name] = nested.from_dict(value, name)
        return cls(**record)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), allow_nan=False, separators=(",", ":"))

    @classmethod
    def from_json(cls, text: str | bytes) -> Sample:
        try:
            record = json.loads(text)
        except ValueError as err:
            raise SchemaError("record", f"not valid JSON ({err})") from None
        return cls.from_dict(record)


def _plain(value: Any) -> Any:
    if isinstance(value, Enum):
        return value.value
    if hasattr(value, "__dataclass_fields__"):
        return {f.name: _plain(getattr(value, f.name)) for f in fields(value)}
    if isinstance(value, tuple):
        return [_plain(v) for v in value]
    return value
