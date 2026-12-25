"""Catch bad data before it reaches a GPU, and summarise what a dataset contains."""

from __future__ import annotations

import io
import json
import math
import tarfile
from collections import Counter, defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from drivevla.data.labels import LabelConfig, PoseLog, make_labels
from drivevla.data.schema import Labels, NavCommand, Sample, SchemaError
from drivevla.data.sharding import ShardReader
from drivevla.data.splits import EpisodeInfo, SplitSpec
from drivevla.utils.manifest import FileEntry, Manifest, verify_files

if TYPE_CHECKING:
    from PIL.Image import Image as PILImage

LABEL_TOLERANCE_M = 1e-3
POSE_TOLERANCE_M = 0.5


@dataclass(frozen=True)
class Issue:
    """``code`` is one of: file, pair, key, schema, image, time, poses, pose, labels, speed,
    split, count."""

    shard: str
    key: str
    code: str
    message: str

    def __str__(self) -> str:
        return f"{self.code:7} {self.shard} {self.key}: {self.message}"


def validate_dataset(manifest: Manifest, root: Path, spec: SplitSpec) -> list[Issue]:
    """Check every shard in the manifest. An empty list means nothing was found."""
    report = verify_files(manifest, root)
    issues = [Issue(name, "", "file", "missing") for name in report.missing]
    issues += [Issue(name, "", "file", "does not match its checksum") for name in report.corrupt]
    for name in report.verified:
        issues += _validate_shard(manifest.entries[name], Path(root) / name, spec)
    return issues


def _validate_shard(entry: FileEntry, path: Path, spec: SplitSpec) -> Iterator[Issue]:
    def issue(key: str, code: str, message: object) -> Issue:
        return Issue(entry.path, key, code, str(message))

    if entry.meta.get("split_id") != spec.split_id:
        yield issue("", "split", f"built with {entry.meta.get('split_id')}, not {spec.split_id}")
    try:
        tar = tarfile.open(path)  # noqa: SIM115 - used as a context manager just below
    except tarfile.TarError as err:
        yield issue("", "file", f"not a readable tar: {err}")
        return
    with tar:
        members = {member.name: member for member in tar.getmembers()}

        def read(name: str) -> bytes:
            return tar.extractfile(members[name]).read()

        images = {n.removesuffix(".jpg") for n in members if n.endswith(".jpg")}
        records = {
            n.removesuffix(".json")
            for n in members
            if n.endswith(".json") and not n.endswith("/camera.json")
        }
        for key in sorted(images ^ records):
            yield issue(key, "pair", "image without a record, or record without an image")
        paired = [
            k for n in members if (k := n.removesuffix(".jpg")) in images & records and k != n
        ]
        if len(paired) != entry.n_samples:
            yield issue("", "count", f"{len(paired)} samples, manifest says {entry.n_samples}")

        config = LabelConfig(**entry.meta["labels"])
        logs: dict[str, PoseLog | None] = {}
        last_time: dict[str, float] = {}
        for key in paired:
            problem = _image_problem(read(f"{key}.jpg"))
            if problem:
                yield issue(key, "image", problem)
            try:
                sample = Sample.from_json(read(f"{key}.json"))
            except SchemaError as err:
                yield issue(key, "schema", err)
                continue
            episode = sample.episode_id
            if key != f"{episode}/{sample.frame:06d}":
                yield issue(key, "key", f"holds the record of {episode} frame {sample.frame}")
                continue
            if sample.timestamp <= last_time.get(episode, -math.inf):
                yield issue(key, "time", "timestamp does not increase")
            last_time[episode] = sample.timestamp
            s = sample.scenario
            info = EpisodeInfo(episode, sample.source, s.town, s.weather, s.route_id)
            if spec.assign(info).value != entry.split:
                yield issue(key, "split", f"in {entry.split}, belongs in {spec.assign(info).value}")
            problem = _speed_problem(sample)
            if problem:
                yield issue(key, "speed", problem)

            if episode not in logs:
                try:
                    logs[episode] = PoseLog.load(io.BytesIO(read(f"{episode}/poses.npz")))
                except Exception as err:  # numpy raises many types for damaged files
                    logs[episode] = None
                    yield issue(episode, "poses", f"missing or unreadable pose log: {err}")
            log = logs[episode]
            if log is not None:
                for code, problem in _pose_problems(sample, log, config):
                    yield issue(key, code, problem)


def _image_problem(data: bytes) -> str | None:
    from PIL import Image

    try:
        with Image.open(io.BytesIO(data)) as image:
            pixels = np.asarray(image.convert("RGB"))
    except Exception as err:  # Pillow raises many types for damaged files
        return f"does not decode: {err}"
    if pixels.std() < 1.0:
        return "blank image"
    return None


def _speed_problem(sample: Sample) -> str | None:
    """Does the first waypoint agree with how fast the car says it is going?"""
    labels = sample.labels
    if labels.waypoints[0] is None or labels.target_speed is None:
        return None
    implied = math.hypot(*labels.waypoints[0]) / labels.spacing_s
    reported = (abs(sample.ego.speed) + labels.target_speed) / 2
    if abs(implied - reported) > 2.0 + 0.25 * reported:
        return f"waypoints imply {implied:.1f} m/s but the speed is about {reported:.1f} m/s"
    return None


def _same_labels(a: Labels, b: Labels) -> bool:
    if a.mask != b.mask or (a.target_speed is None) != (b.target_speed is None):
        return False
    distance = np.abs(a.to_arrays()[0] - b.to_arrays()[0]).max()
    speed = abs((a.target_speed or 0.0) - (b.target_speed or 0.0))
    return max(distance, speed) <= LABEL_TOLERANCE_M


def _pose_problems(sample: Sample, log: PoseLog, config: LabelConfig) -> Iterator[tuple[str, str]]:
    try:
        expected = make_labels(log, sample.timestamp, config)
    except ValueError as err:
        yield "pose", str(err)
        return
    x, y = (float(np.interp(sample.timestamp, log.t, c)) for c in (log.x, log.y))
    offset = math.hypot(x - sample.ego.x, y - sample.ego.y)
    if offset > POSE_TOLERANCE_M:
        yield "pose", f"ego is {offset:.2f} m away from the pose log at this time"
    if not _same_labels(sample.labels, expected):
        yield "labels", "do not match labels recomputed from the pose log"


# --- Statistics -------------------------------------------------------------------------------

_SPEED_EDGES = [0, 1, 2, 4, 6, 8, 10, 12, 15, 20, 30]
_CURVATURE_EDGES = [-0.1, -0.05, -0.02, -0.005, 0.005, 0.02, 0.05, 0.1]  # 1/m, left positive


def _path_curvature(labels: Labels) -> float:
    """Curvature of the arc from the ego through its furthest known waypoint."""
    point = [p for p in labels.waypoints if p is not None][-1]
    squared = point[0] ** 2 + point[1] ** 2
    return 0.0 if squared < 1.0 else 2 * point[1] / squared


def _histogram(values: list[float], edges: list[float]) -> dict[str, list]:
    """Values beyond the outer edges are counted in the outer bins."""
    counts, _ = np.histogram(np.clip(values, edges[0], edges[-1]), bins=edges)
    return {"edges": edges, "counts": counts.tolist()}


def dataset_stats(manifest: Manifest, root: Path) -> dict[str, Any]:
    """Counts per category, hours, and speed and curvature histograms. JSON-friendly."""
    by: dict[str, Counter[str]] = defaultdict(Counter)
    spans: dict[str, tuple[float, float]] = {}
    speeds, curvatures = [], []
    for entry in manifest.entries.values():
        with ShardReader(Path(root) / entry.path) as reader:
            for i in range(len(reader)):
                sample = reader.sample(i)
                first, _ = spans.get(sample.episode_id, (sample.timestamp, 0.0))
                spans[sample.episode_id] = (first, sample.timestamp)
                speeds.append(abs(sample.ego.speed))
                curvatures.append(_path_curvature(sample.labels))
                command, instruction = sample.command, sample.instruction
                for name, value in {
                    "split": entry.split,
                    "source": sample.source,
                    "town": sample.scenario.town,
                    "weather": sample.scenario.weather,
                    "maneuver": None if command is None else NavCommand(command).name,
                    "instruction_source": None if instruction is None else instruction.source.value,
                }.items():
                    by[name][str(value)] += 1
    return {
        "content_hash": manifest.content_hash(),
        "samples": len(speeds),
        "episodes": len(spans),
        "hours": sum(last - first for first, last in spans.values()) / 3600,
        "bytes": sum(entry.bytes for entry in manifest.entries.values()),
        "samples_by": {name: dict(sorted(counts.items())) for name, counts in by.items()},
        "histograms": {
            "speed_mps": _histogram(speeds, _SPEED_EDGES),
            "curvature_per_m": _histogram(curvatures, _CURVATURE_EDGES),
        },
    }


def sample_grid(
    manifest: Manifest, root: Path, rows: int, columns: int, seed: int, draw: bool = True
) -> PILImage:
    """Random samples with their ground-truth waypoints drawn on, for checking by eye.

    Samples without a camera calibration are shown without waypoints.
    """
    from PIL import Image, ImageDraw

    rng = np.random.default_rng(seed)
    entries = [manifest.entries[name] for name in sorted(manifest.entries)]
    weights = np.array([entry.n_samples for entry in entries], dtype=float)
    chosen = rng.choice(len(entries), size=rows * columns, p=weights / weights.sum())
    grid: PILImage | None = None
    for tile, shard in enumerate(chosen):
        with ShardReader(Path(root) / entries[shard].path) as reader:
            sample, jpeg = reader.read(int(rng.integers(len(reader))))
            camera = reader.camera(sample.episode_id)
        image = Image.open(io.BytesIO(jpeg)).convert("RGB")
        if draw and camera is not None:
            points = [p for p in sample.labels.waypoints if p is not None]
            pixels, visible = camera.project(points)
            r = max(1, image.width // 100)
            pen = ImageDraw.Draw(image)
            for u, v in pixels[visible]:
                pen.ellipse([u - r, v - r, u + r, v + r], fill=(0, 255, 0))
        if grid is None:
            width, height = image.size
            grid = Image.new("RGB", (columns * width, rows * height))
        row, column = divmod(tile, columns)
        grid.paste(image.resize((width, height)), (column * width, row * height))
    return grid


def format_stats(stats: dict[str, Any]) -> str:
    """Short text version of :func:`dataset_stats`."""
    lines = [
        f"{stats['samples']} samples, {stats['episodes']} episodes, "
        f"{stats['hours']:.2f} h, {stats['bytes'] / 1e9:.3f} GB",
    ]
    lines += [f"{name}: {json.dumps(counts)}" for name, counts in stats["samples_by"].items()]
    lines += [
        f"{name}: {json.dumps(h['counts'])} for edges {json.dumps(h['edges'])}"
        for name, h in stats["histograms"].items()
    ]
    return "\n".join(lines)
