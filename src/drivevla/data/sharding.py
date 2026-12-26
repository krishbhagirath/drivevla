"""Raw recorded episodes -> WebDataset-style tar shards, and random access into a shard.

Raw layout, one folder per finished episode (written by the recorder, #7)::

    <episode_id>/frames.jsonl       one sample record per line, without "labels"
    <episode_id>/images/<frame:06d>.jpg
    <episode_id>/poses.npz          PoseLog, on the same clock as the frame timestamps
    <episode_id>/camera.json        optional Camera calibration

Labels are worked out here from the pose log, so a different horizon never needs new driving.
"""

from __future__ import annotations

import io
import json
import tarfile
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from drivevla.data.camera import Camera
from drivevla.data.labels import LabelConfig, PoseLog, make_labels
from drivevla.data.schema import NavCommand, Sample, SchemaError
from drivevla.data.splits import EpisodeInfo, SplitSpec, assign_splits
from drivevla.utils.bundle import tar_member_size, tar_size, write_tar
from drivevla.utils.manifest import Manifest, verify_files
from drivevla.utils.storage import GB, StorageGuard

MANIFEST_NAME = "manifest.json"


class ShardingError(ValueError):
    """Raw data or an existing shard folder is not usable."""


# --- Reading raw episodes ---------------------------------------------------------------------


def _read_samples(folder: Path, labels: LabelConfig) -> list[Sample]:
    """Every frame that has at least one known future waypoint, labelled."""
    for name in ("frames.jsonl", "poses.npz"):
        if not (folder / name).is_file():
            raise ShardingError(f"{folder.name}: {name} is missing, the episode is incomplete")
    try:
        log = PoseLog.load(folder / "poses.npz")
    except Exception as err:  # numpy raises many types for damaged files
        raise ShardingError(f"{folder.name}: unreadable poses.npz: {err}") from err

    samples: list[Sample] = []
    lines = (folder / "frames.jsonl").read_text(encoding="utf-8").splitlines()
    for number, line in enumerate(lines, start=1):
        where = f"{folder.name} frames.jsonl line {number}"
        try:
            record = json.loads(line)
            if not isinstance(record, dict) or not isinstance(
                record.get("timestamp"), (int, float)
            ):
                raise SchemaError("timestamp", "missing or not a number")
            record["labels"] = make_labels(log, record["timestamp"], labels).to_dict()
            sample = Sample.from_dict(record)
        except SchemaError as err:
            raise SchemaError(f"{where}: {err.path}", err.problem) from None
        except ValueError as err:
            raise ShardingError(f"{where}: {err}") from None
        if sample.episode_id != folder.name:
            raise ShardingError(f"{where}: episode_id is {sample.episode_id!r}")
        if samples and (sample.frame <= samples[-1].frame):
            raise ShardingError(f"{where}: frames are not in increasing order")
        if not _image_path(folder, sample).is_file():
            raise ShardingError(f"{where}: image {sample.frame:06d}.jpg is missing")
        if any(sample.labels.mask):
            samples.append(sample)
    if not samples:
        raise ShardingError(f"{folder.name}: no frame has a known future")
    return samples


def _image_path(folder: Path, sample: Sample) -> Path:
    return folder / "images" / f"{sample.frame:06d}.jpg"


def _record(sample: Sample) -> bytes:
    return sample.to_json().encode()


def _episode_info(samples: list[Sample]) -> EpisodeInfo:
    """Split-relevant facts, which must hold for the whole episode."""
    found = {(s.source, s.scenario.town, s.scenario.weather, s.scenario.route_id) for s in samples}
    if len(found) != 1:
        raise ShardingError(
            f"{samples[0].episode_id}: source, town, weather or route changes mid-episode: {found}"
        )
    source, town, weather, route_id = found.pop()
    return EpisodeInfo(samples[0].episode_id, source, town, weather, route_id)


# --- Writing shards ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _ImageSettings:
    size: tuple[int, int] | None
    quality: int | None

    def encode(self, path: Path) -> bytes:
        """Original bytes, or a re-encoded JPEG if a size or quality was asked for."""
        if self.size is None and self.quality is None:
            return path.read_bytes()
        from PIL import Image

        with Image.open(path) as image:
            image = image.convert("RGB")
            if self.size is not None:
                image = image.resize(self.size, Image.Resampling.LANCZOS)
            buffer = io.BytesIO()
            image.save(buffer, "JPEG", quality=self.quality or 90)
        return buffer.getvalue()


def _episode_bytes(folder: Path, samples: list[Sample], images: _ImageSettings) -> int:
    """Space the episode takes in a tar. Exact, or scaled from one frame when re-encoding."""
    originals = [_image_path(folder, s).stat().st_size for s in samples]
    scale = 1.0
    if images.size is not None or images.quality is not None:
        first = _image_path(folder, samples[0])
        scale = len(images.encode(first)) / first.stat().st_size
    total = sum(tar_member_size(int(size * scale)) for size in originals)
    total += sum(tar_member_size(len(record)) for record in map(_record, samples))
    total += tar_member_size((folder / "poses.npz").stat().st_size)
    return total + tar_member_size(1024)  # camera.json


def _camera_json(folder: Path, images: _ImageSettings) -> bytes | None:
    path = folder / "camera.json"
    if not path.is_file():
        return None
    try:
        camera = Camera.from_dict(json.loads(path.read_text(encoding="utf-8")))
    except ValueError as err:
        raise ShardingError(f"{folder.name}: bad camera.json: {err}") from None
    if images.size is not None:
        camera = camera.resized(*images.size)
    return json.dumps(camera.to_dict()).encode()


def _run_lengths(commands: list[NavCommand | None]) -> list[list[int | None]]:
    """[LEFT, LEFT, None] -> [[1, 2], [None, 1]]. Commands barely change, so this stays small."""
    runs: list[list[int | None]] = []
    for command in commands:
        value = None if command is None else int(command)
        if runs and runs[-1][0] == value:
            runs[-1][1] += 1
        else:
            runs.append([value, 1])
    return runs


def make_shards(
    raw: Path,
    out: Path,
    spec: SplitSpec,
    *,
    target_bytes: int = GB,
    labels: LabelConfig | None = None,
    image_size: tuple[int, int] | None = None,
    jpeg_quality: int | None = None,
    guard: StorageGuard | None = None,
) -> list[str]:
    """Pack every new episode under ``raw`` into shards in ``out``. Returns the shards written.

    An episode is never cut in two, and a shard holds one split of one source. Episodes already
    in the manifest are skipped, so run this again after recording more. A shard that is gone
    and was never archived is rebuilt under the same name.
    """
    raw, out = Path(raw), Path(out)
    labels = labels or LabelConfig()
    images = _ImageSettings(image_size, jpeg_quality)
    settings = {
        "split_id": spec.split_id,
        "labels": asdict(labels),
        "image": {"size": list(image_size) if image_size else None, "quality": jpeg_quality},
    }
    manifest_path = out / MANIFEST_NAME
    manifest = Manifest.load(manifest_path) if manifest_path.exists() else Manifest()

    # What do we already have?
    done: set[str] = set()
    for entry in manifest.entries.values():
        if any(entry.meta.get(key) != value for key, value in settings.items()):
            raise ShardingError(
                f"{out} was built with other settings (split file, labels or image size). "
                "Use a new output folder."
            )
        done.update(entry.meta["episodes"])
    report = verify_files(manifest, out)
    if report.corrupt:
        raise ShardingError(f"corrupt shards, delete them and run again: {report.corrupt}")
    jobs = [
        (name, manifest.entries[name].meta["episodes"])
        for name in report.missing
        if not manifest.is_archived(name)
    ]

    # Plan new shards from new episodes.
    infos: list[EpisodeInfo] = []
    sizes: dict[str, int] = {}
    for folder in sorted(
        p for p in raw.iterdir() if p.is_dir() and p.name not in done and not p.name.startswith(".")
    ):
        samples = _read_samples(folder, labels)
        infos.append(_episode_info(samples))
        sizes[folder.name] = _episode_bytes(folder, samples, images)
    groups: dict[str, list[str]] = {}
    for info in infos:
        split = assign_splits([info], spec)[info.episode_id].value
        groups.setdefault(f"{info.source}-{split}", []).append(info.episode_id)
    for prefix, episodes in sorted(groups.items()):
        index = sum(name.startswith(f"{prefix}-") for name in manifest.entries)
        batch: list[str] = []
        for episode in episodes:
            if batch and tar_size(sum(sizes[e] for e in [*batch, episode])) > target_bytes:
                jobs.append((f"{prefix}-{index:06d}.tar", batch))
                index, batch = index + 1, []
            batch.append(episode)
        jobs.append((f"{prefix}-{index:06d}.tar", batch))

    for name, episodes in jobs:
        _write_shard(raw, out, name, episodes, spec, labels, images, settings, manifest, guard)
        manifest.save(manifest_path)  # after every shard, so an interrupted run can continue
    return [name for name, _ in jobs]


def _write_shard(
    raw: Path,
    out: Path,
    name: str,
    episodes: list[str],
    spec: SplitSpec,
    labels: LabelConfig,
    images: _ImageSettings,
    settings: dict[str, Any],
    manifest: Manifest,
    guard: StorageGuard | None,
) -> None:
    loaded = {episode: _read_samples(raw / episode, labels) for episode in episodes}
    info = _episode_info(loaded[episodes[0]])

    def members() -> Iterator[tuple[str, Path | bytes]]:
        for episode, samples in loaded.items():
            folder = raw / episode
            yield f"{episode}/poses.npz", folder / "poses.npz"
            camera = _camera_json(folder, images)
            if camera is not None:
                yield f"{episode}/camera.json", camera
            for sample in samples:
                key = f"{episode}/{sample.frame:06d}"
                yield f"{key}.jpg", images.encode(_image_path(folder, sample))
                yield f"{key}.json", _record(sample)

    expected = tar_size(sum(_episode_bytes(raw / e, s, images) for e, s in loaded.items()))
    write_tar(out / name, members(), guard, expected_bytes=expected)
    samples = [sample for episode in loaded.values() for sample in episode]
    manifest.add_file(
        out,
        name,
        n_samples=len(samples),
        split=spec.assign(info).value,
        source=info.source,
        meta={
            **settings,
            "episodes": episodes,
            "commands": _run_lengths([s.command for s in samples]),
        },
    )


# --- Reading shards ---------------------------------------------------------------------------


class ShardReader:
    """Random access to one shard. Samples keep tar order: by episode, then by frame.

    Not safe to share between threads or processes. Open one per worker.
    """

    def __init__(self, path: Path) -> None:
        self._tar = tarfile.open(path)  # noqa: SIM115 - closed in close()
        self._members = {member.name: member for member in self._tar.getmembers()}
        self.keys = [name.removesuffix(".jpg") for name in self._members if name.endswith(".jpg")]
        lost = [key for key in self.keys if f"{key}.json" not in self._members]
        if lost:
            self.close()
            raise ShardingError(f"{path}: images without a record: {lost[:5]}")

    def _bytes(self, name: str) -> bytes:
        return self._tar.extractfile(self._members[name]).read()

    def __len__(self) -> int:
        return len(self.keys)

    def sample(self, index: int) -> Sample:
        return Sample.from_json(self._bytes(f"{self.keys[index]}.json"))

    def read(self, index: int) -> tuple[Sample, bytes]:
        """The sample record and its JPEG bytes."""
        return self.sample(index), self._bytes(f"{self.keys[index]}.jpg")

    def poses(self, episode_id: str) -> PoseLog:
        return PoseLog.load(io.BytesIO(self._bytes(f"{episode_id}/poses.npz")))

    def camera(self, episode_id: str) -> Camera | None:
        name = f"{episode_id}/camera.json"
        return Camera.from_dict(json.loads(self._bytes(name))) if name in self._members else None

    def close(self) -> None:
        self._tar.close()

    def __enter__(self) -> ShardReader:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
