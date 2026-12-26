# Data format

One schema for CARLA and real-world data so loaders, models and metrics never branch on the source. Implemented in `drivevla.data.schema`, `geometry`, `labels` and `splits`; records are validated on construction and a bad one raises `SchemaError` naming the field.

## Conventions

- **Ego frame** at sample time t: x forward, y left, z up; metres; yaw in radians, CCW positive, wrapped to [-π, π).
- **World frame**: right-handed ENU. CARLA's world is left-handed (y right): convert **only** in `drivevla.simulation`, using the `carla_*` functions in `drivevla.data.geometry`.
- **Steer** is positive to the left, matching yaw. CARLA's is positive to the right, so flip it at the same boundary (`carla_steer_to_left_positive`).
- Timestamps: seconds (float64) from episode start, plus simulator frame id.
- Images: JPEG (quality configurable, default 90), RGB, default resolution 400×225 (16:9, configurable; *size/quality trade-off measured in #9*).

## Hierarchy

```
dataset/
  manifest.json                 # every shard: path, sha256, bytes, n_samples, split, source
  shards/
    carla-train-000000.tar      # WebDataset-compatible tar (stdlib tarfile; no extra deps)
    ...
```

A shard groups whole episodes (no episode split across train/val/test). Inside a tar, samples are keyed `<episode_id>/<frame:06d>`:

| Member | Content |
|---|---|
| `<key>.jpg` | front RGB |
| `<key>.json` | per-sample record (below) |

Per-episode high-rate pose logs (e.g. 20 Hz) are stored as `<episode_id>/poses.npz` so future waypoints can be regenerated at any horizon/spacing without re-collecting. `PoseLog` defines its columns: `t, x, y, z, yaw, speed` (ENU, radians, speed signed along ego x).

Episode ids may only use letters, digits, `-` and `_`: they become tar keys, and a dot would split a WebDataset key.

## Per-sample record

```jsonc
{
  "schema_version": 1,
  "source": "carla",                 // carla | nuscenes | navsim | ...
  "episode_id": "town03_r0012_s7",
  "frame": 412, "timestamp": 82.4,
  "ego": {"x": 0, "y": 0, "z": 0, "yaw": 0,     // world pose (ENU)
          "speed": 7.9, "accel": [0.3, -0.1], "yaw_rate": 0.02},
  "last_controls": {"steer": 0.05, "throttle": 0.40, "brake": 0.0},  // applied on the tick BEFORE this frame: model input
  "controls": {"steer": 0.04, "throttle": 0.41, "brake": 0.0},       // expert action AT this frame: analysis only
  "command": 1,                      // NavCommand, same values as CARLA RoadOption: 1 left, 2 right,
                                     // 3 straight, 4 follow lane, 5 change left, 6 change right
  "instruction": {"text": "In 25 metres, turn left at the intersection.",
                  "type": "navigation", "source": "template", "template_id": "nav_left_03"},
  "labels": {"waypoints": [[x,y], ..., null],   // H entries, ego frame; null = future unknown
             "target_speed": 6.5,        // expert speed 0.5 s ahead (>= 0), or null
             "stop": false,              // expert is at standstill somewhere in the horizon, or null
             "horizon_s": 2.0, "spacing_s": 0.5},
  "scenario": {"town": "Town03", "weather": "WetCloudyNoon", "time_of_day": "noon",
               "n_vehicles": 40, "n_pedestrians": 30, "route_id": "r0012"},
  "events": {"collision": false, "red_light": false, "lane_invasion": false}
}
```

Rules:
- `labels.*` are targets only. Nothing under `labels` may be fed to a model as input. `Sample.inputs()` returns the complete list of allowed inputs: command, instruction text, speed, accel, yaw rate, `last_controls` and timestamp.
- `controls`, `events` and the world pose are not inputs either. `controls` is the expert's answer at time t, and a world pose lets a model memorise the map.
- Waypoints past the end of an episode, or inside a gap in the pose log (> 0.25 s by default), are `null`. They are never padded. `Labels.to_arrays()` returns a mask that losses and metrics must apply.
- `instruction.source` ∈ {`template`, `human`, `llm_paraphrase`, `derived_from_future`}; reported separately in evaluation.
- Real-world adapters fill unavailable fields with `null` and declare availability in the manifest.

## Splits

Split **by route / town / weather**, never by frame. The rules are in `configs/data/splits/v1.json`:

| Split | Rule |
|---|---|
| `test_town` | town is in `test_towns` (`Town05`; `Town05_Opt` counts as the same town). Checked first. |
| `test_weather` | weather is in `test_weathers` (`WetSunset`, `SoftRainSunset`) |
| `val` | 10% of the remaining routes, picked by a salted hash of source + town + route |
| `train` | everything else |

Every run of a route lands in the same split, and collecting more episodes never moves existing ones.

`split_id` is the version plus a hash of the rules, and is stored with every shard. Loaders refuse to mix ids. Don't edit a split file once data has been built from it: add `v2.json`.
