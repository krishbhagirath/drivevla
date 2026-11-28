# CLAUDE.md — engineering rules for DriveVLA

Read this first in every session. It is the contract for how work happens in this repo.

## What this project is

- Imitation-learned driving policy: RGB + language instruction + telemetry → **numeric** future ego-frame waypoints (+ target speed) → classical controller → CARLA.
- Research question: does a pretrained VLM backbone beat a conventional CNN imitation baseline on driving, language grounding and generalization? Negative results are fine; fabricated ones are not.
- Simulation only. Never describe it as safe for real vehicles.
- Plan and status: GitHub issues + milestones; `docs/project-plan.md` (critical path), `docs/experiments.md` (results log).

## Hard rules

1. **No text-as-action.** The VLM provides features; a learned head regresses numbers. Never route VLM text output into an autopilot.
2. **Controller is separate and dumb.** `drivevla.control` tracks the predicted trajectory. It must not plan routes or override the policy (except an explicitly logged, opt-in safety stop used only for measuring interventions).
3. **No future leakage.** Inputs may use only what is available at inference time: current/past sensors, telemetry, and the route-planner command/instruction. Ground-truth future poses are labels only.
4. **Baselines before complexity.** Single front camera first. No multi-camera, diffusion heads, big (>~3B) backbones, ROS2, Isaac Sim or paid APIs unless an issue explicitly justifies it.
5. **Compare fairly.** Same data splits, routes, seeds and evaluation code across models in a comparison.
6. **Report honestly.** Real measured numbers only, with commit SHA + config + seed + machine. Say what is verified vs assumed.

## Hardware & storage constraints (do not violate)

| Machine | Use | Budget |
|---|---|---|
| Local Windows laptop (CPU) | dev, CPU tests, permanent archive | ≤ ~100 GB total project footprint |
| Shared A100 server (no admin, shared drive ~94% full) | training, feature extraction, LoRA, offline eval | **≤ ~15 GB peak additional disk**; 1 GPU by default |
| RTX 4090 machine (specs unverified until #4) | CARLA, data collection, closed-loop eval, videos | TBD by #4 |

- **Check free space before any download/transfer** and respect `configs/hardware/*.local.yaml` budgets. Measure real sizes before downloading models or datasets.
- **Never delete the only copy** of a dataset shard or checkpoint. Deletion code must verify an archived copy (manifest + checksum) exists first.
- **Never modify system drivers or existing shared conda environments.** Create new, isolated envs; ask before installing anything system-wide.
- **One training job at a time** on the shared server by default; running a second (e.g. on another GPU) needs a justification and a check of CPU/dataloader contention. Single-process offline eval alongside training is fine.
- No persistent network link between machines: code via GitHub; data/checkpoints via checksum-verified compressed files (`scripts/data/transfer*`, issue #5).
- Save LoRA adapters + head weights, not full backbone copies. Rotate checkpoints.

## Dependency isolation

- `import drivevla` must not import torch, transformers, peft, cv2 or carla (tested). Import heavy deps inside functions/modules that need them.
- `drivevla.simulation` is the only place that imports `carla`.
- Model developers must never need CARLA installed. CI installs only `.[dev]`.

## Code standards

- Python ≥ 3.10, type hints, small modules with clear interfaces, `ruff` lint+format, `pytest`.
- Configs in YAML under `configs/`; machine paths only from `*.local.yaml` or env vars. Never hardcode paths.
- Coordinate convention (see `docs/data-format.md`): ego frame x forward, y left, z up, metres, radians, CCW-positive yaw. CARLA is left-handed (y right) — convert at the simulation boundary only.
- Seeds: every script takes `--seed`; record it in outputs.
- Mark hardware tests `@pytest.mark.gpu` / `@pytest.mark.carla`.

## Workflow

- Feature branch per issue (`<num>-<slug>`), PR into `main` with `Closes #NN`. Don't push substantive changes straight to `main`.
- Remote machines are run by humans. When they must run something: give exact **single-line** commands (chain with `&&`, no `\` continuations or heredocs), absolute paths, run long jobs in `tmux`, and say which machine and the expected output.
- Never commit credentials, hostnames, usernames, private IPs/paths, datasets, weights or videos. `tests/test_repo_hygiene.py` guards some of this; don't rely on it alone.
- When an issue needs hardware you can't access, finish the code + CPU tests, then write the precise validation command for the human.
