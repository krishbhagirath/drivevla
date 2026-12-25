# DriveVLA

**A Vision-Language-Action (VLA) driving policy learned by imitation, evaluated closed-loop in CARLA.**

> ⚠️ **Research project, simulation only.** Nothing here is safe or intended for use on a real vehicle.

> 🚧 **Status: planning / scaffold.** No model has been trained yet and there are no results. The work plan lives in the [issue tracker](../../issues) and [`docs/project-plan.md`](docs/project-plan.md).

## Research question

> Does a pretrained vision-language backbone improve autonomous driving performance, language grounding, and generalization compared to conventional imitation learning?

Negative results are acceptable. The goal is a rigorous, reproducible comparison, not a guaranteed win for the VLA.

## What the system does

```
RGB front camera + natural-language navigation instruction + vehicle telemetry (+ history, later)
        │
        ▼
Pretrained vision-language backbone (frozen → LoRA)      ◄─ Stage A replaces this with a small CNN
        │
        ▼
Telemetry + temporal fusion
        │
        ▼
Learned trajectory head  →  K future ego-frame waypoints + target speed   (numbers, not text)
        │
        ▼
Low-level controller (pure pursuit + PID)  →  steer / throttle / brake
        │
        ▼
CARLA ego vehicle (no human intervention)
```

The VLM does **not** emit text commands for a conventional autopilot. The learned head regresses a numeric trajectory; a separate classical controller only tracks it. Details: [`docs/architecture.md`](docs/architecture.md).

## Training stages

| Stage | Model | Purpose |
|---|---|---|
| A | CNN + telemetry + discrete command → waypoints | Conventional imitation-learning baseline |
| B | Frozen VLM features + learned head | Does pretrained V+L representation help? |
| C | LoRA-fine-tuned VLM + head | Does adapting the backbone help? |
| D | + temporal context | Stability, interaction with moving agents |
| E | DAgger on the best model | Does learning from its own mistakes reduce crashes? |
| F (if time) | Real-world pretraining → CARLA adaptation | Does real-world data help sim driving/generalization? |

## Repository layout

```
configs/          YAML configs (hardware/ holds *.example.yaml; real ones are *.local.yaml, gitignored)
envs/             Conda env files per machine (local CPU / A100 training / RTX 4090 simulation)
src/drivevla/     Python package: data, models, training, control, simulation, evaluation, visualization, utils
scripts/          Entry-point scripts grouped by setup / data / training / evaluation / simulation
tests/            pytest (CPU in CI; gpu/carla markers skipped)
docs/             Architecture, plan, hardware, data format, experiments, roadmap
data/, checkpoints/   Local mount points only — never committed
```

## Quick start (CPU development)

```bash
conda env create -f envs/local-cpu.yml   # or: pip install -e ".[dev]"
ruff check . && pytest -m "not gpu and not carla"
```

Model developers never need CARLA installed. Simulation-only code imports `carla` lazily.

## Hardware model

Three machines with different jobs and **no persistent link between them**. Code moves via GitHub; data shards and checkpoints move as checksum-verified compressed files. See [`docs/hardware.md`](docs/hardware.md).

| Machine | Role |
|---|---|
| Local laptop (CPU) | Development, tests, permanent dataset/checkpoint archive (≤ ~100 GB) |
| A100 server (shared) | Training, VLM feature extraction, LoRA, offline eval — **≤ ~15 GB additional disk** |
| RTX 4090 machine | CARLA, expert data collection, closed-loop eval, latency, videos |

## Contributing

See [`CONTRIBUTING.md`](CONTRIBUTING.md). Issues carry `hardware:*` labels that say **where a task must run**, not who may write it — anyone can implement almost anything.

## License

MIT for this repository's code. Third-party models and datasets keep their own licenses (tracked in `docs/`); several candidate datasets are non-commercial.
