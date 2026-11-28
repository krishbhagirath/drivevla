## What & why
<!-- One or two sentences. Link the issue: "Closes #NN". -->

## How it was tested
- [ ] `ruff check . && ruff format --check .`
- [ ] `pytest -m "not gpu and not carla"` (CPU)
- [ ] Hardware validation (if the issue requires it) — machine: <!-- a100 / rtx4090 / local / cross-machine -->, command run, and result summary below

## Results / evidence
<!-- Metrics, logs, plots, storage measurements. Real numbers only — never estimated or fabricated. -->

## Checklist
- [ ] No credentials, hostnames, usernames, private paths, or personal machine info added
- [ ] No datasets, model weights, checkpoints, or videos committed
- [ ] New configs are machine-independent (paths via `configs/hardware/*.local.yaml` / env vars)
- [ ] Importing `drivevla` still does not import torch/transformers/carla
- [ ] Docs updated if interfaces, schemas, or workflows changed
