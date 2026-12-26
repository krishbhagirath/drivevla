# Contributing to DriveVLA

## Picking up work

1. Pick an open issue whose dependencies (listed in its body) are closed. Issues labelled `blocked` are waiting on something external (hardware access, a decision, a credential).
2. Comment on the issue to claim it, then branch: `git checkout -b <issue-number>-<short-slug>` (e.g. `26-pure-pursuit-controller`).
3. Open a PR into `main` with `Closes #NN`. CI must pass. Small PRs beat big ones.

`main` is protected by convention: no direct pushes of substantive changes.

## Implementation vs execution

Labels say where an issue gets done:

| Label | Meaning |
|---|---|
| `code` | Write and test it on any laptop. No GPU, server access or CARLA needed. |
| `a100` | Runs on the A100 server. |
| `4090` | Runs on the RTX 4090 with CARLA. |
| `stretch-goal` | Only if there's time. |
| `blocked` | Waiting on something outside the repo. |

An issue with both `a100` and `4090` needs both machines. Where hardware is needed, the code and the run are separate issues.

If you can write the code but not run it, open the PR with CPU tests and leave a precise "how to validate on <machine>" section. Someone with access runs it and posts the output.

## Standards

- Python ≥ 3.10, type hints on public functions, docstrings on public classes.
- `ruff check .` and `ruff format .` before pushing.
- Tests: `pytest`. Mark tests needing hardware with `@pytest.mark.gpu` or `@pytest.mark.carla` (skipped in CI).
- Config in YAML under `configs/`; **no hardcoded machine paths**. Machine paths come from `configs/hardware/<machine>.local.yaml` (gitignored) or env vars.
- `import drivevla` must not import torch, transformers, peft, or carla (enforced by `tests/test_package.py`).

## Never commit

- Credentials, tokens, SSH keys, hostnames, usernames, private IPs, or personal machine details.
- Datasets, images, videos, model weights, checkpoints, or LoRA adapters (use the transfer workflow, issue #5).
- Files > 1 MB (enforced by `tests/test_repo_hygiene.py`).

## Results

Report real measured numbers only, with the commit SHA, config, seed and machine. A run that failed or a negative result is still a result: record it in `docs/experiments.md`.

## Remote-machine commands

When an issue asks someone to run something on a remote machine, give **single-line** commands (chain with `&&`), use absolute paths, and run long jobs inside `tmux`. Multi-line pastes into tmux are unreliable.
