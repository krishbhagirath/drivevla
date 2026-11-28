# Environments

Three isolated environments so nobody installs what they don't need.

| File | Machine | Contents | Notes |
|---|---|---|---|
| `local-cpu.yml` | any laptop / CI | core + dev + data + CPU torch | Model/dataset dev and unit tests. No CARLA. |
| `a100-train.yml` | A100 server | core + train + vlm (CUDA torch) | NEW env — never modify existing shared envs. Size must be measured (#4). |
| `rtx4090-sim.yml` | RTX 4090 | core + data + train (CUDA torch) + CARLA client | Python version must match the CARLA client wheel (#6). |

Versions are unpinned placeholders until #2 (local) / #4 (A100) / #6 (CARLA) verify them.
After verification, pin exact versions here and record the measured install size in `docs/hardware.md`.

Disk-saving defaults for the A100 (shared drive):
- `PIP_NO_CACHE_DIR=1` and `conda clean -a -y` after install.
- `HF_HOME` pointed inside the budgeted work directory.
- Create the env with `--prefix` inside the work directory if the default env location is on the full drive.
