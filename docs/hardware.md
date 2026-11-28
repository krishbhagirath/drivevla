# Hardware, storage and cross-machine workflow

No hostnames, usernames, IPs or credentials belong in this file or anywhere in the repo. Machine-specific values go in `configs/hardware/<machine>.local.yaml` (gitignored).

## Machines

### A — Local development + permanent archive
- Windows laptop, integrated graphics, ~140 GB free. **Project budget ≤ ~100 GB.**
- Jobs: development, CPU tests, dataset archive, sharding/packaging, checkpoint archive, visualization, remote access.
- Not for: model training, CARLA.

### B — Shared A100 training server
| Item | Value | Verified? |
|---|---|---|
| GPUs | 4 × A100 SXM4 80 GB (use **1** by default) | reported by owner |
| CPU / RAM | 64-core EPYC, ~503 GiB | reported |
| OS | Ubuntu 20.04 | reported |
| Driver / CUDA | driver 535 (CUDA 12.2 runtime ceiling); CUDA 12.9 toolkit installed | reported; **PyTorch execution unverified (#4)** |
| Disk | shared drive ~112 GB free, ~94% used; no access to other volumes | reported |
| Privileges | no admin; must not modify existing conda envs or drivers | — |

**Disk budget: ≤ 10–15 GB peak additional.** Planned breakdown, *estimates to be replaced with measurements in #4*:

| Item | Estimate | Notes |
|---|---|---|
| New conda env (python + CUDA torch + transformers/peft) | ~5–8 GB | CUDA wheels bundle large nvidia-* libs; `PIP_NO_CACHE_DIR=1`, `conda clean -a` |
| VLM weights (0.5–2B, bf16) | ~1–5 GB | one model at a time; HF cache inside work dir |
| Training shard window | ≤ 4–6 GB | bounded LRU cache (#15) |
| Checkpoints (adapters + heads, keep last 2) | < 1 GB | never full-backbone copies |
| Cached frozen-VLM features | ~0.1–2 GB | depends on pooling dim (#63) |

Driver note: driver 535 supports CUDA 12.x runtimes via minor-version compatibility, so PyTorch `cu121` wheels are the first thing to try; `cu124`+ may also work but must be tested. BF16 is supported in hardware on A100 — confirm in software in #4.

### C — RTX 4090 simulation machine
- RTX 4090, 24 GB. **OS, CPU, RAM, free disk, remote access and graphics API: unverified — #5.**
- Jobs: CARLA, expert data collection, closed-loop eval, latency benchmarking, videos.
- CARLA package size is roughly 10–25 GB depending on version/maps (*verify in #6*). CARLA uses Vulkan on Linux and DirectX on Windows; headless runs use `-RenderOffScreen`.

## Cross-machine workflow

No persistent link between B and C. Everything is designed to work with offline, resumable file transfers.

```
           GitHub (code + configs + manifests' schemas only)
          ▲            ▲              ▲
          │ push/pull  │              │
   ┌──────┴───┐   ┌────┴─────┐   ┌────┴──────┐
   │ Local A  │   │ A100 (B) │   │ 4090 (C)  │
   │ archive  │◄──┤ train    │   │ CARLA     │
   │ + mfst   │──►│ window   │   │ collect   │
   └──────────┘   └──────────┘   └───────────┘
     shards ◄──────────────────────── (C→A) raw episodes / shards
     shards ───────► (A→B) training window
     ckpts  ◄─────── (B→A) adapters + heads
     ckpts  ────────────────────────► (A→C) deploy for closed loop
```

- Units of transfer: **dataset shards** (`.tar`, 0.5–2 GB) and **checkpoint bundles** (`.tar` with adapter + head + config + metrics), each listed in a manifest with SHA-256.
- Tools: `rsync --partial --append-verify` (Linux↔Linux), `scp` fallback; on Windows, `scp` or WinSCP. Always verify checksums after transfer (`scripts/data/verify_manifest.py`, #7).
- Archive of record: machine A (or C if #5 shows more space). B never holds the only copy.
- Deletion policy: a shard/checkpoint may be deleted from B or C only after the manifest shows a verified copy in the archive.

## Remote command conventions

- Humans run all ssh/scp. Instructions to them are **single-line** commands (`&&`-chained), absolute paths, long jobs inside `tmux`.
- Always set `CUDA_VISIBLE_DEVICES` explicitly on B (shared GPUs).
