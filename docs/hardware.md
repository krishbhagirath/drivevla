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
| Driver / CUDA | driver 535 (CUDA 12.2 runtime ceiling); CUDA 12.9 toolkit installed | reported; **PyTorch execution unverified (#3)** |
| Disk | shared drive ~112 GB free, ~94% used; no access to other volumes | reported |
| Privileges | no admin; must not modify existing conda envs or drivers | — |

**Disk budget: ≤ 10–15 GB peak additional.** Planned breakdown, *estimates to be replaced with measurements in #3*:

| Item | Estimate | Notes |
|---|---|---|
| New conda env (python + CUDA torch + transformers/peft) | ~5–8 GB | CUDA wheels bundle large nvidia-* libs; `PIP_NO_CACHE_DIR=1`, `conda clean -a` |
| VLM weights (0.5–2B, bf16) | ~1–5 GB | one model at a time; HF cache inside work dir |
| Training shard window | ≤ 4–6 GB | bounded LRU cache (#8) |
| Checkpoints (adapters + heads, keep last 2) | < 1 GB | never full-backbone copies |
| Cached frozen-VLM features | ~0.1–2 GB | depends on pooling dim (#14) |

Driver note: driver 535 supports CUDA 12.x runtimes via minor-version compatibility, so PyTorch `cu121` wheels are the first thing to try; `cu124`+ may also work but must be tested. BF16 is supported in hardware on A100 — confirm in software in #3.

### C — RTX 4090 simulation machine
- RTX 4090, 24 GB. **OS, CPU, RAM, free disk, remote access and graphics API: unverified — #4.**
- Jobs: CARLA, expert data collection, closed-loop eval, latency benchmarking, videos.
- CARLA package size is roughly 10–25 GB depending on version/maps (*verify in #4*). CARLA uses Vulkan on Linux and DirectX on Windows; headless runs use `-RenderOffScreen`.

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
- Tools: `rsync --partial --append-verify` (Linux↔Linux), `scp` fallback; on Windows, `scp` or WinSCP. Always verify checksums after transfer (`scripts/data/verify_manifest.py`, #5).
- Archive of record: machine A (or C if #4 shows more space). B never holds the only copy.
- Deletion policy: a shard/checkpoint may be deleted from B or C only after the manifest shows a verified copy in the archive.

## Transfer workflow

**Draft: the commands below have not been run between the real machines yet. #26 does that.**

Each folder of files that moves has a `manifest.json` next to it with the size and SHA-256 of every file. The rule is: pack, copy, verify at the destination, and only then delete at the source.

Replace `<sim>`, `<a100>` and `<archive>` with your own SSH host aliases, and the `/ABS/...` paths with real ones. Don't commit either.

**1. Pack on the source machine.** `--hardware-config` is where the disk budget comes from. The write is refused if it would go over.

`python scripts/data/pack.py episodes/<id> --root /ABS/work --out /ABS/work/out/<name>.tar --manifest /ABS/work/out/manifest.json --hardware-config configs/hardware/rtx4090.local.yaml --storage-root /ABS/work`

**2. Copy.** Re-running the same command resumes an interrupted transfer.

| Direction | Run on | Command |
|---|---|---|
| 4090 → archive | archive, Windows | `sftp -a -r <sim>:/ABS/work/out/ D:/ABS/incoming/` |
| 4090 → archive | archive, Linux or WSL | `rsync -av --partial --append-verify <sim>:/ABS/work/out/ /ABS/incoming/` |
| archive → A100 | archive, Linux or WSL | `rsync -av --partial --append-verify /ABS/archive/shards/<name>.tar <a100>:/ABS/work/shards/` |
| archive → A100 | archive, Windows | `scp D:/ABS/archive/shards/<name>.tar <a100>:/ABS/work/shards/` (does not resume) |
| A100 → archive | archive, Windows | `sftp -a <a100>:/ABS/work/out/<run>.tar D:/ABS/incoming/` |
| archive → 4090 | archive, Linux or WSL | `rsync -av --partial --append-verify /ABS/archive/checkpoints/<run>.tar <sim>:/ABS/work/checkpoints/` |

If verification says a file is corrupt, delete that copy and transfer it again. `--append-verify` skips files that already have the right size, so it will not repair one.

**3. Verify at the destination.** Exits 1 on any missing or corrupt file.

`python scripts/data/verify_manifest.py --manifest /ABS/dest/manifest.json --root /ABS/dest`

On the archive, also record the verified copies. `--merge` adds a new batch to the archive's own manifest and checks only that batch. File names have to be unique across batches:

`python scripts/data/verify_manifest.py --manifest /ABS/archive/manifest.json --merge /ABS/archive/incoming-manifest.json --root /ABS/archive --record laptop --archive`

**4. Clean up the source.** Copy the archive's manifest back, then do a dry run. Add `--delete` when the list looks right:

`python scripts/data/safe_cleanup.py <name>.tar --manifest /ABS/work/out/manifest.json --root /ABS/work/out --archive-manifest /ABS/work/archive-manifest.json`

It refuses if the archive has no verified copy, if the local file differs from the archived one, or if the folder is itself an archive.

### Checkpoint bundles

`drivevla.utils.bundle.pack_checkpoint` writes one tar per run and `unpack_checkpoint` reads it back:

| Member | Content |
|---|---|
| `bundle.json` | bundle version, git SHA, weight file names |
| `config.yaml` | fully resolved config, including the backbone id |
| `metrics.json` | offline metrics at export time |
| `weights/head.*` | trajectory head and fusion weights (required) |
| `weights/adapter.*` | LoRA adapter, if there is one |

Backbone weights are never included.

## Remote command conventions

- Humans run all ssh/scp. Instructions to them are **single-line** commands (`&&`-chained), absolute paths, long jobs inside `tmux`.
- Always set `CUDA_VISIBLE_DEVICES` explicitly on B (shared GPUs).
