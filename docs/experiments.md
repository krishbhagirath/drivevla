# Experiments

**No experiments have been run yet.** This file is the log of record. Every entry must contain real measured values.

## Protocol (applies to every comparison)

- Same dataset version (manifest hash), same splits, same evaluation routes and seeds.
- Offline: ADE, FDE (metres), target-speed MAE, trajectory jerk, latency (ms, p50/p95), peak GPU memory.
- Closed-loop (CARLA): route completion %, success rate, collisions/km, red-light violations/km, lane departures/km, off-road events, comfort (jerk, lateral accel), intervention count, policy latency.
- Language grounding: same frame × {left, right, straight} → trajectory divergence; instruction masking; shuffled instructions; held-out paraphrases; opposite-instruction pairs scored only if both succeed; held-out direction + style combinations; impossible requests.
- ≥ 3 training seeds for headline numbers; report mean ± std. Closed-loop: ≥ 3 eval seeds per route.

## Planned ablations

| ID | Config | Issue |
|---|---|---|
| A1 | CNN behaviour-cloning baseline | #11, #13 |
| A2 | Frozen VLM + learned head | #15 |
| A3 | LoRA-fine-tuned VLA | #16 |
| A4 | VLA + temporal context | #17 |
| A5 | VLA with language masked/removed | #21 |
| A6 | CARLA-only vs real-world pretrain → CARLA adapt | #20 (if time) |
| A7 | Best model + DAgger rounds, vs the same amount of extra expert data | #44, #45 |

## Log

<!-- Template:
### YYYY-MM-DD — <short title> (#issue)
- Commit / config / seed / machine:
- Data manifest hash:
- Result:
- Notes / conclusion:
-->
