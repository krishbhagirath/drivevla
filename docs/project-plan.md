# Project plan

Snapshot of the initial plan (2026-11-28). The GitHub issues are the source of truth.

## v1 success criteria

- [ ] Conventional baseline drives in CARLA (#11, #13)
- [ ] VLA takes RGB + a natural-language instruction and predicts numeric trajectories (#14, #15, #16)
- [ ] A separate controller executes those trajectories with no human input (#12, #18)
- [ ] Evaluated across several routes and conditions (#22)
- [ ] Language grounding tested (#21)
- [ ] Baseline vs VLA compared with numbers (#22)
- [ ] Real-world data used in at least one controlled experiment (#19, #20)
- [ ] Training and simulation are reproducible (#24)
- [ ] Storage limits respected (#3, #5, #8)
- [ ] Docs and demo videos (#23, #24)

## Critical path

Longest chain of dependencies (small=1, medium=2, large=3):

#2 -> #4 -> #7 -> #9 -> #11 -> #15 -> #16 -> #18 -> #22 -> #24

## What can run in parallel

Issues in the same wave don't depend on each other.

- Wave 1: #1 Initialize repository and project structure (any), #2 Dev environment, CI and config utilities (any)
- Wave 2: #3 Verify A100 server environment and disk budget (a100), #4 Verify RTX 4090 machine and install CARLA (rtx4090), #5 Cross-machine transfer workflow for shards and checkpoints (any, cross-machine), #6 Dataset schema, ego-frame labels and episode splits (any)
- Wave 3: #7 CARLA expert agent, synchronized recording and instruction generation (rtx4090), #8 Sharding, bounded cache/streaming and dataset validation (any), #12 Closed-loop foundation: controller, policy interface, CARLA runner, monitors (any, rtx4090)
- Wave 4: #9 Collect and archive the first CARLA expert dataset (rtx4090, local-storage), #10 Training pipeline: loaders, losses, metrics, trainer and smoke tests (any, a100), #19 Real-world dataset: pick one, build the adapter, validate it (any, local-storage), #23 Visualization: overlays, episode playback, plots and demo videos (any, rtx4090)
- Wave 5: #11 CNN behaviour-cloning baseline: build, train, evaluate offline (a100), #14 Pick a VLM, build feature extraction and cache features (a100)
- Wave 6: #13 Deploy the baseline in CARLA and set up the benchmark routes (rtx4090, cross-machine), #15 Frozen-backbone VLA: fusion, trajectory head, train and compare (a100)
- Wave 7: #16 LoRA fine-tuned VLA (a100), #17 Temporal VLA (history frames) (a100), #21 Language grounding and instruction ablations (cross-machine)
- Wave 8: #18 Deploy the VLA in CARLA and profile latency (rtx4090, cross-machine), #20 Real-world pretraining vs CARLA-only training (a100, cross-machine)
- Wave 9: #22 Main benchmark, generalization tests and failure analysis (cross-machine)
- Wave 10: #24 Docs, reproducibility check and v1.0 release (any, cross-machine)

## All issues

| # | Issue | Runs on | Size | Depends on |
|---|---|---|---|---|
| #1 | Initialize repository and project structure | any | small | - |
| #2 | Dev environment, CI and config utilities | any | medium | - |
| #3 | Verify A100 server environment and disk budget | a100 | medium | #2 |
| #4 | Verify RTX 4090 machine and install CARLA | rtx4090 | medium | #2 |
| #5 | Cross-machine transfer workflow for shards and checkpoints | any, cross-machine | medium | #2 |
| #6 | Dataset schema, ego-frame labels and episode splits | any | medium | #2 |
| #7 | CARLA expert agent, synchronized recording and instruction generation | rtx4090 | large | #4, #6 |
| #8 | Sharding, bounded cache/streaming and dataset validation | any | large | #5, #6 |
| #9 | Collect and archive the first CARLA expert dataset | rtx4090, local-storage | large | #7, #8 |
| #10 | Training pipeline: loaders, losses, metrics, trainer and smoke tests | any, a100 | large | #3, #6, #8 |
| #11 | CNN behaviour-cloning baseline: build, train, evaluate offline | a100 | large | #9, #10 |
| #12 | Closed-loop foundation: controller, policy interface, CARLA runner, monitors | any, rtx4090 | large | #4, #6 |
| #13 | Deploy the baseline in CARLA and set up the benchmark routes | rtx4090, cross-machine | medium | #5, #11, #12 |
| #14 | Pick a VLM, build feature extraction and cache features | a100 | large | #3, #9, #10 |
| #15 | Frozen-backbone VLA: fusion, trajectory head, train and compare | a100 | large | #11, #14 |
| #16 | LoRA fine-tuned VLA | a100 | large | #15 |
| #17 | Temporal VLA (history frames) | a100 | medium | #15 |
| #18 | Deploy the VLA in CARLA and profile latency | rtx4090, cross-machine | medium | #13, #16 |
| #19 | Real-world dataset: pick one, build the adapter, validate it | any, local-storage | large | #6, #8 |
| #20 | Real-world pretraining vs CARLA-only training | a100, cross-machine | large | #16, #19 |
| #21 | Language grounding and instruction ablations | cross-machine | medium | #15, #13 |
| #22 | Main benchmark, generalization tests and failure analysis | cross-machine | large | #18, #21 |
| #23 | Visualization: overlays, episode playback, plots and demo videos | any, rtx4090 | medium | #6, #12 |
| #24 | Docs, reproducibility check and v1.0 release | any, cross-machine | medium | #22, #23 |
| #25 | Future roadmap (stretch goals, not in v1) | any | large | #22 |
