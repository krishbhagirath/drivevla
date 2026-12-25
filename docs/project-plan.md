# Project plan

Snapshot of the plan (2026-12-24). The GitHub issues are the source of truth.

## How the work is split

Every piece of work is either a **code** issue or a **run** issue.

- **Code issues** (`type:implementation`, `hardware:any`) can be done on any laptop. They're tested on CPU in CI and need no server access, GPU or CARLA.
- **Run issues** (`type:execution`, titles start with `Run:`) need a specific machine. Whoever has access runs the code from the linked code issue and posts the results.

So the code side never waits on hardware access, and the people with machine access mostly run things and report back.

## v1 success criteria

- [ ] Conventional baseline drives in CARLA (#13)
- [ ] VLA takes RGB + a natural-language instruction and predicts numeric trajectories (#15, #16, #18)
- [ ] A separate controller executes those trajectories with no human input (#12, #30)
- [ ] Evaluated across several routes and conditions (#22)
- [ ] The car follows direction, speed, stop/start, lane change and distance instructions, tested with opposite pairs (#21, #36)
- [ ] Baseline vs VLA compared with numbers (#22)
- [ ] DAgger tested on the best model (#44, #45)
- [ ] Training and simulation are reproducible (#24, #38)
- [ ] Storage limits respected (#3, #5, #8)
- [ ] Docs, demo videos and the live typing demo (#23, #24, #37)

## Critical path

Longest chain of dependencies (small=1, medium=2, large=3):

#2 -> #5 -> #8 -> #43 -> #7 -> #27 -> #9 -> #29 -> #32 -> #33 -> #18 -> #36 -> #22 -> #24 -> #38

## What can run in parallel

Issues in the same wave don't depend on each other.

- Wave 1: #1 Initialize repository and project structure (any), #2 Dev environment, CI and config utilities (any)
- Wave 2: #3 Verify A100 server environment and disk budget (a100), #4 Verify RTX 4090 machine and install CARLA (rtx4090), #5 Transfer workflow for shards and checkpoints (code) (any), #6 Dataset schema, ego-frame labels and episode splits (any)
- Wave 3: #8 Sharding, bounded cache/streaming and dataset validation (any), #12 Closed-loop code: controller, policy interface, CARLA runner, monitors (code) (any), #26 Run: verify transfers between the real machines (cross-machine)
- Wave 4: #10 Training pipeline: loaders, losses, metrics and trainer (code) (any), #19 Real-world dataset: research and adapter (code) (any), #23 Visualization: overlays, episode playback and plots (code) (any), #43 Add driving style to the dataset format (code) (any)
- Wave 5: #7 CARLA expert agent, recorder and instruction generation (code) (any), #11 CNN behaviour-cloning baseline model and offline eval script (code) (any), #14 VLM backbone wrapper, benchmark and feature extraction scripts (code) (any), #28 Run: training smoke test on the A100 (a100)
- Wave 6: #15 Frozen-backbone VLA: fusion, trajectory head, VLAPolicy (code) (any), #27 Run: validate the expert and recorder on the 4090 (rtx4090), #44 DAgger: learn from the model's own mistakes (code) (any)
- Wave 7: #9 Collect and archive the first CARLA expert dataset (local-storage, rtx4090), #16 LoRA fine-tuning support (code) (any), #17 Temporal VLA with history frames (code) (any), #21 Language grounding probes and ablation configs (code) (any), #30 Run: validate the closed-loop runner and controller in CARLA (rtx4090)
- Wave 8: #29 Run: train and evaluate the CNN baseline on the A100 (a100), #31 Run: benchmark VLM candidates, pick one, extract features (a100)
- Wave 9: #13 Deploy the baseline in CARLA and set up the benchmark routes (cross-machine, rtx4090), #32 Run: train the frozen VLA on the A100 and compare to the baseline (a100)
- Wave 10: #33 Run: LoRA fine-tune the VLA on the A100 (a100), #34 Run: train the temporal VLA and compare history lengths (a100)
- Wave 11: #18 Deploy the VLA in CARLA and profile latency (cross-machine, rtx4090)
- Wave 12: #36 Run: language grounding experiments (cross-machine), #37 Run: record demo videos (rtx4090), #45 Run: DAgger rounds on the 4090 and A100 (a100, cross-machine, rtx4090)
- Wave 13: #22 Main benchmark, generalization tests and failure analysis (cross-machine)
- Wave 14: #24 Final docs, reproduction guide and v1.0 release (code/docs) (any)
- Wave 15: #38 Run: reproduce the full pipeline from the docs (cross-machine)

## All issues

| # | Type | Issue | Runs on | Size | Depends on |
|---|---|---|---|---|---|
| #1 | code | Initialize repository and project structure | any | small | - |
| #2 | code | Dev environment, CI and config utilities | any | medium | - |
| #3 | run | Verify A100 server environment and disk budget | a100 | medium | #2 |
| #4 | run | Verify RTX 4090 machine and install CARLA | rtx4090 | medium | #2 |
| #5 | code | Transfer workflow for shards and checkpoints (code) | any | medium | #2 |
| #6 | code | Dataset schema, ego-frame labels and episode splits | any | medium | #2 |
| #7 | code | CARLA expert agent, recorder and instruction generation (code) | any | large | #6, #43 |
| #8 | code | Sharding, bounded cache/streaming and dataset validation | any | large | #5, #6 |
| #9 | run | Collect and archive the first CARLA expert dataset | local-storage, rtx4090 | large | #8, #26, #27 |
| #10 | code | Training pipeline: loaders, losses, metrics and trainer (code) | any | large | #6, #8 |
| #11 | code | CNN behaviour-cloning baseline model and offline eval script (code) | any | medium | #10 |
| #12 | code | Closed-loop code: controller, policy interface, CARLA runner, monitors (code) | any | large | #6 |
| #13 | run | Deploy the baseline in CARLA and set up the benchmark routes | cross-machine, rtx4090 | medium | #26, #29, #30 |
| #14 | code | VLM backbone wrapper, benchmark and feature extraction scripts (code) | any | medium | #10 |
| #15 | code | Frozen-backbone VLA: fusion, trajectory head, VLAPolicy (code) | any | medium | #11, #14 |
| #16 | code | LoRA fine-tuning support (code) | any | medium | #15 |
| #17 | code | Temporal VLA with history frames (code) | any | small | #15 |
| #18 | run | Deploy the VLA in CARLA and profile latency | cross-machine, rtx4090 | medium | #13, #33, #34 |
| #19 | code | Real-world dataset: research and adapter (code) | any | large | #6, #8 |
| #20 | later | Real-world pretraining vs CARLA-only training | a100, cross-machine | large | #18, #33, #35 |
| #21 | code | Language grounding probes and ablation configs (code) | any | medium | #15 |
| #22 | run | Main benchmark, generalization tests and failure analysis | cross-machine | large | #18, #36 |
| #23 | code | Visualization: overlays, episode playback and plots (code) | any | medium | #6, #12 |
| #24 | code | Final docs, reproduction guide and v1.0 release (code/docs) | any | medium | #22, #23 |
| #25 | later | Future roadmap (stretch goals, not in v1) | any | large | #22 |
| #26 | run | Run: verify transfers between the real machines | cross-machine | small | #3, #4, #5 |
| #27 | run | Run: validate the expert and recorder on the 4090 | rtx4090 | small | #4, #7 |
| #28 | run | Run: training smoke test on the A100 | a100 | small | #3, #10 |
| #29 | run | Run: train and evaluate the CNN baseline on the A100 | a100 | medium | #9, #11, #28 |
| #30 | run | Run: validate the closed-loop runner and controller in CARLA | rtx4090 | medium | #12, #27 |
| #31 | run | Run: benchmark VLM candidates, pick one, extract features | a100 | medium | #3, #9, #14 |
| #32 | run | Run: train the frozen VLA on the A100 and compare to the baseline | a100 | small | #15, #29, #31 |
| #33 | run | Run: LoRA fine-tune the VLA on the A100 | a100 | medium | #16, #32 |
| #34 | run | Run: train the temporal VLA and compare history lengths | a100 | small | #17, #32 |
| #35 | later | Run: download, convert and validate the real-world subset | local-storage | small | #19 |
| #36 | run | Run: language grounding experiments | cross-machine | medium | #18, #21, #32 |
| #37 | run | Run: record demo videos | rtx4090 | small | #18, #23 |
| #38 | run | Run: reproduce the full pipeline from the docs | cross-machine | small | #24 |
| #43 | code | Add driving style to the dataset format (code) | any | small | #6, #8 |
| #44 | code | DAgger: learn from the model's own mistakes (code) | any | medium | #7, #10, #12 |
| #45 | run | Run: DAgger rounds on the 4090 and A100 | a100, cross-machine, rtx4090 | medium | #18, #44 |
