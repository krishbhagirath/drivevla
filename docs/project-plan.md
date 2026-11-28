# Project plan

Generated from the issue definitions used to bootstrap the tracker. **GitHub issues are the source of truth**; this file is a snapshot of the initial plan (2026-11-28).

## Initial-release success criteria

- [ ] A trained conventional baseline navigates CARLA (#31, #32)
- [ ] A trained VLA interprets RGB + natural-language instructions (#37–#43)
- [ ] The VLA predicts numeric trajectories executed by a separate controller (#26, #36, #43)
- [ ] Evaluated across multiple routes and conditions (#51, #52)
- [ ] Language grounding experimentally demonstrated or refuted (#50)
- [ ] Baseline vs VLA quantitatively compared (#51)
- [ ] Real-world data used in ≥ 1 controlled experiment (#48, #49, #53)
- [ ] Reproducible training + simulation workflows (#60, #64)
- [ ] Storage limits respected (#4, #7, #15)
- [ ] Clear docs and demo videos (#58, #59, #61)

## Critical path

Longest dependency chain, weighting small=1, medium=2, large=3:

#1 → #2 → #7 → #14 → #15 → #19 → #22 → #23 → #24 → #25 → #38 → #40 → #43 → #51 → #52 → #54 → #59 → #61

| # | Issue | Runs on | Size |
|---|---|---|---|
| #1 | Initialize repository and project structure | any | small |
| #2 | Configure development environment and dependency management | any | medium |
| #7 | Implement cross-machine dataset and checkpoint transfer workflow | any | medium |
| #14 | Implement compressed dataset sharding | any | medium |
| #15 | Implement bounded dataset caching and streaming | any | large |
| #19 | Implement PyTorch driving dataset and data loaders | any | medium |
| #22 | Implement reusable training and checkpointing framework | any | large |
| #23 | Run end-to-end training smoke tests | a100 | small |
| #24 | Train conventional behavior cloning baseline on the A100 | a100, cross-machine | medium |
| #25 | Evaluate baseline trajectory prediction performance | a100 | small |
| #38 | Train frozen-backbone VLA on the A100 | a100 | medium |
| #40 | Fine-tune VLA on the A100 | a100 | large |
| #43 | Deploy trained VLA in CARLA | rtx4090, cross-machine | medium |
| #51 | Benchmark conventional baseline against VLA | cross-machine | medium |
| #52 | Evaluate unseen roads and environmental conditions | rtx4090 | small |
| #54 | Conduct failure analysis and document model limitations | any | medium |
| #59 | Write architecture and experiment documentation | any | medium |
| #61 | Finalize README, model documentation, and project release | any | small |

## Parallel waves

Issues in the same wave have no dependencies on each other and can be worked in parallel (once the previous waves they depend on are done). Wave = longest dependency depth.

**Wave 1:** #1 Initialize repository and project structure *(any)*, #8 Research and select suitable real-world driving datasets *(any)*

**Wave 2:** #2 Configure development environment and dependency management *(any)*, #3 Set up CI, linting, formatting, and unit testing *(any)*

**Wave 3:** #4 Verify A100 server environment and storage constraints *(a100)*, #5 Verify RTX 4090 machine hardware and graphics compatibility *(rtx4090)*, #7 Implement cross-machine dataset and checkpoint transfer workflow *(any)*, #9 Define the unified driving dataset schema *(any)*

**Wave 4:** #6 Install and validate CARLA on the RTX 4090 *(rtx4090)*, #10 Implement trajectory coordinate transformations and label generation *(any)*, #13 Implement route-conditioned language instruction generation *(any)*, #14 Implement compressed dataset sharding *(any)*, #18 Create reproducible episode-level training, validation, and test splits *(any)*, #21 Implement trajectory prediction losses and evaluation metrics *(any)*, #27 Implement common driving policy inference interface *(any)*, #33 Research and select a lightweight pretrained VLM *(a100)*, #35 Implement vehicle telemetry fusion *(any)*, #62 Verify cross-machine dataset and checkpoint transfer end-to-end *(cross-machine)*

**Wave 5:** #11 Implement CARLA expert route-following agent *(rtx4090)*, #12 Implement synchronized RGB camera and telemetry recording *(rtx4090)*, #15 Implement bounded dataset caching and streaming *(any)*, #16 Implement dataset validation, statistics, and visualization *(any)*, #26 Implement low-level waypoint tracking controller *(any)*, #34 Implement multimodal VLM feature extraction *(any)*, #36 Implement numerical trajectory action prediction head *(any)*, #45 Implement selected real-world dataset adapter *(any)*, #55 Implement driving visualization and trajectory overlays *(any)*, #60 Create reproducible installation and execution instructions *(any)*

**Wave 6:** #17 Collect and archive initial CARLA expert demonstrations *(rtx4090, local-storage)*, #19 Implement PyTorch driving dataset and data loaders *(any)*, #28 Implement CARLA closed-loop policy execution *(rtx4090)*, #37 Integrate frozen-backbone VLA architecture *(any)*, #46 Validate real-world trajectory and instruction annotations *(local-storage)*, #47 Implement storage-efficient real-world dataset loading *(any)*

**Wave 7:** #20 Implement conventional CNN-based driving policy *(any)*, #22 Implement reusable training and checkpointing framework *(any)*, #29 Implement collision, traffic violation, and route monitoring *(rtx4090)*, #41 Implement temporal observation fusion *(any)*, #56 Implement recorded episode playback *(any)*, #63 Precompute and cache frozen-VLM features on the A100 *(a100)*

**Wave 8:** #23 Run end-to-end training smoke tests *(a100)*, #30 Validate controller using expert trajectories *(rtx4090)*, #39 Implement LoRA fine-tuning *(any)*

**Wave 9:** #24 Train conventional behavior cloning baseline on the A100 *(a100, cross-machine)*

**Wave 10:** #25 Evaluate baseline trajectory prediction performance *(a100)*, #31 Deploy conventional driving baseline in CARLA *(rtx4090, cross-machine)*

**Wave 11:** #32 Record initial closed-loop baseline results *(rtx4090)*, #38 Train frozen-backbone VLA on the A100 *(a100)*

**Wave 12:** #40 Fine-tune VLA on the A100 *(a100)*, #42 Train temporal VLA and compare offline performance *(a100)*, #50 Implement language-grounding and instruction ablation experiments *(cross-machine)*

**Wave 13:** #43 Deploy trained VLA in CARLA *(rtx4090, cross-machine)*, #48 Pretrain model using real-world driving data *(a100)*

**Wave 14:** #44 Profile inference latency and GPU memory usage *(rtx4090)*, #49 Adapt real-world pretrained model to CARLA *(a100)*, #51 Benchmark conventional baseline against VLA *(cross-machine)*, #58 Record autonomous driving demonstration videos *(rtx4090)*, #64 End-to-end training-to-simulation reproducibility check *(cross-machine)*

**Wave 15:** #52 Evaluate unseen roads and environmental conditions *(rtx4090)*, #53 Compare real-world pretraining against CARLA-only training *(cross-machine)*, #57 Generate comparative benchmark plots *(any)*

**Wave 16:** #54 Conduct failure analysis and document model limitations *(any)*

**Wave 17:** #59 Write architecture and experiment documentation *(any)*

**Wave 18:** #61 Finalize README, model documentation, and project release *(any)*

## All issues

| # | Milestone | Issue | Runs on | Size | Depends on |
|---|---|---|---|---|---|
| #1 | M1 | Initialize repository and project structure | any | small | — |
| #2 | M1 | Configure development environment and dependency management | any | medium | #1 |
| #3 | M1 | Set up CI, linting, formatting, and unit testing | any | small | #1 |
| #4 | M1 | Verify A100 server environment and storage constraints | a100 | medium | #2 |
| #5 | M1 | Verify RTX 4090 machine hardware and graphics compatibility | rtx4090 | small | #2 |
| #6 | M1 | Install and validate CARLA on the RTX 4090 | rtx4090 | medium | #5 |
| #7 | M1 | Implement cross-machine dataset and checkpoint transfer workflow | any | medium | #2 |
| #8 | M2 | Research and select suitable real-world driving datasets | any | medium | — |
| #9 | M2 | Define the unified driving dataset schema | any | small | #2 |
| #10 | M2 | Implement trajectory coordinate transformations and label generation | any | medium | #9 |
| #11 | M2 | Implement CARLA expert route-following agent | rtx4090 | medium | #6 |
| #12 | M2 | Implement synchronized RGB camera and telemetry recording | rtx4090 | medium | #6, #9, #10 |
| #13 | M2 | Implement route-conditioned language instruction generation | any | small | #9 |
| #14 | M2 | Implement compressed dataset sharding | any | medium | #7, #9 |
| #15 | M2 | Implement bounded dataset caching and streaming | any | large | #14 |
| #16 | M2 | Implement dataset validation, statistics, and visualization | any | medium | #9, #10, #14 |
| #17 | M2 | Collect and archive initial CARLA expert demonstrations | rtx4090, local-storage | large | #11, #12, #13, #14, #16 |
| #18 | M2 | Create reproducible episode-level training, validation, and test splits | any | small | #9 |
| #19 | M3 | Implement PyTorch driving dataset and data loaders | any | medium | #9, #15, #18 |
| #20 | M3 | Implement conventional CNN-based driving policy | any | medium | #9, #19 |
| #21 | M3 | Implement trajectory prediction losses and evaluation metrics | any | small | #9 |
| #22 | M3 | Implement reusable training and checkpointing framework | any | large | #19, #21 |
| #23 | M3 | Run end-to-end training smoke tests | a100 | small | #4, #20, #22 |
| #24 | M3 | Train conventional behavior cloning baseline on the A100 | a100, cross-machine | medium | #17, #23 |
| #25 | M3 | Evaluate baseline trajectory prediction performance | a100 | small | #21, #24 |
| #26 | M4 | Implement low-level waypoint tracking controller | any | medium | #10 |
| #27 | M4 | Implement common driving policy inference interface | any | small | #9 |
| #28 | M4 | Implement CARLA closed-loop policy execution | rtx4090 | large | #6, #26, #27 |
| #29 | M4 | Implement collision, traffic violation, and route monitoring | rtx4090 | medium | #28 |
| #30 | M4 | Validate controller using expert trajectories | rtx4090 | small | #28, #29, #11 |
| #31 | M4 | Deploy conventional driving baseline in CARLA | rtx4090, cross-machine | small | #24, #30, #62 |
| #32 | M4 | Record initial closed-loop baseline results | rtx4090 | small | #29, #31 |
| #33 | M5 | Research and select a lightweight pretrained VLM | a100 | medium | #4 |
| #34 | M5 | Implement multimodal VLM feature extraction | any | medium | #27, #33 |
| #35 | M5 | Implement vehicle telemetry fusion | any | small | #9 |
| #36 | M5 | Implement numerical trajectory action prediction head | any | small | #21 |
| #37 | M5 | Integrate frozen-backbone VLA architecture | any | medium | #34, #35, #36 |
| #38 | M5 | Train frozen-backbone VLA on the A100 | a100 | medium | #37, #63, #25 |
| #39 | M5 | Implement LoRA fine-tuning | any | medium | #37, #22 |
| #40 | M5 | Fine-tune VLA on the A100 | a100 | large | #39, #38 |
| #41 | M5 | Implement temporal observation fusion | any | medium | #19, #37 |
| #42 | M5 | Train temporal VLA and compare offline performance | a100 | medium | #41, #38 |
| #43 | M5 | Deploy trained VLA in CARLA | rtx4090, cross-machine | medium | #31, #37, #40 |
| #44 | M5 | Profile inference latency and GPU memory usage | rtx4090 | small | #27, #43 |
| #45 | M6 | Implement selected real-world dataset adapter | any | large | #8, #9, #10, #14 |
| #46 | M6 | Validate real-world trajectory and instruction annotations | local-storage | small | #45, #16 |
| #47 | M6 | Implement storage-efficient real-world dataset loading | any | small | #15, #45 |
| #48 | M6 | Pretrain model using real-world driving data | a100 | medium | #47, #40 |
| #49 | M6 | Adapt real-world pretrained model to CARLA | a100 | medium | #48 |
| #50 | M6 | Implement language-grounding and instruction ablation experiments | cross-machine | medium | #38, #25 |
| #51 | M6 | Benchmark conventional baseline against VLA | cross-machine | medium | #32, #43, #50 |
| #52 | M6 | Evaluate unseen roads and environmental conditions | rtx4090 | small | #51 |
| #53 | M6 | Compare real-world pretraining against CARLA-only training | cross-machine | small | #49, #51 |
| #54 | M6 | Conduct failure analysis and document model limitations | any | medium | #51, #52 |
| #55 | M7 | Implement driving visualization and trajectory overlays | any | medium | #10, #27 |
| #56 | M7 | Implement recorded episode playback | any | small | #55, #28 |
| #57 | M7 | Generate comparative benchmark plots | any | small | #51 |
| #58 | M7 | Record autonomous driving demonstration videos | rtx4090 | small | #43, #56 |
| #59 | M7 | Write architecture and experiment documentation | any | medium | #51, #54 |
| #60 | M7 | Create reproducible installation and execution instructions | any | medium | #2, #4, #6 |
| #61 | M7 | Finalize README, model documentation, and project release | any | small | #57, #58, #59, #60, #64 |
| #62 | M1 | Verify cross-machine dataset and checkpoint transfer end-to-end | cross-machine | small | #7, #4, #5 |
| #63 | M5 | Precompute and cache frozen-VLM features on the A100 | a100 | medium | #34, #17, #18 |
| #64 | M7 | End-to-end training-to-simulation reproducibility check | cross-machine | small | #60, #43 |
| #65 | Future Roadmap (post-release) | [Stretch] Instruction-conditioned behaviour: schema and parameterised expert | any | large | #13, #51 |
| #66 | Future Roadmap (post-release) | [Stretch] Instruction-conditioned behaviour: data collection and controlled evaluation | rtx4090 | large | #65 |
| #67 | Future Roadmap (post-release) | [Stretch] DAgger-style learner-state relabelling | rtx4090 | large | #51 |
| #68 | Future Roadmap (post-release) | [Stretch] Failure-focused data collection | rtx4090 | medium | #54 |
| #69 | Future Roadmap (post-release) | [Stretch] Multi-camera perception | any | large | #51 |
| #70 | Future Roadmap (post-release) | [Stretch] Probabilistic trajectory prediction | any | medium | #36 |
| #71 | Future Roadmap (post-release) | [Stretch] Diffusion or flow-matching action head | a100 | large | #51 |
| #72 | Future Roadmap (post-release) | [Stretch] Real-time model distillation | a100 | medium | #44, #51 |
| #73 | Future Roadmap (post-release) | [Stretch] Zero-shot evaluation in another game environment (e.g. GTA V) | rtx4090 | medium | #51 |
