# Architecture

Status: **design, not yet implemented.** Choices marked *(decide in #NN)* are open and must be settled by measurement in that issue.

## 1. Data flow

```
                 ┌──────────────── observation at time t ────────────────┐
 RGB (front)  ──►│ image encoder                                         │
 instruction  ──►│   Stage A: small CNN (e.g. ResNet-18) + command embed │──► z_vis+lang
                 │   Stage B/C: VLM (image+text jointly)                 │
                 └───────────────────────────────────────────────────────┘
 telemetry (speed, accel, yaw rate, last controls) ──► MLP ──► z_state
 history (Stage D): past K frames' features + telemetry ──► temporal module
                                  │
                          fusion (concat + MLP, or small transformer)
                                  │
                       trajectory head (MLP / GRU decoder)
                                  │
            waypoints  W ∈ R^{H×2}  (ego frame, metres)  +  target speed v* (m/s)
                                  │
              controller: pure pursuit (lateral) + PID (longitudinal)
                                  │
                      steer ∈ [-1,1], throttle ∈ [0,1], brake ∈ [0,1]
```

## 2. Components

### 2.1 Policy interface (#12)
One interface for every model so the CARLA runner, offline evaluator and latency profiler never special-case a model:

```python
class DrivingPolicy(Protocol):
    def reset(self) -> None: ...
    def predict(self, obs: Observation) -> PolicyOutput: ...


# Observation: rgb (H,W,3 uint8), instruction: str, command: int, telemetry: dict, timestamp: float
# PolicyOutput: waypoints (H,2) float32 ego-frame, target_speed: float | None, aux: dict
```

### 2.2 Output representation
- Default horizon **H = 4 waypoints at 0.5 s spacing (2 s)**, ego frame at time t (x forward, y left). Configurable (e.g. 8 × 0.5 s) for ablation.
- **Target speed** is predicted explicitly. Rationale: deriving speed from waypoint spacing is noisy at low speed and when stopped; an explicit target speed gives the PID a clean setpoint. Waypoint spacing is still used as a consistency check.
- Rejected as primary action: generated text tokens, direct steer/throttle regression (worse decoupling from controller dynamics, harder to compare across controllers).

### 2.3 Vision-language backbone (#14, #14)
- Target 0.5–2B parameters, open weights, permissive-enough license, works with Hugging Face `transformers`, exposes hidden states.
- Candidate families to benchmark (**availability/licence/size must be verified in #14, not assumed**): SmolVLM (256M/500M/2.2B), Qwen2-VL / Qwen2.5-VL / newer Qwen-VL small variants, PaliGemma 2 (3B, gated licence), InternVL small variants, Florence-2 (vision encoder only for a weaker comparison).
- Feature extraction: run image + instruction through the VLM in a single forward pass; take hidden states from a configurable layer; pool either (a) mean over all tokens, (b) mean over image tokens + last text token, or (c) learned attention pooling over the last-layer tokens. Choose by offline ADE + language-sensitivity probe (#14, #21).
- Stage B (frozen): features can be **precomputed once and cached** (#14). This trades a few KB/frame of disk for a 10–100× faster head-training loop and lets head ablations run cheaply.
- Stage C (LoRA, #16): LoRA on attention/MLP projections of the language model (and optionally the vision projector); head trained jointly. Save adapter + head only.

### 2.4 Conventional baseline (#11)
ImageNet-pretrained ResNet-18/34 (torchvision) on the front image; discrete navigation command (one-hot, ~6 classes from the route planner) and telemetry concatenated; same head and loss as the VLA. Same inputs except free-form language → the comparison isolates the backbone.

### 2.5 Temporal fusion (#17)
Start simple: concatenate pooled features of the last K frames (K≈2–4, at 5 Hz) + telemetry history into a small GRU or 2-layer transformer. Ablate K. Expensive full-sequence VLM passes are avoided by reusing cached per-frame features.

### 2.6 Controller (#12)
- Lateral: **pure pursuit** on the predicted waypoints with speed-dependent lookahead; Stanley as a configurable alternative.
- Longitudinal: **PID** on target speed with brake when `v* < v − margin` or `v* ≈ 0`.
- Validated independently by replaying expert future waypoints in CARLA (#12): if the controller cannot drive on *perfect* waypoints, policy results are meaningless.

## 3. Language

- Training instructions are **generated from the route planner's next maneuver** (CARLA `RoadOption` + distance to the junction), never from the ego's future trajectory. Example: "In 25 metres, turn left at the intersection." (#7)
- Templates are split: train paraphrases vs **held-out paraphrases** for evaluation (#21).
- The discrete command used by the baseline is derived from the same route context, so both models get the same information.
- Real-world datasets: distinguish human-authored annotations from programmatically generated instructions in metadata (`instruction_source`) (#19).
- **Instruction types in the first release:** direction, speed, stop/start, lane change, following distance, and requests the car should refuse. They can be combined ("turn left and drive slowly") (#7, #43).
- Style text comes from the settings the expert was given, never from how it ended up driving. The CNN baseline gets the same settings as switches, so the comparison stays fair (#11).
- The main language test runs the same scene with two different instructions and only counts if the car gets both right. Some direction + style combinations are kept out of training (#21, #36).

## 4. Where things run

| Piece | Implement anywhere | Execute |
|---|---|---|
| dataset, models, losses, controller, metrics | ✓ (CPU tests) | — |
| VLM feature extraction / training / LoRA | ✓ (tiny-model CPU tests) | A100 |
| CARLA collection / closed-loop / videos | ✓ (mocked-client tests) | RTX 4090 |
| transfer / archive | ✓ | cross-machine / local |

## 5. Out of scope for the initial release

Multi-camera, BEV/LiDAR, diffusion/flow heads, RL fine-tuning, models > ~3B, real-vehicle deployment. See `roadmap.md`.
