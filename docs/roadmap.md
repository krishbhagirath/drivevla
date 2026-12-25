# Roadmap — beyond the initial release

None of this is part of the initial release. Each item has a `stretch-goal` issue in the "Future Roadmap" milestone. The initial design keeps hooks open for them (instruction `type` field, policy interface returning `aux`, configurable heads).

## More instructions

Speed, following distance, lane changes and stop/start are part of the initial release. These are not:
- Warnings: "Watch for people ahead."
- Overtaking: "Pass the slow truck" / "Stay behind it."
- Objects and multi-step requests: "Stop at the blue sign", "Turn right, then left."
- Reacting to the scene: more space for cyclists, slower in rain or near pedestrians.

Each one needs demonstrations where the expert's behaviour really changes with the instruction, and a way to measure it.

## Real-world pretraining

The nuScenes adapter (#19) stays in the repo. Converting the data (#35) and testing whether pretraining on it helps in CARLA (#20) happen only if there's time.

## Other optional extensions

- **RL fine-tuning** — a short RL stage after imitation learning, to try to beat the expert.
- **Failure-focused data collection** — mine closed-loop failures and collect targeted demonstrations.
- **Multi-camera perception** — side/rear cameras once single-camera baselines are solid.
- **Probabilistic trajectory prediction** — multi-modal (mixture/anchor) heads with NLL/minADE.
- **Diffusion or flow-matching action heads** — compare against the regression head under the same budget.
- **Real-time distillation** — distil the VLA into a small student for latency.
- **Zero-shot evaluation in another game environment** (e.g. GTA V) — a fun generalisation test; check the game's EULA/ToS for automation and research use first.
