# Roadmap — beyond the initial release

None of this is part of the initial release. Each item has a `stretch-goal` issue in the "Future Roadmap" milestone. The initial design keeps hooks open for them (instruction `type` field, policy interface returning `aux`, configurable heads).

## Instruction-conditioned adaptive driving

Extend language from *where* to go to *how* to drive:
- "Give cyclists additional space."
- "Drive cautiously in the rain."
- "Reduce speed around pedestrians."
- "Maintain additional following distance."
- "Navigate cautiously through the construction zone."

Requirements before it is meaningful:
- Demonstrations where the expert's behaviour actually changes with the instruction (parameterised expert: speed caps, lateral offsets, headway), with matched pairs of the same scene under different instructions.
- Controlled evaluation showing behaviour changes with the instruction and *not* without it (e.g. measured lateral clearance to cyclists, headway distributions).
- Schema: `instruction.type = "behavior"` is already reserved.

## Other optional extensions

- **DAgger-style relabelling** — run the learner, have the expert label learner-visited states, aggregate.
- **Failure-focused data collection** — mine closed-loop failures and collect targeted demonstrations.
- **Multi-camera perception** — side/rear cameras once single-camera baselines are solid.
- **Probabilistic trajectory prediction** — multi-modal (mixture/anchor) heads with NLL/minADE.
- **Diffusion or flow-matching action heads** — compare against the regression head under the same budget.
- **Real-time distillation** — distil the VLA into a small student for latency.
- **Zero-shot evaluation in another game environment** (e.g. GTA V) — a fun generalisation test; check the game's EULA/ToS for automation and research use first.
