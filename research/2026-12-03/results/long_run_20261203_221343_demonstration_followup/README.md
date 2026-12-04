# Demonstration warm start and PPO refinement

Pipeline execution completed.

Source commit: `e259b2b9d95b6b9a31c37c616f8739d7d2dfc7f7`.

This intervention adds successful simulator demonstrations to the paper-inspired PPO setup. It is not a pure-PPO versus BPTT comparison.
The demonstration teacher queries simulator poses and numerical IK. The learned student receives only the existing two-camera, joint-sensor and controller-memory observation.
Every frozen evaluation runs the neural student without the teacher. Base, six arm joints and three finger closures remain controllable.

## What changed

| Factor | Original pilot | This intervention |
| --- | --- | --- |
| Successful demonstrations | None | Simulator teacher, failures retained in attempt counts |
| Actor initialization | Random | Supervised demonstration fit, then actor-only PPO warm start |
| Action standard deviation | Initially 0.35 | Initially 0.05, bounded to [0.02,0.20] during refinement |
| Discount | 0.99 | 0.997 for the longer task |
| PPO learning rate | 0.001, adaptive | 0.0001, fixed for refinement |
| Entropy coefficient | 0.01 | 0.001 during refinement |
| Goal | Success-gated reaching then lifting | Full lift from near starts |

These factors change together. Results cannot identify which factor caused any difference or establish algorithm superiority.

## Demonstration collection

Teacher contact-lift successes: **64/64** attempted demonstrations.
These are scripted teacher outcomes, not learned successes. Successful examples within the 20-second limit are retained for supervision; failed attempts remain in the report.

Student fitting used 51 training and 13 validation demonstrations, split by whole episode.
Optimization: 3000 steps, learning rate 0.0003, batch 256.
Low validation action error is not successful closed-loop behavior.

## Frozen learned-policy results

| Policy and test | Completed lift successes | Collision-frame fraction | Median minimum tool error (m) |
| --- | ---: | ---: | ---: |
| Demonstration student, training cube range | 0/33 | 0.0010 | 0.1221 |
| Demonstration student, held-out cube range | 0/32 | 0.0032 | 0.0515 |
| Student + PPO, training cube range | 0/32 | 0.0022 | 0.1191 |
| Student + PPO, held-out cube range | 0/32 | 0.0093 | 0.0687 |

| Diagnostic (episode medians) | Down-axis angle at closest approach (deg) | Peak cube rise (cm) | Peak finger contacts | Maximum lift hold (s) |
| --- | ---: | ---: | ---: | ---: |
| BC / training range | 7.0 | 0.0 | 0.0 | 0.000 |
| BC / held out | 10.7 | 0.0 | 0.5 | 0.000 |
| BC+PPO / training range | 3.7 | 0.0 | 0.0 | 0.000 |
| BC+PPO / held out | 13.2 | 0.0 | 0.0 | 0.000 |

Peaks may occur at different times. Only the success outcome establishes the combined grasp/lift/hold criterion.

All checks use frozen weights, seed1042 and near-start base distributions; held-out checks shift cube positions only.
A full lift requires an 8-cm rise, contact from at least two fingers, nearby tool and 0.5-s hold. No cube attachment or teacher control is used in student evaluation.
One training seed and correlated episodes do not establish general reliability, broad-start navigation or real-robot transfer.

## Execution and compute

| Phase | Wall seconds | Result |
| --- | ---: | --- |
| demonstrations | 978.3 | exit 0; normal |
| behavior_cloning | 18.0 | exit 0; normal |
| bc_in_distribution | 438.2 | exit 0; normal |
| bc_held_out | 478.2 | exit 0; normal |
| ppo_refinement | 1881.1 | exit 0; normal |
| ppo_refined_in_distribution | 432.1 | exit 0; normal |
| ppo_refined_held_out | 474.2 | exit 0; normal |

[Measured GPU/shared memory, utilization, power and temperature](COMPUTE.md).

## Scope and credit

No BPTT actor or latent safety filter is established by this pipeline. The world-model experiment is a separate prediction check.
PPO starting values: Kim et al. Table3. Domain randomization direction: SuperMimic. PPO/GAE, Isaac Lab/RSL-RL and RPI robot assets retain their upstream credit.
Demonstration supervision, integration and experimental changes: Mateusz Zalewski, with OpenAI Codex assistance.
Raw camera demonstrations and trained weights remain on SVR2. No physical robot was commanded.
