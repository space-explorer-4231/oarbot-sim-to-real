# Demonstration warm start and PPO refinement

Pipeline execution completed.

Source commit: `080e6cca7b1988ae77605879b3384d2bdff23ee3`.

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

No completed demonstration report is available.

Student fitting used 51 training and 13 validation demonstrations, split by whole episode.
Optimization: 3000 steps, learning rate 0.0003, batch 256.
Low validation action error is not successful closed-loop behavior.

## Frozen learned-policy results

| Policy and test | Completed lift successes | Collision-frame fraction | Median minimum tool error (m) |
| --- | ---: | ---: | ---: |
| Demonstration student, training cube range | 0/32 | 0.0003 | 0.1082 |
| Demonstration student, held-out cube range | 0/32 | 0.0003 | 0.1048 |
| Student + PPO, training cube range | Not measured | — | — |
| Student + PPO, held-out cube range | Not measured | — | — |

| Diagnostic (episode medians) | Down-axis angle at closest approach (deg) | Peak cube rise (cm) | Peak finger contacts | Maximum lift hold (s) |
| --- | ---: | ---: | ---: | ---: |
| BC / training range | 4.4 | 0.0 | 0.0 | 0.000 |
| BC / held out | 3.5 | 0.0 | 0.0 | 0.000 |

Peaks may occur at different times. Only the success outcome establishes the combined grasp/lift/hold criterion.

All checks use frozen weights, seed1042 and near-start base distributions; held-out checks shift cube positions only.
A full lift requires an 8-cm rise, contact from at least two fingers, nearby tool and 0.5-s hold. No cube attachment or teacher control is used in student evaluation.
One training seed and correlated episodes do not establish general reliability, broad-start navigation or real-robot transfer.

## Execution and compute

| Phase | Wall seconds | Result |
| --- | ---: | --- |
| behavior_cloning | 18.0 | exit 0; normal |
| bc_in_distribution | 422.1 | exit 0; normal |
| bc_held_out | 420.1 | exit 0; normal |

[Measured GPU/shared memory, utilization, power and temperature](COMPUTE.md).

## Scope and credit

No BPTT actor or latent safety filter is established by this pipeline. The world-model experiment is a separate prediction check.
PPO starting values: Kim et al. Table3. Domain randomization direction: SuperMimic. PPO/GAE, Isaac Lab/RSL-RL and RPI robot assets retain their upstream credit.
Demonstration supervision, integration and experimental changes: Mateusz Zalewski, with OpenAI Codex assistance.
Raw camera demonstrations and trained weights remain on SVR2. No physical robot was commanded.
