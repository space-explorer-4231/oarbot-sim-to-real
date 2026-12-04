# Demonstration warm start and PPO refinement

Queued; waiting for the preceding pilot and its evaluations to finish.

Source commit: `cd387237de3493f0c9044def48afa87f8388723e`.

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

## Frozen learned-policy results

| Policy and test | Completed lift successes | Collision-frame fraction | Median minimum tool error (m) |
| --- | ---: | ---: | ---: |
| Demonstration student, training cube range | Not measured | — | — |
| Demonstration student, held-out cube range | Not measured | — | — |
| Student + PPO, training cube range | Not measured | — | — |
| Student + PPO, held-out cube range | Not measured | — | — |

All checks use frozen weights, seed1042 and near-start base distributions; held-out checks shift cube positions only.
A full lift requires an 8-cm rise, contact from at least two fingers, nearby tool and 0.5-s hold. No cube attachment or teacher control is used in student evaluation.
One training seed and correlated episodes do not establish general reliability, broad-start navigation or real-robot transfer.

## Execution and compute

| Phase | Wall seconds | Result |
| --- | ---: | --- |

## Scope and credit

No BPTT actor or latent safety filter is established by this pipeline. The world-model experiment is a separate prediction check.
PPO starting values: Kim et al. Table3. Domain randomization direction: SuperMimic. PPO/GAE, Isaac Lab/RSL-RL and RPI robot assets retain their upstream credit.
Demonstration supervision, integration and experimental changes: Mateusz Zalewski, with OpenAI Codex assistance.
Raw camera demonstrations and trained weights remain on SVR2. No physical robot was commanded.
