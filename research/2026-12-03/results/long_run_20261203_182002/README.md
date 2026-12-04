# Whole-body OARBot lifting pilot

Stopped before completing the pipeline.

Source commit: `bafd08a172f3f0c5ba64372658484de6e433f269`. Seed **42**; **256 arenas**.
Configured limit: **3 learning hours or 1,000 PPO updates**, whichever comes first.

The shared actor controls the mobile base, six arm joints and three finger closures.
Inputs are both RGB-D devices, joint measurements and internal controller memory.
This run trains lifting only. Pushing, BPTT actor optimization and real-robot transfer are not completed by this pipeline.

| Measurement | Completed lift successes |
| --- | --- |
| Training episodes | 0/115 (0.00%) |
| Frozen policy, new starts inside training position ranges | Not measured |
| Frozen policy, held-out cube positions and broader starts | Not measured |

Training reward alone is not successful grasping. Evaluation freezes policy weights and uses seed 1042.
The two evaluation distributions differ in both cube positions and initial base starts; their difference does not isolate one factor.
One training seed and correlated parallel episodes do not establish general reliability or a causal improvement over the historical run.

## Execution measurements

| Stage | Recorded span (s) | Result |
| --- | ---: | --- |
| ppo | 1911.8 | exit None; intentional observation-contract correction; preserved regular checkpoint |

Observed span from session start to the last PPO log write (23:51:54 UTC). The native process exit time was not recorded; the later manual status timestamp is not training duration.


Pipeline error: `Intentionally stopped before evaluation: distal finger positions and finger velocities were not exported by the referenced ROS2 driver. A new sensor-contract-v4 run replaces this pilot.`.

## PPO settings and math

The starting settings follow Kim et al. Table 3: gamma 0.99, GAE lambda 0.95, learning rate 0.001, clipping 0.2, entropy 0.01, eight epochs, four minibatches, gradient norm 1 and 64 steps per environment.
The adaptive KL schedule, 256/128/64 MLP, whole-body actions, vision features, curriculum and rewards are project adaptations.

Each full update collects `256 × 64 = 16,384` transitions.
The [research note](../../research_findings.pdf) and [LaTeX source](../../research_findings.tex) contain the objectives, controller equations and attribution.

## World-model prediction

A completed prediction report is unavailable. No world-model or BPTT result is claimed.

## Files and credit

JSON files contain measured counts and execution records. Trained checkpoints and raw camera/internal transition arrays remain on SVR2 and are not published here.
Algorithms and research findings belong to their original authors: Kim et al., PPO/GAE authors, SuperMimic, Isaac Lab/RSL-RL developers and RPI Robotics.
Task adaptation, implementation and analysis: Mateusz Zalewski, with OpenAI Codex assistance. No physical robot was commanded.
