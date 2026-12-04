# Measured intervention after the paper-inspired PPO pilot

Prepared December 3. **This is programming and an experiment plan, not a learned-success result.**

The initial pilot retains Kim et al.'s Table 3 PPO values, with an OARBot whole-body task and visual observations. It is allowed to finish its bounded run and frozen checks. Its checkpoints and unsuccessful episodes are preserved.

The next intervention addresses sparse successful experience. A numerical-IK simulation teacher generates complete contact grasps and lifts from randomized near-table starts. It controls the real simulated mobile base, six arm joints and fingers; it does not attach or teleport the cube. Friction, calibration offsets and existing sensor noise remain active. Every teacher attempt, including failures, is recorded. Successful demonstrations must meet the existing physical lift criterion within 20 simulated seconds.

The student receives the unchanged actor observation vector: both RGB-D devices, available internal joint readings, controller memory and the task instruction. The teacher's simulator positions, IK solutions and contact flags are never student inputs. The teacher uses privileged simulator information to generate action labels; that is supervised imitation learning, which must be disclosed. It is not pure PPO and is not a learned result until the frozen neural student succeeds without its teacher.

Kim et al. Table 2 describes 25 observations (six joint angles, six velocities, target position/orientation and six previous commands) and six arm actions. The current task has 16,112 camera-derived/internal features and 12 whole-body actions. Its input size, mobility, grasping and sensing requirements differ substantially. This is a scope mismatch, not evidence that large inputs alone caused the unsuccessful training; that causal claim would require a separate input ablation.

The configured sequence is:

1. Preserve the paper-inspired pilot and complete its evaluation.
2. Attempt 64 teacher demonstrations: eight arenas in eight batches, seed 742. Retain failed-attempt counts. Stop rather than claim competence if too few successful examples exist.
3. Fit the same 256/128/64 ELU actor architecture for 3,000 supervised updates at learning rate 0.0003 and batch size 256. Split by complete demonstration, not by adjacent image frames.
4. Test frozen student weights on new starts, then held-out cube positions, using 16 arenas and seed 1042. No teacher is present in evaluation.
5. Warm-start only the PPO actor. The critic and optimizer begin fresh. Refine for up to half an hour at 128 arenas, then repeat the frozen tests. Preserve the pre-refinement policy even if PPO makes it worse.

The refinement changes discount from 0.99 to 0.997, learning rate from adaptive 0.001 to fixed 0.0001, entropy coefficient from 0.01 to 0.001, and initial action standard deviation from 0.35 to 0.05. Standard deviation is bounded to [0.02,0.20] to keep scalar Gaussian sampling valid and limit disruption of the demonstrations. All other PPO Table 3 starting values remain. These are engineering adaptations, not settings claimed to come from the first paper. The longer discount time scale is motivated by the longer base-plus-grasp sequence; its benefit is unproven.

Several factors change together, including the goal schedule and availability of demonstrations. This experiment can establish whether the resulting student completes the task; it cannot isolate a cause or establish PPO-versus-BPTT superiority. Near-start base motion is still learned, but broad-start navigation and obstacle avoidance are not thereby validated.

The world-model fitting experiment remains separate. Accurate observation predictions, credible reward/termination predictions and a real simulator evaluation are needed before claiming successful BPTT policy training. A differentiable loss alone is not a validated world-model controller. The safety paper's latent reachability filter remains future work.

Compute sampling records this project's NVIDIA-reported GPU allocation, process RSS, shared-memory headroom, utilization, CPU use, power reading and temperature every five seconds. It reports time-weighted averages and peaks with graphs. Spark memory is unified: these memory measures overlap, and the driver does not report a dedicated VRAM total. The current pilot's sampling starts partway through learning; earlier averages cannot be reconstructed. Follow-up monitoring starts before its first simulation phase.

Sources and authors retain credit in SOURCES.json and the research note. Experimental integration: Mateusz Zalewski, with OpenAI Codex assistance. No physical robot is commanded.
