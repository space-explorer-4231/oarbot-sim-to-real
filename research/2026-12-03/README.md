# OARBot training audit and experimental revisions

December 3, 2026. **The mobile robot physically grasped, lifted and released a
cube under scripted control. Learned task success is not yet established.**
The isolated candidate includes new controls, perception and curriculum checks.

**Active run:** the new 256-arena, seed-42 whole-body PPO pilot started at
19:05 Eastern on December 3. It stops after three learning hours or 1,000
updates, then saves and runs frozen-policy checks. Final outcomes are pending.
It trains reaching, then grasp/lift through a success-gated curriculum; all
base, arm and finger actions remain available. See the [active run record](results/long_run_20261203_190526/README.md).

Read the [research note](research_findings.pdf) or its editable
[LaTeX source](research_findings.tex). [STATUS.json](STATUS.json) lists completed
and pending work. The production project and November checkpoints are preserved.

The [next intervention](FOLLOWUP_PLAN.md) adds successful simulation demonstrations,
tests the resulting neural policy without its teacher, then refines it with PPO.
It is separately labelled imitation-plus-PPO, and no learned success is claimed
before its frozen evaluation. Compute monitoring now records time-weighted GPU
allocation and shared-memory measures, utilization, CPU, power and temperature.

## Main findings

- **Experience collection dominates:** the final recovered update spent 17.95 s
  collecting data and 0.517 s optimizing PPO. Scaling should target measured
  collection throughput.
- **The wrist has a calculated close-range blind spot:** at the intended
  downward pre-grasp, the cube center projects below the RGB image and its
  14.5 cm optical depth fails the 25 cm cutoff. Native images confirm the
  close-range limitation. Physical calibration remains unmeasured.
- **Difficulty advances despite zero success:** the original curriculum uses
  sample count. The candidate uses complete, successful episodes.
- **Positive push reward does not prove a push:** the original term also rewards
  a stationary cube. The candidate measures signed movement toward the goal.
- **The command adapter needs continuity checks:** the candidate adds bounded
  arm/finger reference trajectories and exposes controller memory to the actor.
- **A thousand camera-equipped arenas executed:** scripted sampling reached
  910 transitions/s, with about 634 s total startup/check time and 28.2 GiB
  minimum system memory available. This is execution evidence, not trained success
  or PPO throughput. See the [scaling measurements](results/scaling_v2.json).
- **ROS sensor availability matters:** the pinned driver publishes zero distal
  finger positions and finger velocities. The new actor masks those simulator-only
  measurements. Default joint-state publication in the source is 10 Hz; the actual
  installed rate remains unverified. See the [interface audit](results/ros_interface_audit.json).

The [complete historical run](results/baseline_complete_run.json) contains
**973 complete episodes, zero successes, 188 failures and 785 timeouts**.
Its [193 PPO updates](results/baseline_full_scalars.png) show rising reward,
not task completion. These are training outcomes, not held-out evaluation.

The [scripted mobile grasp](results/scripted_physics_v2.json) drove 18.9 cm,
lifted the cube 20.1 cm, and first met success at 11.75 simulated seconds.
It uses diagnostic simulator truth and is not a learned policy. Actual joint
acceleration still exceeds the command reference cap; drive calibration remains.
On [one identical saved room RGB-D frame](results/camera_target_comparison.json),
HSV/component detection reduced target error from 10.40 cm to 2.96 cm. This is
one noise-free frame, not a general accuracy benchmark.

## Code

[iteration_1_candidate](iteration_1_candidate/) is an isolated project copy with
Controls-only, Gated-only, Progress-only and combined Research task IDs.
[Candidate notes](iteration_1_candidate/CANDIDATE_NOTES.txt) explain the changes,
compatibility and validation steps. Controls variants change actor input size
and need fresh compatible checkpoints.

The default candidate retains the paper's PPO starting values. A separate
gamma=0.997 configuration is an ablation, not a claimed improvement.
The combined candidate uses actual sensor frame counters for four distinct
camera frames, with noise sampled once per new frame. It holds the ready arm
pose at zero action and rejects incompatible checkpoint action/sensor contracts.
Optional transition recording prepares camera/internal data for world-model
validation; reset observations are explicitly masked out as dynamics targets.
OARBot world-model/BPTT and learned safety training are pending; the note explains
their objectives and a fair comparison protocol.

The active WholeBody-Curriculum task uses higher-resolution room RGB/depth,
four fresh frames per device and a 16,112-value actor input. Lesson 0 reaches
the pre-grasp pose; lesson 1 grasps/lifts; lesson 2 broadens starts and obstacle
difficulty. Reaching completions are logged separately from successful lifts.
Friction `[0.3,1.2]`, calibration offsets `[-0.01,0.01]` rad and sensor noise
are randomized. A compact observation-model prediction experiment follows PPO;
it does not train a BPTT actor or establish a learned safety filter.

## Read progress or stop this isolated project

In an SSH terminal on SVR2:

```bash
cd /home/zalewm3/isaac_lab/research_20261203_repo/research/2026-12-03/iteration_1_candidate
python3 scripts/status.py
```

The three-hour cap applies after simulator initialization. The console's ETA
refers to all 1,000 updates and does not account for that earlier cap.
Training runs without the WebRTC viewer so its GPU budget goes to the task
cameras and physics. Both RGB-D devices remain enabled.

To cancel this project's entire session and save the current trainer checkpoint:

```bash
python3 scripts/stop.py
```

This cancels the project supervisor before stopping its native child, preventing
an unwanted evaluation phase from starting afterward. It does not stop another
user's job. An interrupted save can take time at a native rendering boundary.
Do not start another training/viewing instance alongside the current run.

## Reproduce the offline checks

From the repository root, using Python with PyTorch, NumPy, OpenCV and Matplotlib:

```bash
python -m unittest discover -s research/2026-12-03 -p "test_*.py" -v
python research/2026-12-03/audit_training_design.py --baseline isaac_lab/iteration_1
python research/2026-12-03/audit_camera_geometry.py --calibration isaac_lab/iteration_1/assets/sensor_mounts.json
```

The reference-generator tests exercise reversals and joint stops. Adapter tests
use a fake asset to check routing and observations; they do not simulate physics.
Do not run these fake-SDK tests inside an active Isaac application.

`inspect_saved_run.py` reads the complete run, configuration, source/asset hashes,
TensorBoard scalars and current resource status on the server. It does not launch
Kit or send robot commands. `analyze_episodes.py` summarizes actual episode CSVs,
excluding partial warm starts and manual resets:

```bash
python analyze_episodes.py /path/to/episodes.csv --num-envs 100 --legacy-stage-labels --output results/complete_run.json
```

Use `--legacy-stage-labels` only for the original sample-count curriculum, whose
logger recorded the end stage. The inference is labelled in its output.
New candidate logs store the episode's starting stage directly.

## Evidence and attribution

[SOURCES.json](SOURCES.json) records pinned sources and supplied-paper hashes.
The note credits Kim et al., SuperMimic, Nakamura et al., PPO/GAE, Isaac Lab,
RSL-RL, RPI Robotics and the hardware authors. Original revisions and analysis:
Mateusz Zalewski, with OpenAI Codex assistance.

The source papers' results are not this project's results. No physical robot was
commanded. Full paper texts, credentials, private Notion notes, robot binaries
and trained checkpoints are omitted from the public research package.
