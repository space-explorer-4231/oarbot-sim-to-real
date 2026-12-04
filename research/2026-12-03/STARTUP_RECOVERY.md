# Startup recovery, December 3, 2026

The bounded 256-environment PPO training finished at 22:07 Eastern, preserving model_136_interrupted.pt. It logged 1,691 complete episodes with zero reaches or lifts. The first frozen evaluation and first teacher launch crashed during native initialization, before any evaluation or demonstration outcome. They remain recorded as failed attempts.

A new SSH process did not inherit DISPLAY. Explicit DISPLAY=:0 with the existing server display allowed the frozen checkpoint to execute 32 finite-action steps. This is an execution check, not a success evaluation. The launcher now reuses that existing display when DISPLAY is absent and its socket exists. It does not change X access rules.

The new collector also imported USD and the IK helper before SimulationApp. Moving those imports inside the launch_simulation context removed that initialization-order problem.

The recovery follow-up is 20261203_221343_demonstration_followup, launched at 22:13 Eastern with the same planned task and seeds. Its metadata retains teacher successes and failures. A successful privileged teacher remains separate from a learned camera/internal-state policy. Native teacher outcomes were pending at the start of this note.
