# Elapsed-command clock diagnostic

Status: prepared, not a learned result.

The non-clocked teacher achieved 64/64 scripted physical lifts. Its cloned student achieved 0/33 near-start frozen trials and 0/32 held-out cube-position trials. Low offline action MSE therefore did not establish closed-loop competence.

Hypothesis: the teacher waits and switches motion stages on timed loops. Similar sensor snapshots can therefore have different expert commands at different times. This may contribute to action averaging or missed phase transitions. It is not yet a proven cause.

A separate version-6 task appends one elapsed-command fraction to internal sensors. The controller can count its commands on a real robot. It never receives an expert phase label, object pose, contact-success flag, or hidden calibration value. Four history samples increase the actor input from 16,112 to 16,116 values. The version-5 tasks and running policies remain unchanged.

The preserved demonstrations receive the same clock by counting each episode's own rows. Previous time samples clip at zero after reset. Camera features and original sensor columns remain unchanged. Fitting uses the same seed, 3,000 supervised updates, architecture and whole-demonstration split. Its playback-only critic is resized; subsequent PPO would create a fresh critic.

Planned comparison: the same 16 arenas, seed 1042, 2,400 control steps and near-start/held-out cube-position protocols as the first cloned student. This short diagnostic stops after frozen tests, with no PPO refinement, and launches only after the active follow-up finishes and the GPU is free.

A gain would support a timing-sensitive policy under this protocol. It would not establish broad-start robustness, real transfer, BPTT, or a general solution. A negative result remains a useful falsification.
