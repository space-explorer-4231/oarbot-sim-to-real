# Late PPO penalty spike

In the completed 256-arena run, update 129 logged mean reward 13.45, collision penalty 0.0000 and joint-velocity penalty -0.0009. Update 130 logged mean reward -4528.47, collision penalty -91.7668 and joint-velocity penalty -617.8246. At update 131 the per-term values returned to 0.0000 and -0.0011, while the rolling return still included the outlier.

RSL-RL 5.0.1 logs a deque of the latest 100 completed returns. Its PPO implementation clones raw rewards before timeout bootstrapping, so the inspected source does not support blaming in-place timeout-bootstrap mutation. The saved first 16-arena transition subset had raw per-step rewards between -20.0141 and 0.0313 and did not capture the extreme across all 256 arenas. The physical joint/force state at the spike remains unverified.

Both penalty functions are unbounded in the audited configuration. This is a concrete robustness concern for a future bounded-penalty/dynamics-termination test. It is separate from the clock hypothesis and should not be silently changed in its matched comparison. Zero successes before update 130 remain zero, so this late event does not explain all earlier learning failures.
