"""Opt-in, unvalidated-in-physics research variant; preserves the baseline task.

Changes are hypotheses to measure separately. This is not a successful policy.
"""
from isaaclab.utils.configclass import configclass
from .iteration_1_env_cfg import Iteration1EnvCfg, RewardsCfg, score


@configclass
class ResearchRewardsCfg(RewardsCfg):
    # Signed displacement normalized by the initial 12-cm push distance.
    push = score('push_progress', 4/.12)


@configclass
class ResearchEnvCfg(Iteration1EnvCfg):
    research_controls: bool = True
    success_gated_curriculum: bool = True
    curriculum_min_episodes: int = 50
    curriculum_success_threshold: float = .6
    arm_reference_acceleration: float = 1.6
    encoder_bias_range: float = 0.
    rewards: ResearchRewardsCfg = ResearchRewardsCfg()


@configclass
class ResearchEvalEnvCfg(ResearchEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.eval_mode = True
        self.seed = 1042
        self.scene.num_envs = 8


@configclass
class ControlsOnlyEnvCfg(ResearchEnvCfg):
    success_gated_curriculum: bool = False
    rewards: RewardsCfg = RewardsCfg()


@configclass
class GatedOnlyEnvCfg(ResearchEnvCfg):
    research_controls: bool = False
    rewards: RewardsCfg = RewardsCfg()


@configclass
class ProgressOnlyEnvCfg(ResearchEnvCfg):
    research_controls: bool = False
    success_gated_curriculum: bool = False


@configclass
class ControlsOnlyEvalEnvCfg(ControlsOnlyEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.eval_mode=True; self.seed=1042; self.scene.num_envs=8


@configclass
class GatedOnlyEvalEnvCfg(GatedOnlyEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.eval_mode=True; self.seed=1042; self.scene.num_envs=8


@configclass
class ProgressOnlyEvalEnvCfg(ProgressOnlyEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.eval_mode=True; self.seed=1042; self.scene.num_envs=8
