"""Opt-in research variants; preserves the historical baseline task.

Changes are hypotheses to measure separately. This is not a successful policy.
"""
from isaaclab.utils.configclass import configclass
from .iteration_1_env_cfg import Iteration1EnvCfg, RewardsCfg, TerminationsCfg, LOGIC, score
from isaaclab.managers import TerminationTermCfg


@configclass
class ResearchRewardsCfg(RewardsCfg):
    # Signed displacement normalized by the initial 12-cm push distance.
    push = score('push_progress', 4/.12)


@configclass
class ResearchEnvCfg(Iteration1EnvCfg):
    policy_contract_version: int = 4
    ros_finger_fields: bool = True
    research_controls: bool = True
    success_gated_curriculum: bool = True
    curriculum_min_episodes: int = 50
    curriculum_success_threshold: float = .6
    arm_reference_acceleration: float = 1.6
    arm_local_action_scale: float = .5
    arm_action_mapping: str = 'ready_centered_cubic_v1'
    vision_target_mapping: str = 'hsv_component_v1'
    fresh_camera_history: bool = True
    vision_diagnostics: bool = False
    encoder_bias_range: float = 0.
    rewards: ResearchRewardsCfg = ResearchRewardsCfg()

    def __post_init__(self):
        super().__post_init__()
        group=self.observations.policy
        group.history_length=None
        group.internal.history_length=4
        group.room_rgbd.history_length=0
        group.wrist_rgbd.history_length=0


@configclass
class ResearchEvalEnvCfg(ResearchEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.eval_mode = True
        self.seed = 1042
        self.scene.num_envs = 8


@configclass
class HighResResearchEnvCfg(ResearchEnvCfg):
    """Same observations/actions, more pixels on a 4-cm cube at about 3 m."""
    def __post_init__(self):
        super().__post_init__()
        self.scene.room_rgb.width=640;self.scene.room_rgb.height=360
        self.scene.room_depth.width=320;self.scene.room_depth.height=288


@configclass
class HighResResearchEvalEnvCfg(HighResResearchEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.eval_mode=True;self.seed=1042;self.scene.num_envs=8


@configclass
class SkillRewardsCfg(ResearchRewardsCfg):
    reach_subtask=score('reach_subtask',10.)


@configclass
class SkillTerminationsCfg(TerminationsCfg):
    reach_subtask=TerminationTermCfg(func=LOGIC+'reach_subtask')


@configclass
class SkillCurriculumEnvCfg(HighResResearchEnvCfg):
    policy_contract_version: int = 5
    skill_curriculum: bool = True
    internal_feature_dim: int = 76
    initial_state_stage_override: int = -1
    task_mode_override: int = 0
    rewards: SkillRewardsCfg = SkillRewardsCfg()
    terminations: SkillTerminationsCfg = SkillTerminationsCfg()


@configclass
class SkillCurriculumEvalEnvCfg(SkillCurriculumEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.eval_mode=True;self.seed=1042;self.scene.num_envs=8


@configclass
class ClockedSkillEnvCfg(SkillCurriculumEnvCfg):
    """Separate diagnostic policy with a deployable elapsed-command clock."""
    policy_contract_version: int = 6
    controller_clock_feature: bool = True
    internal_feature_dim: int = 77


@configclass
class ClockedSkillEvalEnvCfg(ClockedSkillEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.eval_mode=True;self.seed=1042;self.scene.num_envs=8


@configclass
class ControlsOnlyEnvCfg(ResearchEnvCfg):
    ros_finger_fields: bool = False
    success_gated_curriculum: bool = False
    rewards: RewardsCfg = RewardsCfg()
    vision_target_mapping: str = 'legacy'
    fresh_camera_history: bool = False

    def __post_init__(self):
        super().__post_init__()
        self.observations.policy.history_length=4


@configclass
class GatedOnlyEnvCfg(ResearchEnvCfg):
    research_controls: bool = False
    rewards: RewardsCfg = RewardsCfg()
    vision_target_mapping: str = 'legacy'
    fresh_camera_history: bool = False

    def __post_init__(self):
        super().__post_init__()
        self.observations.policy.history_length=4


@configclass
class ProgressOnlyEnvCfg(ResearchEnvCfg):
    research_controls: bool = False
    success_gated_curriculum: bool = False
    vision_target_mapping: str = 'legacy'
    fresh_camera_history: bool = False

    def __post_init__(self):
        super().__post_init__()
        self.observations.policy.history_length=4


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
