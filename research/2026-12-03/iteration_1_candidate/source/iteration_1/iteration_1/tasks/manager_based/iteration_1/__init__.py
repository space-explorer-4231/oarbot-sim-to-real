import gymnasium as gym
from . import agents

for task_id in ("Oarbot-Iteration1-Mobile-v0", "Template-Iteration-1-v0"):
    gym.register(id=task_id, entry_point="isaaclab.envs:ManagerBasedRLEnv", disable_env_checker=True,
        kwargs={"env_cfg_entry_point": f"{__name__}.iteration_1_env_cfg:Iteration1EnvCfg",
                "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg"})
gym.register(id="Oarbot-Iteration1-Mobile-Eval-v0", entry_point="isaaclab.envs:ManagerBasedRLEnv", disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}.iteration_1_env_cfg:Iteration1EvalEnvCfg",
            "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg"})

for task_id, config in (("Oarbot-Iteration1-Research-v0", "ResearchEnvCfg"),
                         ("Oarbot-Iteration1-WholeBody-Clock-v0", "ClockedSkillEnvCfg"),
                         ("Oarbot-Iteration1-WholeBody-Clock-Eval-v0", "ClockedSkillEvalEnvCfg"),
                         ("Oarbot-Iteration1-WholeBody-Curriculum-v0", "SkillCurriculumEnvCfg"),
                         ("Oarbot-Iteration1-WholeBody-Curriculum-Eval-v0", "SkillCurriculumEvalEnvCfg"),
                         ("Oarbot-Iteration1-Research-HiRes-v0", "HighResResearchEnvCfg"),
                         ("Oarbot-Iteration1-Research-HiRes-Eval-v0", "HighResResearchEvalEnvCfg"),
                         ("Oarbot-Iteration1-Research-Eval-v0", "ResearchEvalEnvCfg"),
                         ("Oarbot-Iteration1-Controls-v0", "ControlsOnlyEnvCfg"),
                         ("Oarbot-Iteration1-Controls-Eval-v0", "ControlsOnlyEvalEnvCfg"),
                         ("Oarbot-Iteration1-Gated-v0", "GatedOnlyEnvCfg"),
                         ("Oarbot-Iteration1-Gated-Eval-v0", "GatedOnlyEvalEnvCfg"),
                         ("Oarbot-Iteration1-Progress-v0", "ProgressOnlyEnvCfg"),
                         ("Oarbot-Iteration1-Progress-Eval-v0", "ProgressOnlyEvalEnvCfg")):
    gym.register(id=task_id, entry_point="isaaclab.envs:ManagerBasedRLEnv", disable_env_checker=True,
        kwargs={"env_cfg_entry_point":f"{__name__}.research_cfg:{config}",
                "rsl_rl_cfg_entry_point":f"{agents.__name__}.rsl_rl_ppo_cfg:ResearchPPORunnerCfg",
                "long_horizon_cfg_entry_point":f"{agents.__name__}.rsl_rl_ppo_cfg:ResearchLongHorizonPPORunnerCfg"})
