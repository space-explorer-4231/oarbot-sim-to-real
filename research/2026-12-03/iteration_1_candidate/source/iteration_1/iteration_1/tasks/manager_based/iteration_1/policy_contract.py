"""Reject same-shaped checkpoints whose actions or observations mean something else."""


def policy_contract(cfg):
    contract={'version':getattr(cfg,'policy_contract_version',0),
        'joint_observations':'ros2_exported_fingers_v1' if getattr(cfg,'research_controls',False) and getattr(cfg,'ros_finger_fields',False) else 'simulated_joint_states_v0',
        'arm_mapping':getattr(cfg,'arm_action_mapping','integrated_velocity_v0')
            if getattr(cfg,'research_controls',False) else 'integrated_velocity_v0',
        'arm_local_scale':getattr(cfg,'arm_local_action_scale',None)
            if getattr(cfg,'research_controls',False) else None,
        'arm_speed_factor':cfg.actions.whole_body.arm_speed_factor,
        'base_speed':cfg.actions.whole_body.base_speed,
        'yaw_rate':cfg.actions.whole_body.yaw_rate,
        'targets':getattr(cfg,'vision_target_mapping','legacy'),
        'fresh_camera_history':getattr(cfg,'fresh_camera_history',False),
        'lesson_instruction':'reach_or_full_lift_v1' if getattr(cfg,'skill_curriculum',False) else 'none',
        'actuator_calibration':'hidden_after_reference_v1' if getattr(cfg,'research_controls',False) else 'legacy',
        'cameras':{name:[getattr(cfg.scene,name).width,getattr(cfg.scene,name).height,
                         getattr(cfg.scene,name).update_period]
                   for name in ('room_rgb','room_depth','wrist_rgb','wrist_depth')}}
    if getattr(cfg,'controller_clock_feature',False):
        contract['controller_clock']='elapsed_since_reset_20s_v1'
    return contract


def validate_policy_contract(cfg, infos):
    if not getattr(cfg,'policy_contract_version',0):return
    saved=infos.get('oarbot_policy_contract') if isinstance(infos,dict) else None
    expected=policy_contract(cfg)
    if saved!=expected:
        raise ValueError('Checkpoint action/sensor contract differs. Use its original task/config '
                         'or start a fresh run. Saved='+repr(saved)+' expected='+repr(expected))
