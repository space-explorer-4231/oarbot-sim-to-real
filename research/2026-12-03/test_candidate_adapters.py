"""Run actual adapter Python against a fake asset; no physics is simulated.

Checks command routing, internal observation dimensions and legacy compatibility.
Native API compatibility, rendering and learned success require SVR2 checks.
"""
import importlib.util
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import unittest
import tempfile
import csv
import torch

LEAF=Path(__file__).parent/'iteration_1_candidate/source/iteration_1/iteration_1/tasks/manager_based/iteration_1'
PKG='candidate_adapter_test'
package=ModuleType(PKG);package.__path__=[str(LEAF)];sys.modules[PKG]=package
isaac=ModuleType('isaaclab');isaac.__path__=[];sys.modules['isaaclab']=isaac
managers=ModuleType('isaaclab.managers');sys.modules['isaaclab.managers']=managers
class ActionTerm:
    def __init__(self,cfg,env):self.cfg=cfg;self._env=env;self._asset=env.scene[cfg.asset_name]
managers.ActionTerm=ActionTerm
arm=[f'j2n6s300_joint_{i}' for i in range(1,7)]
wheels=['front_left_wheel','front_right_wheel','rear_left_wheel','rear_right_wheel']
fingers=[f'j2n6s300_joint_finger_{i}' for i in range(1,4)]+[f'j2n6s300_joint_finger_tip_{i}' for i in range(1,4)]
for name,fields in [('robot_cfg',{'ARM_JOINTS':arm}),('mobile_robot_cfg',{'WHEEL_JOINTS':wheels,'FINGER_JOINTS':fingers})]:
    module=ModuleType(PKG+'.'+name)
    for k,v in fields.items():setattr(module,k,v)
    sys.modules[module.__name__]=module

def load(name):
    spec=importlib.util.spec_from_file_location(PKG+'.'+name,LEAF/(name+'.py'))
    module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)
    return module
actions=load('whole_body_actions');sensors=load('sensor_observations')
utils=ModuleType('isaaclab.utils');utils.__path__=[];sys.modules['isaaclab.utils']=utils
math_module=ModuleType('isaaclab.utils.math')
for name in ('quat_apply','quat_from_euler_xyz','combine_frame_transforms'):
    setattr(math_module,name,lambda *args,**kwargs:None)
sys.modules[math_module.__name__]=math_module
logic=load('task_logic')

def make(research=True):
    names=wheels+arm+fingers+[f'passive_roller_{i}' for i in range(36)]
    q=torch.zeros((4,len(names)))
    q[:,4:10]=torch.tensor([.14,-.5965,1.7082,.2592,-.9765,1.9708])
    asset=SimpleNamespace(joint_names=names,data=SimpleNamespace(default_joint_pos=q.clone(),joint_pos=q.clone(),joint_vel=torch.zeros_like(q)))
    asset.commands=[]
    asset.set_joint_position_target_index=lambda **kwargs:asset.commands.append(('position',kwargs))
    asset.set_joint_velocity_target_index=lambda **kwargs:asset.commands.append(('velocity',kwargs))
    cfg=SimpleNamespace(research_controls=research,success_gated_curriculum=research,
        task_mode_override=-1,curriculum_min_episodes=50,curriculum_success_threshold=.6,
        arm_reference_acceleration=1.6,arm_local_action_scale=.5,encoder_noise_std=0.)
    env=SimpleNamespace(num_envs=4,device='cpu',step_dt=1/60,cfg=cfg,scene={'robot':asset})
    acfg=SimpleNamespace(asset_name='robot',arm_speed_factor=.5,base_speed=.2,yaw_rate=.4,finger_closed=1.45,tip_closed=.4)
    term=actions.WholeBodyAction(acfg,env)
    env.action_manager=SimpleNamespace(get_term=lambda _:term,action=torch.zeros((4,12)))
    return env,asset,term


class AdapterTests(unittest.TestCase):
    def test_episode_is_logged_at_its_start_stage_and_not_promoted_on_time(self):
        env,asset,term=make()
        with tempfile.TemporaryDirectory() as directory:
            env.cfg.log_dir=directory;env.cfg.eval_mode=False;env.cfg.curriculum_stage_override=-1
            env.common_step_counter=1000000
            env._episode_start_stage=torch.zeros(4)
            env._episode_steps=torch.full((4,),1200.)
            env.episode_length_buf=torch.full((4,),1200.)
            env.max_episode_length=1200
            env._collision_frames=torch.zeros(4)
            env._min_distance=torch.ones(4)
            env._score_values={'success':torch.zeros(4,dtype=torch.bool),'bad':torch.zeros(4,dtype=torch.bool)}
            logic._record_episodes(env,torch.arange(4))
            self.assertEqual(logic.stage_number(env),0)
            with (Path(directory)/'episodes.csv').open() as stream:rows=list(csv.DictReader(stream))
            self.assertTrue(all(row['curriculum_stage']=='0' for row in rows))
            self.assertTrue(all(row['outcome']=='timeout' for row in rows))

    def test_exactly_driven_joints_receive_commands(self):
        env,asset,term=make()
        term.process_actions(torch.ones((4,12)))
        term.apply_actions()
        self.assertEqual(len(asset.commands),3)
        routed=[]
        for _,kwargs in asset.commands:
            self.assertEqual(kwargs['joint_ids'].dtype,torch.int32)
            self.assertTrue(torch.isfinite(kwargs['target']).all())
            routed+=kwargs['joint_ids'].tolist()
        self.assertEqual(sorted(routed),list(range(16)))

    def test_reversals_still_obey_command_acceleration(self):
        env,asset,term=make()
        q=asset.data.joint_pos[:,4:10].clone();v=torch.zeros_like(q)
        for i in range(100):
            a=torch.full((4,12),1. if i<50 else -1.)
            term.process_actions(a)
            velocity=(term._arm-q)*60
            # Float32 positions introduce finite-difference quantization error.
            self.assertLessEqual(float(((velocity-v)*60).abs().max()),1.605)
            q=term._arm.clone();v=velocity.clone()

    def test_actor_has_internal_commands_but_no_direct_scene_state(self):
        env,asset,term=make()
        env._joint_bias.fill_(.01)
        obs=sensors.internal_sensors(env)
        self.assertEqual(tuple(obs.shape),(4,74))
        self.assertTrue(torch.isfinite(obs).all())
        # A static actuator-reference offset is not silently copied into the
        # measurement channel; independent encoder bias defaults to zero.
        torch.testing.assert_close(obs[:,:16],asset.data.joint_pos[:,:16].sin())

    def test_legacy_action_integrator_preserved(self):
        env,asset,term=make(False)
        start=asset.data.joint_pos[:,4:10].clone()
        a=torch.ones((4,12));term.process_actions(a)
        torch.testing.assert_close(term._arm,start+term.arm_speed/60)
        self.assertEqual(sensors.internal_sensors(env).shape[-1],62)

    def test_hidden_actuator_offset_cannot_enter_actor_controller_memory(self):
        env,asset,term=make();other,other_asset,other_term=make()
        env._joint_bias.fill_(.01);other._joint_bias.fill_(-.01)
        action=torch.full((4,12),.3)
        for _ in range(20):
            term.process_actions(action);other_term.process_actions(action)
        torch.testing.assert_close(sensors.internal_sensors(env),sensors.internal_sensors(other))
        term.apply_actions();other_term.apply_actions()
        positive=asset.commands[1][1]['target'];negative=other_asset.commands[1][1]['target']
        torch.testing.assert_close(positive-negative,torch.full_like(positive,.02))

    def test_actor_does_not_receive_unpublished_distal_and_finger_velocity_states(self):
        env,asset,term=make();env.cfg.ros_finger_fields=True
        asset.data.joint_pos[:,13:16]=.7
        asset.data.joint_vel[:,10:16]=5.
        result=sensors.internal_sensors(env)
        torch.testing.assert_close(result[:,13:16],torch.zeros((4,3)))
        torch.testing.assert_close(result[:,29:32],torch.ones((4,3)))
        torch.testing.assert_close(result[:,42:48],torch.zeros((4,6)))
        env.cfg.ros_finger_fields=False
        raw=sensors.internal_sensors(env)
        self.assertTrue(bool((raw[:,13:16]>.6).all()))
        self.assertTrue(bool((raw[:,42:48]==.5).all()))

    def test_curriculum_instruction_is_explicit_and_not_a_contact_sensor(self):
        env,asset,term=make();env.cfg.skill_curriculum=True
        env._episode_start_stage=torch.tensor([0.,1.,2.,0.])
        result=sensors.internal_sensors(env)
        self.assertEqual(tuple(result.shape),(4,76))
        torch.testing.assert_close(result[:,-2:],torch.tensor([[1.,0.],[0.,1.],[0.,1.],[1.,0.]]))

    def test_reaching_lesson_is_not_logged_as_a_successful_lift(self):
        env,asset,term=make()
        with tempfile.TemporaryDirectory() as directory:
            env.cfg.log_dir=directory;env.cfg.eval_mode=False;env.cfg.curriculum_stage_override=-1
            env.common_step_counter=100;env._episode_start_stage=torch.zeros(4)
            env._episode_steps=torch.full((4,),100.);env.episode_length_buf=torch.full((4,),100.)
            env.max_episode_length=1200;env._collision_frames=torch.zeros(4);env._min_distance=torch.zeros(4)
            env._score_values={'success':torch.zeros(4,dtype=torch.bool),'bad':torch.zeros(4,dtype=torch.bool),
                               'reach_subtask':torch.ones(4,dtype=torch.bool)}
            logic._record_episodes(env,torch.arange(4))
            with (Path(directory)/'episodes.csv').open() as f:rows=list(csv.DictReader(f))
            self.assertTrue(all(x['outcome']=='reach_subtask_success' for x in rows))


if __name__=='__main__':unittest.main(verbosity=2)
