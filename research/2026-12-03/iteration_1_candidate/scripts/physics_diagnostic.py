"""Scripted simulation feasibility and camera checks, not a learned policy.

Uses simulator truth for a diagnostic controller and numerical IK. It does not
train a policy, export these truth values to the actor, or command real hardware.
The 120-second diagnostic horizon is longer than the training episode.
"""
import argparse
import json
import math
from pathlib import Path
import sys
import time
import traceback
import numpy as np
import torch
import gymnasium as gym
from isaaclab_tasks.utils import add_launcher_args, launch_simulation, resolve_task_config, setup_preset_cli

parser=argparse.ArgumentParser()
parser.add_argument('--task',default='Oarbot-Iteration1-Research-v0')
parser.add_argument('--num_envs',type=int,default=1)
parser.add_argument('--seed',type=int,default=42)
add_launcher_args(parser)
args,remaining=setup_preset_cli(parser)
sys.argv=[sys.argv[0]]+remaining
import iteration_1.tasks


def main():
    root=Path(__file__).resolve().parents[1]
    out=root/'verification/physics_diagnostic'
    out.mkdir(parents=True,exist_ok=True)
    report={'classification':'scripted simulation diagnostic using privileged state, not learned success',
            'task':args.task,'seed':args.seed,'training_episode_seconds':20,
            'diagnostic_episode_seconds':120,'phases':[]}
    def save():
        (out/'result.json').write_text(json.dumps(report,indent=2)+'\n')
    cfg,_=resolve_task_config(args.task,'')
    cfg.scene.num_envs=1
    cfg.curriculum_stage_override=0;cfg.task_mode_override=0;cfg.seed=args.seed
    cfg.joint_calibration_range=0.
    cfg.encoder_noise_std=0.;cfg.depth_dropout=0.
    cfg.depth_noise_base=0.;cfg.depth_noise_distance=0.;cfg.rgb_noise_std=0.
    cfg.episode_length_s=120.
    for name in ('room_rgb','room_depth','wrist_rgb','wrist_depth'):
        getattr(cfg.scene,name).update_latest_camera_pose=True
    cfg.terminations.lift_success=None;cfg.terminations.push_success=None
    cfg.log_dir=str(out/'episode_log')
    with launch_simulation(cfg,args):
        from pxr import Usd
        from PIL import Image
        from isaaclab.utils.math import quat_apply_inverse
        from iteration_1.tasks.manager_based.iteration_1.whole_body_actions import tensor
        from iteration_1.tasks.manager_based.iteration_1.tool_frame import tool_pose
        from iteration_1.tasks.manager_based.iteration_1 import sensor_observations as sensors
        from kinematics_diagnostic import IKPreview
        env=gym.make(args.task,cfg=cfg)
        core=env.unwrapped
        robot=core.scene['robot']
        term=core.action_manager.get_term('whole_body')
        wrist_id=robot.body_names.index('j2n6s300_link_6')
        riser_id=robot.body_names.index('robot_arm_riser_link')
        model=IKPreview(Usd.Stage.Open(str(root/'assets/oarbot_iteration_1.usdc')))
        # The action adapter uses finite practical caps for continuous joints.
        model.low=np.maximum(model.low,term.lo.cpu().numpy())
        model.high=np.minimum(model.high,term.hi.cpu().numpy())
        rng=np.random.default_rng(args.seed)
        start_wall=time.monotonic()
        sample_count=0
        max_reference_acc=0.
        max_measured_velocity=0.
        max_measured_acceleration=0.
        old_ref_v=None;old_qd=None
        first_success_time=None
        max_after_settle_acceleration=0.
        trace=[]
        with torch.inference_mode():env.reset()
        cube0=tensor(core.scene['cube'].data.root_pos_w)[0].clone()
        base_goal=tensor(robot.data.root_pos_w)[0].clone()
        base_goal[:2]=cube0[:2]+base_goal.new_tensor([-.70,0.])

        def qarm():
            return tensor(robot.data.joint_pos)[:,term.arm_ids]

        def action_for(goal,closure=0.):
            a=torch.zeros((1,12),device=core.device)
            goal=torch.as_tensor(goal,device=core.device,dtype=a.dtype).reshape(1,6)
            if term.research:
                a[:,3:9]=term.position_action(goal)
            else:
                a[:,3:9]=(goal-term._arm)/(term.arm_speed*core.step_dt)
            a[:,9:]=2*closure-1
            # Oracle diagnostic base servo. Not part of actor observations.
            base=tensor(robot.data.root_pos_w)[0]
            quat=tensor(robot.data.root_quat_w)
            error=base_goal[:2]-base[:2]
            vel=torch.cat((error*.8,error.new_zeros(1))).clamp(-.10,.10)
            body=quat_apply_inverse(quat,vel.reshape(1,3))[0]
            a[0,:2]=body[:2]/term.cfg.base_speed
            x,y,z,w=quat[0]
            yaw=torch.atan2(2*(w*z+x*y),1-2*(y*y+z*z))
            a[0,2]=-yaw*.8/term.cfg.yaw_rate
            return a.clamp(-1,1)

        def step(goal,closure=0.,count=1):
            nonlocal sample_count,old_ref_v,old_qd,max_reference_acc
            nonlocal max_measured_velocity,max_measured_acceleration
            nonlocal first_success_time,max_after_settle_acceleration
            for _ in range(count):
                with torch.inference_mode():
                    observation,reward,terminated,truncated,_=env.step(action_for(goal,closure))
                sample_count+=1
                if bool(terminated.any()) or bool(truncated.any()):
                    raise RuntimeError('Diagnostic triggered failure/time limit; environment reset')
                if not bool(torch.isfinite(observation['policy']).all()):
                    raise RuntimeError('Non-finite sensor observation')
                qd=tensor(robot.data.joint_vel)[:,term.arm_ids].clone()
                max_measured_velocity=max(max_measured_velocity,float(qd.abs().max()))
                if old_qd is not None:
                    acceleration=float(((qd-old_qd)/core.step_dt).abs().max())
                    max_measured_acceleration=max(max_measured_acceleration,acceleration)
                    if sample_count>60:max_after_settle_acceleration=max(max_after_settle_acceleration,acceleration)
                old_qd=qd
                if first_success_time is None and float(core._lift_hold[0])>=.5:
                    first_success_time=sample_count*core.step_dt
                if term.research:
                    v=term._arm_reference.v.clone()
                    if old_ref_v is not None:
                        max_reference_acc=max(max_reference_acc,float(((v-old_ref_v)/core.step_dt).abs().max()))
                    old_ref_v=v
                if sample_count%16==0:
                    hand,_=tool_pose(robot,wrist_id)
                    trace.append({'step':sample_count,'tool':hand[0].cpu().tolist(),
                        'cube':tensor(core.scene['cube'].data.root_pos_w)[0].cpu().tolist(),
                        'base':tensor(robot.data.root_pos_w)[0].cpu().tolist(),
                        'q':qarm()[0].cpu().tolist(),'q_ref':term._arm[0].cpu().tolist()})
                if sample_count%128==0:
                    print('PHYSICS_DIAGNOSTIC_STEP',sample_count,flush=True)

        def capture(name):
            hand,rotation=tool_pose(robot,wrist_id)
            cube=tensor(core.scene['cube'].data.root_pos_w)
            row={'name':name,'simulated_seconds':sample_count*core.step_dt,
                'tool_world_m':hand[0].cpu().tolist(),'tool_quat_xyzw':rotation[0].cpu().tolist(),
                'cube_world_m':cube[0].cpu().tolist(),
                'base_world_m':tensor(robot.data.root_pos_w)[0].cpu().tolist(),
                'grasp_score':float(core._score_values['grasp'][0]),
                'lift_hold_seconds':float(core._lift_hold[0]),'cameras':{}}
            for device,near,far in [('room',.5,3.86),('wrist',.25,2.88)]:
                feature=sensors.camera_features(core,device,near,far)
                camera=core.scene[device+'_depth']
                actual=quat_apply_inverse(tensor(camera.data.quat_w_ros),
                    cube-tensor(camera.data.pos_w))[0]
                api_actual=actual.clone()
                if device=='wrist':
                    # Native camera Xform metadata can lag Fabric articulation
                    # transforms. Derive diagnostic truth from the live wrist
                    # link and the fixed authored mount instead.
                    wrist=tensor(robot.data.body_link_pose_w)[0,wrist_id]
                    rw=sensors._rotation(wrist[3:],core.device)
                    mount=sensors.CALIBRATION['wrist']['depth']
                    rc=rw@sensors._rotation(mount['quat_xyzw'],core.device)@torch.diag(wrist.new_tensor([1.,-1.,-1.]))
                    pc=wrist[:3]+rw@wrist.new_tensor(mount['pos'])
                    actual=(cube[0]-pc)@rc
                estimated=feature[0,-8:-5]*4
                conf=float(feature[0,-5])
                row['cameras'][device]={'true_cube_optical_m':actual.cpu().tolist(),
                    'camera_api_cube_optical_m':api_actual.cpu().tolist(),
                    'diagnostic_truth_source':'live wrist link plus fixed mount' if device=='wrist' else 'static room camera',
                    'depth_K':tensor(camera.data.intrinsic_matrices)[0].cpu().tolist(),
                    'rgb_K':tensor(core.scene[device+'_rgb'].data.intrinsic_matrices)[0].cpu().tolist(),
                    'estimated_blue_optical_m':estimated.cpu().tolist(),
                    'blue_confidence':conf,'green_confidence_when_green_target_hidden':float(feature[0,-1]),
                    'blue_position_error_m':float((actual-estimated).norm()) if conf>0 else None,
                    'depth_frame':int(tensor(camera.frame)[0])}
                for channel in ('rgb','depth'):
                    sensor=core.scene[device+'_'+channel]
                    data=tensor(sensor.data.output[channel])[0]
                    if channel=='rgb':pixels=data[...,:3].cpu().numpy().astype('uint8')
                    else:
                        np.savez_compressed(out/f'{name}_{device}_raw_depth.npz',depth=data[...,0].cpu().numpy())
                        pixels=((data[...,0].nan_to_num(far).clamp(near,far)-near)/(far-near)*255).byte().cpu().numpy()
                    Image.fromarray(pixels).save(out/f'{name}_{device}_{channel}.png')
            report['phases'].append(row);save()
            print('PHYSICS_DIAGNOSTIC_PHASE',json.dumps(row),flush=True)

        def solve(position):
            p=tensor(robot.data.body_link_pose_w)[0,riser_id].cpu().numpy()
            model.set_base_pose(p[:3],[p[6],p[3],p[4],p[5]])
            seed=qarm()[0].cpu().numpy().astype(float)
            solutions=[]
            for candidate in [seed]+[rng.uniform(model.low,model.high) for _ in range(10)]:
                result=model.solve(np.asarray(position),[0,1,0,0],candidate)
                if result.get('success'):
                    q=np.asarray(result['q_rad'])
                    for j in (0,3,4,5):
                        q[j]=seed[j]+(q[j]-seed[j]+math.pi)%(2*math.pi)-math.pi
                    if np.all(q>=model.low) and np.all(q<=model.high):
                        solutions.append(q)
            if not solutions:raise RuntimeError('No IK endpoint for '+str(position))
            return min(solutions,key=lambda q:np.linalg.norm((q-seed)/term.arm_speed.cpu().numpy()))

        def move(position,name):
            goal=solve(position)
            initial=qarm()[0].cpu().numpy()
            lower_bound=float(np.max(np.abs(goal-initial)/term.arm_speed.cpu().numpy()))
            report.setdefault('planned_motion',[]).append({'phase':name,'q_goal_rad':goal.tolist(),
                'velocity_only_time_lower_bound_seconds':lower_bound})
            save()
            cap=math.ceil(max(5.,2*lower_bound+4.)/core.step_dt)
            for i in range(cap):
                step(goal)
                if i>20 and float((qarm()-torch.as_tensor(goal,device=core.device)).abs().max())<.025:
                    break
            else:raise RuntimeError('Joint target tracking did not settle for '+name)
            step(goal,count=32)
            capture(name)
            return goal

        try:
            hold=qarm()[0].clone()
            before=tensor(robot.data.root_pos_w)[0].clone()
            step(hold,count=240)
            after=tensor(robot.data.root_pos_w)[0].clone()
            report['base_travel_m']=float((after-before)[:2].norm())
            p=tensor(robot.data.body_link_pose_w)[0,riser_id].cpu().numpy()
            model.set_base_pose(p[:3],[p[6],p[3],p[4],p[5]])
            expected=model.fk(qarm()[0].cpu().numpy())[:3,3]
            actual=tool_pose(robot,wrist_id)[0][0].cpu().numpy()
            report['fk_runtime_position_error_m']=float(np.linalg.norm(expected-actual))
            if report['fk_runtime_position_error_m']>.005:
                raise RuntimeError('USD FK and live tool pose disagree')
            capture('after_base_drive')
            cube=tensor(core.scene['cube'].data.root_pos_w)[0].cpu().numpy().copy()
            move(cube+np.array([0,0,.22]),'above_cube')
            grasp_q=move(cube+np.array([0,0,.045]),'pregrasp')
            step(grasp_q,closure=1.,count=150)
            capture('closed')
            # Solve each new waypoint from the measured mobile-base frame.
            lift_q=solve(cube+np.array([0,0,.25]))
            for i in range(math.ceil(15/core.step_dt)):
                step(lift_q,closure=1.)
                if i>120 and float(core._lift_hold[0])>=.75:break
            capture('lifted')
            raised=float(tensor(core.scene['cube'].data.root_pos_w)[0,2]-cube0[2])
            report['cube_rise_m']=raised
            report['scripted_grasp_success']=bool(raised>.08 and float(core._lift_hold[0])>=.5)
            step(lift_q,closure=0.,count=180)
            capture('released')
            report['cube_drop_after_release_m']=float(report['phases'][-2]['cube_world_m'][2]-
                                                        report['phases'][-1]['cube_world_m'][2])
        except Exception as error:
            report['error']=str(error);report['traceback']=traceback.format_exc()
            report['scripted_grasp_success']=False
            print('PHYSICS_DIAGNOSTIC_ERROR',traceback.format_exc(),flush=True)
        finally:
            report.update(control_steps=sample_count,simulated_seconds=sample_count*core.step_dt,
                wall_seconds=time.monotonic()-start_wall,
                max_command_reference_acceleration_rad_s2=max_reference_acc,
                first_success_simulated_seconds=first_success_time,
                max_measured_arm_velocity_rad_s=max_measured_velocity,
                max_measured_arm_acceleration_rad_s2=max_measured_acceleration,
                max_measured_arm_acceleration_after_first_second_rad_s2=max_after_settle_acceleration)
            (out/'trace.json').write_text(json.dumps(trace)+'\n')
            save()
            print('PHYSICS_DIAGNOSTIC_COMPLETE',json.dumps(report),flush=True)
            env.close()


if __name__=='__main__':main()
