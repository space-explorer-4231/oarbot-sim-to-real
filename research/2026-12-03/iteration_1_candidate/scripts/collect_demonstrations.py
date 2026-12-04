"""Generate simulator-teacher demonstrations for a camera/internal-state student.

The teacher uses simulator positions and numerical IK. Those values are never
recorded as student inputs. This is imitation-learning supervision, not PPO
success, and all teacher failures remain in the attempt counts.
"""
import argparse
from datetime import datetime,timezone
import hashlib
import json
import math
from pathlib import Path
import sys
import time
import numpy as np
import torch
import gymnasium as gym
from isaaclab_tasks.utils import add_launcher_args,launch_simulation,resolve_task_config,setup_preset_cli

parser=argparse.ArgumentParser()
parser.add_argument('--task',default='Oarbot-Iteration1-WholeBody-Curriculum-v0')
parser.add_argument('--num_envs',type=int,default=8)
parser.add_argument('--batches',type=int,default=4)
parser.add_argument('--seed',type=int,default=742)
parser.add_argument('--output',type=Path,default=None)
add_launcher_args(parser)
args,remaining=setup_preset_cli(parser);sys.argv=[sys.argv[0]]+remaining
import iteration_1.tasks


def main():
    if args.output is None:parser.error('--output is required to preserve demonstration data')
    from iteration_1.tasks.manager_based.iteration_1.policy_contract import policy_contract
    root=Path(__file__).resolve().parents[1];out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    if (out/'metadata.json').exists():raise ValueError('Demonstration output exists; preserve prior data')
    cfg,_=resolve_task_config(args.task,'');cfg.scene.num_envs=args.num_envs;cfg.seed=args.seed
    cfg.curriculum_stage_override=1;cfg.initial_state_stage_override=0;cfg.task_mode_override=0
    cfg.episode_length_s=20.;cfg.log_dir=str(out/'teacher_episode_log')
    # Keep simulating briefly after a successful lift to teach the student to hold.
    # Failure/time-limit terminations remain enabled; such examples are rejected.
    cfg.terminations.lift_success=None;cfg.terminations.push_success=None
    metadata={'classification':'privileged simulator teacher demonstrations for imitation; not learned task success',
        'started_utc':datetime.now(timezone.utc).isoformat(),'seed':args.seed,'num_envs':args.num_envs,
        'batches':args.batches,'episode_seconds':20,'policy_contract':policy_contract(cfg),
        'student_inputs':'existing actor observation only: both RGB-D devices, available joint states, controller memory',
        'teacher_inputs':'simulator cube/base/riser transforms, numerical IK and joint tracking',
        'randomization':'existing near-start distribution, friction/calibration/sensor noise retained',
        'selection':'successful contact lifts within20s only; every attempted demonstration is reported',
        'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'attempts':[]}
    def save():(out/'metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
    save();started=time.monotonic()
    with launch_simulation(cfg,args):
        from pxr import Usd
        from isaaclab.utils.math import quat_apply_inverse
        from iteration_1.tasks.manager_based.iteration_1.whole_body_actions import tensor
        from kinematics_diagnostic import IKPreview
        env=gym.make(args.task,cfg=cfg);core=env.unwrapped;robot=core.scene['robot']
        term=core.action_manager.get_term('whole_body');n=core.num_envs
        riser_id=robot.body_names.index('robot_arm_riser_link')
        model=IKPreview(Usd.Stage.Open(str(root/'assets/oarbot_iteration_1.usdc')))
        model.low=np.maximum(model.low,term.lo.cpu().numpy());model.high=np.minimum(model.high,term.hi.cpu().numpy())
        rng=np.random.default_rng(args.seed)
        feasibility=root.parent/'results/scripted_physics_v2.json'
        hints=[np.asarray(x['q_goal_rad']) for x in json.loads(feasibility.read_text()).get('planned_motion',[])] if feasibility.exists() else []
        def qarm():return tensor(robot.data.joint_pos)[:,term.arm_ids]
        try:
            for batch in range(args.batches):
                with torch.inference_mode():obs,_=env.reset()
                alive=torch.ones(n,dtype=torch.bool,device=core.device)
                success=torch.zeros_like(alive);success_step=torch.full((n,),-1,device=core.device)
                steps=0;observations=[];actions=[];phases=[];ik_failed=[]
                cube=tensor(core.scene['cube'].data.root_pos_w).clone()
                base_goal=cube.clone();base_goal[:,0]-=.70

                def command(goal,closure):
                    a=torch.zeros((n,12),device=core.device)
                    a[:,3:9]=term.position_action(goal);a[:,9:]=2*closure-1
                    base=tensor(robot.data.root_pos_w);quat=tensor(robot.data.root_quat_w)
                    velocity=torch.zeros((n,3),device=core.device)
                    velocity[:,:2]=((base_goal[:,:2]-base[:,:2])*.8).clamp(-.10,.10)
                    a[:,:2]=quat_apply_inverse(quat,velocity)[:,:2]/term.cfg.base_speed
                    x,y,z,w=quat.unbind(-1)
                    yaw=torch.atan2(2*(w*z+x*y),1-2*(y*y+z*z))
                    a[:,2]=-yaw*.8/term.cfg.yaw_rate
                    return a.clamp(-1,1)

                def step(goal,closure,phase):
                    nonlocal obs,steps
                    if steps>=1199:return False
                    with torch.inference_mode():
                        a=command(goal,closure)
                        observations.append(obs['policy'].cpu().numpy().astype(np.float16))
                        actions.append(a.cpu().numpy());phases.append(phase)
                        obs,_,terminated,truncated,_=env.step(a)
                    steps+=1;alive.logical_and_(~(terminated|truncated))
                    newly=alive&(core._lift_hold>=.5)&~success
                    success_step[newly]=steps;success.logical_or_(newly)
                    return bool(alive.any())

                def solve_all(positions):
                    seed=qarm().cpu().numpy().astype(float);poses=tensor(robot.data.body_link_pose_w)[:,riser_id].cpu().numpy()
                    goals=seed.copy()
                    for index in range(n):
                        if not bool(alive[index]):continue
                        p=poses[index];model.set_base_pose(p[:3],[p[6],p[3],p[4],p[5]])
                        candidates=[seed[index]]+hints+[rng.uniform(model.low,model.high) for _ in range(3)]
                        solutions=[]
                        for candidate in candidates:
                            result=model.solve(positions[index],[0,1,0,0],candidate)
                            if not result.get('success'):continue
                            q=np.asarray(result['q_rad'])
                            for j in (0,3,4,5):q[j]=seed[index,j]+(q[j]-seed[index,j]+math.pi)%(2*math.pi)-math.pi
                            if np.all(q>=model.low) and np.all(q<=model.high):
                                solutions.append(q)
                                if len(solutions)>=2:break
                        if solutions:
                            goals[index]=min(solutions,key=lambda q:np.linalg.norm((q-seed[index])/term.arm_speed.cpu().numpy()))
                        else:alive[index]=False;ik_failed.append(index)
                    return torch.as_tensor(goals,device=core.device,dtype=term._raw.dtype)

                hold=qarm().clone()
                for k in range(360):
                    if not step(hold,0.,0):break
                    error=(base_goal[:,:2]-tensor(robot.data.root_pos_w)[:,:2]).norm(dim=-1)
                    if k>=239 and bool((error[alive]<.02).all()):break
                cube=tensor(core.scene['cube'].data.root_pos_w).cpu().numpy().copy()
                for phase,height in ((1,.22),(2,.045)):
                    positions=cube+np.array([0,0,height]);goal=solve_all(positions)
                    for k in range(240):
                        if not step(goal,0.,phase):break
                        error=(qarm()-goal).abs().amax(-1)
                        if k>20 and bool((error[alive]<.025).all()):break
                    for _ in range(24):
                        if not step(goal,0.,phase):break
                for _ in range(150):
                    if not step(goal,1.,3):break
                lift_goal=solve_all(cube+np.array([0,0,.25]))
                for k in range(240):
                    if not step(lift_goal,1.,4):break
                    if k>=120 and bool((success|~alive).all()):break
                retained=(success&alive).cpu().numpy()
                for index in range(n):
                    metadata['attempts'].append({'episode_id':batch*n+index,'batch':batch,'environment':index,
                        'success':bool(retained[index]),'first_success_seconds':float(success_step[index])*core.step_dt if bool(success[index]) else None,
                        'ik_failed':index in ik_failed,'recorded_seconds':steps*core.step_dt})
                if retained.any():
                    states=np.stack(observations)[:,retained];labels=np.stack(actions)[:,retained]
                    ids=np.broadcast_to(np.arange(batch*n,(batch+1)*n)[retained],states.shape[:2])
                    phase_ids=np.broadcast_to(np.asarray(phases)[:,None],states.shape[:2])
                    np.savez_compressed(out/f'demonstrations_{batch:03d}.npz',
                        observation=states.reshape(-1,states.shape[-1]),action=labels.reshape(-1,12),
                        episode_id=ids.reshape(-1),phase=phase_ids.reshape(-1))
                metadata.update(successful_demonstrations=sum(x['success'] for x in metadata['attempts']),
                                attempted_demonstrations=len(metadata['attempts']),wall_seconds=time.monotonic()-started)
                save();print('DEMONSTRATION_BATCH',json.dumps({'batch':batch,'successes':int(retained.sum()),'attempted':n,'steps':steps}),flush=True)
        finally:
            metadata['finished_utc']=datetime.now(timezone.utc).isoformat();metadata['wall_seconds']=time.monotonic()-started
            save();env.close()
    print('DEMONSTRATIONS_COMPLETE',json.dumps(metadata),flush=True)


if __name__=='__main__':main()
