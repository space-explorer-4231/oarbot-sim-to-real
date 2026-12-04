"""Sequential demonstration warm start and PPO refinement after the paper pilot.

Waits without claiming the GPU. All evaluation uses frozen student weights and
the existing camera/internal observation contract, never the diagnostic teacher.
"""
import argparse
from datetime import datetime,timezone
import importlib.util
import json
import os
from pathlib import Path
import signal
import subprocess
import time
from processes import ROOT,active_tasks,request_stop


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--previous',required=True)
    parser.add_argument('--demo-envs',type=int,default=8);parser.add_argument('--demo-batches',type=int,default=8)
    parser.add_argument('--ppo-envs',type=int,default=128);parser.add_argument('--ppo-hours',type=float,default=.5)
    parser.add_argument('--fit-steps',type=int,default=3000)
    parser.add_argument('--reuse-demonstrations',type=Path)
    parser.add_argument('--controller-clock',action='store_true')
    parser.add_argument('--eval-envs',type=int,default=16)
    parser.add_argument('--eval-steps',type=int,default=2400)
    parser.add_argument('--bc-only',action='store_true',help='Finish after both frozen cloned-policy tests')
    parser.add_argument('--deadline',default='2026-12-04T05:00:00+00:00')
    args=parser.parse_args();deadline=datetime.fromisoformat(args.deadline)
    if Path(args.previous).name!=args.previous:raise ValueError('Expected preceding session directory name')
    stamp=datetime.now().strftime('%Y%m%d_%H%M%S')+'_demonstration_followup'
    out=ROOT/'verification/research_sessions'/stamp;out.mkdir(parents=True)
    status={'started_utc':datetime.now(timezone.utc).isoformat(),'supervisor_pid':os.getpid(),
        'configuration':{k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},'source_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        'scope':'Simulation demonstration teacher -> camera/internal student -> PPO refinement; not pure PPO or a BPTT result',
        'running':'waiting_previous','completed':False,'stages':[]}
    def save():
        status['updated_utc']=datetime.now(timezone.utc).isoformat()
        temp=out/'status.tmp';temp.write_text(json.dumps(status,indent=2)+'\n');temp.replace(out/'status.json')
    def remaining():return (deadline-datetime.now(timezone.utc)).total_seconds()
    def available():
        return int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')))/1024**2
    def phase(name,command,timeout,extra_env=None):
        if active_tasks():raise RuntimeError('Native project process remains; no overlapping GPU run launched')
        if remaining()<60:raise RuntimeError('Deadline reached before '+name)
        status['running']=name;save();started=time.monotonic();minimum=available();reason=None
        environment=dict(os.environ);environment.update(extra_env or {})
        limit=min(timeout,remaining())
        with (out/(name+'.log')).open('w') as stream:
            child=subprocess.Popen(command,cwd=ROOT,env=environment,stdin=subprocess.DEVNULL,
                                   stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
            while child.poll() is None:
                time.sleep(2);minimum=min(minimum,available())
                if minimum<20:reason='20 GiB memory reserve reached'
                elif time.monotonic()-started>limit:reason='phase/deadline budget reached'
                if reason:
                    native=[pid for pid,_ in active_tasks() if os.getpgid(pid)==child.pid]
                    if native:request_stop(set(native))
                    else:os.killpg(child.pid,signal.SIGTERM)
                    try:child.wait(timeout=60)
                    except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGTERM);child.wait(timeout=15)
                    break
                (out/'heartbeat.json').write_text(json.dumps({'stage':name,'elapsed_seconds':time.monotonic()-started,
                    'available_gib':available(),'native_pid':child.pid,'utc':datetime.now(timezone.utc).isoformat()})+'\n')
        row={'stage':name,'command':command,'exit_code':child.returncode,'stop_reason':reason,'wall_seconds':time.monotonic()-started,
             'minimum_available_gib':minimum};status['stages'].append(row);save()
        print('FOLLOWUP_STAGE',json.dumps(row),flush=True)
        if child.returncode or reason:raise RuntimeError(name+' failed/stopped: '+str(row))
    save();print('FOLLOWUP_WAITING',stamp,flush=True)
    try:
        previous_file=ROOT/'verification/research_sessions'/args.previous/'status.json'
        while True:
            if remaining()<(900 if args.controller_clock else 1800):
                raise RuntimeError('Not enough time remains for a measured follow-up')
            previous=json.loads(previous_file.read_text())
            if previous.get('cancelled'):raise RuntimeError('Previous session was cancelled; follow-up not launched')
            if not previous.get('running'):break
            time.sleep(10)
        if active_tasks():raise RuntimeError('Previous native phase is still exiting; follow-up not launched')
        occupied=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
        if occupied:raise RuntimeError('GPU occupied by another process; follow-up not launched')
        checkpoint=previous.get('checkpoint') or previous.get('previous_checkpoint')
        if not checkpoint or not Path(checkpoint).is_file():raise RuntimeError('No preserved PPO checkpoint for actor contract template')
        status['previous_checkpoint']=checkpoint
        status['running']='starting';save()
        with (out/'compute_monitor.log').open('w') as stream:
            subprocess.Popen(['python3','-u','scripts/compute_monitor.py','--session',stamp],cwd=ROOT,
                stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
        dataset=args.reuse_demonstrations.resolve() if args.reuse_demonstrations else out/'demonstrations'
        if not args.reuse_demonstrations:
            phase('demonstrations',['bash','scripts/run.sh','demo','--num_envs',str(args.demo_envs),
                '--batches',str(args.demo_batches),'--seed','742','--output',str(dataset)],2400)
        else:
            status['reused_demonstrations']=str(dataset);save()
        teacher=json.loads((dataset/'metadata.json').read_text());status['teacher_attempts']=teacher['attempted_demonstrations']
        status['teacher_successes']=teacher['successful_demonstrations'];save()
        if teacher['successful_demonstrations']<6:raise RuntimeError('Too few successful teacher demonstrations; no student competence claimed')
        student=out/'student'
        phase('behavior_cloning',['/opt/isaaclab/_isaac_sim/python.sh','scripts/fit_imitation.py',str(dataset),
            '--template',str(checkpoint),'--output',str(student),'--steps',str(args.fit_steps)]
            +(['--controller-clock'] if args.controller_clock else []),1200)
        spec=importlib.util.spec_from_file_location('followup_episode_analysis',ROOT.parent/'analyze_episodes.py')
        analysis=importlib.util.module_from_spec(spec);spec.loader.exec_module(analysis)
        task='Oarbot-Iteration1-WholeBody-Clock-v0' if args.controller_clock else 'Oarbot-Iteration1-WholeBody-Curriculum-v0'
        eval_task='Oarbot-Iteration1-WholeBody-Clock-Eval-v0' if args.controller_clock else 'Oarbot-Iteration1-WholeBody-Curriculum-Eval-v0'
        status['evaluation']={}
        def evaluate(label,model,held_out=False):
            run=Path(model).parent;folder=run/'evaluation'
            before=set(folder.glob('*')) if folder.exists() else set()
            phase(label,['bash','scripts/run.sh','play','--task',eval_task if held_out else task,
                '--num_envs',str(args.eval_envs),'--checkpoint',str(model),'--steps',str(args.eval_steps),'--seed','1042','--no-watch',
                'env.task_mode_override=0','env.curriculum_stage_override=1',
                'env.initial_state_stage_override=0'],900)
            created=set(folder.glob('*'))-before
            if len(created)!=1:raise RuntimeError('Ambiguous frozen-policy evaluation folder')
            result,_=analysis.analyze(created.pop()/'episodes.csv',args.eval_envs)
            result['classification']='frozen camera/internal student evaluation; no teacher at inference'
            result['held_out_cube_positions']=held_out;result['initial_base_distribution']='near-start training range'
            result['cautions']=[x for x in result['cautions'] if not x.startswith('Training episodes')]
            (out/(label+'.json')).write_text(json.dumps(result,indent=2)+'\n')
            status['evaluation'][label]=result['all_complete'];save()
        evaluate('bc_in_distribution',student/'model_bc.pt')
        evaluate('bc_held_out',student/'model_bc.pt',True)
        if args.bc_only:
            status['checkpoint']=str(student/'model_bc.pt')
            status['completed']=True;status['running']=None;save()
            print('FOLLOWUP_COMPLETE_BC_ONLY',str(out),flush=True)
            return
        evaluation_reserve=600 if args.controller_clock else 900
        budget=min(args.ppo_hours,max(0,(remaining()-evaluation_reserve)/3600))
        if budget<.1:raise RuntimeError('Demonstration student evaluated; insufficient time for PPO refinement plus final evaluation')
        run_name='demo_refine_'+stamp
        phase('ppo_refinement',['bash','scripts/research_train.sh','--task',task,'--num_envs',str(args.ppo_envs),
            '--hours',str(budget),'--max_iterations','1000','--run_name',run_name,
            '--bc_checkpoint',str(student/'model_bc.pt'),'--seed','42',
            'env.task_mode_override=0','env.curriculum_stage_override=1','env.initial_state_stage_override=0',
            'agent.algorithm.gamma=0.997','agent.algorithm.learning_rate=0.0001',
            'agent.algorithm.entropy_coef=0.001','agent.algorithm.schedule=fixed'],budget*3600+600,
            {'OARBOT_MODEL_DATA_ENVS':'8'})
        runs=list((ROOT/'logs/rsl_rl/oarbot_iteration_1_research').glob('*'+run_name))
        if len(runs)!=1:raise RuntimeError('Could not identify refinement checkpoint')
        final=max(runs[0].glob('model_*.pt'),key=lambda p:p.stat().st_mtime)
        status['checkpoint']=str(final);status['training_run']=str(runs[0]);save()
        result,_=analysis.analyze(runs[0]/'episodes.csv',args.ppo_envs)
        (out/'refinement_training.json').write_text(json.dumps(result,indent=2)+'\n')
        evaluate('ppo_refined_in_distribution',final)
        evaluate('ppo_refined_held_out',final,True)
        status['completed']=True;status['running']=None;save()
        print('FOLLOWUP_COMPLETE',str(out),flush=True)
    except Exception as error:
        status['error']=str(error);status['running']=None;save();raise


if __name__=='__main__':main()
