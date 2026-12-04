"""Bounded simulation-only PPO pilot, frozen evaluation and model-prediction audit.

Runs sequentially on one GPU and survives an SSH disconnect. It never commands
ROS hardware and never claims a successful policy merely because training ran.
"""
import argparse
from datetime import datetime,timezone
import importlib.util
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from processes import ROOT,active_tasks,request_stop


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--num-envs',type=int,default=256)
    parser.add_argument('--hours',type=float,default=3.)
    parser.add_argument('--iterations',type=int,default=1000)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--eval-envs',type=int,default=64)
    parser.add_argument('--eval-steps',type=int,default=2400)
    parser.add_argument('--model-steps',type=int,default=1000)
    parser.add_argument('--task',default='Oarbot-Iteration1-WholeBody-Curriculum-v0')
    parser.add_argument('--eval-task',default='Oarbot-Iteration1-WholeBody-Curriculum-Eval-v0')
    parser.add_argument('--memory-reserve-gib',type=float,default=20.)
    args=parser.parse_args()
    if active_tasks():raise SystemExit('This project already has an active native task')
    compute=subprocess.run(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],capture_output=True,text=True,check=True)
    if compute.stdout.strip():raise SystemExit('GPU compute is occupied; do not overlap this research session')
    stamp=datetime.now().strftime('%Y%m%d_%H%M%S')
    out=ROOT/'verification/research_sessions'/stamp;out.mkdir(parents=True,exist_ok=True)
    research=ROOT.parent
    status={'started_utc':datetime.now(timezone.utc).isoformat(),'supervisor_pid':os.getpid(),'configuration':vars(args),
            'scope':'single-seed whole-body lifting with a separately logged reaching lesson; pushing and actor BPTT are not run',
            'source_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
            'stages':[],'completed':False}
    def save():
        status['updated_utc']=datetime.now(timezone.utc).isoformat()
        (out/'status.json').write_text(json.dumps(status,indent=2)+'\n')
    def memory():
        row=next(x for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:'))
        return int(row.split()[1])/(1024**2)
    def phase(name,command,timeout,extra_env=None):
        status['running']=name;save();started=time.monotonic();minimum=memory();reason=None
        environment=dict(os.environ);environment.update(extra_env or {})
        with (out/(name+'.log')).open('w') as f:
            child=subprocess.Popen(command,cwd=ROOT,env=environment,stdin=subprocess.DEVNULL,
                                   stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
            while child.poll() is None:
                time.sleep(2);minimum=min(minimum,memory())
                if minimum<args.memory_reserve_gib:reason='memory reserve reached'
                elif time.monotonic()-started>timeout:reason='phase timeout'
                if reason:
                    # Signal only this project's native leaf, preserving the
                    # trainer's checkpoint-saving KeyboardInterrupt handler.
                    native=[t for t in active_tasks() if os.getpgid(t[0])==child.pid]
                    if native:
                        request_stop({pid for pid,path in native})
                    else:os.killpg(child.pid,signal.SIGTERM)
                    try:child.wait(timeout=60)
                    except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGTERM);child.wait(timeout=15)
                    break
                (out/'heartbeat.json').write_text(json.dumps({'stage':name,'elapsed_seconds':time.monotonic()-started,
                    'available_gib':memory(),'native_pid':child.pid,'utc':datetime.now(timezone.utc).isoformat()})+'\n')
        row={'stage':name,'exit_code':child.returncode,'stop_reason':reason,
             'wall_seconds':time.monotonic()-started,'minimum_available_gib':minimum}
        status['stages'].append(row);save()
        print('RESEARCH_SESSION_STAGE',json.dumps(row),flush=True)
        if child.returncode or reason:raise RuntimeError(name+' failed or stopped: '+str(row))
    try:
        run_name=f'lift_pilot_hires{args.num_envs}_s{args.seed}_{stamp}'
        phase('ppo',['bash','scripts/research_train.sh','--task',args.task,
            '--num_envs',str(args.num_envs),'--max_iterations',str(args.iterations),'--hours',str(args.hours),
            '--seed',str(args.seed),'--run_name',run_name,'env.task_mode_override=0'],
            args.hours*3600+1200,{'OARBOT_MODEL_DATA_ENVS':'16'})
        runs=sorted((ROOT/'logs/rsl_rl/oarbot_iteration_1_research').glob('*'+run_name))
        if len(runs)!=1:raise RuntimeError('Could not identify one new training run')
        run=runs[0];status['training_run']=str(run)
        checkpoints=list(run.glob('model_*.pt'))
        checkpoint=max(checkpoints,key=lambda p:p.stat().st_mtime)
        status['checkpoint']=str(checkpoint);save()
        spec=importlib.util.spec_from_file_location('session_episode_analysis',research/'analyze_episodes.py')
        analysis=importlib.util.module_from_spec(spec);spec.loader.exec_module(analysis)
        if (run/'episodes.csv').exists():
            result,_=analysis.analyze(run/'episodes.csv',args.num_envs)
            (out/'training_episodes.json').write_text(json.dumps(result,indent=2)+'\n')
        status['evaluation']={}
        for label,task,overrides in (
            ('in_distribution',args.task,['env.curriculum_stage_override=1','env.initial_state_stage_override=0']),
            ('held_out',args.eval_task,[]),
            ('reach_skill',args.task,['env.curriculum_stage_override=0','env.initial_state_stage_override=0'])):
            before=set((run/'evaluation').glob('*')) if (run/'evaluation').exists() else set()
            phase('eval_'+label,['bash','scripts/run.sh','play','--task',task,'--num_envs',str(args.eval_envs),
                '--checkpoint',str(checkpoint),'--steps',str(args.eval_steps),'--seed','1042','--no-watch',
                'env.task_mode_override=0']+overrides,1800)
            created=set((run/'evaluation').glob('*'))-before
            if len(created)!=1:raise RuntimeError('Ambiguous evaluation folder')
            folder=created.pop()
            result,_=analysis.analyze(folder/'episodes.csv',args.eval_envs)
            result['classification']='frozen policy '+label+' evaluation; no policy updates'
            result['cautions']=[x for x in result['cautions'] if not x.startswith('Training episodes')]
            (out/('evaluation_'+label+'.json')).write_text(json.dumps(result,indent=2)+'\n')
            status['evaluation'][label]=result['all_complete'];save()
        phase('world_model_prediction',['/opt/isaaclab/_isaac_sim/python.sh',str(research/'fit_world_model.py'),
            str(run/'world_model_data'),'--output',str(out/'world_model'),'--device','cuda',
            '--steps',str(args.model_steps),'--max-chunks','16'],1800)
        model_report=json.loads((out/'world_model/prediction_report.json').read_text())
        status['world_model_prediction_gate_passed']=model_report['prediction_gate_passed']
        status['bptt_actor_trained']=False
        status['completed']=True;status['running']=None;save()
        print('RESEARCH_SESSION_COMPLETE',str(out),flush=True)
    except Exception as error:
        status['error']=str(error);status['running']=None;save()
        raise


if __name__=='__main__':main()
