"""Sequential camera-equipped arena benchmark with a shared-memory reserve.

No PPO optimizer runs here. The result measures scripted sampling throughput,
not learned success or the final training speed. Only this launch's processes
are stopped if its timeout/memory bound is reached.
"""
import argparse
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import signal
import subprocess
import time
from processes import ROOT,active_tasks


def available_gib():
    values=dict(line.split(':',1) for line in Path('/proc/meminfo').read_text().splitlines())
    return int(values['MemAvailable'].split()[0])/(1024**2)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--counts',type=int,nargs='+',default=[16,100,1000])
    parser.add_argument('--steps',type=int,default=32)
    parser.add_argument('--timeout',type=float,default=900)
    parser.add_argument('--memory-reserve-gib',type=float,default=20)
    args=parser.parse_args()
    if active_tasks():raise SystemExit('This candidate already has an active simulator.')
    compute=subprocess.run(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],capture_output=True,text=True,check=True)
    if compute.stdout.strip():raise SystemExit('GPU compute is occupied; do not overlap the benchmark.')
    folder=ROOT/'verification/scaling';folder.mkdir(parents=True,exist_ok=True)
    report={'captured_utc':datetime.now(timezone.utc).isoformat(),'task':'Oarbot-Iteration1-Research-v0',
            'classification':'scripted camera sampling; no PPO optimizer','steps_per_mode':args.steps,
            'memory_reserve_gib':args.memory_reserve_gib,'rows':[]}
    for count in args.counts:
        result=ROOT/f'verification/setup_check/result_{count}.json'
        previous=result.stat().st_mtime if result.exists() else 0.
        log=folder/f'count_{count}.log';started=time.monotonic();minimum=available_gib()
        command=['bash','scripts/run.sh','check','--task',report['task'],'--num_envs',str(count),'--steps',str(args.steps)]
        reason=None
        with log.open('w') as f:
            child=subprocess.Popen(command,cwd=ROOT,stdin=subprocess.DEVNULL,stdout=f,
                                   stderr=subprocess.STDOUT,start_new_session=True)
            while child.poll() is None:
                time.sleep(.5);minimum=min(minimum,available_gib())
                if minimum<args.memory_reserve_gib:reason='memory reserve reached'
                elif time.monotonic()-started>args.timeout:reason='benchmark timeout'
                if reason:
                    os.killpg(child.pid,signal.SIGTERM)
                    try:child.wait(timeout=10)
                    except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()
                    break
        row={'num_envs':count,'exit_code':child.returncode,'stop_reason':reason,
             'total_wall_seconds':time.monotonic()-started,'minimum_system_available_gib':minimum}
        if child.returncode==0 and result.exists() and result.stat().st_mtime>previous:
            evidence=json.loads(result.read_text())
            row['rollout_wall_seconds']=evidence['rollout_wall_seconds']
            row['transitions']=evidence['transitions']
            row['transitions_per_second']=evidence['transitions']/evidence['rollout_wall_seconds']
            row['process_peak_rss_gib']=evidence['peak_process_rss_gib']
            row['camera_outputs']=evidence['camera_outputs']
            row['visible_fractions']={k:{n:v for n,v in mode.items() if 'visible_fraction' in n}
                                      for k,mode in evidence['modes'].items()}
        report['rows'].append(row)
        (folder/'result.json').write_text(json.dumps(report,indent=2)+'\n')
        print('SCALING_RESULT',json.dumps(row),flush=True)
        if reason or child.returncode:break


if __name__=='__main__':main()
