"""Sample this project's compute without creating a CUDA context.

DGX Spark has unified memory. Per-process NVIDIA memory, process RSS, and system
memory pressure overlap and must not be added or labelled dedicated VRAM.
"""
import argparse
import csv
from datetime import datetime,timezone
import json
import math
import os
from pathlib import Path
import subprocess
import time
from processes import ROOT,active_tasks

GPU_FIELDS=['utilization.gpu','utilization.memory','memory.total','memory.used',
            'temperature.gpu','power.draw','clocks.sm']


def number(value):
    try:
        x=float(value.strip())
        return x if math.isfinite(x) else None
    except ValueError:return None


def gpu_sample(pids):
    result={}
    try:
        command=['nvidia-smi','--query-gpu='+','.join(GPU_FIELDS),'--format=csv,noheader,nounits']
        p=subprocess.run(command,capture_output=True,text=True,timeout=3,check=True)
        values=next(csv.reader(p.stdout.splitlines()))
        for key,value in zip(GPU_FIELDS,values):result['gpu_'+key.replace('.','_')]=number(value)
        command=['nvidia-smi','--query-compute-apps=pid,used_memory','--format=csv,noheader,nounits']
        p=subprocess.run(command,capture_output=True,text=True,timeout=3,check=True)
        known=[];unknown=0
        for row in csv.reader(p.stdout.splitlines()):
            if len(row)!=2:continue
            if int(row[0].strip()) not in pids:continue
            value=number(row[1])
            if value is None:unknown+=1
            else:known.append(value/1024)
        result['project_nvidia_reported_memory_gib']=sum(known) if known and not unknown else None
        result['project_gpu_processes_reported']=len(known)+unknown
    except (OSError,subprocess.SubprocessError,ValueError,StopIteration):
        result['nvidia_query_failed']=True
    return result


def cpu_counters():
    values=[int(x) for x in Path('/proc/stat').read_text().splitlines()[0].split()[1:9]]
    return sum(values),values[3]+values[4]


def process_sample(pids):
    ticks=0;rss=0;live=[]
    for pid in pids:
        try:
            # comm in /proc/stat may contain spaces/parentheses.
            fields=(Path('/proc')/str(pid)/'stat').read_text().rsplit(')',1)[1].split()
            ticks+=int(fields[11])+int(fields[12])
            rss+=int(fields[21])*os.sysconf('SC_PAGE_SIZE')
            live.append(pid)
        except (OSError,ValueError,IndexError):continue
    return ticks,rss/1024**3,live


def weighted_summary(rows):
    """Trapezoid averages over available endpoints; gaps remain missing."""
    keys=sorted({k for r in rows for k,v in r.items() if isinstance(v,(int,float)) and not isinstance(v,bool) and k not in ('elapsed_seconds',)})
    result={}
    for key in keys:
        valid=[r[key] for r in rows if r.get(key) is not None]
        if not valid:continue
        area=duration=0.
        for a,b in zip(rows,rows[1:]):
            if a.get(key) is None or b.get(key) is None:continue
            dt=b['elapsed_seconds']-a['elapsed_seconds']
            area+=(a[key]+b[key])*.5*dt;duration+=dt
        result[key]={'time_weighted_average':area/duration if duration else None,
                     'minimum':min(valid),'maximum':max(valid),'samples':len(valid),
                     'covered_seconds':duration}
    return result


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--session',required=True)
    parser.add_argument('--interval',type=float,default=5.)
    parser.add_argument('--max-hours',type=float,default=4.5)
    args=parser.parse_args()
    if Path(args.session).name!=args.session:raise ValueError('Expected session directory name')
    out=ROOT/'verification/research_sessions'/args.session
    if not (out/'status.json').exists():raise ValueError('Session not found')
    path=out/'compute_samples.jsonl'
    if path.exists():raise ValueError('Monitor samples already exist; do not overwrite evidence')
    rows=[];start=time.monotonic();previous_cpu=None;previous_process=None
    with path.open('x') as stream:
        while time.monotonic()-start<args.max_hours*3600:
            now=time.monotonic();status=json.loads((out/'status.json').read_text())
            pids={pid for pid,_ in active_tasks()}
            mem={k:int(v.split()[0]) for k,v in (x.split(':',1) for x in Path('/proc/meminfo').read_text().splitlines())}
            row={'utc':datetime.now(timezone.utc).isoformat(),'elapsed_seconds':now-start,
                 'phase':status.get('running'),'system_available_gib':mem['MemAvailable']/1024**2,
                 'system_total_minus_available_gib':(mem['MemTotal']-mem['MemAvailable'])/1024**2,
                 'system_total_minus_free_gib':(mem['MemTotal']-mem['MemFree'])/1024**2}
            total,idle=cpu_counters()
            if previous_cpu:
                dticks=total-previous_cpu[0]
                row['system_cpu_busy_percent']=100*(1-(idle-previous_cpu[1])/dticks) if dticks else None
            previous_cpu=(total,idle)
            ticks,rss,live=process_sample(pids)
            row['project_process_rss_gib']=rss;row['project_pids']=live
            if previous_process and set(live)==previous_process[2]:
                row['project_cpu_percent_one_core']=100*(ticks-previous_process[0])/os.sysconf('SC_CLK_TCK')/(now-previous_process[1])
            previous_process=(ticks,now,set(live))
            row.update(gpu_sample(pids));stream.write(json.dumps(row)+'\n');stream.flush();rows.append(row)
            summary={'classification':'Observed compute monitoring segment; startup and earlier training were not sampled',
                     'memory_semantics':'GB10 unified memory; per-process NVIDIA allocation, RSS and system pressure overlap; device total/used may be unavailable. Do not sum these or call them dedicated VRAM.',
                     'sampling_started_utc':rows[0]['utc'],'sampling_ended_utc':row['utc'],
                     'observed_seconds':row['elapsed_seconds'],'samples':len(rows),
                     'overall':weighted_summary(rows),
                     'by_phase':{phase:weighted_summary([r for r in rows if r['phase']==phase])
                                 for phase in sorted({r['phase'] for r in rows if r['phase']})}}
            temp=out/'compute_summary.tmp';temp.write_text(json.dumps(summary,indent=2)+'\n');temp.replace(out/'compute_summary.json')
            if not status.get('running') and (status.get('completed') or status.get('error')):break
            time.sleep(max(.1,args.interval-(time.monotonic()-now)))


if __name__=='__main__':main()
