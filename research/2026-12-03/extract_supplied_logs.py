"""Recover numerical training snapshots from user-supplied terminal excerpts.

Only whitelisted training metrics are exported. These excerpts are incomplete
and cannot establish the run's final outcome or episode-level success rate.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import statistics

ROOT=Path(__file__).resolve().parent
INPUTS=[
    Path('C:/Users/matza/.codex/attachments/e5943c76-e886-4914-b64c-14894e8198df/Pasted text.txt'),
    Path('C:/Users/matza/.codex/attachments/fa48dcbe-4f86-4188-b852-416c604ac563/Pasted text.txt')]
KEYS={'Total steps','Steps per second','Collection time','Learning time','Mean value loss',
      'Mean surrogate loss','Mean entropy loss','Mean reward','Mean episode length',
      'Mean action std','Iteration time','Time elapsed','ETA'}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('inputs',nargs='*',type=Path,help='Original terminal excerpts; sanitized output is included with this audit')
    args=parser.parse_args()
    rows=[];sources=[]
    for path in args.inputs or INPUTS:
        data=path.read_bytes();text=data.decode('utf-8-sig',errors='replace')
        sources.append({'attachment_id':path.parent.name,'sha256':hashlib.sha256(data).hexdigest(),
            'extension_config_warning_lines':sum("Extensions config 'extension.toml' doesn't exist" in l for l in text.splitlines())})
        current=None
        for line in text.splitlines():
            m=re.search(r'^\s*Learning iteration (\d+)/(\d+)',line)
            if m:
                if current:rows.append(current)
                current={'iteration':int(m[1]),'max_iterations':int(m[2]),'source':path.parent.name}
                continue
            if current is None:continue
            m=re.match(r'^\s*([A-Za-z_][A-Za-z_ /]*):\s*([-+0-9.eE:s]+)\s*$',line)
            if not m:continue
            key,value=m.groups()
            if key not in KEYS and not key.startswith(('Episode_Reward/','Episode_Termination/')):continue
            if key in ('Time elapsed','ETA'):current[key]=value;continue
            try:current[key]=float(value.rstrip('s'))
            except ValueError:pass
        if current:rows.append(current)
    rows.sort(key=lambda r:r['iteration'])
    latest=rows[-1] if rows else None
    result={'classification':'partial historical terminal metrics; not final-run or held-out evaluation',
        'sources':sources,'snapshots':rows,'latest_supplied_snapshot':latest,
        'known_snapshot_iteration_range':[rows[0]['iteration'],rows[-1]['iteration']] if rows else None,
        'latest_collection_share_of_iteration':latest['Collection time']/latest['Iteration time'] if latest else None,
        'all_supplied_success_metrics_zero':all(r.get('Episode_Termination/lift_success',0)==0 and
            r.get('Episode_Termination/push_success',0)==0 for r in rows),
        'notes':['Zero termination metrics in excerpts do not replace a complete episode CSV audit.',
                 'The final checkpoint and full-run outcome have not been retrieved.',
                 'At iteration index 102, 103 updates x 100 environments x 64 steps = 659200 transitions.']}
    out=ROOT/'results';out.mkdir(exist_ok=True)
    (out/'supplied_training_metrics.json').write_text(json.dumps(result,indent=2)+'\n')
    if rows:
        columns=['iteration','Total steps','Mean reward','Episode_Termination/lift_success',
            'Episode_Termination/push_success','Episode_Termination/failed','Episode_Termination/time_out',
            'Collection time','Learning time','Iteration time']
        with (out/'supplied_training_metrics.csv').open('w',newline='') as stream:
            w=csv.DictWriter(stream,fieldnames=columns,extrasaction='ignore');w.writeheader();w.writerows(rows)
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,axes=plt.subplots(1,3,figsize=(12,3.3),layout='constrained')
        x=[r['Total steps'] for r in rows]
        # Show the known snapshots only: never imply a measured trajectory
        # across the large gap between the two terminal excerpts.
        axes[0].plot(x,[r['Mean reward'] for r in rows],marker='.',linestyle='none')
        axes[0].set(ylabel='Logged mean reward',title='Reward alone is insufficient')
        axes[1].plot(x,[r['Episode_Termination/lift_success'] for r in rows],marker='o',
                     markersize=4,markerfacecolor='none',linestyle='none',label='lift')
        axes[1].plot(x,[r['Episode_Termination/push_success'] for r in rows],marker='x',
                     markersize=3,linestyle='none',label='push')
        axes[1].set(ylabel='Logged termination metric',ylim=(-.02,1),title='No success in these snapshots');axes[1].legend()
        axes[2].plot(x,[r['Collection time'] for r in rows],marker='.',linestyle='none',label='collection')
        axes[2].plot(x,[r['Learning time'] for r in rows],marker='.',linestyle='none',label='PPO optimization')
        axes[2].set(ylabel='Seconds per update',title='Collection dominates');axes[2].legend()
        for a in axes:a.set_xlabel('Collected transitions');a.grid(alpha=.2);a.ticklabel_format(axis='x',style='sci',scilimits=(0,0))
        fig.suptitle('User-supplied November 23 excerpts; each point is a recorded snapshot, gaps are unobserved',fontsize=10)
        fig.savefig(out/'supplied_training_metrics.png',dpi=200)
    print(json.dumps({'snapshots':len(rows),'latest':latest,
        'collection_share':result['latest_collection_share_of_iteration'],
        'sources':sources},indent=2))


if __name__=='__main__':main()
