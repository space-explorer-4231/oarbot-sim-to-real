"""Summarize actual episode CSVs without treating shaping rewards as success."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics


def wilson(successes, count, z=1.959963984540054):
    if not count:return None
    p=successes/count;denom=1+z*z/count
    center=(p+z*z/(2*count))/denom
    half=z*math.sqrt(p*(1-p)/count+z*z/(4*count*count))/denom
    return [max(0,center-half),min(1,center+half)]


def summarize(rows):
    outcomes=Counter(r['outcome'] for r in rows)
    finite_errors=[float(r['min_tool_error_m']) for r in rows if math.isfinite(float(r['min_tool_error_m']))]
    n=len(rows);k=outcomes['success']
    result={'episodes':n,'outcomes':dict(outcomes),'successes':k,
        'reach_subtask_successes':outcomes['reach_subtask_success'],
        'success_rate':k/n if n else None,'wilson_95_descriptive':wilson(k,n),
        'median_min_tool_error_m':statistics.median(finite_errors) if finite_errors else None,
        'median_episode_seconds':statistics.median(float(r['seconds_recorded']) for r in rows) if n else None,
        'collision_frame_fraction':sum(float(r['collision_frames']) for r in rows)/
            max(1,sum(float(r['steps_recorded']) for r in rows))}
    for key in ('down_axis_angle_at_closest_rad','peak_cube_rise_m','peak_contact_fingers',
                'max_reach_hold_seconds','max_lift_hold_seconds'):
        values=[float(r[key]) for r in rows if r.get(key) and math.isfinite(float(r[key]))]
        if values:result['median_'+key]=statistics.median(values)
    return result


def analyze(path, num_envs, legacy_stage_labels=False):
    with Path(path).open(newline='') as stream:rows=list(csv.DictReader(stream))
    excluded=Counter();kept=[]
    for original in rows:
        r=dict(original)
        if bool(int(float(r['warm_start']))):excluded['partial_warm_start']+=1;continue
        if r['outcome']=='manual_reset':excluded['manual_reset']+=1;continue
        if r['outcome'] not in ('success','failure','timeout','reach_subtask_success'):
            excluded['unknown_outcome']+=1;continue
        if float(r['steps_recorded'])<=0:excluded['no_recorded_steps']+=1;continue
        if legacy_stage_labels:
            # Original logger writes the stage at episode END. Infer its start
            # from recorded length; retain the original label for transparency.
            r['reported_end_stage']=r['curriculum_stage']
            start=max(0,int(r['control_step'])-int(float(r['steps_recorded'])))
            transitions=start*num_envs
            r['curriculum_stage']=str(0 if transitions<250000 else 1 if transitions<1000000 else 2)
        kept.append(r)
    groups=defaultdict(list)
    for r in kept:groups[(r['mode'],r['curriculum_stage'])].append(r)
    by_mode={mode:summarize([r for r in kept if r['mode']==mode]) for mode in ('lift','push')}
    report={'input':str(path),'sha256':hashlib.sha256(Path(path).read_bytes()).hexdigest(),
        'num_envs':num_envs,'rows':len(rows),'excluded':dict(excluded),'all_complete':summarize(kept),
        'by_mode':by_mode,
        'by_mode_and_start_stage':{f'{m}/stage{s}':summarize(g) for (m,s),g in sorted(groups.items())},
        'max_recorded_control_step':max((int(r['control_step']) for r in rows),default=0),
        'stage_labels_inferred_from_legacy_clock':legacy_stage_labels,
        'cautions':['Training episodes are not held-out evaluation.',
            'Wilson intervals describe episode counts under an independence assumption; they do not replace multiple training seeds.',
            'A low reaching error is not a completed grasp, lift or push.',
            'Absent episode data cannot establish a success rate.']}
    return report,kept


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('csv',type=Path)
    parser.add_argument('--num-envs',type=int,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--legacy-stage-labels',action='store_true')
    args=parser.parse_args()
    report,rows=analyze(args.csv,args.num_envs,args.legacy_stage_labels)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    if rows:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,axes=plt.subplots(1,2,figsize=(9,3.4),layout='constrained')
        for mode in ('lift','push'):
            samples=sorted([r for r in rows if r['mode']==mode],key=lambda r:int(r['control_step']))
            points=[]
            for i in range(0,len(samples),100):
                batch=samples[i:i+100]
                points.append((int(batch[-1]['control_step'])*args.num_envs,
                    sum(r['outcome']=='success' for r in batch)/len(batch),
                    statistics.median(float(r['min_tool_error_m']) for r in batch)))
            if points:
                x,y,d=zip(*points)
                axes[0].plot(x,y,marker='.',label=mode)
                axes[1].plot(x,d,marker='.',label=mode)
        axes[0].set(ylabel='Observed success fraction',xlabel='Collected transitions',ylim=(-.02,1.02))
        axes[1].set(ylabel='Median minimum tool error (m)',xlabel='Collected transitions')
        for axis in axes:axis.legend();axis.grid(alpha=.2)
        fig.suptitle('Complete recorded episodes, batches of at most 100; training data')
        fig.savefig(args.output.with_suffix('.png'),dpi=200)
    print(json.dumps(report['all_complete'],indent=2))


if __name__=='__main__':main()
