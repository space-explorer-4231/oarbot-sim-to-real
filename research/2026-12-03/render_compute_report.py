"""Render measured compute samples, preserving Spark's unified-memory semantics."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import numpy as np


def render(folder):
    folder=Path(folder);summary=json.loads((folder/'compute_summary.json').read_text())
    raw=[]
    for line in (folder/'compute_samples.jsonl').read_text().splitlines():
        try:
            row=json.loads(line)
            if row['elapsed_seconds']<=summary['observed_seconds']+.001:raw.append(row)
        except json.JSONDecodeError:continue
    buckets=defaultdict(list)
    for row in raw:buckets[int(row['elapsed_seconds']//60)].append(row)
    keys=['project_nvidia_reported_memory_gib','project_process_rss_gib','system_available_gib',
          'system_total_minus_available_gib','gpu_utilization_gpu','project_cpu_percent_one_core',
          'system_cpu_busy_percent','gpu_power_draw','gpu_temperature_gpu','gpu_clocks_sm']
    trend=[]
    for minute,rows in sorted(buckets.items()):
        row={'elapsed_minutes':float(np.mean([r['elapsed_seconds'] for r in rows]))/60,
             'phase':rows[-1].get('phase')}
        for key in keys:
            values=[r[key] for r in rows if r.get(key) is not None]
            if values:row[key]=float(np.mean(values))
        trend.append(row)
    (folder/'compute_metrics.json').write_text(json.dumps({'bin_seconds':60,'description':'Means within observed one-minute bins; averages in compute_summary are time-weighted from original samples','rows':trend},indent=2)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(3,2,figsize=(12,10),layout='constrained')
    def line(ax,key,label,scale=1):
        rows=[r for r in trend if key in r]
        if rows:ax.plot([r['elapsed_minutes'] for r in rows],[r[key]*scale for r in rows],label=label)
    line(axes[0,0],'project_nvidia_reported_memory_gib','NVIDIA process allocation')
    line(axes[0,0],'project_process_rss_gib','Process RSS')
    line(axes[0,0],'system_total_minus_available_gib','System total minus available')
    axes[0,0].set(title='Overlapping memory measures; do not add',ylabel='GiB');axes[0,0].legend(fontsize=8)
    axes[0,0].set_ylim(bottom=0)
    line(axes[0,1],'system_available_gib','System available')
    axes[0,1].set(title='Shared system memory headroom',ylabel='GiB')
    headroom=[r['system_available_gib'] for r in trend if 'system_available_gib' in r]
    axes[0,1].set_ylim(0,max(headroom)*1.2 if headroom else 128)
    line(axes[1,0],'gpu_utilization_gpu','Reported GPU utilization')
    line(axes[1,0],'system_cpu_busy_percent','System CPU busy')
    axes[1,0].set(title='Reported utilization',ylabel='Percent',ylim=(0,100));axes[1,0].legend(fontsize=8)
    line(axes[1,1],'project_cpu_percent_one_core','Project CPU cores',.01)
    axes[1,1].set(title='Project CPU time / elapsed time',ylabel='Equivalent fully used CPU cores')
    axes[1,1].set_ylim(bottom=0)
    line(axes[2,0],'gpu_power_draw','NVIDIA reported power')
    axes[2,0].set(title='GPU/device power reading; not wall power',ylabel='Watts')
    axes[2,0].set_ylim(bottom=0)
    line(axes[2,1],'gpu_temperature_gpu','Reported GPU temperature')
    axes[2,1].set(title='Reported GPU temperature',ylabel='Degrees C')
    axes[2,1].set_ylim(0,100)
    for ax in axes.flat:ax.set_xlabel('Minutes since monitoring started');ax.grid(alpha=.2)
    fig.suptitle('OARBot observed compute segment — one-minute bins, unified-memory GB10')
    fig.savefig(folder/'compute_usage.png',dpi=150);plt.close(fig)
    rows=['# Measured compute','',summary['classification']+'.',
        '',f"Monitoring began `{summary['sampling_started_utc']}` and ended `{summary['sampling_ended_utc']}`.",
        f"Observed duration: **{summary['observed_seconds']/60:.1f} minutes**; **{summary['samples']} samples**.",
        '', '**Memory is unified on Spark.** NVIDIA process allocation, process RSS and system memory pressure overlap. They are not additive; device-wide dedicated VRAM usage was unavailable.',
        '', '| Measurement | Time-weighted average | Maximum |','| --- | ---: | ---: |']
    for key,label,unit in [('project_nvidia_reported_memory_gib','NVIDIA-reported project GPU allocation','GiB'),
        ('project_process_rss_gib','Project process RSS','GiB'),('system_total_minus_available_gib','System total minus available memory','GiB'),
        ('gpu_utilization_gpu','NVIDIA GPU utilization','%'),('project_cpu_percent_one_core','Project CPU use (100%=one core)','%'),
        ('gpu_power_draw','NVIDIA power reading','W'),('gpu_temperature_gpu','GPU temperature','C')]:
        value=summary['overall'].get(key)
        if value and value['time_weighted_average'] is not None:
            rows.append(f"| {label} | {value['time_weighted_average']:.2f} {unit} | {value['maximum']:.2f} {unit} |")
        else:rows.append(f'| {label} | Unavailable | Unavailable |')
    power=summary['overall'].get('gpu_power_draw')
    if power and power['time_weighted_average'] is not None:
        rows+=['',f"Integrated NVIDIA power reading over covered samples: **{power['time_weighted_average']*power['covered_seconds']/3600:.2f} Wh**. This excludes unsampled time and is not total computer wall energy."]
    rows+=['','![Observed compute plots](compute_usage.png)','',
        'Averages use trapezoidal time integration over valid adjacent samples. Missing readings remain unavailable rather than becoming zero.',
        'The graph uses one-minute bins; the summary retains extrema from the original sampling interval. GPU utilization is the driver reading and does not independently identify the rendering/physics bottleneck.',
        'Per-phase summaries and measurement coverage are in compute_summary.json. This monitored segment cannot reconstruct earlier VRAM or startup averages.','']
    (folder/'COMPUTE.md').write_text('\n'.join(rows),encoding='utf-8')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('folder',type=Path);args=parser.parse_args();render(args.folder)
