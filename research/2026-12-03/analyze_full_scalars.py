"""Export the full recovered historical run without server paths/process data."""
import argparse
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('audit',type=Path)
    parser.add_argument('--output',type=Path,default=Path(__file__).parent/'results')
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    audit=json.loads(args.audit.read_text());scalars=audit['scalars']
    with (args.output/'baseline_full_scalars.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['tag','step','value'])
        for tag,rows in scalars.items():
            w.writerows((tag,r['step'],r['value']) for r in rows)
    fig,axes=plt.subplots(2,2,figsize=(10,6),layout='constrained')
    def plot(ax,tag,label):
        rows=scalars[tag];ax.plot([r['step'] for r in rows],[r['value'] for r in rows],label=label)
        ax.set_xlabel('PPO update index');ax.grid(alpha=.2)
    plot(axes[0,0],'Train/mean_reward','Training reward');axes[0,0].set_ylabel('Logged mean episode return')
    for mode in ('lift','push'):
        plot(axes[0,1],f'Episode_Termination/{mode}_success',mode)
    axes[0,1].set_ylim(-.02,1.02);axes[0,1].set_ylabel('Logged termination metric');axes[0,1].legend()
    for label,tag in [('Collection','Perf/collection_time'),('Optimization','Perf/learning_time')]:
        plot(axes[1,0],tag,label)
    axes[1,0].set_ylabel('Seconds per update');axes[1,0].legend()
    plot(axes[1,1],'Loss/learning_rate','Adaptive PPO learning rate')
    axes[1,1].set_ylabel('Learning rate');axes[1,1].set_yscale('log')
    fig.suptitle('Recovered Nov 23 run: reward rose, but no completed task success')
    fig.savefig(args.output/'baseline_full_scalars.png',dpi=160);plt.close(fig)
    print(json.dumps({'updates':len(scalars['Train/mean_reward']),
                      'last_update_index':scalars['Train/mean_reward'][-1]['step'],
                      'scalar_tags':len(scalars)}))


if __name__=='__main__':main()
