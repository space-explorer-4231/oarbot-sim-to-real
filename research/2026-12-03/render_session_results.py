"""Write an evidence-only report for one completed simulation pipeline."""
import argparse
import json
from pathlib import Path


def outcome(result):
    if not result:return 'Not measured'
    count=result['episodes'];success=result['successes'];rate=result['success_rate']
    return f'{success}/{count} ({100*rate:.2f}%)' if count else 'No complete episodes'


def render(folder):
    folder=Path(folder);status=json.loads((folder/'status.json').read_text())
    config=status['configuration'];evaluation=status.get('evaluation',{})
    training_file=folder/'training_episodes.json'
    training=json.loads(training_file.read_text())['all_complete'] if training_file.exists() else None
    phase='Pipeline execution completed' if status.get('completed') else (
        'Run in progress; final outcomes are unavailable' if status.get('running') else 'Stopped before completing the pipeline')
    lines=['# Whole-body OARBot lifting pilot','',phase+'.',
        '',f"Source commit: `{status['source_commit']}`. Seed **{config['seed']}**; **{config['num_envs']} arenas**.",
        f"Configured limit: **{config['hours']:g} learning hours or {config['iterations']:,} PPO updates**, whichever comes first.",
        '', 'The shared actor controls the mobile base, six arm joints and three finger closures.',
        'Inputs are both RGB-D devices, joint measurements and internal controller memory.',
        'This run trains lifting only. Pushing, BPTT actor optimization and real-robot transfer are not completed by this pipeline.',
        '', '| Measurement | Completed lift successes |','| --- | --- |',
        '| Training episodes | '+outcome(training)+' |',
        '| Frozen policy, new starts inside training position ranges | '+outcome(evaluation.get('in_distribution'))+' |',
        '| Frozen policy, held-out cube positions and broader starts | '+outcome(evaluation.get('held_out'))+' |',
        '', 'Training reward alone is not successful grasping. Evaluation freezes policy weights and uses seed 1042.',
        'Training episodes can mix reaching and lifting lessons. The training ratio uses all complete episodes; it is not a frozen full-lift evaluation rate.',
        'The two evaluation distributions differ in both cube positions and initial base starts; their difference does not isolate one factor.',
        'One training seed and correlated parallel episodes do not establish general reliability or a causal improvement over the historical run.',
        '', '## Execution measurements','', '| Stage | Recorded span (s) | Result |','| --- | ---: | --- |']
    for stage in status['stages']:
        result='exit '+str(stage['exit_code'])
        if stage.get('stop_reason'):result+='; '+stage['stop_reason']
        lines.append(f"| {stage['stage']} | {stage['wall_seconds']:.1f} | {result} |")
        if stage.get('wall_seconds_basis'):lines.extend(['',stage['wall_seconds_basis'],''])
    if status.get('error'):lines.extend(['','Pipeline error: `'+status['error'].replace('`','')+'`.'])
    if (folder/'compute_summary.json').exists():
        lines.extend(['','[Measured GPU/shared memory, CPU, utilization, power and temperature](COMPUTE.md).'])
    if training:
        lines.extend(['',f"Training reaching-lesson completions: **{training.get('reach_subtask_successes',0)}**; these are separate from lifts."])
    if evaluation.get('reach_skill'):
        reach=evaluation['reach_skill']
        lines.extend(['',f"Frozen reaching-lesson completions: **{reach.get('reach_subtask_successes',0)}/{reach['episodes']}**.",
            'These reach the pre-grasp pose only and are not counted as successful grasps or lifts.'])
    progress=folder/'training_progress_snapshot.json'
    if status.get('running') and progress.exists():
        snapshot=json.loads(progress.read_text());counts=snapshot['all_complete']
        lines.extend(['',f"Live snapshot at `{snapshot['snapshot_utc']}`: {counts['episodes']} eligible completed episodes, {counts['successes']} lifts and {counts.get('reach_subtask_successes',0)} reaching-lesson completions.",
            'This is an incomplete progress sample, not the final training or evaluation result.'])
    checkpoint_file=folder/'checkpoint_check.json'
    if checkpoint_file.exists():
        checked=json.loads(checkpoint_file.read_text())
        lines.extend(['',f"Checkpoint inspection compared `{checked['first_checkpoint']}` with `{checked['last_checkpoint']}`: actor and critic weights are finite and changed.",
            'This confirms optimizer execution; it does not demonstrate a learned skill.'])
    lines.extend(['','## PPO settings and math','',
        'The starting settings follow Kim et al. Table 3: gamma 0.99, GAE lambda 0.95, learning rate 0.001, clipping 0.2, entropy 0.01, eight epochs, four minibatches, gradient norm 1 and 64 steps per environment.',
        'The adaptive KL schedule, 256/128/64 MLP, whole-body actions, vision features, curriculum and rewards are project adaptations.',
        '',f"Each full update collects `{config['num_envs']} × 64 = {config['num_envs']*64:,}` transitions.",
        'The [research note](../../research_findings.pdf) and [LaTeX source](../../research_findings.tex) contain the objectives, controller equations and attribution.',
        '', '## World-model prediction',''])
    prediction_file=folder/'prediction_report.json'
    if prediction_file.exists():
        prediction=json.loads(prediction_file.read_text())
        lines.extend([f"The compact observation model was fitted on {prediction['training_episodes']} training trajectories and checked on {prediction['validation_episodes']} separate trajectories.",
            'It is a project MLP prototype inspired by model-based learning, not an exact SuperMimic implementation.',
            '', '| Model | 8-step normalized MSE | 32-step normalized MSE |','| --- | ---: | ---: |'])
        for name,model in prediction['models'].items():
            cells=[]
            for horizon in ('8','32'):
                value=model['validation'].get(horizon)
                cells.append(f"{value['normalized_mse']:.6g}" if value else 'Not measured')
            lines.append('| '+name+' | '+' | '.join(cells)+' |')
        baseline=prediction['models']['action_conditioned']['validation']
        cells=[f"{baseline[h]['persistence_normalized_mse']:.6g}" if baseline.get(h) else 'Not measured' for h in ('8','32')]
        lines.append('| Persistence | '+' | '.join(cells)+' |')
        lines.extend(['',f"Minimal observation-prediction gate passed: **{prediction['prediction_gate_passed']}**.",
            'This checks observation prediction only. It does not establish accurate reward/termination models, successful imagined control, a BPTT speedup or safety.',
            'The recording marks auto-reset next observations invalid for dynamics fitting. Episode-end labels also include artificial time limits, which need separate treatment before actor BPTT.'])
    else:lines.append('A completed prediction report is unavailable. No world-model or BPTT result is claimed.')
    lines.extend(['','## Files and credit','',
        'JSON files contain measured counts and execution records. Trained checkpoints and raw camera/internal transition arrays remain on SVR2 and are not published here.',
        'Algorithms and research findings belong to their original authors: Kim et al., PPO/GAE authors, SuperMimic, Isaac Lab/RSL-RL developers and RPI Robotics.',
        'Task adaptation, implementation and analysis: Mateusz Zalewski, with OpenAI Codex assistance. No physical robot was commanded.',''])
    (folder/'README.md').write_text('\n'.join(lines),encoding='utf-8')
    scalars_file=folder/'training_metrics.json'
    if scalars_file.exists():
        rows=json.loads(scalars_file.read_text())
        if rows:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
            fig,axes=plt.subplots(1,3,figsize=(12,3.5),layout='constrained')
            def curve(ax,key,label):
                valid=[r for r in rows if key in r]
                if valid:ax.plot([r['iteration'] for r in valid],[r[key] for r in valid],label=label)
            curve(axes[0],'Mean reward','Training return');axes[0].set_ylabel('Logged mean reward')
            curve(axes[1],'Episode_Termination/lift_success','Logged lift termination metric');axes[1].set_ylabel('Training termination metric')
            curve(axes[2],'Collection time','Collection');curve(axes[2],'Learning time','Optimization');axes[2].set_ylabel('Seconds per update');axes[2].legend()
            for ax in axes:ax.set_xlabel('PPO update index');ax.grid(alpha=.2)
            fig.suptitle('Single-seed whole-body lifting pilot — training measurements')
            fig.savefig(folder/'training_metrics.png',dpi=160);plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('folder',type=Path);args=parser.parse_args();render(args.folder)
