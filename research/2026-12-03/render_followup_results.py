"""Report a measured imitation/PPO intervention without relabelling its teacher."""
import argparse
import json
import math
from pathlib import Path


def render(folder):
    folder=Path(folder);status=json.loads((folder/'status.json').read_text())
    def read(name):
        p=folder/name
        return json.loads(p.read_text()) if p.exists() else None
    lines=['# Demonstration warm start and PPO refinement','',
        'Pipeline execution completed.' if status.get('completed') else ('Queued; waiting for the preceding pilot and its evaluations to finish.' if status.get('running')=='waiting_previous' else ('Run in progress.' if status.get('running') else 'Pipeline stopped before completion.')),
        '',f"Source commit: `{status['source_commit']}`.",
        '', 'This intervention adds successful simulator demonstrations to the paper-inspired PPO setup. It is not a pure-PPO versus BPTT comparison.',
        'The demonstration teacher queries simulator poses and numerical IK. The learned student receives only the existing two-camera, joint-sensor and controller-memory observation.',
        'Every frozen evaluation runs the neural student without the teacher. Base, six arm joints and three finger closures remain controllable.',
        '', '## What changed','', '| Factor | Original pilot | This intervention |', '| --- | --- | --- |',
        '| Successful demonstrations | None | Simulator teacher, failures retained in attempt counts |',
        '| Actor initialization | Random | Supervised demonstration fit, then actor-only PPO warm start |',
        '| Action standard deviation | Initially 0.35 | Initially 0.05, bounded to [0.02,0.20] during refinement |',
        '| Discount | 0.99 | 0.997 for the longer task |',
        '| PPO learning rate | 0.001, adaptive | 0.0001, fixed for refinement |',
        '| Entropy coefficient | 0.01 | 0.001 during refinement |',
        '| Goal | Success-gated reaching then lifting | Full lift from near starts |',
        '', 'These factors change together. Results cannot identify which factor caused any difference or establish algorithm superiority.',
        '', '## Demonstration collection','']
    teacher=read('teacher_metadata.json')
    if teacher:
        lines.extend([f"Teacher contact-lift successes: **{teacher.get('successful_demonstrations',0)}/{teacher.get('attempted_demonstrations',len(teacher.get('attempts',[])))}** attempted demonstrations.",
            'These are scripted teacher outcomes, not learned successes. Successful examples within the 20-second limit are retained for supervision; failed attempts remain in the report.'])
    else:lines.append('No completed demonstration report is available.')
    fit=read('imitation_report.json')
    if fit:
        lines.extend(['',f"Student fitting used {fit['training_demonstrations']} training and {fit['validation_demonstrations']} validation demonstrations, split by whole episode.",
            f"Optimization: {fit['optimizer_steps']} steps, learning rate {fit['learning_rate']}, batch {fit['batch_size']}.",
            'Low validation action error is not successful closed-loop behavior.'])
    lines.extend(['','## Frozen learned-policy results','',
        '| Policy and test | Completed lift successes | Collision-frame fraction | Median minimum tool error (m) |',
        '| --- | ---: | ---: | ---: |'])
    for key,label in [('bc_in_distribution','Demonstration student, training cube range'),
        ('bc_held_out','Demonstration student, held-out cube range'),
        ('ppo_refined_in_distribution','Student + PPO, training cube range'),
        ('ppo_refined_held_out','Student + PPO, held-out cube range')]:
        report=read(key+'.json')
        if report:
            row=report['all_complete'];error=row['median_min_tool_error_m']
            lines.append(f"| {label} | {row['successes']}/{row['episodes']} | {row['collision_frame_fraction']:.4f} | {error:.4f} |" if error is not None else f"| {label} | No completed episodes | — | — |")
        else:lines.append(f'| {label} | Not measured | — | — |')
    diagnostic_rows=[]
    for key,label in [('bc_in_distribution','BC / training range'),('bc_held_out','BC / held out'),
                      ('ppo_refined_in_distribution','BC+PPO / training range'),('ppo_refined_held_out','BC+PPO / held out')]:
        report=read(key+'.json')
        if not report:continue
        values=report['all_complete']
        if 'median_peak_cube_rise_m' not in values:continue
        diagnostic_rows.append(f"| {label} | {math.degrees(values['median_down_axis_angle_at_closest_rad']):.1f} | {100*values['median_peak_cube_rise_m']:.1f} | {values['median_peak_contact_fingers']:.1f} | {values['median_max_lift_hold_seconds']:.3f} |")
    if diagnostic_rows:
        lines.extend(['','| Diagnostic (episode medians) | Down-axis angle at closest approach (deg) | Peak cube rise (cm) | Peak finger contacts | Maximum lift hold (s) |',
            '| --- | ---: | ---: | ---: | ---: |']+diagnostic_rows+
            ['','Peaks may occur at different times. Only the success outcome establishes the combined grasp/lift/hold criterion.'])
    lines.extend(['','All checks use frozen weights, seed1042 and near-start base distributions; held-out checks shift cube positions only.',
        'A full lift requires an 8-cm rise, contact from at least two fingers, nearby tool and 0.5-s hold. No cube attachment or teacher control is used in student evaluation.',
        'One training seed and correlated episodes do not establish general reliability, broad-start navigation or real-robot transfer.',
        '', '## Execution and compute','', '| Phase | Wall seconds | Result |','| --- | ---: | --- |'])
    for phase in status['stages']:
        lines.append(f"| {phase['stage']} | {phase['wall_seconds']:.1f} | exit {phase['exit_code']}; {phase.get('stop_reason') or 'normal'} |")
    if (folder/'compute_summary.json').exists():lines.extend(['','[Measured GPU/shared memory, utilization, power and temperature](COMPUTE.md).'])
    if status.get('error'):lines.extend(['','Stop/error: `'+status['error'].replace('`','')+'`.'])
    lines.extend(['','## Scope and credit','',
        'No BPTT actor or latent safety filter is established by this pipeline. The world-model experiment is a separate prediction check.',
        'PPO starting values: Kim et al. Table3. Domain randomization direction: SuperMimic. PPO/GAE, Isaac Lab/RSL-RL and RPI robot assets retain their upstream credit.',
        'Demonstration supervision, integration and experimental changes: Mateusz Zalewski, with OpenAI Codex assistance.',
        'Raw camera demonstrations and trained weights remain on SVR2. No physical robot was commanded.',''])
    (folder/'README.md').write_text('\n'.join(lines),encoding='utf-8')
    if fit and fit.get('trace'):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,ax=plt.subplots(figsize=(7,4),layout='constrained')
        for key,label in [('training_mse_groups','Training'),('validation_mse_groups','Held-out demonstrations')]:
            ax.plot([r['step'] for r in fit['trace']],[r[key] for r in fit['trace']],label=label)
        ax.set(xlabel='Supervised optimizer step',ylabel='Mean action-group MSE',title='Demonstration action prediction; not task success')
        ax.legend();ax.grid(alpha=.2);fig.savefig(folder/'imitation_fit.png',dpi=160);plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('folder',type=Path);args=parser.parse_args();render(args.folder)
