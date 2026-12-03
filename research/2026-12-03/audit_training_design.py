"""Reproduce analytical diagnostics; these are not robot success measurements."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
DEFAULTS = [ROOT.parents[1]/'isaac_lab/iteration_1',
            ROOT.parent/'oarbot-github-upload-20261123/isaac_lab/iteration_1']


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--baseline',type=Path,default=next((p for p in DEFAULTS if p.exists()),DEFAULTS[0]))
    args=parser.parse_args()
    leaf=args.baseline/'source/iteration_1/iteration_1/tasks/manager_based/iteration_1'
    # Constants are verified against the archived source and kept explicit so the
    # numerical experiment remains reviewable without importing the simulator.
    text = (leaf/'task_logic.py').read_text()
    required = ['250000', '1000000', '4500.', 'delta/0.08', 'planar-0.70']
    assert all(s in text for s in required), 'Baseline changed; re-audit constants'
    dt, sigma, steps, n = 1/60, .35, 64, 100
    speed = np.array([.628]*3+[.838]*3)*.5
    gamma = .99
    sample_rng = np.random.default_rng(42)
    # Independent initial Gaussian actions: diagnostic of the action map, not a
    # claim that the trained policy has independent, zero-mean actions forever.
    actions = sample_rng.normal(0, sigma, (200_000, 6)).clip(-1, 1)
    target_v = actions*speed
    target_a = np.diff(target_v, axis=0)/dt
    push_idle_rate = 4*(1-math.tanh(.12/.08))
    result = {
        'classification': 'analytical design audit, not a physics rollout',
        'baseline_commit': '0a73282ff42994a89b3c507713e369d9c6754476',
        'source_sha256': {p.name:hashlib.sha256(p.read_bytes().replace(b'\r\n',b'\n')).hexdigest()
                          for p in leaf.glob('*.py')},
        'control_hz': 60, 'camera_hz': 15, 'num_envs': n,
        'samples_per_ppo_update': n*steps,
        'stage_1_update_equivalent': 250_000/(n*steps),
        'stage_2_update_equivalent': 1_000_000/(n*steps),
        'penalty_ramp_update_equivalent': 4500/steps,
        'curriculum_uses_success': False,
        'discount_1_second': gamma**60,
        'discount_5_seconds': gamma**300,
        'discount_10_seconds': gamma**600,
        'discount_20_seconds': gamma**1200,
        'discount_efold_seconds': -dt/math.log(gamma),
        'discount_sum_effective_steps': 1/(1-gamma),
        'camera_history_span_seconds': 3*dt,
        'camera_frame_period_seconds': 1/15,
        'static_push_rate_at_reset_per_second': push_idle_rate,
        'static_push_undiscounted_reward_20_seconds': 20*push_idle_rate,
        'static_push_discounted_reward_20_seconds':
            dt*push_idle_rate*(1-gamma**1200)/(1-gamma),
        'target_acceleration_fraction_over_1_6':
            (np.abs(target_a)>1.6).mean(axis=0).tolist(),
        'target_acceleration_rms_rad_s2': np.sqrt((target_a**2).mean(axis=0)).tolist(),
        'initial_random_target_displacement_rms_20s_rad_unclamped_approx':
            (sigma*speed*dt*math.sqrt(1200)).tolist(),
        'notes': [
            'Target acceleration is not measured physical acceleration.',
            'Random-walk approximation excludes servo dynamics, action correlation, and joint bounds.',
            'Positive idle pushing reward establishes a shaping offset; it does not prove that idling is globally optimal.',
            'A short discount horizon does not prevent a critic from propagating reward; this is an ablation hypothesis.',
            'Simulator pose access in training-only scores is distinct from actor observation leakage.'
        ]
    }
    out = ROOT/'results'; out.mkdir(exist_ok=True)
    (out/'design_audit.json').write_text(json.dumps(result, indent=2)+'\n')
    plt.rcParams.update({'font.size':10, 'axes.spines.top':False, 'axes.spines.right':False})
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4), layout='constrained')
    seconds = np.linspace(0, 20, 601)
    for g in (.99, .997):
        axes[0].plot(seconds, g**(seconds/dt), label=f'gamma={g}')
    axes[0].set(xlabel='Delay (simulated seconds)', ylabel='Future reward multiplier', title='A. Discount at 60 Hz')
    axes[0].legend()
    distance = np.linspace(0, .2, 250)
    axes[1].plot(distance, 4*(1-np.tanh(distance/.08)))
    axes[1].scatter([.12], [push_idle_rate], color='crimson', zorder=3)
    axes[1].annotate(f'Idle at reset: {push_idle_rate:.3f}/s', (.12,push_idle_rate),
                     xytext=(.045, 2.5), arrowprops={'arrowstyle':'->'})
    axes[1].set(xlabel='Cube-to-push-goal distance (m)', ylabel='Shaping reward rate', title='B. Baseline push reward')
    updates = np.arange(220)
    stages = np.where(updates*steps*n<250_000,0,np.where(updates*steps*n<1_000_000,1,2))
    axes[2].step(updates, stages, where='post')
    axes[2].set(xlabel='PPO updates (100 environments)', ylabel='Curriculum stage',
                title='C. Advances with zero success', yticks=[0,1,2])
    fig.suptitle('Analytical diagnostics of the November 23 implementation; not robot performance', fontsize=11)
    fig.savefig(out/'design_audit.png', dpi=220)
    print(json.dumps({k:v for k,v in result.items() if k not in ('source_sha256','notes')}, indent=2))


if __name__ == '__main__':
    main()
