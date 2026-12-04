"""Supervised warm start from successful simulator demonstrations, not PPO/BPTT."""
import argparse
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import torch
from imitation_policy import StudentPolicy,imitation_loss,add_controller_clock


def demonstration_split(episode_ids,seed):
    episodes=np.unique(episode_ids)
    shuffled=np.random.default_rng(seed).permutation(episodes)
    held_out=shuffled[:max(1,int(np.ceil(len(episodes)*.2)))]
    return np.isin(episode_ids,held_out),held_out


def main():
    parser=argparse.ArgumentParser();parser.add_argument('dataset',type=Path)
    parser.add_argument('--template',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--steps',type=int,default=3000);parser.add_argument('--batch-size',type=int,default=256)
    parser.add_argument('--seed',type=int,default=42);parser.add_argument('--device',default='cuda')
    parser.add_argument('--controller-clock',action='store_true',
        help='Separate v6 diagnostic: append elapsed-command time to internal history')
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(4);torch.manual_seed(args.seed);rng=np.random.default_rng(args.seed)
    files=sorted(args.dataset.glob('demonstrations_*.npz'))
    if not files:raise ValueError('No demonstration chunks')
    values={}
    for path in files:
        with np.load(path) as data:
            for key in ('observation','action','episode_id'):values.setdefault(key,[]).append(data[key])
    values={k:np.concatenate(v) for k,v in values.items()}
    validation,held_out_episodes=demonstration_split(values['episode_id'],args.seed);train=~validation
    if len(np.unique(values['episode_id'][train]))<3 or not validation.any():
        raise ValueError('Need at least three training demonstrations and a separate validation episode')
    template=torch.load(args.template,map_location='cpu',weights_only=False)
    metadata=json.loads((args.dataset/'metadata.json').read_text())
    if metadata['policy_contract']!=template['infos']['oarbot_policy_contract']:
        raise ValueError('Demonstration/template sensor contract mismatch')
    output_contract=dict(metadata['policy_contract'])
    if args.controller_clock:
        if output_contract['version']!=5:raise ValueError('Clock adaptation expects preserved v5 demonstrations')
        values['observation']=add_controller_clock(values['observation'],values['episode_id'])
        output_contract.update(version=6,controller_clock='elapsed_since_reset_20s_v1')
        # Playback constructs a critic although the actor alone selects actions.
        # PPO refinement initializes a fresh critic instead of using these weights.
        state=template['critic_state_dict'];dim=values['observation'].shape[-1]
        state['mlp.0.weight']=torch.zeros((state['mlp.0.weight'].shape[0],dim))
        for key in ('_mean','_std','_var'):
            state['obs_normalizer.'+key]=torch.full((1,dim),0. if key=='_mean' else 1.)
        state['obs_normalizer.count']=torch.zeros_like(state['obs_normalizer.count'])
    device=torch.device(args.device)
    model=StudentPolicy(values['observation'].shape[-1]).to(device)
    train_x=values['observation'][train].astype(np.float32)
    mean=train_x.mean(0);std=np.maximum(train_x.std(0),.05)
    model.mean.copy_(torch.from_numpy(mean).to(device));model.std.copy_(torch.from_numpy(std).to(device))
    x=torch.as_tensor(values['observation'].astype(np.float32),device=device)
    y=torch.as_tensor(values['action'],device=device)
    train_ids=np.flatnonzero(train);val_ids=np.flatnonzero(validation)
    # Initialization is fresh: this isolates demonstration fitting from the old unsuccessful actor.
    optimizer=torch.optim.Adam(model.parameters(),lr=3e-4)
    start=time.monotonic();trace=[]
    for step in range(args.steps):
        ids=torch.as_tensor(rng.choice(train_ids,args.batch_size),device=device)
        loss=imitation_loss(model(x[ids]),y[ids])
        optimizer.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step()
        if step%100==0 or step==args.steps-1:
            with torch.no_grad():
                selected=torch.as_tensor(rng.choice(val_ids,min(2048,len(val_ids)),replace=False),device=device)
                v=imitation_loss(model(x[selected]),y[selected])
            row={'step':step,'training_mse_groups':float(loss.detach()),'validation_mse_groups':float(v),
                 'elapsed_seconds':time.monotonic()-start};trace.append(row)
            print('IMITATION_FIT',json.dumps(row),flush=True)
    template['actor_state_dict']=model.rsl_actor(template['actor_state_dict'],int(train.sum()))
    template['infos'].update(training_method='behavior_cloning_from_privileged_sim_teacher',
        demonstration_teacher_privileged=True,student_actor_scene_truth=False,
        oarbot_policy_contract=output_contract,
        imitation_dataset_sha256=hashlib.sha256((args.dataset/'metadata.json').read_bytes()).hexdigest())
    checkpoint=args.output/'model_bc.pt';torch.save(template,checkpoint)
    report={'classification':'behavior-cloning warm start; validation action error is not task success',
        'captured_utc':datetime.now(timezone.utc).isoformat(),'seed':args.seed,
        'teacher_uses_privileged_simulator_state':True,'student_uses_privileged_simulator_state':False,
        'controller_clock':args.controller_clock,'output_policy_contract':output_contract,
        'training_demonstrations':len(np.unique(values['episode_id'][train])),
        'validation_demonstrations':len(np.unique(values['episode_id'][validation])),
        'held_out_demonstration_ids':held_out_episodes.tolist(),
        'split':'seeded whole-successful-demonstration split; at least one held-out demonstration',
        'training_samples':int(train.sum()),'validation_samples':int(validation.sum()),
        'optimizer_steps':args.steps,'learning_rate':3e-4,'batch_size':args.batch_size,
        'normalization':'training episodes only; standard-deviation floor0.05, RSL epsilon0.01',
        'wall_seconds':time.monotonic()-start,'trace':trace,'checkpoint':checkpoint.name,
        'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'source_chunks':[{'name':p.name,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in files]}
    (args.output/'imitation_report.json').write_text(json.dumps(report,indent=2)+'\n')
    print('IMITATION_COMPLETE',json.dumps(report),flush=True)


if __name__=='__main__':main()
