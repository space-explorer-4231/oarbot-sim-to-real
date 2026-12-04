"""Research diagnostic: fit an action-conditioned observation dynamics model.

This is a compact MLP adaptation inspired by model-based learning, not an exact
SuperMimic reproduction. It does not train a BPTT actor. Whole episodes are held
out; multi-step predictions must beat persistence before imagined control is
credible. No simulator target or body coordinates enter this dataset/model.
"""
import argparse
import json
from pathlib import Path
import time
import hashlib
import numpy as np
import torch
from torch import nn


class ObservationModel(nn.Module):
    def __init__(self,dim,conditioned=True,width=256):
        super().__init__();self.conditioned=conditioned
        self.trunk=nn.Sequential(nn.Linear(dim+12,width),nn.ELU(),nn.Linear(width,width),nn.ELU())
        self.delta=nn.Linear(width,dim);self.reward=nn.Linear(width,1);self.terminal=nn.Linear(width,1)
        nn.init.zeros_(self.delta.weight);nn.init.zeros_(self.delta.bias)

    def forward(self,state,action):
        if not self.conditioned:action=action*0
        hidden=self.trunk(torch.cat((state,action),-1))
        return state+self.delta(hidden),self.reward(hidden).squeeze(-1),self.terminal(hidden).squeeze(-1)


def load_data(folder,max_chunks):
    arrays={}
    files=sorted(Path(folder).glob('transitions_*.npz'))[:max_chunks]
    for f in files:
        with np.load(f) as a:
            for key in a.files:arrays.setdefault(key,[]).append(a[key])
    if not arrays:raise ValueError('No transition chunks found')
    return {key:np.concatenate(values,axis=0) for key,values in arrays.items()},files


def windows(data,horizon,validation):
    """Return starts whose entire sequence belongs to one held-out/train episode."""
    ep=data['episode_id'];t,b=ep.shape
    same=ep[:t-horizon+1]==ep[horizon-1:]
    split=(ep[:t-horizon+1]%5==0) if validation else (ep[:t-horizon+1]%5!=0)
    # A terminal at the last step is allowed for terminal-head supervision.
    for offset in range(horizon-1):
        same &= ~data['done'][offset:offset+t-horizon+1].astype(bool)
    return np.argwhere(same&split)


def evaluate(model,data,starts,horizon,mean,std,device,max_windows=512):
    if not len(starts):return None
    starts=starts[np.linspace(0,len(starts)-1,min(len(starts),max_windows)).astype(int)]
    ts=torch.as_tensor(starts[:,0],device=device);envs=torch.as_tensor(starts[:,1],device=device)
    prediction=data['observation'][ts,envs];persist=prediction.clone()
    losses=[];baselines=[]
    with torch.no_grad():
        for k in range(horizon):
            action=data['action'][ts+k,envs]
            prediction,_,_=model(prediction,action)
            target=data['next_observation'][ts+k,envs]
            valid=data['dynamics_valid'][ts+k,envs]
            if bool(valid.any()):
                losses.append(float((prediction[valid]-target[valid]).square().mean()))
                baselines.append(float((persist[valid]-target[valid]).square().mean()))
    return {'windows':len(starts),'normalized_mse':float(np.mean(losses)),
            'persistence_normalized_mse':float(np.mean(baselines)),
            'final_step_normalized_mse':losses[-1],
            'final_step_persistence_normalized_mse':baselines[-1]}


def evaluate_heads(model,data,mask,reward_scale,constant_reward,constant_prevalence,max_samples=4096):
    indices=torch.nonzero(mask,as_tuple=False)
    if len(indices)>max_samples:
        indices=indices[torch.linspace(0,len(indices)-1,max_samples,device=indices.device).long()]
    t,b=indices[:,0],indices[:,1]
    with torch.no_grad():
        _,reward,logit=model(data['observation'][t,b],data['action'][t,b])
        target=data['reward'][t,b];ended=data['done'][t,b].bool()
        error=(reward-target)*reward_scale;probability=logit.sigmoid()
        result={'samples':len(indices),'reward_rmse':float(error.square().mean().sqrt()),
            'constant_training_mean_reward_rmse':float(((target-constant_reward)*reward_scale).square().mean().sqrt()),
            'episode_end_positives':int(ended.sum()),'episode_end_brier':float((probability-ended.float()).square().mean()),
            'constant_prevalence_brier':float((constant_prevalence-ended.float()).square().mean()),
            'constant_baselines_fitted_on':'training episodes only',
            'note':'episode-end labels include artificial time limits; these are not physical safety labels'}
        for label,selected in [('ending',ended),('continuing',~ended)]:
            result[label+'_samples']=int(selected.sum())
            result[label+'_reward_rmse']=float(error[selected].square().mean().sqrt()) if bool(selected.any()) else None
        return result


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('dataset',type=Path);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--device',default='cpu');parser.add_argument('--steps',type=int,default=1000)
    parser.add_argument('--max-chunks',type=int,default=8);parser.add_argument('--batch-size',type=int,default=32)
    parser.add_argument('--window',type=int,default=8);parser.add_argument('--seed',type=int,default=42)
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(4);torch.manual_seed(args.seed);rng=np.random.default_rng(args.seed)
    raw,files=load_data(args.dataset,args.max_chunks)
    train_mask=raw['episode_id']%5!=0;val_mask=~train_mask
    train_episodes=np.unique(raw['episode_id'][train_mask]);val_episodes=np.unique(raw['episode_id'][val_mask])
    report={'classification':'observation-model prediction pilot, not BPTT policy training',
            'fitter_source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'source_chunks':[f.name for f in files],'seed':args.seed,
            'training_episodes':len(train_episodes),'validation_episodes':len(val_episodes),
            'episode_split':'episode_id modulo 5 equals zero is held out',
            'fitting_window':args.window,'optimizer_steps_each_model':args.steps,'models':{}}
    completed=np.unique(raw['episode_id'][raw['done'].astype(bool)])
    report['completed_validation_trajectories']=int((completed%5==0).sum())
    starts=windows(raw,args.window,False)
    if not len(starts) or not len(val_episodes):raise ValueError('Insufficient separate episodes/windows')
    x=raw['observation'][train_mask]
    mean=x.mean(0);std=np.maximum(x.std(0),.01)
    device=torch.device(args.device)
    data={key:torch.as_tensor(value,device=device) for key,value in raw.items()}
    mu=torch.as_tensor(mean,device=device);sd=torch.as_tensor(std,device=device)
    data['observation']=(data['observation']-mu)/sd
    data['next_observation']=(data['next_observation']-mu)/sd
    reward_scale=max(float(np.std(raw['reward'][train_mask])),.01)
    data['reward']=data['reward']/reward_scale
    report['normalization']='training episodes only; per-feature std floor 0.01'
    for conditioned in (True,False):
        torch.manual_seed(args.seed)
        rng=np.random.default_rng(args.seed)
        name='action_conditioned' if conditioned else 'action_ignorant'
        model=ObservationModel(x.shape[-1],conditioned).to(device)
        optimizer=torch.optim.Adam(model.parameters(),lr=3e-4)
        start=time.monotonic();last_loss=None
        for iteration in range(args.steps):
            selected=starts[rng.integers(len(starts),size=args.batch_size)]
            ts=torch.as_tensor(selected[:,0],device=device);envs=torch.as_tensor(selected[:,1],device=device)
            state=data['observation'][ts,envs];loss=0.
            for k in range(args.window):
                state,reward,done=model(state,data['action'][ts+k,envs])
                target=data['next_observation'][ts+k,envs]
                valid=data['dynamics_valid'][ts+k,envs].float()
                dynamic=(state-target).square().mean(-1)
                loss=loss+(dynamic*valid).sum()/valid.sum().clamp_min(1)
                loss=loss+.1*(reward-data['reward'][ts+k,envs]).square().mean()
                loss=loss+.1*nn.functional.binary_cross_entropy_with_logits(done,data['done'][ts+k,envs].float())
            loss=loss/args.window;optimizer.zero_grad();loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step();last_loss=float(loss.detach())
        metrics={str(h):evaluate(model,data,windows(raw,h,True),h,mu,sd,device)
                 for h in (1,8,32) if h<=len(raw['done'])}
        report['models'][name]={'wall_seconds':time.monotonic()-start,'final_training_loss':last_loss,
                                'validation':metrics,
                                'reward_and_episode_end':evaluate_heads(model,data,
                                    torch.as_tensor(val_mask,device=device),reward_scale,
                                    float(data['reward'][torch.as_tensor(train_mask,device=device)].mean()),
                                    float(data['done'][torch.as_tensor(train_mask,device=device)].float().mean()))}
        torch.save({'model':model.state_dict(),'mean':mean,'std':std,'reward_scale':reward_scale,
                    'conditioned':conditioned,'observation_dim':x.shape[-1]},args.output/f'{name}.pt')
        print(name,json.dumps(report['models'][name]),flush=True)
    # This is a minimal prediction gate, not sufficient evidence for safe BPTT.
    action=report['models']['action_conditioned']['validation']
    ignorant=report['models']['action_ignorant']['validation']
    report['prediction_gate_passed']=bool(report['completed_validation_trajectories']>=5 and all(
        action.get(str(h)) and action[str(h)]['normalized_mse']<.95*min(
            action[str(h)]['persistence_normalized_mse'],ignorant[str(h)]['normalized_mse']) for h in (8,32)))
    report['limitations']=['Partial observations need not be Markov.',
        'Prediction error alone does not validate imagined-policy optimization.',
        'Episode-end prediction includes time limits without an episode clock; separate true termination labels are needed for actor BPTT.',
        'No physical state, contact labels, real robot validation or learned safety guarantee.']
    (args.output/'prediction_report.json').write_text(json.dumps(report,indent=2)+'\n')
    print('PREDICTION_GATE',report['prediction_gate_passed'],flush=True)


if __name__=='__main__':main()
