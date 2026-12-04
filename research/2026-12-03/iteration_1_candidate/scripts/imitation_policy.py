"""Camera/internal-state student with the same MLP as the PPO actor.

Only a demonstration teacher may query scene truth. This module accepts the
existing actor observation vector and never imports a simulator interface.
Normalization matches RSL-RL 5 EmpiricalNormalization's (x-mean)/(std+0.01).
"""
import torch
from torch import nn


class StudentPolicy(nn.Module):
    def __init__(self,dim):
        super().__init__()
        self.register_buffer('mean',torch.zeros(1,dim))
        self.register_buffer('std',torch.ones(1,dim))
        self.mlp=nn.Sequential(nn.Linear(dim,256),nn.ELU(),nn.Linear(256,128),nn.ELU(),
                               nn.Linear(128,64),nn.ELU(),nn.Linear(64,12))

    def forward(self,observation):
        return self.mlp((observation-self.mean)/(self.std+.01))

    def load_rsl_actor(self,state):
        self.mlp.load_state_dict({key[4:]:value for key,value in state.items() if key.startswith('mlp.')})
        self.mean.copy_(state['obs_normalizer._mean']);self.std.copy_(state['obs_normalizer._std'])

    def rsl_actor(self,template,count,action_std=.05):
        state={key:value.clone() for key,value in template.items()}
        state.update({'mlp.'+key:value.detach().cpu() for key,value in self.mlp.state_dict().items()})
        state['obs_normalizer._mean']=self.mean.detach().cpu()
        state['obs_normalizer._std']=self.std.detach().cpu()
        state['obs_normalizer._var']=self.std.detach().cpu().square()
        state['obs_normalizer.count']=torch.tensor(count,dtype=state['obs_normalizer.count'].dtype)
        state['distribution.std_param']=torch.full_like(state['distribution.std_param'],action_std)
        return state


def imitation_loss(prediction,target):
    # Equal group contribution; avoid six arm outputs eclipsing three base outputs.
    terms=[(prediction[:,a:b]-target[:,a:b]).square().mean() for a,b in ((0,3),(3,9),(9,12))]
    return torch.stack(terms).mean()
