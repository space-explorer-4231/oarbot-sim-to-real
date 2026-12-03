"""Record camera/internal transitions for later world-model validation.

Terminal next observations are automatically reset observations in Isaac Lab.
They are retained with an explicit dynamics_valid=False flag and must never be
used as continuous dynamics targets. No simulator scene state is recorded.
"""
import json
import os
from pathlib import Path
import numpy as np
import torch


def current_features(policy, internal_dim):
    expected=4*internal_dim+2*4*1976
    if policy.shape[-1]!=expected:
        raise ValueError('Unexpected actor layout for world-model recording')
    room=4*internal_dim;wrist=room+4*1976
    return torch.cat((policy[:,room-internal_dim:room],
                      policy[:,wrist-1976:wrist],policy[:,-1976:]),-1)


class TransitionRecorder:
    def __init__(self,folder,num_envs,internal_dim,chunk_steps=256,contract=None):
        self.folder=Path(folder);self.folder.mkdir(parents=True,exist_ok=True)
        self.count=num_envs;self.internal_dim=internal_dim;self.chunk_steps=chunk_steps
        self.episode=np.arange(num_envs,dtype=np.int64)
        self.serial=0;self.rows=[];self.transitions=0
        (self.folder/'metadata.json').write_text(json.dumps({
            'schema':1,'description':'Unstacked camera features and internal sensors at 60 Hz',
            'policy_contract':contract,'internal_dim':internal_dim,'camera_dim_each':1976,
            'selected_environment_count':num_envs,'dynamics_terminal_mask_required':True,
            'action':'clipped normalized policy request; not measured motor torque',
            'actor_ground_truth_scene_state':False},indent=2)+'\n')

    def append(self,previous,action,reward,following,done,frame_ids):
        n=self.count
        def host(x):return x[:n].detach().cpu().numpy().copy()
        terminal=host(done).astype(bool)
        row={'observation':host(current_features(previous,self.internal_dim)),
             'action':host(action.clamp(-1,1)),
             'reward':host(reward),'next_observation':host(current_features(following,self.internal_dim)),
             'done':terminal,'dynamics_valid':~terminal,
             'episode_id':self.episode.copy(),'camera_frame_id':host(frame_ids)}
        self.rows.append(row);self.transitions+=n
        self.episode[terminal]+=self.count
        if len(self.rows)>=self.chunk_steps:self.flush()

    def flush(self):
        if not self.rows:return
        arrays={key:np.stack([row[key] for row in self.rows]) for key in self.rows[0]}
        target=self.folder/f'transitions_{self.serial:05d}.npz'
        temp=target.with_suffix('.tmp')
        with temp.open('wb') as f:np.savez_compressed(f,**arrays)
        os.replace(temp,target);self.serial+=1;self.rows.clear()
        (self.folder/'progress.json').write_text(json.dumps({'chunks':self.serial,'transitions':self.transitions})+'\n')
