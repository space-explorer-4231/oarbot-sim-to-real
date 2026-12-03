"""Experimental controls and curriculum, independent of Isaac's native runtime.

Copyright 2026 Mateusz Zalewski. Developed with OpenAI Codex assistance.
Command limits do not guarantee physical tracking limits or hardware safety.
"""
from collections import deque
import torch


class JointReference:
    """Acceleration/velocity/position bounded *command* trajectory.

    Uses exact discrete braking distance for q[t+1] = q[t] + dt*v[t+1].
    State starts at rest inside the bounds. Do not overwrite its position without
    resetting velocity too. The physical joint may lag this command trajectory.
    """
    def __init__(self, initial, lo, hi, vmax, amax, dt):
        self.q = initial.clone()
        self.v = torch.zeros_like(initial)
        self.lo = torch.as_tensor(lo, device=initial.device, dtype=initial.dtype)
        self.hi = torch.as_tensor(hi, device=initial.device, dtype=initial.dtype)
        self.vmax = torch.as_tensor(vmax, device=initial.device, dtype=initial.dtype)
        self.amax = torch.as_tensor(amax, device=initial.device, dtype=initial.dtype)
        self.dt = float(dt)
        if self.dt <= 0 or bool((self.amax<=0).any()) or bool((self.vmax<=0).any()):
            raise ValueError('dt, velocity and acceleration limits must be positive')
        if not bool(torch.isfinite(initial).all()) or bool(((initial<self.lo)|(initial>self.hi)).any()):
            raise ValueError('Initial reference must be finite and within joint bounds')

    def reset(self, ids, positions):
        self.q[ids] = positions.clamp(self.lo, self.hi)
        self.v[ids] = 0

    def _stop_speed(self, distance):
        d = distance.clamp_min(0)
        b = self.amax*self.dt
        k = torch.ceil((torch.sqrt(1+8*d/(self.amax*self.dt**2))-1)/2).clamp_min(1)
        return (d/self.dt+b*k*(k-1)/2)/k

    def velocity(self, desired):
        # Braking viability prevents a hard position clip from causing an
        # otherwise unreported jump in reference velocity/acceleration.
        upper = torch.minimum(self.vmax, self._stop_speed(self.hi-self.q))
        lower = -torch.minimum(self.vmax, self._stop_speed(self.q-self.lo))
        requested = torch.maximum(torch.minimum(desired, upper), lower)
        v = self.v+(requested-self.v).clamp(-self.amax*self.dt, self.amax*self.dt)
        v = torch.maximum(torch.minimum(v, upper), lower)
        self.q.add_(self.dt*v)
        self.v.copy_(v)
        return self.q

    def position(self, desired):
        error = desired.clamp(self.lo, self.hi)-self.q
        v = error.sign()*torch.minimum(self.vmax, self._stop_speed(error.abs()))
        return self.velocity(v)


class SuccessCurriculum:
    """Advance only on completed episodes of the current starting stage.

    Each required task mode needs its own evidence. Warm-start partial episodes
    and outcomes from older stages cannot silently promote a harder curriculum.
    Frozen evaluation never calls this object.
    """
    def __init__(self, modes=(0,1), window=100, minimum=50, threshold=.6, max_stage=2):
        if not 0<threshold<=1 or minimum<1 or window<minimum:
            raise ValueError('Invalid curriculum window or success threshold')
        self.modes=tuple(modes)
        self.window,self.minimum,self.threshold,self.max_stage=window,minimum,threshold,max_stage
        self.stage=0
        self.history={m:deque(maxlen=window) for m in self.modes}
        self.advancements=[]

    def observe(self, mode, success, start_stage, warm_start=False, outcome='timeout'):
        if warm_start or outcome=='manual_reset' or int(start_stage)!=self.stage or mode not in self.history:
            return False
        self.history[mode].append(bool(success))
        ready=all(len(h)>=self.minimum and sum(h)/len(h)>=self.threshold for h in self.history.values())
        if ready and self.stage<self.max_stage:
            self.advancements.append({'from_stage':self.stage,
                'evidence':{str(m):{'episodes':len(h),'successes':sum(h)} for m,h in self.history.items()}})
            self.stage+=1
            for h in self.history.values():h.clear()
            return True
        return False

    def state_dict(self):
        return {'configuration':{'modes':list(self.modes),'window':self.window,'minimum':self.minimum,
                                  'threshold':self.threshold,'max_stage':self.max_stage},
                'stage':self.stage,'history':{str(m):list(h) for m,h in self.history.items()},
                'advancements':self.advancements}

    def load_state_dict(self, state):
        if state.get('configuration')!=self.state_dict()['configuration']:
            raise ValueError('Saved curriculum configuration differs from this run')
        stage=int(state['stage'])
        if not 0<=stage<=self.max_stage:raise ValueError('Invalid saved curriculum stage')
        self.stage=stage
        for m in self.modes:self.history[m]=deque(state['history'].get(str(m),[]),maxlen=self.window)
        self.advancements=list(state.get('advancements',[]))


def distance_progress(previous, current, initialized):
    """Signed progress in metres; stationary geometry earns exactly zero.

    A reward design choice, not a claim of potential-based policy invariance.
    The first step after each episode reset has no previous observation.
    """
    return torch.where(initialized, previous-current, torch.zeros_like(current))


class FreshFrameHistory:
    """Per-environment history indexed by actual sensor frame IDs, not calls.

    Call reset for episode resets; repeated frame IDs do not create fake fresh
    frames. The caller is responsible for applying sensor noise once per frame.
    """
    def __init__(self, num_envs, length, feature_dim, device='cpu'):
        self.buffer=torch.zeros((num_envs,length,feature_dim),device=device)
        self.last=torch.full((num_envs,),-1,device=device,dtype=torch.long)
        self.seen=torch.zeros(num_envs,device=device,dtype=torch.bool)

    def reset(self, ids):
        self.buffer[ids]=0;self.last[ids]=-1;self.seen[ids]=False

    def update(self, features, frame_ids):
        ids=frame_ids.to(device=self.last.device,dtype=torch.long)
        changed=(ids>self.last)|~self.seen
        new=changed&~self.seen
        continuing=changed&self.seen
        # Fill a first frame consistently; no stale image from a prior episode.
        self.buffer[new]=features[new,None,:]
        self.buffer[continuing,:-1]=self.buffer[continuing,1:].clone()
        self.buffer[continuing,-1]=features[continuing]
        self.last[changed]=ids[changed];self.seen[changed]=True
        return self.buffer.flatten(1)
