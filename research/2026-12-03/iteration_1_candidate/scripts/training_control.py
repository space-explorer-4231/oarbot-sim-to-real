"""Cooperative time/stop control outside Kit's native signal handlers."""
import json
import os
from pathlib import Path
import time


class TrainingControl:
    def __init__(self,run_dir,hours,steps_per_update,clock=time.monotonic):
        self.run_dir=Path(run_dir)
        self.stop_file=self.run_dir/'STOP_REQUESTED'
        self.active_file=self.run_dir.parents[2]/'active_training.json'
        self.hours=float(hours);self.steps_per_update=steps_per_update;self.clock=clock
        self.completed_before=0;self.calls=0;self.deadline=None

    @property
    def completed_updates(self):return self.completed_before+self.calls//self.steps_per_update

    def start(self):
        self.deadline=self.clock()+self.hours*3600 if self.hours>0 else None
        self.run_dir.mkdir(parents=True,exist_ok=True)
        self.active_file.parent.mkdir(parents=True,exist_ok=True)
        temp=self.active_file.with_suffix('.tmp')
        temp.write_text(json.dumps({'pid':os.getpid(),'run_dir':str(self.run_dir),
            'stop_file':str(self.stop_file),'mechanism':'cooperative Python step boundary'})+'\n')
        temp.replace(self.active_file)

    def check(self):
        if self.stop_file.exists() or (self.deadline is not None and self.clock()>=self.deadline):
            raise KeyboardInterrupt

    def wrap(self,step):
        def checked_step(action):
            self.check()
            result=step(action);self.calls+=1
            return result
        return checked_step

    def close(self):
        try:
            record=json.loads(self.active_file.read_text())
            if record['pid']==os.getpid():self.active_file.unlink()
        except FileNotFoundError:pass
