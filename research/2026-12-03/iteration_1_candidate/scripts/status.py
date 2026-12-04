"""Read training status without opening Isaac Sim or using the GPU."""
import json
from pathlib import Path
from processes import ROOT, active_tasks

print('Active tasks:', active_tasks() or 'none')
sessions=ROOT/'verification/research_sessions'
records=sorted(sessions.glob('*/status.json'),key=lambda p:p.stat().st_mtime) if sessions.exists() else []
live_records=[]
for record in records:
    try:
        if json.loads(record.read_text()).get('running'):live_records.append(record)
    except (OSError,ValueError):pass
for record in live_records or records[-1:]:
    try:
        status=json.loads(record.read_text())
        print('Research session:',record.parent.name)
        print('Phase:',status.get('running') or ('completed' if status.get('completed') else 'stopped'))
        print('Configuration:',status['configuration'])
        if status.get('error'):print('Session stop/error:',status['error'])
        heartbeat=record.parent/'heartbeat.json'
        if status.get('running') and heartbeat.exists():
            print('Latest phase heartbeat:',json.loads(heartbeat.read_text()))
        log=record.parent/(status['running']+'.log') if status.get('running') else None
        if log and log.exists():
            with log.open('rb') as stream:
                stream.seek(max(0,log.stat().st_size-12000))
                print('\nLatest phase output:\n'+'\n'.join(stream.read().decode(errors='replace').splitlines()[-15:]))
    except (OSError,ValueError,KeyError) as error:
        print('Session metadata could not be read:',error)
record = ROOT/'logs/launches/last_launch.json'
if record.exists():
    launch=json.loads(record.read_text())
    print('Last background launch:', launch)
    log=Path(launch['log'])
    if log.exists():
        print('\nLatest console output:')
        print('\n'.join(log.read_text(errors='replace').splitlines()[-15:]))
for runs in (ROOT/'logs/rsl_rl/oarbot_iteration_1',ROOT/'logs/rsl_rl/oarbot_iteration_1_research'):
    if not runs.exists():continue
    paths=sorted((p for p in runs.iterdir() if p.is_dir()), key=lambda p:p.stat().st_mtime)
    if paths:
        latest=paths[-1]
        checkpoints=sorted(latest.glob('model_*.pt'), key=lambda p:p.stat().st_mtime)
        print('Latest run:',latest)
        print('Latest checkpoint:',checkpoints[-1] if checkpoints else 'not saved yet')
        print('Episode measurements:',latest/'episodes.csv')
