"""Locate only this user's Python simulation tasks belonging to this project."""
from pathlib import Path
import os
import sys
import json
import signal
import time

ROOT = Path(__file__).resolve().parents[1]
ALLOWED = {ROOT/'scripts'/name for name in (
    'view.py', 'check_setup.py', 'physics_diagnostic.py', 'collect_demonstrations.py',
    'fit_imitation.py', 'evaluate.py', 'rsl_rl/train.py', 'rsl_rl/play.py')}
ALLOWED.add(ROOT.parent/'fit_world_model.py')
SUPERVISOR = ROOT/'scripts/research_session.py'
SUPERVISORS = {SUPERVISOR, ROOT/'scripts/learning_followup.py'}

def _matching_tasks(allowed, proc_root=Path('/proc')):
    found = []
    for entry in proc_root.iterdir():
        if not entry.name.isdigit() or int(entry.name) == os.getpid(): continue
        try:
            if entry.stat().st_uid != os.getuid(): continue
            args = (entry/'cmdline').read_bytes().split(b'\0')
            if len(args)<2 or not Path(args[0].decode()).name.startswith('python'): continue
            # isaaclab.sh may use `python -c ... -p SCRIPT`, rather than `python SCRIPT`.
            for argument in args[1:]:
                value = argument.decode(errors='replace')
                if not value.endswith('.py'): continue
                path = Path(value)
                if not path.is_absolute(): path = (entry/'cwd').resolve()/path
                path = path.resolve()
                if path in allowed:
                    found.append((int(entry.name), str(path)))
                    break
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            pass
    return found


def active_tasks():
    found = _matching_tasks(ALLOWED)
    # The CLI parent waits for its Python child; interrupt only the child so it
    # can finish saving without a second signal forwarded by the parent.
    matched = {pid for pid, _ in found}
    parents = set()
    for pid in matched:
        try:
            ancestor = pid
            for _ in range(64):
                lines = (Path('/proc')/str(ancestor)/'status').read_text().splitlines()
                ancestor = int(next(line.split()[1] for line in lines if line.startswith('PPid:')))
                if ancestor <= 1: break
                parents.add(ancestor)
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            pass
    return [(pid, path) for pid, path in found if pid not in parents]


def cancel_research_sessions():
    """Cancel orchestration first, so a clean trainer stop cannot launch evaluation.

    Never used by the supervisor's own resource monitor: that monitor should
    stop only its current child. Match this UID and exact project script path.
    """
    supervisors = _matching_tasks(SUPERVISORS)
    records = []
    for status_file in (ROOT/'verification/research_sessions').glob('*/status.json'):
        try:
            status = json.loads(status_file.read_text())
            if not status.get('running'): continue
            pid = status.get('supervisor_pid')
            if pid is None:
                # Compatibility with sessions launched before supervisor_pid
                # was recorded: phase children are direct supervisor children.
                heartbeat = json.loads((status_file.parent/'heartbeat.json').read_text())
                native = Path('/proc')/str(heartbeat['native_pid'])/'status'
                pid = int(next(x.split()[1] for x in native.read_text().splitlines() if x.startswith('PPid:')))
            if pid in {p for p, _ in supervisors}: records.append((status_file, status))
        except (OSError, ValueError, KeyError, StopIteration):
            continue
    cancelled = []
    for pid, _ in supervisors:
        try: os.kill(pid, signal.SIGTERM)
        except ProcessLookupError: continue
        cancelled.append(pid)
    deadline = time.monotonic()+5
    while _matching_tasks(SUPERVISORS) and time.monotonic()<deadline:
        time.sleep(.1)
    if _matching_tasks(SUPERVISORS):
        raise RuntimeError('Research supervisor is still exiting; native stop has not been sent')
    for status_file, status in records:
        from datetime import datetime, timezone
        status.update(running=None, completed=False, cancelled=True,
                      error='Cancelled by project stop command; subsequent phases were not launched',
                      updated_utc=datetime.now(timezone.utc).isoformat())
        temp=status_file.with_suffix('.tmp');temp.write_text(json.dumps(status,indent=2)+'\n');temp.replace(status_file)
    return cancelled


def request_stop(allowed_pids=None):
    tasks=[t for t in active_tasks() if allowed_pids is None or t[0] in allowed_pids]
    control_file=ROOT/'logs/active_training.json'
    record=json.loads(control_file.read_text()) if control_file.exists() else {}
    requested=[]
    for pid,path in tasks:
        if record.get('pid')==pid:
            stop=Path(record['stop_file']).resolve()
            if not stop.is_relative_to((ROOT/'logs').resolve()):
                raise ValueError('Training stop path is outside project logs')
            stop.write_text('Stop requested by project controller.\n')
            requested.append((pid,'cooperative stop file'))
        else:
            os.kill(pid,signal.SIGINT);requested.append((pid,'SIGINT legacy fallback'))
    return requested

if __name__ == '__main__':
    tasks = active_tasks()
    if '--guard' in sys.argv and tasks:
        raise SystemExit('An Iteration 1 task is already running: '+str(tasks)+
                         '. Use python3 scripts/stop.py before starting another.')
    if '--guard' not in sys.argv:
        print('Active Iteration 1 tasks:', tasks or 'none')
