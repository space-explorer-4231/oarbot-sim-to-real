"""Cancel this project's supervisor, then request checkpoint-saving native stop."""
import time
from processes import active_tasks, cancel_research_sessions, request_stop

for pid in cancel_research_sessions(): print(f'Cancelled research supervisor: {pid}')
tasks = active_tasks()
if not tasks: print('No Iteration 1 simulation or trainer is running.')
for pid,method in request_stop():print(f'Requested stop: {pid} via {method}')
deadline = time.monotonic()+15
while active_tasks() and time.monotonic()<deadline:
    time.sleep(.25)
remaining = active_tasks()
if remaining:
    print('Still shutting down:', remaining)
    raise SystemExit(1)
print('Iteration 1 tasks stopped.')
