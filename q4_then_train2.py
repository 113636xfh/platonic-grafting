"""Wait for the running evaluation pass, then resume trainings (checkpoints make this cheap)."""
import os
import subprocess
import time
from pathlib import Path

time.sleep(45)
free = 0
deadline = time.time() + 4 * 3600
while time.time() < deadline:
    if not subprocess.run(['pgrep', '-f', 'python3 -u q4_eval_all.py'], capture_output=True).stdout.strip():
        free += 1
        if free >= 2:
            break
    else:
        free = 0
    time.sleep(30)
else:
    print('waiter timed out', flush=True)
    raise SystemExit(1)
if subprocess.run(['pgrep', '-f', 'python3 -u q4_run_all.py'], capture_output=True).stdout.strip():
    print('a training pass is already running', flush=True)
    raise SystemExit(0)
with Path('/content/q4_chain2.log').open('a') as fh:
    c = subprocess.Popen(['python3', '-u', 'q4_run_all.py'], cwd='/content', stdin=subprocess.DEVNULL,
                         stdout=fh, stderr=subprocess.STDOUT, start_new_session=True,
                         env={**os.environ, 'Q4_GROUPED_EXPERTS': '1',
                              'PYTORCH_CUDA_ALLOC_CONF': 'expandable_segments:True'})
Path('/content/q4_chain2.pid').write_text(str(c.pid))
print('training pass relaunched:', c.pid, flush=True)
