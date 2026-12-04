"""After the training pass ends, evaluate whatever CORE-631 results are still missing."""
import os
import subprocess
import time
from pathlib import Path

time.sleep(30)
free = 0
deadline = time.time() + 5 * 3600
while time.time() < deadline:
    if subprocess.run(['pgrep', '-f', 'python3 -u q4_run_all.py'], capture_output=True).returncode != 0:
        free += 1
        if free >= 2:
            break
    else:
        free = 0
    time.sleep(30)
else:
    print('final waiter timed out', flush=True)
    raise SystemExit(1)
if subprocess.run(['pgrep', '-f', 'python3 -u q4_eval_all.py'], capture_output=True).stdout.strip():
    print('an evaluation pass is already running', flush=True)
    raise SystemExit(0)
with Path('/content/q4_eval_final.log').open('a') as fh:
    c = subprocess.Popen(['python3', '-u', 'q4_eval_all.py'], cwd='/content', stdin=subprocess.DEVNULL,
                         stdout=fh, stderr=subprocess.STDOUT, start_new_session=True,
                         env={**os.environ, 'Q4_GROUPED_EXPERTS': '1',
                              'PYTORCH_CUDA_ALLOC_CONF': 'expandable_segments:True'})
Path('/content/q4_eval_final.pid').write_text(str(c.pid))
print('final evaluation pass launched:', c.pid, flush=True)
