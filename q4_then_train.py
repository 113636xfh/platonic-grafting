"""Start the remaining training pass once the Q10 evaluation releases the GPU."""
import os
import subprocess
import time
from pathlib import Path

log = Path('/content/q4_chain2.log')
deadline = time.time() + 4 * 3600
time.sleep(60)
free = 0
while time.time() < deadline:
    if subprocess.run(['pgrep', '-f', 'python3 -u q4_eval_all.py'], capture_output=True).returncode != 0:
        free += 1
        if free >= 2:
            break
    else:
        free = 0
    time.sleep(25)
else:
    print('then_train timed out waiting for the evaluation pass', flush=True)
    raise SystemExit(1)
if subprocess.run(['pgrep', '-f', 'python3 -u q4_run_all.py'], capture_output=True).stdout.strip():
    print('a training pass is already running', flush=True)
    raise SystemExit(0)
with log.open('a') as fh:
    child = subprocess.Popen(['python3', '-u', 'q4_run_all.py'], cwd='/content', stdin=subprocess.DEVNULL,
                             stdout=fh, stderr=subprocess.STDOUT, start_new_session=True,
                             env={**os.environ, 'Q4_GROUPED_EXPERTS': '1',
                                  'PYTORCH_CUDA_ALLOC_CONF': 'expandable_segments:True'})
Path('/content/q4_run2.pid').write_text(str(child.pid))
print('Training pass 2 launched:', child.pid, log, flush=True)
