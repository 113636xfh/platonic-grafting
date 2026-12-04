"""Start the CORE evaluation pass as soon as the training pass releases the GPU."""
import os
import subprocess
import time
from pathlib import Path

chain = Path('/content/q4_chain.log')
out = Path('/content/q4_eval_pass.log')
deadline = time.time() + 6 * 3600
while time.time() < deadline:
    text = chain.read_text(errors='ignore') if chain.exists() else ''
    driver = subprocess.run(['pgrep', '-f', 'python3 -u q4_run_all.py'], capture_output=True).returncode == 0
    if 'Q4_DELIVERY_PASS_DONE' in text:
        break
    if not driver:
        print('training pass no longer running; proceeding', flush=True)
        time.sleep(20)
        if subprocess.run(['pgrep', '-f', 'python3 -u q4_(run_all|train)'], capture_output=True).returncode != 0:
            break
    time.sleep(30)
else:
    print('waiter timed out; not launching', flush=True)
    raise SystemExit(1)

with out.open('a') as fh:
    child = subprocess.Popen(['python3', '-u', 'q4_eval_all.py'], cwd='/content', stdin=subprocess.DEVNULL,
                             stdout=fh, stderr=subprocess.STDOUT, start_new_session=True,
                             env={**os.environ, 'Q4_GROUPED_EXPERTS': '1',
                                  'PYTORCH_CUDA_ALLOC_CONF': 'expandable_segments:True'})
Path('/content/q4_eval_pass.pid').write_text(str(child.pid))
print('Eval pass launched:', child.pid, out, flush=True)
