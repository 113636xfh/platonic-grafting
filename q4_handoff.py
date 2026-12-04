"""Release the GPU for evaluation as soon as the first trained bridge is on disk."""
import subprocess
import time
from pathlib import Path

ckpt = Path('/content/q4_q10_ep1.pt')
deadline = time.time() + 45 * 60
while time.time() < deadline:
    if ckpt.exists() and ckpt.stat().st_size > 10_000_000:
        break
    time.sleep(20)
else:
    print('handoff timed out; leaving the training pass in charge', flush=True)
    raise SystemExit(1)
print(f'[handoff] {ckpt} present ({ckpt.stat().st_size} bytes), releasing GPU', flush=True)
subprocess.run(['bash', '-c', "pkill -TERM -f 'python3 -u q4_run_all.py'; true"])
time.sleep(15)
print('still running:', subprocess.run(['pgrep', '-af', 'python3 -u q4_'], capture_output=True, text=True).stdout.strip() or 'nothing', flush=True)
print('Q4_HANDOFF_DONE', flush=True)
