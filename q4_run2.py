"""Resume the training pass (Q13 + four bridges, each followed by its CORE-631 evaluation)."""
import fcntl
import os
import subprocess
from pathlib import Path

log = Path('/content/q4_chain2.log')
with (Path('/content/q4_run2.lock')).open('a') as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    busy = subprocess.run(['pgrep', '-af', 'python3 -u q4_(run_all|eval_all)'], capture_output=True, text=True).stdout.strip()
    if busy:
        print('refusing to launch, active:', busy, flush=True)
        raise SystemExit(1)
    with log.open('a') as fh:
        child = subprocess.Popen(['python3', '-u', 'q4_run_all.py'], cwd='/content', stdin=subprocess.DEVNULL,
                                 stdout=fh, stderr=subprocess.STDOUT, start_new_session=True,
                                 env={**os.environ, 'Q4_GROUPED_EXPERTS': '1',
                                      'PYTORCH_CUDA_ALLOC_CONF': 'expandable_segments:True'})
    Path('/content/q4_run2.pid').write_text(str(child.pid))
    print('Training pass 2 launched:', child.pid, log, flush=True)
