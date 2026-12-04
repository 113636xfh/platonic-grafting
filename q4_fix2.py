"""Free the GPU for the running training pass; quarantine the right-padded Q10 evaluation."""
import os
import subprocess
import time
from pathlib import Path

print('running:', subprocess.run(['pgrep', '-af', 'python3 -u q4_'], capture_output=True, text=True).stdout.strip(), flush=True)
subprocess.run(['bash', '-c', "pkill -TERM -f 'python3 -u q4_eval_all.py'; pkill -TERM -f 'python3 -u q4_then_train.py'; true"])
time.sleep(10)
for name in ('eval_q4_q10_core631.json', 'eval_q4_q10_core631.json.jsonl'):
    src = Path('/content') / name
    if src.exists():
        src.rename(Path('/content') / (name + '.rightpad-bak'))
        print('quarantined', name, flush=True)
print('after:', subprocess.run(['pgrep', '-af', 'python3 -u q4_'], capture_output=True, text=True).stdout.strip() or 'nothing', flush=True)
with Path('/content/q4_then_eval.log').open('a') as fh:
    w = subprocess.Popen(['python3', '-u', 'q4_then_eval.py'], cwd='/content', stdin=subprocess.DEVNULL,
                         stdout=fh, stderr=subprocess.STDOUT, start_new_session=True)
Path('/content/q4_then_eval.pid').write_text(str(w.pid))
print('waiter re-armed for the final evaluation pass:', w.pid, flush=True)
