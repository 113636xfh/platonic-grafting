"""Restart the Q10 CORE evaluation with left-padded batching; discard the right-padded records."""
import os
import subprocess
import time
from pathlib import Path

print('before:', subprocess.run(['pgrep', '-af', 'python3 -u q4_(eval_all|run_all)'],
                                capture_output=True, text=True).stdout.strip() or 'nothing', flush=True)
subprocess.run(['bash', '-c', "pkill -TERM -f 'python3 -u q4_eval_all.py'; true"])
time.sleep(12)
journal = Path('/content/eval_q4_q10_core631.json.jsonl')
if journal.exists():
    journal.rename(Path('/content/eval_q4_q10_core631.rightpad.jsonl.bak'))
    print('right-padded journal archived', flush=True)
with Path('/content/q4_eval_pass.log').open('a') as fh:
    c = subprocess.Popen(['python3', '-u', 'q4_eval_all.py'], cwd='/content', stdin=subprocess.DEVNULL,
                         stdout=fh, stderr=subprocess.STDOUT, start_new_session=True,
                         env={**os.environ, 'Q4_GROUPED_EXPERTS': '1',
                              'PYTORCH_CUDA_ALLOC_CONF': 'expandable_segments:True'})
Path('/content/q4_eval_pass.pid').write_text(str(c.pid))
print('eval pass relaunched with left padding:', c.pid, flush=True)
if not subprocess.run(['pgrep', '-f', 'python3 -u q4_then_train.py'], capture_output=True).stdout.strip():
    with Path('/content/q4_then_train.log').open('a') as fh:
        t = subprocess.Popen(['python3', '-u', 'q4_then_train.py'], cwd='/content', stdin=subprocess.DEVNULL,
                             stdout=fh, stderr=subprocess.STDOUT, start_new_session=True)
    Path('/content/q4_then_train.pid').write_text(str(t.pid))
    print('then_train relaunched:', t.pid, flush=True)
else:
    print('then_train still armed:', subprocess.run(['pgrep', '-f', 'python3 -u q4_then_train.py'],
                                                    capture_output=True, text=True).stdout.strip(), flush=True)
