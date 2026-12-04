import subprocess, time
from pathlib import Path
# keep only the fixed evaluation pass on the GPU
subprocess.run(['bash','-c',"pkill -TERM -f 'python3 -u q4_run_all.py'; pkill -TERM -f 'python3 -u q4_then_train.py'; pkill -TERM -f 'python3 -u q4_then_eval.py'; pkill -TERM -f 'python3 -u q4_final_waiter.py'; true"])
time.sleep(15)
print('progress checkpoints:', subprocess.run(['bash','-c',"ls -la --time-style=+%H:%M /content/q4_q13_ep1_progress.pt 2>/dev/null; tail -2 /content/q4_chain2.log 2>/dev/null"],capture_output=True,text=True).stdout.strip() or 'none', flush=True)
with Path('/content/q4_then_train2.log').open('a') as fh:
    w = subprocess.Popen(['python3','-u','q4_then_train2.py'], cwd='/content', stdin=subprocess.DEVNULL,
                         stdout=fh, stderr=subprocess.STDOUT, start_new_session=True)
Path('/content/q4_then_train2.pid').write_text(str(w.pid))
print('watcher armed:', w.pid, flush=True)
print('running:', subprocess.run(['pgrep','-af','python3 -u q4_'],capture_output=True,text=True).stdout.strip() or 'nothing', flush=True)
