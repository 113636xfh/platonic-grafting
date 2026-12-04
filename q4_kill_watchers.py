"""Kill straggler watchers by PID (pkill -f used to kill its own wrapper shell)."""
import subprocess
import time

wanted = []
for line in subprocess.run(['pgrep', '-af', 'python3 -u q4_'], capture_output=True, text=True).stdout.splitlines():
    pid, _, cmd = line.partition(' ')
    if 'q4_then_train.py' in cmd or 'q4_then_eval.py' in cmd or 'q4_final_waiter.py' in cmd:
        wanted.append((pid, cmd.strip()))
for pid, cmd in wanted:
    subprocess.run(['kill', '-TERM', pid])
    print('killed', pid, cmd, flush=True)
time.sleep(8)
print('running:', subprocess.run(['pgrep', '-af', 'python3 -u q4_'], capture_output=True, text=True).stdout.strip() or 'nothing', flush=True)
