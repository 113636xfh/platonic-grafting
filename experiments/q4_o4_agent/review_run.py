import time
import subprocess
import json
import sys
import pathlib

P = pathlib.Path("../../results/q4_o4_agent/retest")


def execute(mode, n):
    dest = P / (mode + ".jsonl")
    with dest.open("xb", buffering=0) as f:
        subprocess.run(
            ["ssh", "e5", "cd ~/o4_agent_pilot && ~/.venv/bin/python3 - " + mode],
            input=pathlib.Path("review_eval.py").read_bytes(),
            stdout=f,
            check=True,
        )
    rows = [json.loads(line) for line in dest.read_bytes().splitlines()]
    assert len(rows) == n and (mode == "mmau" or all("error" not in r for r in rows)), (
        mode,
        len(rows),
        rows[:1],
    )
    print(mode, len(rows), dest.stat().st_size, flush=True)


for mode in sys.argv[1:]:
    if mode in ["old", "off", "on"]:
        log = P / (mode + ".log")
        if not log.exists():
            proc = subprocess.Popen([sys.executable, "review_start.py", mode])
        for _ in range(240):
            if log.exists() and b"ready: http" in log.read_bytes():
                break
            time.sleep(1)
        else:
            raise TimeoutError(mode)
        execute(mode, 34)
        if mode != "on":
            pid = int(log.read_text(encoding="utf8", errors="ignore").split()[1])
            subprocess.run(
                [
                    "ssh",
                    "e5",
                    f'grep -aq "review_{mode}.json" /proc/{pid}/cmdline && kill -INT {pid}',
                ],
                check=True,
            )
            time.sleep(8)
    else:
        execute(
            mode,
            dict(
                fixed_obqa=100,voice_fixed=48,external_fixed=80,high=50,
                pcm=144,
                external=80,
                long=36,
                deliberate=100,
                obqa=100,
                voice=48,
                mmau=144,
                after=34,
            )[mode],
        )
