import subprocess
import sys
import pathlib

mode = sys.argv[1]
with open(
    "../../results/q4_o4_agent/retest/" + mode + ".log", "xb", buffering=0
) as log:
    subprocess.run(
        ["ssh", "e5", "~/envs/1cat-vllm-1.6.0/bin/python3 -u - " + mode],
        input=pathlib.Path("review_server.py").read_bytes(),
        stdout=log,
        stderr=subprocess.STDOUT,
        check=True,
    )

