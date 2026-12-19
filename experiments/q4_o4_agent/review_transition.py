from review_score import load, P
import sys
import time
import subprocess


def wait_for(fn):
    for i in range(480):
        if fn():
            return
        time.sleep(1)
    raise TimeoutError()


if __name__ == "__main__":
    for mode, n in [("after", 34), ("deliberate", 100), ("high", 50)]:
        wait_for(lambda: len(load(mode)) == n)
        assert not any("error" in x for x in load(mode))
        print(mode, n, flush=True)
    pid = int((P / "on.log").read_bytes().splitlines()[0].split()[1])
    assert not (P / "fixed.log").exists()
    subprocess.run(
        [
            "ssh",
            "e5",
            f'grep -aq "review_on.json" /proc/{pid}/cmdline && kill -INT {pid}',
        ],
        check=True,
    )
    wait_for(lambda: b"[strata] stopped" in (P / "on.log").read_bytes())
    print("isolated baseline stopped", flush=True)
    time.sleep(4)
    proc = subprocess.Popen([sys.executable, "review_start.py", "fixed"])
    wait_for(
        lambda: proc.poll() is not None
        or (
            (P / "fixed.log").exists()
            and b"ready: http" in (P / "fixed.log").read_bytes()
        )
    )
    assert proc.poll() is None
    subprocess.run(
        [
            sys.executable,
            "review_run.py",
            "voice_fixed",
            "fixed_obqa",
            "external_fixed",
        ],
        check=True,
    )
