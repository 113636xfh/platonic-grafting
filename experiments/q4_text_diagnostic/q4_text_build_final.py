"""Build a private Strata executable. In triplet mode copy teacher top-k to last third."""

from pathlib import Path
import shlex, subprocess

base = Path.home() / "strata/Strata-vjp-merged"
build = base / "build-q4lite"
src = base / "engine/src/prefill/vjp_moe.cu"
commands = subprocess.check_output(
    ["ninja", "-t", "commands", "strata"], cwd=build, text=True
).splitlines()
cc = shlex.split(next(c for c in commands if c.startswith("/") and str(src) in c))
link = shlex.split(next(c for c in commands if " -o strata " in c).split("&&")[1])
for name in ("vjp_moe", "vjp_engine"):
    p = Path.cwd() / (name + ".cu")
    obj = str(p) + ".o"
    subprocess.run(
        cc[: cc.index("-MD")] + ["-I" + str(src.parent), "-c", str(p), "-o", obj],
        cwd=build,
        check=True,
    )
    link.insert(link.index("-o"), obj)
link[link.index("strata")] = str(p.parent / "replay")
subprocess.run(link, cwd=build, check=True)
print("built")
