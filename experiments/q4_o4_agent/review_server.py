import sys
import os
import json
import pathlib
import hashlib

mode = sys.argv[1]
assert mode in ["old", "off", "on", "fixed"]
os.chdir("/home/xfh/strata/Strata/terminal")
p = pathlib.Path("/home/xfh/o4_agent_pilot")
cfg = json.loads((p / "strata-sve3-8105.json").read_text())
assert cfg["gpu"] == [1, 2] and cfg["audio"]["device"] == "cuda:3"
if mode == "old":
    cfg["exe"] = "/home/xfh/strata/Strata-upstream/build-q4lite/strata"
if mode not in ("on", "fixed"):
    cfg.pop("audio")
else:
    assert (
        hashlib.sha256(pathlib.Path(cfg["audio"]["adapter"]).read_bytes()).hexdigest()
        == "97df589590c14f541d457f471eecbf0a2055c33f1ab4eef6e665b79aee40bebe"
    )
cfg["log"] = "/dev/stderr"
path = p / ("review_" + mode + ".json")
path.write_text(json.dumps(cfg))
print(
    "review",
    os.getpid(),
    cfg["exe"],
    hashlib.sha256(pathlib.Path(cfg["exe"]).read_bytes()).hexdigest(),
    flush=True,
)
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
if mode == "fixed":
    # Isolated diagnostic: change the renderer only, without changing pad layout.
    import importlib.util
    import types

    sys.path.insert(0, os.getcwd())
    spec = importlib.util.find_spec("serve.server")
    source = pathlib.Path(spec.origin).read_text(encoding="utf8")
    old = "if audios and not self.audio_native_tokens:"
    assert source.count(old) == 1
    source = source.replace(
        old,
        'if audios and not self.audio_native_tokens and getattr(self.audio, "_mode", None) != "sve3_o4":',
    )
    print(
        "SVE3 effort diagnostic",
        hashlib.sha256(source.encode()).hexdigest(),
        flush=True,
    )
    module = types.ModuleType("serve.server")
    module.__file__ = spec.origin
    module.__package__ = "serve"
    module.__spec__ = spec
    sys.modules["serve.server"] = module
    exec(compile(source, spec.origin, "exec"), module.__dict__)
    sys.exit(
        module.main(
            [
                "--engine",
                "strata",
                "--config",
                str(path),
                "--host",
                "127.0.0.1",
                "--port",
                "18105",
            ]
        )
    )
os.execv(
    sys.executable,
    [
        sys.executable,
        "-u",
        "-m",
        "serve.server",
        "--engine",
        "strata",
        "--config",
        str(path),
        "--host",
        "127.0.0.1",
        "--port",
        "18105",
    ],
)
