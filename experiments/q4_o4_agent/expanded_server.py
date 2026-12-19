"""Run the local frontend against the existing binary, without replacing E5 files."""

import pathlib
import subprocess
import zlib
import base64

here = pathlib.Path(__file__).resolve().parent
out = here.parents[1] / "results/q4_o4_agent/expanded"
source = here.parents[2] / "VJP_dtrata/terminal/serve"
modules = {
    k: base64.b64encode(zlib.compress((source / (k + ".py")).read_bytes())).decode()
    for k in ["audio_encoder", "server"]
}
remote = """
import os,sys,importlib.util,hashlib,base64,zlib,json,pathlib
os.environ['CUDA_DEVICE_ORDER']='PCI_BUS_ID'
os.chdir('/srv/strata/Strata/terminal')
sys.path.insert(0,os.getcwd())
p=pathlib.Path('/srv/pg/pilot/review_fixed.json')
cfg=json.loads(p.read_text())
assert cfg['gpu']==[1,2] and cfg['audio']['device']=='cuda:3' and cfg['log']=='/dev/stderr'
assert hashlib.sha256(pathlib.Path(cfg['audio']['adapter']).read_bytes()).hexdigest()=='97df589590c14f541d457f471eecbf0a2055c33f1ab4eef6e665b79aee40bebe'
print('expanded',os.getpid(),hashlib.sha256(p.read_bytes()).hexdigest())
# (the original run used a private venv's site-packages; use your own environment)
import soundfile
sys.path.pop()
assert soundfile.__version__=='0.14.0'
print('decoder',soundfile.__version__,soundfile.__libsndfile_version__)
import serve
for k,v in modules.items():
 name='serve.'+k
 spec=importlib.util.find_spec(name)
 mod=importlib.util.module_from_spec(spec)
 sys.modules[name]=mod
 setattr(serve,k,mod)
 code=zlib.decompress(base64.b64decode(v))
 print(k,hashlib.sha256(code).hexdigest())
 exec(compile(code,spec.origin,'exec'),mod.__dict__)
"""
main = """sys.exit(serve.server.main(['--engine','strata','--config',str(p),'--host','127.0.0.1','--port','18105']))
"""


def invoke(args, code, log):
    with (out / log).open("xb", buffering=0) as f:
        subprocess.run(
            ["ssh", "e5", "~/envs/1cat-vllm-1.6.0/bin/python3 -u - " + args],
            input=("modules=" + repr(modules) + "\n" + remote + code).encode(),
            stdout=f,
            stderr=subprocess.STDOUT,
            check=True,
        )


if __name__ == "__main__":
    invoke("expanded", main, "server.log")
