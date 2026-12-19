"""Windows launcher. Requires E5 Stage 2 exit and a quiet period on both GPUs."""
from repair import out
import subprocess as sp,time,sys,hashlib,json,os
from pathlib import Path
r='/mnt/ssd2/paired_1217_codex'
def ssh(cmd):return sp.check_output(['ssh','-o','ConnectTimeout=10','e5',cmd],timeout=35,text=True).strip()
def copy(name):
    sp.run(['scp','-q','e5:'+r+'/'+name,str(out)],check=True,timeout=60)
def ready():
    s=ssh("test ! -d /proc/2068301 && test -s ~/o4_agent_pilot/stage12/stage2_timbre_sft.npz && nvidia-smi -i 1,2 --query-gpu=memory.used --format=csv,noheader,nounits || echo busy")
    return 'busy' not in s and len(s.splitlines())==2 and max(map(int,s.split()))<60
if __name__=='__main__':
    count=0
    while count<4:
        try:
            count=count+1 if ready() else 0
            if count==1:print('first idle',time.ctime(),flush=True)
        except (OSError,sp.SubprocessError):count=0
        if count<4:time.sleep(25)
    print('launch',time.ctime(),flush=True)
    raw=out/'raw.jsonl'
    if raw.is_file():
        rows=list(map(json.loads,raw.read_bytes().splitlines()))
        assert len(set(tuple(x['key']) for x in rows))==len(rows)
        sp.run(['scp','-q',str(raw),'e5:'+r+'/done.jsonl'],check=True)
    assert ready()
    cmd=f'cd {r} && export CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 PYTHONPATH=$HOME/strata/Strata/terminal && timeout 2400 ~/envs/1cat-vllm-1.6.0/bin/python3 -u evaluate.py'
    with raw.open('ab',buffering=0) as f:
        p=sp.Popen(['ssh','-o','ServerAliveInterval=15','e5',cmd],stdout=f)
        while p.poll() is None:
            try:p.wait(timeout=30)
            except sp.TimeoutExpired:
                for n in ('server.log','engine.log'):
                    try:copy(n)
                    except (sp.SubprocessError,OSError):pass
    for n in ('server.log','engine.log'):
        copy(n)
        assert hashlib.sha256((out/n).read_bytes()).hexdigest()==ssh(f'cd {r} && sha256sum {n}').split()[0]
    print('exit',p.returncode,'rows',len(raw.read_bytes().splitlines()))
    sys.exit(p.returncode)
