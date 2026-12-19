"""Run fixed held-out A/B on private E5 server. No tool dispatcher."""
import base64,concurrent.futures as cf,json,hashlib,os,signal,sys,subprocess as sp,time,urllib.request as http
from pathlib import Path
R=Path(__file__).resolve().parent
os.chdir(R)
P=Path.home()/'o4_agent_pilot'
url='http://127.0.0.1:18479'
read=lambda p:json.loads(Path(p).read_bytes())
old=read('cases.json')
rows=read('dev_items.json')
assert len(rows)==152 and len(set(r['wav_path'] for r in rows))==38
def idle():
 r=sp.check_output(['nvidia-smi','-i','1,2','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True)
 return max(map(int,r.split()))<60 and int(next(x.split()[1] for x in open('/proc/meminfo') if x.startswith('MemAvailable:')))>33000000
def run(label,adapter):
 cfg=read('config.json')
 assert cfg['gpu']==[1,2] and cfg['audio']['device']=='cuda:1'
 cfg['log']=str(R/(label+'.engine.log'))
 cfg['env']['STRATA_POOL_CORES']='11,12,13,14,15,16,17,18'
 cfg['audio']['adapter']=str(adapter)
 path=R/(label+'.json')
 path.write_text(json.dumps(cfg,indent=1))
 print(label,'adapter',hashlib.sha256(adapter.read_bytes()).hexdigest(),file=sys.stderr,flush=True)
 def call(v):
    typ,x=v
    legacy=typ!='breeze'
    msgs=[dict(role='system',content=old['system'])] if legacy else []
    if typ=='text': c=x['messy_spoken']
    else:
        w=(Path(x['wav_path']) if legacy else R.parent/x['wav_path']).read_bytes()
        c=[dict(type='input_audio',input_audio=dict(format='wav',data=base64.b64encode(w).decode()))]
        if not legacy:c.append(dict(type='text',text=x['user_prompt']))
    msgs.append(dict(role='user',content=c))
    body=dict(model=cfg['model_name'],messages=msgs,temperature=0,max_tokens=384 if legacy else 160,reasoning_effort='low' if legacy else 'off',tools=old['tools'] if legacy else x['tools'])
    req=http.Request(url+'/v1/chat/completions',data=json.dumps(body).encode(),headers={'Content-Type':'application/json'})
    with http.urlopen(req,timeout=160) as f:d=json.load(f)
    h=d['choices'][0];m=h['message']
    return dict(key=[x['id'],typ,label],finish=h['finish_reason'],content=m.get('content') or '',calls=m.get('tool_calls') or [],usage=d.get('usage'),reasoning_len=len(m.get('reasoning_content') or ''))
 jobs=[('breeze',r) for r in rows]+[('legacy',x) for x in old['cases']]+[('text',x) for x in old['cases'] if x['expected_tool']][:8]
 assert len(jobs)==200
 for _ in range(40):
    if idle():break
    time.sleep(2)
 assert idle()
 with open(label+'.server.log','a') as f:
    p=sp.Popen([sys.executable,'-m','serve.server','--engine','strata','--config',str(path),'--host','127.0.0.1','--port','18479'],stdout=f,stderr=sp.STDOUT,start_new_session=True)
    try:
        for _ in range(150):
            assert p.poll() is None
            try:
                with http.urlopen(url+'/health',timeout=2) as res:
                    r=json.load(res)
                    if r.get('loaded') and r.get('audio'):break
            except OSError:pass
            time.sleep(2)
        else:raise TimeoutError()
        with cf.ThreadPoolExecutor(3) as ex:
            for row in ex.map(call,jobs):print(json.dumps(row,ensure_ascii=False),flush=True)
    finally:
        if p.poll() is None:
            os.killpg(p.pid,signal.SIGTERM)
            try:p.wait(30)
            except sp.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL)
if __name__=='__main__':
 for label in sys.argv[1:]:
    assert label in ['before','after']
    run(label,P/'stage12/stage2_timbre_sft.npz' if label=='before' else R/'pilot_32.npz')
