import json,hashlib,sys
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0,str(Path.cwd()))
from serve import server as s
assert Path(s.__file__).resolve()==Path.cwd()/"serve/server.py"
import strata_tokenizer as ST
root=Path('/mnt/ssd2/paired_1217_codex')
cfg=json.load(open(Path.home()/'.local/state/strata-e5-2gpu/profile-gpu0-audio.json'))
p=Path(cfg['tokenizer'])
v=json.loads((p/'vocab.json').read_bytes())
t=[None]*len(v)
for k,i in v.items():t[i]=k
c=json.loads((p/'tokenizer.json').read_bytes())
tok=ST.Tokenizer(t,(p/'merges.txt').read_text().split('\n'),json.loads((p/'token_type.json').read_bytes()),c.get('pre') or 'qwen35',c.get('special_ids') or None,normalizer=c.get('normalizer'))
template=p/'chat_template.jinja'
if not template.exists():template=s.ROOT/'serve/chat_template.jinja'
meta=json.loads((root/'cases.json').read_bytes())
probes=[([dict(role='system',content=meta['system']),dict(role='user',content=x['messy_spoken'])],meta['tools']) for x in meta['cases']]
tools=[{'type':'function','function':dict(name='bash',description='Run commands or manage background tasks with the job parameter',parameters={'type':'object','properties':{'job':{'type':'string'},'command':{'type':'string'}}})}]
probes.append(([dict(role='user',content='check the background job'),dict(role='assistant',content='',tool_calls=[dict(id='1',type='function',function=dict(name='bash',arguments=dict(command='echo test')))]),dict(role='tool',tool_call_id='1',content='on-demand checks: job:"16" (status), "16:out" (output)')],tools))
probes.append(([dict(role='user',content=[dict(type='text',text='hello')])],None))
allids=[]
for a in [None,SimpleNamespace(_mode='sve3_o4',no_default_prompt=True,native_audio_tokens=False)]:
    svc=s.Service(s.MockEngine(tok,'test'),tok,s.ChatTemplate(template),model_name=cfg['model_name'],audio=a)
    ids=[]
    for effort in ['off','low','high']:
        kw=s._audio_render_kwargs(dict(reasoning_effort=effort,enable_thinking=effort!='off'),[],False,a)
        for messages,ts in probes:
            ids.append(svc.encode_prompt(messages,ts,kw,store=False))
    allids.append(ids)
print(json.dumps(dict(pairs=len(ids),mismatch=sum(x!=y for x,y in zip(*allids)),sha256=[hashlib.sha256(json.dumps(z).encode()).hexdigest() for z in allids],template=str(template))))
assert allids[0]==allids[1]
