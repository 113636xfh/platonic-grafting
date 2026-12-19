from analyze import *
from collections import Counter,defaultdict
import hashlib
def load(name):
    d={}
    for x in map(json.loads,(out/name).read_bytes().splitlines()):
        k=tuple(x['key'])
        if k in d:
            assert k[1]=='Cclean'
            continue
        d[k]=x
    return d
raw=load('raw.jsonl')
control=load('extra.jsonl')
assert len(raw)==816 and len(control)==75
assert set(x['key'][0] for x in raw.values() if x['key'][1]=='A')==set(cases)
for n in (0,25,50,100):
    for mode in ('B','C','D','ASR'):
        assert all((i,mode,n) in raw for i in cases)
    assert sum(k[1]=='M' and k[2]==n for k in raw)==16
g=defaultdict(set)
for l in (out/'server.log').read_text(encoding='utf8',errors='replace').splitlines():
    if l.startswith('SOFT '):
        _,n,_,h=l.split()
        g[h].add(int(n))
assert len(g)==40 and all(v=={0,25,50,100} for v in g.values())
name=lambda r:[x['function']['name'] for x in r['calls']]
rep={}
for (i,m,n),x in raw.items():
    if m=='before':
        y=raw[i,'after',n]
        rep[i]=[name(x)==name(y),[c['function'] for c in x['calls']]==[c['function'] for c in y['calls']],x['finish']==y['finish'] and x['content']==y['content']]
assert len(rep)==8
data=dict(unique_main=len(raw),unique_control=len(control),features=len(g),repeats=rep)
data['self_report']={}
for n in [0,25,50,100]:
    rows=[r for (i,m,j),r in raw.items() if m=='aware' and j==n]
    data['self_report'][n]=sum(bool(re.search(r'语音|音频|录音|人声|声音|speech|audio|voice|recording|spoken|heard',r['content'],re.I)) and r['finish']=='stop' for r in rows)
print(data)
(out/'validation.json').write_text(json.dumps(data,indent=2))
with (out/'checksums.txt').open('w') as f:
    for glob in ['*.npy','*.jsonl','*.log','*.json']:
        for p in sorted(out.glob(glob)):
            if p.stat().st_size:print(hashlib.sha256(p.read_bytes()).hexdigest(),p.name,file=f)
