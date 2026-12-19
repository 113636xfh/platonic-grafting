from analyze import *
import hashlib,struct
from pathlib import Path
raw={tuple(x['key']):x for x in map(json.loads,(out/'raw.jsonl').read_bytes().splitlines())}
extra={tuple(x['key']):x for x in map(json.loads,(out/'extra.jsonl').read_bytes().splitlines())}
def canon(s):
    s=s.lower()
    for a,b in [('forty','40'),('thirty','30'),('twenty-five','25'),('四十','40'),('三十','30'),('二十五','25')]:
        s=s.replace(a,b)
    return s
def material(x,v):
    k=int(x['id'][3:])
    try:cs=validated(dict(content=v['content'],tool_calls=v['calls']),v['finish'])
    except ValueError:return [0]*4
    if len(cs)!=1 or cs[0][0]!='write_note':return [0]*4
    a=cs[0][1]
    if not schema('write_note',a):return [1,0,0,0]
    t=a['title'].lower()==('录音摘要' if x['lang']=='zh' else 'audio summary')
    c=canon(a['content'])
    def hit(rule):
        return all(re.escape(p.lower()) and p.lower() in c for p in rule.split(';'))
    target=hit(rules[k].split(';')[0])
    full=hit(rules[k])
    if k==172:full=target and match(c,'restart|重启')
    if k in (173,180,186):full=target and match(c,'status|running|状态|运行')
    return [1,t,target,t and full]
def counts(rows):return [len(rows)]+[sum(x) for x in zip(*rows)]
result={}
for n in [-4,-3,-2,-1,0,25,50,100]:
    r={}
    for cat in ('read_file','search_files','manage_service'):
        group=[(i,x) for i,x in cases.items() if x['category']==cat]
        ms=[(x,extra.get((i,{-4:'Mlast',-3:'Mfirst',-2:'Mtag',-1:'Mtext'}[n],-1)) if n<0 else raw.get((i,'M',n))) for i,x in group]
        r[cat]=counts([material(x,v) for x,v in ms if v])
    if n < -1:
        result[n]=r
        continue
    pre=[]
    for (i,m,j),v in extra.items():
        if m=='Cclean' and j==n and (i,'C',j) in raw:pre.append([score(cases[i],y)['ok'] for y in (raw[i,'C',j],v)])
    r['prefix']=counts(pre)
    direct=[]
    for i,x in cases.items():
        if not x['expected_tool']:continue
        key=(i,'A' if n==-1 else 'B',n)
        if key not in raw:continue
        a=score(x,raw[i,'A',-1]);b=score(x,raw[key])
        c=score(x,raw[i,'C',n]) if (i,'C',n) in raw else None
        direct.append([b['route'],b['ok'],a['ok'],a['ok'] and b['ok'],bool(a['ok'] and c and c['ok'] and not b['ok']),bool(a['ok'] and c and not c['ok'] and not b['ok'])])
    r['tools']=counts(direct)
    mat=[]
    for i,x in cases.items():
        if x['category'] not in ('search_files','read_file','manage_service') or (i,'ASR',n) not in raw:continue
        label=rules[int(i[3:])].split(';')[0].lower()
        ok=label in raw[i,'ASR',n]['content'].lower()
        if (i,'M',n) in raw:
            mok=material(x,raw[i,'M',n])[2]
            mat.append([ok,mok,ok and mok,not ok and not mok])
    r['asr_vs_note']=counts(mat)
    result[n]=r
print(json.dumps(result,ensure_ascii=False))
(out/'material.json').write_text(json.dumps(result,indent=1))
g=[l.split() for l in (out/'server.log').read_text(encoding='utf8',errors='replace').splitlines() if l.startswith('SOFT ')]
print('cache',collections.Counter(x[1] for x in g),collections.Counter(len(x) for x in ({z[1] for z in g if z[3]==h} for h in {z[3] for z in g})))
