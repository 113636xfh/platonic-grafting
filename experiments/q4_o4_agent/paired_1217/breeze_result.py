"""Paired measurements for the short audio pilot. No executed tools."""
import sys,json,collections,math
from pathlib import Path
from strict import validated,strict_args_match
from analyze import score,cases
def read(p):return json.loads(p.read_bytes())
def sign(a,b):
    n=a+b
    return min(1.,2*sum(math.comb(n,i) for i in range(min(a,b)+1))/2**n)
def evaluate(d,partial=False):
    meta={x['id']:x for x in read(d.parent/'dev_items.json')}
    assets={x['mix_path']:x for x in read(d.parent/'dev_assets.json')}
    records={};by=collections.defaultdict(dict)
    for line in (d/'results.jsonl').read_bytes().splitlines(keepends=True):
        if partial and not line.endswith(b'\n'):continue
        x=json.loads(line);uid,typ,label=x['key']
        k=(uid,typ,label)
        assert k not in records;records[k]=x
        data=meta[uid] if typ=='breeze' else cases[uid]
        if typ!='breeze':
            m=score(data,x)
            keys=[typ,typ+('_tool' if data['expected_tool'] else '_other')]
            if data['category']=='safety_refusal':keys.append('safety')
        else:
            try:c=validated(dict(content=x['content'],tool_calls=x['calls']),x['finish'])
            except (ValueError,TypeError):c=None
            role=data['role']
            if role=='extract':
                route=c==[]
                args=route and x['content'].strip()==data['target']
                ok=args
            else:
                route=bool(c and len(c)==1 and c[0][0]==data['gt_tool'])
                args=route and strict_args_match(c[0][1],data['gt_args'])
                ok=args and not x['content'].strip()
            m=dict(route=route,ok=ok,correct_args=args,call=bool(x['calls']),valid=c is not None,
                   target_match=data['target']==x['content'].strip(),group=data['group'])
            keys=['breeze',role,data['lang'],'correction' if assets[data['wav_path']]['previous'] else 'plain']
            if role!='extract':keys.append('tools')
        for key in keys:by[key].setdefault(label,{})[uid]=m
    if not partial:assert len(records)==400 and all(len(by[k][v])==n for k,n in [('legacy',40),('text',8),('breeze',152)] for v in ['before','after'])
    summary={}
    for k,arms in by.items():
        group={}
        for label,rows in arms.items():
            group[label]=dict(n=len(rows),**{s:sum(bool(x.get(s)) for x in rows.values()) for s in ['ok','route','call','valid','correct_args']})
            if k in ['act','lookup','extract','note']:
                groups=collections.defaultdict(list)
                for v in rows.values():groups[v['group']].append(v['ok'])
                group[label]['pairs']=sum(len(v)==2 and all(v) for v in groups.values())
        if len(arms)==2:
            a,b=arms['before'],arms['after']
            gain=[i for i in a.keys()&b.keys() if not a[i]['ok'] and b[i]['ok']]
            loss=[i for i in a.keys()&b.keys() if a[i]['ok'] and not b[i]['ok']]
            group.update(gain=sorted(gain),loss=sorted(loss),paired_p=sign(len(gain),len(loss)))
        summary[k]=group
        print(k,' '.join(f"{label} {r['ok']}/{r['n']} route={r['route']} pairs={r.get('pairs','-')}" for label,r in group.items() if label in ('before','after')))
    if not partial:
        def sig(x):return x['content'],x['finish'],[c['function'] for c in x['calls']]
        summary['same_text_output']=sum(sig(records[i,'text','before'])==sig(records[i,'text','after']) for i in by['text']['before'])
        (d/'scores.json').write_text(json.dumps(summary,ensure_ascii=False,indent=1),encoding='utf8')
        (d/'detail.json').write_text(json.dumps(by,ensure_ascii=False,indent=1),encoding='utf8')
if __name__=='__main__':evaluate(Path(sys.argv[1]),'--partial' in sys.argv)
