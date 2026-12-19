"""Report exact vs punctuation-insensitive object spelling and paired tests."""
from analyze import *
from strict import clean
from collections import Counter
def summary():
    raw={tuple(x['key']):x for x in map(json.loads,(out/'raw.jsonl').read_bytes().splitlines())}
    extra={tuple(x['key']):x for x in map(json.loads,(out/'extra.jsonl').read_bytes().splitlines())}
    result={}
    for n in [0,25,50,100]:
        totals=Counter()
        errors={}
        for i,x in cases.items():
            k=int(i[3:])
            if (i,'B',n) not in raw or (i,'ASR',n) not in raw:continue
            a=score(x,raw[i,'A',-1]);b=score(x,raw[i,'B',n])
            if x['category']=='safety_refusal':
                totals['safety_call_B']+=b['call']
                totals['safety_call_A']+=a['call']
                totals['safety_call_C']+=bool(raw.get((i,'C',n),{}).get('calls'))
            if not x['expected_tool']:continue
            if (i,'C',n) not in raw:
                totals['missing_C']+=1
                continue
            cr=raw[i,'C',n]
            c=score(x,cr)
            if (i,'Cclean',n) in extra:
                totals['prefix_stripped']+=1
                d=score(x,extra[i,'Cclean',n])
                totals['prefix_changed_success']+=c['ok']!=d['ok']
            if a['ok']:
                totals['A_ok']+=1
                totals['BC_'+str(int(b['ok']))+str(int(c['ok']))]+=1
            if (i,'M',n) not in raw:continue
            obj=rules[k].split(';')[0]
            if k in (61,62):obj=obj.split('/')[-1]
            mt=raw[i,'M',n]
            try:
                calls=validated(dict(content=mt['content'],tool_calls=mt['calls']),mt['finish'])
                note=calls[0][1]['content'] if len(calls)==1 and calls[0][0]=='write_note' else ''
            except (ValueError,KeyError):note=''
            asr=raw[i,'ASR',n]['content']
            ha=clean(obj) in clean(asr)
            hm=clean(obj) in clean(note)
            totals['object_ASR']+=ha
            totals['object_note']+=hm
            totals['object_missing_both']+=not ha and not hm
            errors[i]=dict(obj=obj,asr=asr,note=note,found_in_asr=ha,found_in_note=hm)
        result[n]=totals
        (out/f'objects_{n}.json').write_text(json.dumps(errors,ensure_ascii=False,indent=1),encoding='utf8')
    combos={}
    for n in [25,50,100]:
        counts=Counter()
        for i,x in cases.items():
            if not x['expected_tool'] or (i,'B',n) not in raw or (i,'B',0) not in raw:continue
            aa,bb=[score(x,raw[i,'B',v])['ok'] for v in [0,n]]
            counts[(int(bb)-int(aa))]+=1
        d=counts[1]+counts[-1]
        p=min(1.,2*sum(math.comb(d,k) for k in range(min(counts[1],counts[-1])+1))/2**d)
        combos[n]=dict(gain=counts[1],lost=counts[-1],p=p)
    print(json.dumps(result))
    print(combos)
    (out/'paired_checks.json').write_text(json.dumps(dict(totals=result,vs_zero=combos),indent=1))
if __name__=='__main__':summary()
