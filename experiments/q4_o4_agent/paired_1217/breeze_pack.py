"""Validate separation and assemble speech-only extension packages. Run after both blind passes."""
from pathlib import Path
import collections,json,re,sys,zipfile,itertools
import numpy as np,soundfile as sf
from breeze_mix import read,save,digest
from role_data import tasks
def seq(x):
    return (str(x['previous']) if x['previous'] else '')+str(x['number'])
def normalize(t):
    # Ignore line count, but never use a label to fix confusable homophones.
    t=re.sub(r'(?<![0-9])10\s*(?:行|lines?)','',t.lower())
    for i,w in enumerate('zero one two three four five six seven eight nine'.split()):
        t=re.sub(r'\b'+w+r'\b',str(i),t).replace('零一二三四五六七八九'[i],str(i))
    return ''.join(re.findall('[0-9]',t))
def run(root):
    old=root.parent/'role_pairs_1217'
    inv=read(root/'inventory.json')
    assert len(inv)==360 and len(set(x['uid'] for x in inv))==360
    refs=read(root/'refs.json')
    assert len(refs)==20 and len(set(x['sha'] for x in refs.values()))==20
    for x in refs.values():assert digest((root/x['path']).read_bytes())==x['sha']
    trans={}
    for mode in ['mix','clean']:
        rows=[json.loads(s) for s in (root/(mode+'0.jsonl')).read_text(encoding='utf8').splitlines()]
        trans[mode]={x['uid']:x for x in rows}
        assert len(rows)==len(trans[mode])==360
    seen=set(h for x in read(root.parent/'v511/audio.json').values() for h in x[:3])
    for s in ('train','dev'):
        for r in read(old/(s+'_assets.json')):seen.update(r['hashes'])
    groups=collections.defaultdict(list);qa={};assets={}
    for x in inv:
        uid=x['uid'];groups[x['pair']].append(x);assets[uid]=x
        assert x['source'].startswith('train-') and refs[x['voice']]['split']==x['split']
        for mode in ('clean','mix'):
            p=root/x[mode+'_path'];y,s=sf.read(p,dtype='float32')
            assert s==16000 and len(y)==x['frames'] and y.ndim==1 and np.max(abs(y))<.999 and np.std(y)>.005
            hashes=[digest(v) for v in (p.read_bytes(),y.tobytes(),(y*32768).astype('<i2').tobytes())]
            assert hashes[0]==x[mode+'_sha'] and seen.isdisjoint(hashes)
            seen.update(hashes)
        assert abs(x['measured_snr']-x['snr'])<.05
        c=trans['clean'][uid];m=trans['mix'][uid]
        good=lambda z:z['finish']=='stop' and normalize(z['text'])==seq(x)
        words=['工单|tickets?','缓存|cache','日志|logs?'][x['kind']]
        key=bool(re.search(words,m['text'],re.I))
        qa[uid]=dict(expected_digits=seq(x),clean_digits=c['text'],mix_transcript=m['text'],clean_ok=good(c),
             mix_ok=good(m),keyword=key,passed=bool(good(c) and good(m) and key))
    for a,b in groups.values():
        assert a['number']!=b['number']
        for k in ['voice','split','snr','noise_sha','offset','kind','previous']:assert a[k]==b[k]
        for x in [a,b]:qa[x['uid']]['pair_pass']=all(qa[y['uid']]['passed'] for y in [a,b])
    for k in ['voice','noise_sha','noise','script','pair']:
        left,right=({x[k] for x in inv if x['split']==s} for s in ('train','dev'))
        assert left.isdisjoint(right)
    left,right=({v for x in inv if x['split']==s for v in (x['previous'],x['number']) if v} for s in ('train','dev'))
    assert left.isdisjoint(right)
    save(root/'qa.json',qa)
    info={}
    for split in ['train','dev']:
        clips=[x for x in inv if x['split']==split]
        rows=[];review=[];items=read(old/(split+'_items.json'))
        for t in items:
            uid=t['id'].split('_')[0]
            if uid not in assets:continue
            x=assets[uid];assert x['split']==split and x['script']==t['transcript']
            task=next(y for y in tasks(x) if y[0]==t['role'])
            assert t['user_prompt']==task[1] and task[2]==t.get('gt_tool') and task[3]==t.get('gt_args',t['target'])
            row=dict(t,id='br_'+t['id'],group='br_'+x['pair'],wav_path=x['mix_path'],alternate_clean=x['clean_path'])
            (rows if qa[uid]['pair_pass'] else review).append(row)
        assert len(rows)+len(review)==4*len(clips) and len(rows)%8==0
        info[split]=dict(scripts=len(clips),minutes=round(sum(x['frames'] for x in clips)/960000,2),
            speakers=collections.Counter(x['voice'] for x in clips),noise_sources=len(set(x['noise_sha'] for x in clips)),
            snr=collections.Counter(x['snr'] for x in clips),noise_types=collections.Counter(x['noise_label'] for x in clips),
            clean_digits=sum(qa[x['uid']]['clean_ok'] for x in clips),mixed_digits=sum(qa[x['uid']]['mix_ok'] for x in clips),
            passed_clips=sum(qa[x['uid']]['passed'] for x in clips),accepted_pairs=len(rows)//8,accepted_tasks=len(rows),
            review_pairs=len(review)//8,review_tasks=len(review),categories=collections.Counter(x['gt_tool'] for x in rows if x['role']=='act'),
            accepted_voices=collections.Counter(x['voice'] for x in clips if qa[x['uid']]['pair_pass']))
        package=root/(split+'.zip')
        with zipfile.ZipFile(package,'w',zipfile.ZIP_DEFLATED) as z:
            for name,data in [('items',rows),('review_only',review),('assets',clips),('checks',{x['uid']:qa[x['uid']] for x in clips})]:
                p=root/(split+'_'+name+'.json');save(p,data);z.write(p,p.name)
            for x in clips:
                for k in ('clean_path','mix_path'):z.write(root/x[k],x[k])
        with zipfile.ZipFile(package) as z:
            assert len(z.namelist())==2*len(clips)+4 and z.testzip() is None
        info[split].update(bytes=package.stat().st_size,sha256=digest(package.read_bytes()))
    save(root/'audit.json',info)
    print(json.dumps(info,ensure_ascii=False))
if __name__=='__main__':run(Path(sys.argv[1]))
