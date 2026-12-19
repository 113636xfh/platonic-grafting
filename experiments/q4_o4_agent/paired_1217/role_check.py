"""Offline, fail-closed checks. No tool calls are executed."""
from pathlib import Path
import collections,sys,hashlib,json,re,zipfile
import numpy as np
import soundfile as sf
from role_data import score
def sha(x):return hashlib.sha256(x).hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf8'))
def check(root):
    seen=set(h for row in read(root.parent/'v511/audio.json').values() for h in row[:3])
    info={};files=[];all_ids=set();nums=set();seen_scripts=set()
    for split in ['train','dev']:
        fs=[root/(split+'_'+x+'.json') for x in ('assets','items')]
        assets,rows=map(read,fs)
        files+=fs
        idx=collections.defaultdict(dict)
        pairs=collections.defaultdict(list)
        used=set()
        for x in rows:
            assert x['id'] not in all_ids and x['split']==split
            all_ids.add(x['id'])
            assert x['effort']=='off' and not x['thinking'] and '<think' not in x['target']
            assert not re.search('ground truth|正确答案|teacher',x['user_prompt'],re.I)
            idx[x['wav_path']][x['role']]=x
            if x['verify_type']=='tool_strict':
                s=x['target']
                f=re.fullmatch(r'<tool_call>\n<function=(\w+)>\n(.*)</function>\n</tool_call>',s,re.S)
                assert f and f[1]==x['gt_tool']
                kv=re.findall(r'<parameter=(\w+)>\n([^\n]+)\n</parameter>',f[2])
                args={k:int(v) if v.isdigit() else v for k,v in kv}
                assert len(kv)==len(args) and args==x['gt_args']
                call={'function':dict(name=f[1],arguments=json.dumps(args))}
                assert score(x,dict(tool_calls=[call]),'tool_calls')
                assert not score(x,dict(tool_calls=[call,call]),'stop')
                assert not score(x,dict(tool_calls=[{'function':dict(name=f[1],arguments={})}]),'stop')
            else:assert not score(x,dict(tool_calls=[{'function':dict(name='read_file',arguments={})}],content=x['target']),'stop')
        assert len(idx)==len(assets)
        for r in assets:
            p=root/r['wav_path'];files.append(p)
            y,s=sf.read(p,dtype='float32')
            h=[sha(v) for v in (p.read_bytes(),y.tobytes(),(y*32768).astype('<i2').tobytes())]
            assert h==r['hashes'] and seen.isdisjoint(h) and s==16000 and len(y)==r['frames']
            seen.update(h)
            z=idx[r['wav_path']];k=r['kind']
            assert all(x['transcript']==r['script'] and x['group']==r['pair'] for x in z.values())
            if k==4:
                assert set(z)=={'clarify'} and abs(y).max()<.02
                continue
            pairs[r['pair']].append(z)
            if k==3:
                a=np.sqrt((y.reshape(-1,160)**2).mean(axis=1))>.035
                bounds=np.flatnonzero(np.diff(np.r_[0,a,0]))
                freqs=[np.argmax(abs(np.fft.rfft(y[i*160:j*160],16000))) for i,j in bounds.reshape(-1,2)]
                assert len(freqs)==int(z['count']['target'])==len(r['events'])
                assert all(abs(x-y[1])<=1 for x,y in zip(freqs,r['events']))
                for key in ['high','low']:
                    assert z[key]['gt_args']==dict(pitch=key,count=sum(int((f>700)==(key=='high')) for f in freqs))
                continue
            script=r['script']
            assert script not in seen_scripts
            seen_scripts.add(script)
            digits='零一二三四五六七八九' if r['zh'] else 'zero one two three four five six seven eight nine'.split()
            found=list(''.join(re.findall(r'[零一二三四五六七八九]，[零一二三四五六七八九]，[零一二三四五六七八九]',script)).replace('，','')) if r['zh'] else re.findall(r'\b(?:'+'|'.join(digits)+r')\b',script)
            ns=[int(''.join(str(digits.index(w)) for w in found[i:i+3])) for i in range(0,len(found),3)]
            n=r['number']
            assert ns==([r['previous']] if r['previous'] is not None else [])+[n]
            used.update(ns)
            assert z['extract']['target']==str(n)
            assert z['note']['gt_args']==dict(kind=['ticket','service','log'][k],number=n)
            assert z['act']['gt_args']==[dict(ticket_id=n),dict(node=n,service='cache'),dict(path=f'logs/{n}.log',tail_lines=10)][k]
            text=z['lookup']['user_prompt']
            paths=dict(re.findall(r'^(\d+) = (.+)$',text,re.M))
            assert z['lookup']['gt_args']==dict(path=paths[str(n)],tail_lines=int(re.search(r'\d+',text)[0]))
        assert nums.isdisjoint(used);nums.update(used)
        for g in pairs.values():
            assert len(g)==2
            a,b=g
            assert set(a)==set(b)
            for role,x in a.items():
                v=b[role]
                assert x['user_prompt']==v['user_prompt'] and x['tools']==v['tools']
                assert (x['target']==v['target'])==(role=='count')
                if role!='count' and 'gt_tool' in v:
                    assert not score(x,dict(tool_calls=[dict(function=dict(name=v['gt_tool'],arguments=v['gt_args']))]),'tool_calls')
        info[split]=dict(clips=len(assets),rows=len(rows),pairs=len(pairs),minutes=round(sum(r['frames'] for r in assets)/960000,2),
            roles=collections.Counter(x['role'] for x in rows),lang=collections.Counter(x['lang'] for x in rows),
            corrected=sum(bool(r.get('previous')) for r in assets),tools=sum('gt_tool' in x for x in rows))
    info.update(v511_files=len(read(root.parent/'v511/audio.json')),pcm_overlap=0,spoken_id_overlap=0,script_duplicates=0)
    for split in ['train','dev']:
        out=root/(split+'.zip')
        with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED) as f:
            for p in files:
                if p.name.startswith(split+'_') or (p.parent.name=='wav' and p.name in {Path(a['wav_path']).name for a in read(root/(split+'_assets.json'))}):
                    f.write(p,p.relative_to(root))
        with zipfile.ZipFile(out) as f:
            assert not f.testzip() and len(f.namelist())==info[split]['clips']+2
        info[split].update(zip_bytes=out.stat().st_size,sha256=sha(out.read_bytes()))
    print(json.dumps(info,indent=1))
    (root/'audit.json').write_text(json.dumps(info,indent=1),encoding='utf8')
if __name__=='__main__':check(Path(sys.argv[1]))
