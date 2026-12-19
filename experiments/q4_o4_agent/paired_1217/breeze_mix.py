"""Mix the archived Breeze parts locally. All paths relative to the data root."""
import json,random,hashlib,zipfile,io,sys,math,collections
from pathlib import Path
import soundfile as sf,numpy as np
from scipy.signal import resample_poly

def read(p):return json.loads(p.read_text(encoding='utf8'))
def digest(x):return hashlib.sha256(x).hexdigest()
def save(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=1),encoding='utf8')
def mix(root):
    refs=read(root/'refs.json')
    noises=read(root/'noise.json')
    beds=zipfile.ZipFile(root/'beds.zip')
    pools={}
    for split in ('train','dev'):
        ns=[n for n in noises if n['split']==split]
        random.Random(split).shuffle(ns)
        pools[split]=ns
    roles=root.parent/'role_pairs_1217'
    scripts=read(roles/'speech.json')
    for d in ('clean','mix'):(root/d).mkdir(exist_ok=True)
    records=[]
    for p in sorted(root.glob('part??.zip')):
        with zipfile.ZipFile(p) as part:
            meta=json.loads(part.read('meta.json'))
            for a in meta:
                uid=a['uid'];n=int(uid[1:4]);side=int(uid[-1])
                r=scripts[2*n+side];assert r['uid']==uid and r['script'].replace('，','、')==a['text']
                ref=refs[a['speaker']];split=r['split']
                assert ref['split']==split and ref['language']==('zh' if r['zh'] else 'en')
                raw=part.read(uid+'.wav')
                assert digest(raw)==a['sha']
                clean=root/'clean'/(uid+'.wav')
                clean.write_bytes(raw)
                y,s=sf.read(clean)
                assert s==16000 and len(y)==a['frames'] and np.isfinite(y).all() and abs(y).max()<.99
                pool=pools[split]
                bed=pool[(n if split=='train' else n-144)%len(pool)]
                key=Path(bed['path']).name
                b,h=sf.read(io.BytesIO(beds.read(key)),always_2d=True)
                b=b.mean(axis=1)
                if h!=16000:
                    g=math.gcd(h,16000);b=resample_poly(b,16000//g,h//g)
                assert digest(b.astype('<f4').tobytes())==bed['sha']
                b-=np.mean(b)
                rng=random.Random(128900+n)
                db=rng.choice([10,14,18,22])
                offset=rng.randrange(len(b))
                # Reflected extension avoids jumps at a repeated background boundary.
                b=np.pad(b,(0,len(y)),mode='reflect')[offset:offset+len(y)]
                assert np.std(b)>1e-5
                b*=np.linalg.norm(y)/np.linalg.norm(b)*10**(-db/20)
                gain=.85/abs(y+b).max()
                target=root/'mix'/(uid+'.wav')
                sf.write(target,gain*(y+b),16000,subtype='PCM_16')
                m,s=sf.read(target)
                measured=20*np.log10(np.linalg.norm(y*gain)/np.linalg.norm(m-y*gain))
                assert abs(measured-db)<.05 and abs(m).max()<.86
                records.append(dict(r,voice=a['speaker'],rate=None,snr=db,tts_seed=a['seed'],tts_text=a['text'],
                    source=ref['source'],gender=ref['gender'],clean_sha=a['sha'],clean_path='clean/'+uid+'.wav',
                    mix_sha=digest(target.read_bytes()),mix_path='mix/'+uid+'.wav',noise=key,noise_label=bed['label'],
                    noise_sha=bed['sha'],offset=offset,gain=gain,measured_snr=round(measured,4),frames=len(m)))
    save(root/'inventory.json',records)
    print(len(records),collections.Counter(x['snr'] for x in records))
if __name__=='__main__':mix(Path(sys.argv[1]))
