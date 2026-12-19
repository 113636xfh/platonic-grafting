"""Build a new utterance-disjoint English dev set. This does not establish unseen speakers across historical training."""
from pathlib import Path
import hashlib,json,math,random,numpy as np,soundfile as sf
from scipy.signal import resample_poly
R=Path.home()/'o4_agent_pilot'
exclude=set(json.load(open('exclude_l2.json')))
seen=set()
for row in json.load(open(R/'v511/audio.json')).values():seen.update(row[:3])
def hashes(p):
    x,s=sf.read(p,dtype='float32',always_2d=True)
    y=x.mean(1);g=math.gcd(s,16000)
    if s!=16000:y=resample_poly(y,16000//g,s//g)
    assert len(y)>0 and np.isfinite(y).all()
    return [hashlib.sha256(v).hexdigest() for v in (p.read_bytes(),y.tobytes(),np.clip(np.floor(y*32768),-32768,32767).astype('<i2').tobytes())]
base=Path('/mnt/ssd2/r8_work/l2_parsed')
for p in sorted(exclude):
    if Path(p).parent.name in ('EBVS','YBAA','NJS','ZHAA') and Path(p).exists():seen.update(hashes(Path(p)))
rows=[];rng=random.Random(1217);spoken=set()
for speaker in ('EBVS','YBAA','NJS','ZHAA'):
    files=sorted((base/speaker).glob('*.wav'))
    rng.shuffle(files)
    count=0
    for p in files:
        if str(p) in exclude or p.name in spoken:continue
        h=hashes(p)
        if seen.intersection(h):continue
        rows.append(dict(wav_path=str(p),speaker=speaker,source_label='male' if speaker in ('EBVS','YBAA') else 'female',hashes=h))
        spoken.add(p.name);seen.update(h)
        count+=1
        if count==10:break
    assert count==10
print(json.dumps(rows,indent=1))
