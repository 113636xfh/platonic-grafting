import os,sys,glob,collections,json,zipfile,csv,io,hashlib,random
from pathlib import Path
import pyarrow.parquet as pq
import soundfile as sf
import numpy as np
from scipy.signal import resample_poly
from math import gcd
src=Path('/mnt/hdd2/Small-audio_encoder')
def convert(f):
 y,s=sf.read(f,always_2d=True);y=y.mean(axis=1);g=gcd(s,16000)
 return resample_poly(y,16000//g,s//g) if s!=16000 else y
def main():
 refs={};seen=set();Path('refs').mkdir(exist_ok=True)
 for p in sorted((src/'r7_downloads/esd').glob('train-*.parquet')):
  idx=0
  for b in pq.ParquetFile(p).iter_batches(batch_size=128):
   for i,r in enumerate(b.to_pylist()):
    k=r['speaker_id']
    if k in refs or r['emotion']!='neutral' or len(r['transcript'])<9 or r['transcript'] in seen:continue
    y=convert(io.BytesIO(r['audio']['bytes']))
    if not 2*16000<len(y)<5*16000 or np.std(y)<.006:continue
    out='refs/'+k+'.wav';sf.write(out,y,16000)
    refs[k]=dict(path=out,text=r['transcript'],gender=r['gender'],language=r['language'],source=p.name,index=idx+i,split='dev' if int(k) in [5,10,15,20] else 'train',sha=hashlib.sha256(Path(out).read_bytes()).hexdigest())
    seen.add(r['transcript'])
   idx+=len(b)
  print(p.name,len(refs),flush=True)
 assert len(refs)==20
 Path('refs.json').write_text(json.dumps(refs,ensure_ascii=False,indent=1))
 z=zipfile.ZipFile(src/'downloads/FSD50K/FSD50K.ground_truth.zip')
 pool=collections.defaultdict(list)
 base=Path('/home/xfh/o4_agent_pilot/v5_data/fsd50k_wavs')
 labels='Bus Engine Train Subway_and_metro_and_underground Wind Computer_keyboard Dishes_and_pots_and_pans Stream Car_passing_by Walk_and_footsteps Printer Bird Crowd Rain'.split()
 for r in csv.DictReader(z.read('FSD50K.ground_truth/dev.csv').decode().splitlines()):
  p=base/(r['fname']+'.wav');label=r['labels'].split(',')[0]
  if label not in labels or not p.exists() or r['split']!='train':continue
  y=convert(p)
  if len(y)<32000 or np.std(y)<.001:continue
  sha=hashlib.sha256(y.astype('<f4').tobytes()).hexdigest()
  if sha in seen:continue
  seen.add(sha);pool[label].append(dict(path=str(p),label=label,sha=sha))
 noises=[]
 for label,rows in pool.items():
  if len(rows)<3:continue
  random.Random(label).shuffle(rows)
  for i,row in enumerate(rows):noises.append(dict(row,split='dev' if i%5==0 else 'train'))
 print(len(noises),collections.Counter(x['label'] for x in noises))
 Path('noise.json').write_text(json.dumps(noises,indent=1))
if __name__=='__main__':main()
