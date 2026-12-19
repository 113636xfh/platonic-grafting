import json,tarfile,io,hashlib,math,re
from pathlib import Path
import numpy as np,soundfile as sf
from scipy.signal import resample_poly
D=Path('v511').resolve()
def hashes(y):
 return [hashlib.sha256(z.tobytes()).hexdigest() for z in (y,np.clip(np.floor(y*32768),-32768,32767).astype('<i2'))]
def pcm(p):
 x,s=sf.read(p,dtype='float32',always_2d=True)
 y=x.mean(1);g=math.gcd(s,16000)
 return resample_poly(y,16000//g,s//g) if s!=16000 else y
def build():
 rows=[json.loads(l) for l in open('review_pcm.jsonl')]
 assert len(rows)==11356 and all(len(r)==8 for r in rows)
 banned={v for r in rows for v in r[2:4]}
 R=Path('/mnt/hdd2/Small-audio_encoder')
 items=[];hold=[]
 def norm(t):return re.sub(r'[\W_]+','',t.casefold())
 for f in sorted((R/'downloads/FLEURS').glob('*/train.tar.gz')):
  lang=f.parent.name
  root=R/'dataset_metadata/FLEURS'/lang
  def labels(file):
   return {x[1]:x[2].strip() for line in file.read_text().splitlines() if len(x:=line.split('\t'))>=3}
  if not (root/'train.tsv').exists():continue
  data=labels(root/'train.tsv')
  seen={norm(t) for g in root.glob('*.tsv') if g.name!='train.tsv' for t in labels(g).values()}
  n=0
  with tarfile.open(f,'r|gz') as tar:
   for m in tar:
    name=Path(m.name).name
    t=data.get(name,'')
    if not m.isfile() or not 5<=len(t)<=180 or norm(t) in seen or '<' in t:continue
    y=pcm(io.BytesIO(tar.extractfile(m).read()))
    if not 16000<=len(y)<=240000 or not np.isfinite(y).all() or y.std()<.001:continue
    p=D/f'fl_{lang}_{n}.wav'
    sf.write(p,y,16000,subtype='PCM_16')
    h=hashes(pcm(p))
    if banned.intersection(h):continue
    seen.add(norm(t));banned.update(h)
    (hold if n<2 else items).append(dict(id=p.stem,lang=lang,bucket='V511_FLEURS',wav_path=str(p),user_prompt='Transcribe the exact spoken words in the original language.',target=t,thinking=False,effort='off',source=name))
    n+=1
    if n==18:break
  print(lang,n,flush=True)
 assert items
 with tarfile.open(D/'fleurs.tmp','w') as tar:
  for i in items+hold:tar.add(i['wav_path'],arcname=Path(i['wav_path']).name)
 (D/'fleurs.tmp').rename(D/'fleurs.tar')
 meta=np.load('../pg_text_dec15/aud_manifest.npz')
 voices={s.split('_')[1] for s in meta['ids']}
 texts={norm(s) for s in meta['txt']}
 cand=json.load(open('/mnt/ssd2/r9_full/clean_full_items.json'))
 for i in cand:
  if i['ds']!='L2Arctic_Err' or i['split']!='train':continue
  p=Path(i['wav_path']);t=i.get('transcript','')
  if not t or norm(t) in texts or not p.is_file():continue
  assert p.parent.name in voices
  h=hashes(pcm(p))
  if banned.intersection(h):continue
  texts.add(norm(t));banned.update(h)
  hold.append(dict(id=i['id'],lang='en',bucket='L2_holdout',wav_path=str(p),target=t))
 print('train',len(items),'hold',len(hold))
 for file,obj in [('extra',items),('holdout',hold)]: (D/(file+'.json')).write_text(json.dumps(obj,ensure_ascii=False))
if __name__=='__main__':build()
