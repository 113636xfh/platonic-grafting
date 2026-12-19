import json,sys,os,time,random,zipfile,io,hashlib,concurrent.futures,subprocess
from pathlib import Path
import numpy as np,soundfile as sf
sys.path.insert(0,'/home/xfh/o4_agent_pilot')
import o4_agent_build_data as o
o.OUT_DIR=Path.cwd()
def create():
 refs=json.load(open('refs.json'))
 rows=json.load(open('speech.json'));pool={}
 for r in rows:
  lang='zh' if r['zh'] else 'en'
  key=r['split']+lang
  if key not in pool:
   ids=sorted(k for k,v in refs.items() if v['split']==r['split'] and v['language']==lang)
   random.Random(key).shuffle(ids);pool[key]=ids
  ids=pool[key];speaker=ids[0]
  if r['uid'].endswith('1'):ids.append(ids.pop(0))
  yield dict(r,speaker=speaker)
def main():
 rows=list(create());refs=json.load(open('refs.json'))
 for i in (1,2):
  assert int(subprocess.check_output(['nvidia-smi','-i',str(i),'--query-gpu=memory.free','--format=csv,noheader,nounits']))>15500
 procs=o.start_breeze_servers((1,2),(18481,18482))
 def worker(num):
  for idx in range(num,len(rows)//10,2):
   out=Path(f'part{idx:02}.zip')
   if out.exists():continue
   t=time.monotonic()
   with zipfile.ZipFile(out.with_suffix('.tmp'),'w',zipfile.ZIP_DEFLATED) as z:
    meta=[]
    for r in rows[10*idx:10*idx+10]:
     ref=refs[r['speaker']]
     instr='自然口语，清楚读出每个数字' if r['zh'] else 'Natural conversational speech, pronounce each digit clearly'
     text=r['script'].replace('，','、') if r['zh'] else r['script']
     for j in range(3):
      seed=217000+int(r['pair'][1:])+j*500
      try:
       y=o.call_breeze_clone(18481+num,text,ref['path'],ref['text'],instr,seed)
       if np.isfinite(y).all() and .001<np.std(y)<.4 and (2.6 if r['previous'] else 1.35)<len(y)/16000<13 and np.mean(abs(y)>.998)<.001:break
      except Exception as e:print(r['uid'],str(e),flush=True)
     else:print('reject',r['uid'],flush=True);continue
     y=y*(.75/max(abs(y)));w=io.BytesIO();sf.write(w,y,16000,format='WAV')
     z.writestr(r['uid']+'.wav',w.getvalue())
     meta.append(dict(uid=r['uid'],speaker=r['speaker'],seed=seed,text=text,frames=len(y),sha=hashlib.sha256(w.getvalue()).hexdigest()))
    z.writestr('meta.json',json.dumps(meta,ensure_ascii=False))
   out.with_suffix('.tmp').replace(out)
   print(out,round(time.monotonic()-t,1),flush=True)
 try:
  with concurrent.futures.ThreadPoolExecutor(2) as ex:list(ex.map(worker,[0,1]))
 finally:o.stop_breeze_servers(procs)
if __name__=='__main__':main()
