"""Run matched, independent OBQA and the original MMAU seed. Save each response locally."""

from pathlib import Path
import json
import subprocess
import time
import sys

HERE = Path(__file__).resolve().parent
DEST = HERE.parents[1] / "results/q4_o4_agent/expanded"
extra = r"""
import pyarrow.parquet as pq
import soundfile as sf
if mode=='heldout':
 t=pq.read_table('/home/xfh/audio_benchmarks/VoiceBench/openbookqa/test-00000-of-00001.parquet',columns=['audio','reference'],use_threads=False)
 for i in range(50,150):
  u=[audio(t['audio'][i].as_py()['bytes']),text('Listen to the spoken multiple-choice question and all four options. Reply with ONLY the correct option letter (A, B, C, or D).')]
  for ef in (['off','low'] if i%2 else ['low','off']):
   run('obqa',i,'match',u,str(t['reference'][i].as_py()).strip().upper(),ef)
if mode=='raw300':
 rng=random.Random(42)
 pool={'speech':[],'sound':[],'music':[]}
 shards=sorted(glob.glob('/home/xfh/audio_benchmarks/MMAU/data/test_mini-*.parquet'))
 for sp in shards:
  for i,t in enumerate(pq.read_table(sp,columns=['task','id','question','choices','answer'],use_threads=False).to_pylist()):
   k=str(t['task']).lower()
   c=list(map(str,t['choices']))
   y=str(t['answer'])
   if k in pool and 2<=len(c)<=4 and y in c:
    pool[k].append((sp,i,str(t['id']),t['question'],c,'ABCD'[c.index(y)]))
 selected={}
 for k,a in pool.items():
  rng.shuffle(a)
  for sp,i,uid,q,c,y in a[:100]:
   selected[sp,i]=(k,uid,q,c,y)
 assert len(selected)==300
 for sp in shards:
  col=pq.read_table(sp,columns=['audio'],use_threads=False)['audio']
  for i in range(len(col)):
   raw=col[i].as_py()['bytes']
   assert raw
   if (sp,i) not in selected:continue
   k,uid,q,c,y=selected[sp,i]
   prompt='Listen to the audio and answer the multiple-choice question. Reply with ONLY the single option letter (A, B, C, or D).\nQuestion: '+q+'\n'+'\n'.join('ABCD'[j]+'. '+s for j,s in enumerate(c))
   info=sf.info(io.BytesIO(raw))
   details=dict(codec=info.format,subtype=info.subtype,rate=info.samplerate,channels=info.channels,sha=hashlib.sha256(raw).hexdigest())
   for cond in (['match','blind'] if i%2 else ['blind','match']):
    run(k,uid,cond,[audio(raw),text(prompt)] if cond=='match' else prompt,y,budget=16)
  del col
"""
for _ in range(300):
    if b"ready: http" in (DEST / "server.log").read_bytes():
        break
    time.sleep(1)
else:
    raise TimeoutError
for mode in sys.argv[1:]:
    src = (
        (HERE / "review_eval.py")
        .read_text(encoding="utf8")
        .replace(
            "    print(json.dumps(rec,",
            '    if mode=="raw300": rec.update(details)\n    print(json.dumps(rec,',
        )
    )
    p = DEST / (mode + ".jsonl")
    with p.open("xb", buffering=0) as f:
        subprocess.run(
            [
                "ssh",
                "e5",
                "cd ~/o4_agent_pilot && OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 ~/.venv/bin/python3 - "
                + mode,
            ],
            input=(src + "\n" + extra).encode(),
            stdout=f,
            check=True,
        )
    rows = list(map(json.loads, p.read_bytes().splitlines()))
    print(
        mode, len(rows), p.stat().st_size, sum("error" in r for r in rows), flush=True
    )
    assert len(rows) == dict(heldout=200, raw300=600, after=34, voice=48)[mode]
