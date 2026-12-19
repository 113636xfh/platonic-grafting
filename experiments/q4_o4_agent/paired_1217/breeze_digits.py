"""Blind transcription. stdout is streamed straight to the local permanent drive."""
import base64,json,zipfile,urllib.request,sys,concurrent.futures,time
from pathlib import Path
def run(x):
 uid,w,zh=x
 inst='你在做听写练习。只提取说话人读出的三位编号，若有改口按顺序输出前后两个编号。只输出数字。' if zh else 'Listen to a recording for a digit recognition test. Extract the three-digit IDs spoken in order, including both the initial and corrected IDs if present. Respond with digits only.'
 b=dict(model='verify-omni',temperature=0,max_tokens=18,messages=[dict(role='system',content=inst),dict(role='user',content=[dict(type='input_audio',input_audio=dict(format='wav',data=base64.b64encode(w).decode()))])])
 req=urllib.request.Request('http://127.0.0.1:18483/v1/chat/completions',data=json.dumps(b).encode(),headers={'Content-Type':'application/json'})
 try:
  with urllib.request.urlopen(req,timeout=90) as f:r=json.load(f)['choices'][0]
  return dict(uid=uid,text=r['message']['content'],finish=r['finish_reason'])
 except urllib.error.HTTPError as e:raise ValueError(e.read()[:250])
def inputs():
 for p in sorted(Path('.').glob('part??.zip')):
  with zipfile.ZipFile(p) as z:
   for a in json.loads(z.read('meta.json')):
    uid=a['uid'];n=int(uid[1:4])
    if int(sys.argv[2])<=n<int(sys.argv[3]):
     yield uid,z.read(uid+'.wav') if sys.argv[1]=='clean' else Path('mix',uid+'.wav').read_bytes(),n%6<3
with concurrent.futures.ThreadPoolExecutor(4) as ex:
 for row in ex.map(run,inputs()):print(json.dumps(row,ensure_ascii=False),flush=True)
