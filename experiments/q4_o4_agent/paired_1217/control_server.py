import json,urllib.request as http,sys
from pathlib import Path
meta=json.loads(Path('cases.json').read_bytes())
cfg=json.loads(Path('config.json').read_bytes())
url='http://127.0.0.1:18479/v1/chat/completions'
for key,t in json.load(sys.stdin):
    body=dict(model=cfg['model_name'],messages=[dict(role='system',content=meta['system']),dict(role='user',content=t)],tools=meta['tools'],temperature=0,max_tokens=384,reasoning_effort='low')
    req=http.Request(url,data=json.dumps(body).encode(),headers={'Content-Type':'application/json'})
    with http.urlopen(req,timeout=180) as f:d=json.load(f)
    h=d['choices'][0];m=h['message']
    print(json.dumps(dict(key=key,finish=h['finish_reason'],content=m.get('content') or '',calls=m.get('tool_calls') or []),ensure_ascii=False),flush=True)
