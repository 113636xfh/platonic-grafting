from pathlib import Path
import json,re,collections
paths=sorted((Path.home()/'.pi/agent/sessions').rglob('*.jsonl'),key=lambda p:p.stat().st_mtime,reverse=True)
for f in paths[:2]:
 a=[json.loads(l) for l in f.read_bytes().splitlines()]
 print(f.name,collections.Counter(x['type'] for x in a))
 for x in a:
  m=x.get('message',{})
  if m.get('role')=='assistant':
   c=m.get('content',[])
   calls=[i['name'] for i in c if i['type']=='toolCall']
   txt=' '.join(i.get('text','') for i in c if i['type']=='text')
   if '<tool_call>' in txt or m.get('stopReason')=='error' or 'job' in calls:
    print(x['timestamp'],m.get('model'),calls,re.findall('<function=([^>]+)>',txt),m.get('stopReason'),str(m.get('errorMessage',''))[:90])
  if m.get('role')=='toolResult' and m.get('isError') and f==paths[0]:
   print(x['timestamp'],m.get('toolName'),'failed',str(m.get('content'))[:90])
 print(collections.Counter(y.get('name') for r in a if r.get('message',{}).get('role')=='assistant' for y in r['message']['content'] if y.get('type')=='toolCall'))
 if f==paths[0]:
  for i,x in enumerate(a):
   s=json.dumps(x,ensure_ascii=False)
   if re.search(r'\bjob\b',s,re.I):print(i,x['type'],x.get('message',{}).get('role'),repr(re.search(r'.{0,30}\bjob\b.{0,48}',s,re.I)[0])[:95])
