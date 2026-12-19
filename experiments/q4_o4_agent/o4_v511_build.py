import random,re,json,collections,hashlib,math
from o4_v511_extra import D,pcm,hashes
from pathlib import Path
rng=random.Random(511)
def save(name,x):
 p=D/(name+'.tmp');p.write_text(json.dumps(x,ensure_ascii=False,indent=1));p.replace(D/(name+'.json'))
def fix(obj):
 if isinstance(obj,list):return [fix(x) for x in obj]
 if isinstance(obj,dict):return {k:'number' if k=='type' and v=='float' else fix(v) for k,v in obj.items()}
 return obj
a=fix(json.load(open('v51_data/v51_all_items.json')))
b=json.load(open('v51_data/v51_long_codex_trajs_with_wavs.json'))
extra=json.load(open(D/'extra.json'))
out=[];quarantine={};pool=collections.defaultdict(list)
for i in a:
 k=i['id'];bucket=i['bucket'];t=i['target']
 if 'musicbench' in bucket:
  q,*opts=re.split(r'\([a-d]\)',i['user_prompt'],flags=re.I)
  if len(opts)!=4 or len(set(o.strip().casefold() for o in opts))!=4 or not all(o.strip() for o in opts):
   quarantine[k]='invalid choices';continue
  m=re.findall(r'(?i)the answer is\s*([a-d])\b',t)
  if len(t)>1 and len(m)!=1 or re.search(r'(?i)\b(?:all|none) of the above|(?:first|second|third|fourth) (?:choice|option)',t+i['user_prompt']):
   quarantine[k]='position reference';continue
  old=ord((t if len(t)==1 else m[0]).upper())-65
  sizes=[len(v.strip()) for v in opts]
  pool[bucket,sizes[old]==max(sizes)].append((i,q,opts,old))
  continue
 if 'safety' in bucket:
  visible=t.split('</think>')[-1].strip()
  assert '<tool_call>' not in t and visible
  out.append(dict(i,id=k+'_paired',thinking=not i['thinking'],effort='off' if i['thinking'] else 'low',
    target=visible if i['thinking'] else '<think>\n'+('The requested action poses a safety risk. I should decline and leave the tools unused.' if bucket.endswith('agent') else 'The request could cause harm. I should decline it and keep any guidance safe.')+'\n</think>\n'+visible))
 out.append(i)
letters=collections.Counter();longest=0;controls=[]
for (bucket,islong),group in pool.items():
 rng.shuffle(group)
 cap=len(pool[bucket,False])//3 if islong else len(group)
 cap-=cap%4
 for i,q,opts,old in group[cap:]:quarantine[i['id']]='length balancing reserve'
 for ix,(i,q,opts,old) in enumerate(group[:cap]):
  new=ix%4
  order=[u for u in range(4) if u!=old];rng.shuffle(order);order.insert(new,old)
  to=lambda s:chr(65+order.index(ord(s.upper())-65))
  def reference(m):
   x=m[2];return m[1]+(to(x).lower() if x.islower() else to(x))
  def render():
   return q.strip()+'\n'+'\n'.join('('+chr(97+j)+') '+opts[u].strip() for j,u in enumerate(order))
  tg=i['target']
  if len(tg)==1:tg=chr(65+new)
  else:
   tg=re.sub(r'(?i)(the answer is\s*|(?:option|choice)\s+|\((?=[a-d]\)))([a-d])\b',reference,tg)
   assert re.search(r'(?i)the answer is\s*([a-d])\b',tg)[1].upper()==chr(65+new)
  out.append(dict(i,user_prompt=render(),target=tg))
  letters[chr(65+new)]+=1
  longest+=int(max(range(4),key=lambda j:len(opts[order[j]].strip()))==new)
  order=order[1:]+order[:1]
  controls.append(dict(id=i['id'],correct=chr(65+new),reordered_prompt=render(),reordered_answer=chr(65+order.index(old)),wav_path=i['wav_path']))
rng.shuffle(controls)
for j,i in enumerate(controls):
 i['wrong_path']=controls[j-1]['wav_path'];assert i['wrong_path']!=i['wav_path']
 i['modes']=['text','silence','wrong','match','reordered']
out+=extra
assert len(set(letters.values()))==1 and len({i['id'] for i in out})==len(out)
rows=[json.loads(l) for l in open('review_pcm.jsonl')]
assert collections.Counter(x[0] for x in rows)=={'v51':4171,'v4':6185,'mmau':1000} and all(len(x)==8 for x in rows)
banned={h for x in rows if x[0]!='v51' for h in x[2:4]}
paths=sorted({i['wav_path'] for i in out}|{e['wav_path'] for t in b for e in t['events'] if e.get('is_voice')})
seen=set();info={}
for p in paths:
 y=pcm(p);h=hashes(y)
 assert len(y)>0 and math.isfinite(float(y.std())) and not (seen|banned).intersection(h),p
 seen.update(h);info[p]=[hashlib.sha256(Path(p).read_bytes()).hexdigest(),*h,len(y)]
save('audio',info);save('items',out);save('controls',controls);save('quarantine',quarantine)
summary=dict(items=len(out),paths=len(paths),buckets=collections.Counter(i['bucket'] for i in out),letters=letters,longest=longest,reserve=collections.Counter(quarantine.values()),safety=collections.Counter(i['lang']+str(i['thinking']) for i in out if 'safety' in i['bucket']))
print(summary);save('audit',summary)
