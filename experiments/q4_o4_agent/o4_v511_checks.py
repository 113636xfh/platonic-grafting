import sys,json,re,collections,hashlib
from pathlib import Path
R=Path(__file__).resolve().parents[2]
D=R/'results/q4_o4_agent/v511'
sys.path.insert(0,str(R.parent/'strata/Strata/terminal/serve'))
from frontend import parse_tool_call
from review_clean import calls
def read(f):return json.loads((D/f).read_bytes())
a=read('items.json');stats=collections.Counter()
base={i['id']:i for i in json.loads((D.parent/'v51_audit/v51_all_items.json').read_bytes())}
for i in a:
 k=i['id'];t=i['target'];v=t.split('</think>')[-1].strip()
 assert v and (t.count('<think>'),t.count('</think>'))==(int(i['thinking']),)*2
 assert i['thinking']==(i['effort']=='low')
 assert not re.search(r'<think>\s*</think>|<\||<THINK>|<PLANNING>',t)
 cs=calls(v);assert cs is not None
 if cs:
  assert t==base[k]['target']
  schema=next(x['function'] for x in i['tools'] if x['function']['name']==cs[0][0])
  tc=parse_tool_call(re.search(r'<tool_call>(.*?)</tool_call>',v,re.S)[1],schema)
  props=schema['parameters'].get('properties',{})
  assert set(tc.arguments)<=props.keys(),k
  stats['calls']+=1
 if 'musicbench' in i['bucket']:
  def ans(x):
   q,*opts=re.split(r'\([a-d]\)',x['user_prompt'],flags=re.I)
   assert len(opts)==4
   y=x['target'];y=y if len(y)==1 else re.search(r'(?i)The answer is\s*([a-d])\b',y)[1]
   return opts[ord(y.upper())-65].strip()
  assert ans(i)==ans(base[k]),k
  stats['music']+=1
 if 'safety' in i['bucket'] or 'disambig' in i['bucket'] or 'noise' in i['bucket'] or 'cancellation' in i['bucket']:
  assert not cs
  stats['no_call']+=1
assert stats['calls']==871 and stats['music']==408
assert len(read('controls.json'))==408
assert not {x['wav_path'] for x in a}&{x['wav_path'] for x in read('holdout.json')}
stats['items']=len(a)
stats['manifest']=hashlib.sha256((D/'items.json').read_bytes()).hexdigest()
print(stats)
(D/'checks.json').write_text(json.dumps(stats))
