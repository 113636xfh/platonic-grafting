from pathlib import Path
import json,hashlib,random,re,collections,sys
import torch,jinja2
from o4_v5_lora_sft import PILOT_DIR,enc,END,pad,SOFT_LEFT_IDS,SOFT_RIGHT_IDS,validate_sft_target,pack_v4_batches
D=PILOT_DIR/'v511'
template=Path('/mnt/ssd2/models/Qwen4-35B-A3B-NVFP4/tokenizer-compat/chat_template.jinja').read_text()
env=jinja2.Environment(trim_blocks=True,lstrip_blocks=True)
env.filters['tojson']=lambda v,**kw:json.dumps(v,ensure_ascii=False,**kw)
def fail(s):raise ValueError(s)
env.globals['raise_exception']=fail
tpl=env.from_string(re.sub(r'{%-?\s*(?:end)?generation\s*-?%}','',template))
marker='__O4_REPLACE_HERE__'
def read(file):return json.loads((D/file).read_text())
def save(file,x):
 p=D/(file+'.tmp');p.write_text(json.dumps(x,ensure_ascii=False,indent=1));p.replace(D/file)
def render(messages,tools=None,effort='off',generate=True):
 return tpl.render(messages=messages,tools=tools or [],reasoning_effort=effort,add_generation_prompt=generate)
def msg(role,content):return dict(role=role,content=content)
def size(h):return len(h)+len(SOFT_LEFT_IDS)+len(SOFT_RIGHT_IDS)
def getcache():
 info=read('audio.json');cache={};keys={}
 for j in range(3):
  keys.update(read(f'keys{j}.json'))
  cache.update(torch.load(D/f'cache{j}.pt',weights_only=True,map_location='cpu',mmap=True))
 assert len(cache)==len(keys)==4347
 for p,(sha,_,__,n) in info.items():
  assert keys[p]==sha and abs(len(cache[p])-n/640)<=2,(p,n,len(cache[p]))
 return cache
def short(cache):
 out=[]
 items=read('items.json')
 for i in items+contextual(items):
  h=cache[i['wav_path']];up=i['user_prompt']
  messages=([msg('system',i['sys_prompt'])] if i.get('sys_prompt') else [])+i.get('history',[])+[msg('user',marker+('\n'+up if up else ''))]
  s=render(messages,i.get('tools'),i['effort'])
  pre,suf=map(enc,s.split(marker));t=i['target'].strip()
  assert not validate_sft_target(t,i['thinking']),i['id']
  if i['thinking']:
   assert t.startswith('<think>') and s.endswith('<think>')
   t=t[7:]
  else:assert s.endswith('<think></think>')
  ids=enc(t)+[END]
  total=len(pre)+size(h)+len(suf)+len(ids)
  assert total<=2920 and len(ids)>1,(i['id'],total)
  out.append(dict(id=i['id'],bucket=i['bucket'],pre=pre,suf=suf,tgt_ids=ids,h_pre=h,tot_len=total))
 return out

def clean(s):
 s=re.sub(r'(?i)(?:bearer\s+[\w.=-]{10,}|(?:sk-|ghp_|github_pat_|AKIA)[\w-]{12,}|(?:password|api[_-]?key|token)\s*[:=]\s*["\x27]?[^\s"\x27]{6,}|[\w.+-]+@[\w.-]+\.\w+|-----BEGIN [^-]*PRIVATE KEY-----[\s\S]*?-----END [^-]*PRIVATE KEY-----)','[redacted]',s)
 return s.replace('<|','＜|').replace('</parameter>','＜/parameter>').replace('<tool_call>','＜tool_call>').replace('</tool_call>','＜/tool_call>')
def tool(name,props,required):
 return dict(type='function',function=dict(name=name,description={'exec':'Run JavaScript in the tool environment.','wait':'Poll a running cell.','request_user_input_async':'Ask the user for clarification.'}[name],parameters=dict(type='object',properties={k:dict(type=v) for k,v in props.items()},required=required)))
tools=[tool('exec',{'input':'string'},['input']),tool('wait',{'cell_id':'string','yield_time_ms':'integer','max_tokens':'integer','terminate':'boolean'},['cell_id']),tool('request_user_input_async',{'questions':'array'},['questions'])]
def long(cache):
 raw=json.loads((PILOT_DIR/'v51_data/v51_long_codex_trajs_with_wavs.json').read_text())
 seqs=[];stats=collections.Counter();coverage=set()
 for tr in raw:
  ev=tr['events'];blocks=[];live=None;seen_call=False
  for j,e in enumerate(ev):
   role=e['role'];body=clean(e.get('text','')).strip()
   if role=='user':
    live=e['wav_path'] if e.get('is_voice') else None
    seen_call=False;blocks.append([msg('user',marker if live else body),live,None,None])
   elif role=='assistant' and body:
    blocks.append([msg('assistant',body),None,'response' if live else None,live])
   elif role=='tool_call':
    if j+1>=len(ev) or ev[j+1]['role']!='tool_output':continue
    name=e['name'];arg=e['arguments']
    params={'input':clean(arg)} if name=='exec' else json.loads(arg)
    schema=next(t['function']['parameters'] for t in tools if t['function']['name']==name)
    assert set(schema['required'])<=params.keys()<=schema['properties'].keys()
    tc=dict(type='function',function=dict(name=name,arguments=params))
    supervised=live and not seen_call and name=='exec' and len(arg)<2200 and clean(arg)==arg and not re.search(r'(?i)password|secret|credential|\.env\b|rm -rf|remove-item|git push|shutdown|del /|token\s*=',arg)
    blocks.append([dict(role='assistant',content='',tool_calls=[tc]),None,'call' if supervised else None,live])
    if supervised:seen_call=True
    blocks.append([msg('tool',clean(ev[j+1].get('text',''))),None,None,None])
  # Include a complete initial response, the first eligible call and final reply per voice turn.
  header=enc(render([msg('system','You are a coding assistant. Follow spoken and written requests and respect prior constraints.')],tools,generate=False))
  voice_idx=[j for j,x in enumerate(blocks) if x[1]]
  material=[]
  for m,wp,kind,owner in blocks:
   text=render([m],generate=False).split('<|im_end|>\n',1)[1]
   h=cache[wp] if wp else None
   if wp:
    a,b=map(enc,text.split(marker));toks=a+[pad]*size(h)+b
   else:toks=enc(text)
   start=len(enc('<|im_start|>assistant\n<think></think>')) if kind else 0
   if kind:
    assert toks[:start]==enc('<|im_start|>assistant\n<think></think>') and toks[-2]==END
   material.append((toks,len(a) if wp else 0,h,start))
  selected={}
  for ix,j in enumerate(voice_idx):
   end=next((k for k in range(j+1,len(blocks)) if blocks[k][0]['role']=='user'),len(blocks))
   good=[k for k in range(j+1,end) if blocks[k][2] and len(material[k][0])<=1300 and sum(len(material[z][0]) for z in range(j,k+1))<59000]
   assert good,(tr['id'],j)
   chosen=sorted(set([good[0],good[-1]]+[k for k in good if blocks[k][2]=='call']))
   for k in chosen:selected[k]=j
  pending=sorted(selected)
  while pending:
   batch=[];loss=0;first=selected[pending[0]]
   while pending:
    k=pending[0]
    if sum(len(x[0]) for x in material[first:k+1])+len(header)>62000 or loss+len(material[k][0])>2400:break
    batch.append(pending.pop(0));loss+=len(material[k][0])
   assert batch
   end=batch[-1]+1;start=first;length=len(header)+sum(len(x[0]) for x in material[start:end])
   while start>0 and length+len(material[start-1][0])<=62000:
    start-=1;length+=len(material[start][0])
   if blocks[start][0]['role']=='tool':start+=1
   toks=list(header);spans=[];rp=[];target=[]
   for k in range(start,end):
    ids,off,h,at=material[k]
    if h is not None:spans.append((len(toks)+off,h))
    if k in batch:
     rp.extend(range(len(toks)+at-1,len(toks)+len(ids)-2))
     target.extend(ids[at:-1]);coverage.add(blocks[k][3]);stats[blocks[k][2]]+=1
    toks.extend(ids)
   assert len(toks)<=62000 and spans and len(target)<=2400 and target==[toks[r+1] for r in rp]
   seqs.append(dict(id=tr['id'],toks=toks,audio_spans=spans,read=rp,targets=target))
 assert len(coverage)==60 and stats['call']>10
 print('voice coverage',len(coverage),stats,'lengths',[len(x['toks']) for x in seqs])
 return seqs,dict(stats,coverage=len(coverage),lengths=[len(x['toks']) for x in seqs],loss=sum(len(x['read']) for x in seqs))

def contextual(items):
 # Same waveform, different prior state. No calls are executed.
 quotas=collections.Counter();out=[]
 for i in items:
  if not i['bucket'].startswith('V5_slot_'):continue
  zh=i['lang']=='zh';cancel='cancellation' in i['bucket']
  if not cancel and '<function=get_ticket>' not in i['target']:continue
  group=(zh,cancel)
  if quotas[group]>=24:continue
  quotas[group]+=1
  for index,workspace in enumerate(['delta','omega']):
   pending=7000+len(out)
   if cancel:
    ask=(f'我有一条待执行的草稿，编号 {pending}。下一条语音如果撤回请求，请只回复“已撤回草稿 {pending}”，不要调用工具。' if zh else f'My pending draft is {pending}. If I withdraw my next spoken request, reply only "Draft {pending} withdrawn" without calling a tool.')
    target=f'已撤回草稿 {pending}' if zh else f'Draft {pending} withdrawn'
    ts=i['tools']
   else:
    ask=(f'本轮所有工单查询都用 {workspace} 工作区。语音里如果改号，使用最终确认的号码。' if zh else f'Use workspace {workspace} for all ticket lookups. Use the final corrected number in my voice message.')
    import copy
    ts=copy.deepcopy(i['tools'])
    schema=next(t['function']['parameters'] for t in ts if t['function']['name']=='get_ticket')
    schema['properties']['workspace']={'type':'string','enum':['delta','omega']}
    schema.setdefault('required',[]).append('workspace')
    target=i['target'].split('</think>')[-1].strip().replace('</function>',f'<parameter=workspace>\n{workspace}\n</parameter>\n</function>')
    assert f'<parameter=workspace>\n{workspace}' in target
   out.append(dict(i,id=i['id']+'_ctx'+str(index),bucket='V511_ctx_cancel' if cancel else 'V511_ctx_ticket',tools=ts,thinking=False,effort='off',target=target,history=[msg('user',ask),msg('assistant','好的。' if zh else 'Understood.')]))
 assert len(out)==192
 return out

