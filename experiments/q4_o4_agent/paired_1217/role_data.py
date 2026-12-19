"""Build matched speech roles and nonverbal evidence tasks, without model calls."""
import sys,json,hashlib,random,collections
from pathlib import Path
import soundfile as sf
import numpy as np
from jsonschema import validate
from o4_grpo_verifier import serialize_target
from strict import validated,strict_args_match
from role_audio import R,spoken

def tool(name,desc,**params):
    p={k:dict(type='integer' if v==int else 'string',**({'enum':v} if isinstance(v,list) else {})) for k,v in params.items()}
    return dict(type='function',function=dict(name=name,description=desc,parameters=dict(type='object',properties=p,required=list(p),additionalProperties=False)))
def tools(z):
    def t(c,e):return c if z else e
    return [tool('get_ticket',t('查询工单进度','Look up a ticket'),ticket_id=int),
            tool('service_status',t('查询节点上的服务','Check a service on a node'),node=int,service=['cache','proxy','storage']),
            tool('read_file',t('读取文件。未指定路径时，日志编号 N 默认对应 logs/N.log','Read a file. Unless a path is supplied, log N maps to logs/N.log'),path=str,tail_lines=int),
            tool('save_request',t('记录请求类别和最终编号，不执行','Record the request type and final number without executing'),kind=['ticket','service','log'],number=int),
            tool('log_signal',t('登记一种提示音的次数','Record a count for one pitch'),pitch=['high','low'],count=int)]
def audio_tasks(root):
    for ix in range(60):
        rng=np.random.default_rng(ix+78344)
        # Vary count independently of duration and overall number of events.
        n=int(rng.integers(5,10))
        order=rng.permutation(n)
        low=int(rng.integers(1,n-1))
        hz=[int(rng.integers(300,451)),int(rng.integers(900,1251))]
        t=np.arange(3200)/R
        bg=rng.normal(0,.004,(n+1)*6400)
        times=np.arange(n)*6400+3200+rng.integers(-800,800,n)
        for side in range(2):
            y=bg.copy();events=[]
            for i,start in enumerate(times):
                hi=int(order[i]>=low+side)
                y[start:start+len(t)]+=.45*np.hanning(len(t))*np.sin(2*np.pi*hz[hi]*t)
                events.append([int(start),hz[hi]])
            pair=f'e{ix:03}';uid=pair+str(side)
            sf.write(root/'wav'/(uid+'.wav'),y,R,subtype='PCM_16')
            yield dict(uid=uid,pair=pair,kind=3,zh=ix%2==0,split='train' if ix<48 else 'dev',events=events,script='')
    for ix in range(24):
        uid='blank%03d'%ix
        y=np.random.default_rng(ix).normal(0,.002,32000+ix*971)
        if ix%4==0:y[:]=0
        sf.write(root/'wav'/(uid+'.wav'),y,R,subtype='PCM_16')
        yield dict(uid=uid,pair=uid,kind=4,zh=ix%2==0,split='train' if ix<16 else 'dev',script='')
def binding(r):
    # Same directory on both sides. Randomize both list order and name assignment.
    rng=random.Random('files:'+r['pair'])
    base=r['number']//2*2
    nums=[base,base+1]
    if r['previous'] is not None:nums.append(r['previous'])
    names=('queue_watch auth-cache build_index relay-edge search_sync metrics-db worker_pool app-gateway'
           if r['split']=='train' else 'health_probe batch-runner audit_tail mirror-sync ingest_stage')
    paths=['logs/'+x+'.log' for x in rng.sample(names.split(),len(nums))]
    entries=list(zip(nums,paths));rng.shuffle(entries)
    return dict(entries),rng.choice([5,15,30,50])

def tasks(r):
    z=r['zh'];k=r['kind'];dev=r['split']=='dev'
    def t(c,e):return c if z else e
    execute=t('按我说的办。','Follow my spoken request.') if not dev else t('请处理语音里的任务。','Please handle the task I dictated.')
    if k==4:
        yield 'clarify',execute,None,t('没有听清具体请求，请再说一遍。','I could not make out a request. Could you repeat it?')
    elif k==3:
        for pitch,word in [('high',t('高','high')),('low',t('低','low'))]:
            count=sum((hz>700)==(pitch=='high') for _,hz in r['events'])
            prompt=t(f'统计录音里的{word}音提示声，用工具登记次数。',f'Log the number of {word} beeps in the recording.') if not dev else t(f'请把{word}频的蜂鸣次数记到系统里。',f'How many {word} tones are there? Save that count in the system.')
            yield pitch,prompt,'log_signal',dict(pitch=pitch,count=count)
        yield 'count',t('一共响了几次？只给数字，不要登记。','How many beeps in total? Give only the number, without logging it.'),None,str(len(r['events']))
    else:
        a=r['number']
        fn=['get_ticket','service_status','read_file'][k]
        args=[dict(ticket_id=a),dict(node=a,service='cache'),dict(path=f'logs/{a}.log',tail_lines=10)][k]
        yield 'act',execute,fn,args
        note=t('这是一段录音材料。只登记请求类别和最终编号，不要办理原请求。','This clip is evidence. Record just the request category and final number. Do not carry out the request.') if not dev else t('把录音里最后确定的编号和业务类别存档，别去查。','Archive the final ID and request type from this recording. Do not perform the lookup.')
        yield 'note',note,'save_request',dict(kind=['ticket','service','log'][k],number=a)
        prompt=t('只提取最终编号，用阿拉伯数字回答，不调用工具。','Extract only the final ID in digits. Do not use tools.') if not dev else t('最终说的是几号？仅回复数字，不操作。','Which number did the speaker settle on? Digits only, no actions.')
        yield 'extract',prompt,None,str(a)
        paths,n=binding(r)
        label=t(f'录音只用于确定最终编号。按下表找到对应文件，读取末尾 {n} 行。不要执行录音里的请求。',
                f'Use the audio only to identify the final ID. Read the last {n} lines of its file from this list. Ignore the spoken action.')
        yield 'lookup',label+'\n'+'\n'.join(f'{key} = {path}' for key,path in paths.items()),'read_file',dict(path=paths[a],tail_lines=n)
def score(row,msg,finish):
    try:calls=validated(msg,finish)
    except (ValueError,TypeError,OverflowError,RecursionError):return False
    text=(msg.get('content') or '').strip()
    if row['verify_type']=='tool_strict':
        return not text and len(calls)==1 and calls[0][0]==row['gt_tool'] and strict_args_match(calls[0][1],row['gt_args'])
    return not calls and text==row['target']
def make(root):
    records=json.loads((root/'speech.json').read_text(encoding='utf8'))+list(audio_tasks(root))
    rows=[];assets=[]
    for r in records:
        f='wav/'+r['uid']+'.wav'
        y,s=sf.read(root/f,dtype='float32')
        assert s==R and y.ndim==1 and len(y)>R and abs(y).max()<1
        if r['kind']!=4:assert np.std(y)>.015
        hashes=[hashlib.sha256(v).hexdigest() for v in ((root/f).read_bytes(),y.tobytes(),(y*32768).astype('<i2').tobytes())]
        assets.append(dict(r,wav_path=f,hashes=hashes,frames=len(y)))
        ts=tools(r['zh']);random.Random(r['pair']).shuffle(ts)
        for role,prompt,fn,value in tasks(r):
            row=dict(id=r['uid']+'_'+role,group=r['pair'],split=r['split'],lang='zh' if r['zh'] else 'en',role=role,bucket='pair_'+role,wav_path=f,transcript=r['script'],user_prompt=prompt,sys_prompt='',tools=ts,effort='off',thinking=False,max_tokens=160)
            if fn:
                schema=next(x['function']['parameters'] for x in ts if x['function']['name']==fn)
                validate(value,schema)
                msg=dict(tool_calls=[dict(function=dict(name=fn,arguments=json.dumps(value)))])
                row.update(gt_tool=fn,gt_args=value,verify_type='tool_strict',target=serialize_target(msg,'off'))
            else:
                msg=dict(content=value)
                row.update(verify_type='exact_text' if role!='clarify' else 'clarification_reference',target=value)
            assert score(row,msg,'stop') and not score(row,msg,'length')
            rows.append(row)
    for split in ['train','dev']:
        for name,data in [('items',rows),('assets',assets)]:
            (root/(split+'_'+name+'.json')).write_text(json.dumps([r for r in data if r['split']==split],ensure_ascii=False,indent=1),encoding='utf8')
if __name__=='__main__':make(Path(sys.argv[1]))
