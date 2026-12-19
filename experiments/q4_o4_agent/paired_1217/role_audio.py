"""Offline synthesis. Run from the repository root with a fresh output directory."""
import json,random,hashlib,sys
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from math import gcd
R=16000
def spoken(n,zh):
    return ('，'.join('零一二三四五六七八九'[int(x)] for x in str(n)) if zh else ', '.join('zero one two three four five six seven eight nine'.split()[int(x)] for x in str(n)))
def synth(v,p,text):
    import win32com.client as com
    s=com.Dispatch('SAPI.SpFileStream')
    s.Format.Type=22
    s.Open(str(p),3,False)
    try:
        v.AudioOutputStream=s
        v.Speak(text,16)
    finally:s.Close()
    y,r=sf.read(p)
    g=gcd(r,R)
    return resample_poly(y,R//g,r//g)
def prompts(k,z,d):
    return ([f'查一下工单{d}的进度',f'帮我看看编号为{d}的工单办到哪儿了',f'我想知道工单{d}现在什么状态',f'麻烦跟进一下这张工单，号码是{d}，只看进度'],
    [f'Check the status of ticket {d}',f'How is ticket number {d} coming along',f'Look up the progress on ticket {d}',f'Could you tell me where things stand on ticket {d}'],
    [f'检查一下节点{d}上的缓存服务状态',f'帮我查查{d}号节点上缓存服务还在运行吗',f'缓存服务正常吗，查一下节点{d}',f'我要看缓存服务的运行情况，节点编号{d}'],
    [f'Check the cache service on node {d}',f'Is the cache service running on node {d}',f'Look up the status of the cache service on node {d}',f'Can you check whether the cache service is up on node number {d}'],
    [f'读一下第{d}号日志的末尾十行',f'帮我打开编号{d}的日志，只看最后十行',f'我想看日志{d}的最后十行',f'找出编号为{d}的日志，读末尾十行'],
    [f'Read the last ten lines of log number {d}',f'Show me the final ten lines from log {d}',f'Get the last ten lines from log number {d}',f'Can I see the tail of log {d}, just ten lines'])[2*k+int(not z)]
def main(root):
    import win32com.client as com
    root.mkdir(parents=True,exist_ok=True)
    wav=root/'wav';wav.mkdir(exist_ok=True)
    v=com.Dispatch('SAPI.SpVoice')
    voices={a.GetDescription().split()[1]:a for a in v.GetVoices()}
    rng=random.Random(121717)
    numbers=[(a,b) for a in range(10,100) for b in (0,2,4,6,8)]
    rng.shuffle(numbers)
    rows=[]
    ids=[(10*a+b)//2 for a,b in numbers[::-1][:180]]
    for ix in range(180):
        k=ix%3;zh=ix%6<3;dev=ix>=144
        voice='Huihui' if zh else ('David' if dev else 'Zira')
        v.Voice=voices[voice];rate=rng.choice([-1,0,1,2]);v.Rate=rate
        pair='s%03d'%ix
        a,b=numbers.pop()
        prefix=10*a+b
        rev=(ix//6)%3==1
        other=set(ids[:144] if dev else ids[144:])
        prev=next(n for n in (prefix+2 if b<8 else prefix-2, prefix+10 if a<99 else prefix-10, prefix+100 if a<90 else prefix-100,2*ids[(ix+1 if ix not in (143,179) else ix-1)]) if n//2 not in other and n//2 in ids)
        snr=rng.choice([None,19,25,32])
        for side in (0,1):
            val=prefix+side;uid=pair+str(side)
            d=spoken(prev if rev else val,zh)
            script=prompts(k,zh,d)[3 if dev else (ix//18)%3]
            if rev:script+=('。说错了，编号改为' if zh else '. Sorry, change the number to ')+spoken(val,zh)
            script+='。' if zh else '.'
            p=wav/(uid+'.wav')
            y=synth(v,root/'scratch.wav',script)
            y=y*.72/np.max(abs(y))
            if snr:y+=np.random.default_rng(121700+ix).normal(0,np.std(y)*10**(-snr/20),len(y))
            assert np.isfinite(y).all() and np.max(abs(y))<1
            sf.write(p,y,R,subtype='PCM_16')
            rows.append(dict(uid=uid,pair=pair,kind=k,zh=zh,split='dev' if dev else 'train',voice=voice,rate=rate,snr=snr,number=val,previous=prev if rev else None,script=script))
        if ix%30==0:print(ix,flush=True)
    (root/'speech.json').write_text(json.dumps(rows,ensure_ascii=False,indent=1),encoding='utf8')
if __name__=='__main__':main(Path(sys.argv[1]).resolve())
