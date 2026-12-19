"""Short isolated adaptation using Stage 2 model and analytical VJP, Qwen4 native templating."""
import os,sys,json,random,hashlib,time,math,tempfile,subprocess
from pathlib import Path
sys.path.append('/home/xfh/.venv/lib/python3.12/site-packages')
sys.path.insert(0,'/home/xfh/o4_agent_pilot/stage12')
import stage2_timbre_sft_grpo as s
from o4_v511_data import render,marker,msg,size,validate_sft_target
from q4_audio_direct import enc,pad,tensor,DEFAULT_LM_HEAD_ST,load_lm_head
import torch,numpy as np
R=Path(__file__).resolve().parent
base=s.OUT_CKPT
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def export(step):
    name='pilot_%02d.npz'%step
    tmp=R/('temp'+name)
    model.export_bundle(tmp)
    with np.load(tmp) as x,np.load(base) as b:
        assert set(x)==set(b) and np.array_equal(x['soft'],b['soft'])
        assert all(np.isfinite(x[k]).all() for k in x)
        assert not np.array_equal(x['W_base'],b['W_base'])
    tmp.replace(R/name)
    h=sha(R/name)
    print('READY',name,h,flush=True)
    ack=R/(name+'.ack')
    while not ack.exists() or ack.read_text().strip()!=h:time.sleep(1)
def build():
    cache=torch.load(R/'tower.pt',weights_only=True,map_location='cpu')
    train=json.load(open(R/'train_items.json'))
    dev=json.load(open(R/'dev_items.json'))
    assert len(train)==504 and len(dev)==152 and {x['wav_path'] for x in train}.isdisjoint(x['wav_path'] for x in dev)
    rng=random.Random(1217);rng.shuffle(train)
    by={}
    for x in train:by.setdefault(x['wav_path'],{})[x['role']]=x
    items=[]
    for i,variants in enumerate(by.values()):
        x=variants[['act','extract','note','lookup'][i%4]]
        t=render([msg('user',marker+'\n'+x['user_prompt'])],x['tools'],'off')
        assert t.endswith('<think></think>') and not validate_sft_target(x['target'],False)
        pre,suf=map(enc,t.split(marker));h=cache[x['wav_path']]
        ids=enc(x['target'])+[s.END]
        n=len(pre)+len(suf)+size(h)+len(ids)
        assert n<=2920
        items.append(dict(id=x['id'],pre=pre,suf=suf,h=h,ids=ids,tot_len=n))
    batches=s.pack_v4_batches(items,2920,1217)[:32]
    print('plan',len(batches),sum(map(len,batches)),len(pre),len(suf),flush=True)
    (R/'plan.json').write_text(json.dumps([[x['id'] for x in b] for b in batches]))
    return batches
os.chdir('/home/xfh/pg_text_dec15')
assert sha(base)=='4a10b3a1bc0dcabcef886c2a3c7377dc8498aeed912c06d0ea95cd468de8afe1'
assert not list(R.glob('pilot_*.npz'))
torch.cuda.set_device(0)
torch.manual_seed(1217)
batches=build()
model=s.O4LoRAFullBridge(base,r=64,alpha=64.,dropout=.05)
s.load_bundle_weights(model,base)
model.soft.requires_grad_(False)
lora=[p for m in model.lora_modules.values() for p in (m.lora_A,m.lora_B)]
bridge=[model.W_full,model.b_full,model.dw_conv.weight,model.dw_conv.bias,model.dw_gate]
assert len(lora)==58
params=lora+bridge
ref=[p.detach().clone() for p in params]
head=load_lm_head(DEFAULT_LM_HEAD_ST,'cuda:0')
opt=torch.optim.AdamW([dict(params=lora,lr=1.2e-5),dict(params=bridge,lr=8e-6)],weight_decay=0.)
c=s.build_vjp_tune_config('1,2',profile='8k',resident_cpu_experts='off',pipe_chunk_override=256)
c.prefill_chunk=128;c.max_context=3072;c.kv_resident=512;c.ple_row_cache=65536
c.vram_reserve_mib=c.vram_reserve_later_mib=4800
a,e=s.build_strata_args(c)
e.update(STRATA_VJP_CKPT_INT8='0',STRATA_VJP_PIPELINE='1',STRATA_VJP_FFN_CHUNK='2048',STRATA_HOST_CORE='last',STRATA_VJP_STAGE_CPUS='18,19',STRATA_POOL_CORES='11,12,13,14,15,16,17')
cl=s.StrataVjpClient('./replay',a,e,tempfile.mkdtemp(dir='/dev/shm'))
try:
    model.train()
    for step,batch in enumerate(batches,1):
        st=time.monotonic()
        scale=min(1,step/4)*(.55+.45*math.cos(math.pi*max(0,step-4)/28))
        for pg,lr in zip(opt.param_groups,[1.2e-5,8e-6]):pg['lr']=lr*scale
        opt.zero_grad(set_to_none=True)
        toks,cu,pos,vals,read,targets=[],[0],[],[],[],[]
        for it in batch:
            z=model.forward_audio(it['h'])
            assert len(z)==size(it['h'])
            first=len(toks)+len(it['pre'])
            pos.extend(range(first,first+len(z)));vals.append(z)
            toks.extend(it['pre']+[pad]*len(z)+it['suf'])
            read.extend(range(len(toks)-1,len(toks)+len(it['ids'])-1))
            targets.extend(it['ids']);toks.extend(it['ids']);cu.append(len(toks))
        z=torch.cat(vals);p=np.array(pos)
        ck,h,_,_=cl.grad_forward(np.array(toks),np.array(cu),np.array(read),[],l0_zero_pos=p,hc_replace_injections=[(2,p,z.detach().cpu().numpy())],keep_ckpt=True)
        ce,_,_,top=s.chunked_hidden_ce_kl_and_grad(h,np.array(targets),head,'cuda:0')
        grads,_=cl.grad_backward(ck,len(toks),np.array(read),top,[(2,p)],full_hc_taps=True)
        z.backward(tensor(grads[0]))
        (.001*sum(((x-y)**2).sum() for x,y in zip(params,ref))).backward()
        gn=float(torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True))
        assert np.isfinite(ce)
        opt.step()
        print('STEP',step,len(toks),round(ce,5),round(gn,4),round(time.monotonic()-st,2),flush=True)
        if step in (8,len(batches)):export(step)
finally:cl.close()
print('FINISHED')
