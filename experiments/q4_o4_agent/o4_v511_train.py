"""v5.1.1 A then B. All outputs are isolated in v511."""
from __future__ import annotations

import io
import json
import math
import os
import random
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint as recompute

sys.path.insert(0, "/home/xfh/pg_text_dec15")
sys.path.insert(0, "/home/xfh/o4_agent_pilot")

from o4_agent_train_eval import (
    PILOT_DIR,
    SOFT_LEFT_IDS,
    SOFT_RIGHT_IDS,
    make_agent_prefix,
    make_analysis_prefix,
    make_user_suffix,
)
from o4_v4_lora_sft import O4LoRAFullBridge, pack_v4_batches, validate_sft_target
from q4_audio_direct import DEFAULT_LM_HEAD_ST, enc, load_lm_head, pad, tensor
from q4_audio_soft import END
from q4_aut_vjp_train import chunked_hidden_ce_kl_and_grad
from q4_text_engine import build_strata_args, build_vjp_tune_config, StrataVjpClient


from o4_v511_data import D,read as manifest,save,short,long,getcache,contextual,size
from o4_v5_lora_sft import start_3k_v5
import hashlib,subprocess

def start_64k_v51():
    c = build_vjp_tune_config(
        "1,2", profile="64k", resident_cpu_experts="off"
    )
    c.max_context = 65536
    c.vram_reserve_mib, c.vram_reserve_later_mib = 6400, 5500
    a, e = build_strata_args(c)
    e["STRATA_VJP_CKPT_INT8"] = "1"
    e["STRATA_VJP_FFN_CHUNK"] = "2048"
    print(c.summary(), flush=True)
    return StrataVjpClient("./replay", a, e, tempfile.mkdtemp(dir="/dev/shm"))



def checkpoint(model,name):
    tmp=D/(name+'.tmp.npz')
    model.export_bundle(tmp)
    with np.load(tmp) as data:
        assert len([k for k in data if k.startswith('lora_') and k.endswith('_A')])==29
        assert all(np.isfinite(data[k]).all() for k in data)
    publish(tmp,name)

def publish(tmp,name):
    final=D/(name+'.npz')
    assert not final.exists(),final
    tmp.replace(final)
    digest=hashlib.sha256(final.read_bytes()).hexdigest()
    print('CHECKPOINT',final,digest,flush=True)
    ack=D/(name+'.npz.ack')
    while not ack.exists() or ack.read_text().strip()!=digest:time.sleep(3)
    print('Local SHA256 confirmed',name,flush=True)

def save_resume(model,opt,step,parent):
    # Numeric npz wrapper uses the same atomic transfer and digest acknowledgement
    # as the inference bundles. Store full precision trainable tensors only.
    state=dict(step=step,parent=parent,optimizer=opt.state_dict(),
               params={k:p.detach() for k,p in model.named_parameters() if p.requires_grad},
               cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all())
    buf=io.BytesIO()
    torch.save(state,buf)
    name=f'Br2_resume_{step:04d}'
    tmp=D/(name+'.tmp.npz')
    np.savez(tmp,state=np.frombuffer(buf.getbuffer(),dtype=np.uint8))
    publish(tmp,name)

def restore(model,opt,parent):
    files=sorted(D.glob('Br2_resume_????.npz'))
    if not files:return 0
    f=files[-1]
    digest=hashlib.sha256(f.read_bytes()).hexdigest()
    assert Path(str(f)+'.ack').read_text().strip()==digest
    with np.load(f,allow_pickle=False) as z:
        state=torch.load(io.BytesIO(z['state'].tobytes()),map_location='cpu',weights_only=True)
    assert state['parent']==parent and state['step']==int(f.stem[-4:])
    trainable={k:p for k,p in model.named_parameters() if p.requires_grad}
    assert trainable.keys()==state['params'].keys()
    with torch.no_grad():
        for k,p in trainable.items():p.copy_(state['params'][k])
    opt.load_state_dict(state['optimizer'])
    torch.set_rng_state(state['cpu'])
    torch.cuda.set_rng_state_all(state['cuda'])
    print('Restored full training state',f,flush=True)
    return state['step']

def main(stage):
    os.chdir("/home/xfh/pg_text_dec15")
    torch.manual_seed(20261229)
    assert os.environ['CUDA_VISIBLE_DEVICES']=='1,2' and os.environ['CUDA_DEVICE_ORDER']=='PCI_BUS_ID'
    cache=getcache()
    items=short(cache)
    seqs,summary=long(cache)
    assert len(items)==manifest('audit.json')['items']+192
    assert all(x['read'][-1]<len(x['toks']) and all(x['toks'][st:st+size(h)]==[pad]*size(h) for st,h in x['audio_spans']) for x in seqs)
    batches=pack_v4_batches(items, max_toks=2920, seed=20261228)
    if stage=='A':
        schedule=[('short',b) for b in batches]
        path=PILOT_DIR/'o4_agent_bundle_v4_lora64.npz'
    else:
        assert stage=='B'
        path=D/'stageA.npz'
        schedule=[]
        for ep in range(3):
            order=list(seqs); random.Random(511+ep).shuffle(order)
            for j,x in enumerate(order):
                offset=2*(ep*len(order)+j)
                schedule.extend([('long',x),('short',batches[offset]),('short',batches[offset+1])])
    total_steps=len(schedule)
    print('TRAIN',stage,'items',len(items),'steps',total_steps,flush=True)
    assert torch.cuda.device_count()==2
    model=O4LoRAFullBridge(path,r=64,alpha=64.0,dropout=0.05)
    assert len(model.lora_modules)==29
    bA=np.load(path)
    assert np.array_equal(bA['left_ids'],SOFT_LEFT_IDS) and np.array_equal(bA['right_ids'],SOFT_RIGHT_IDS)
    with torch.no_grad():
        for name, mod in model.lora_modules.items():
            key = name.replace(".", "_")
            mod.lora_A.copy_(torch.as_tensor(bA[f"lora_{key}_A"], dtype=torch.float32, device=mod.lora_A.device))
            mod.lora_B.copy_(torch.as_tensor(bA[f"lora_{key}_B"], dtype=torch.float32, device=mod.lora_B.device))

    with torch.no_grad():
        h=max((h for x in seqs for _,h in x['audio_spans']),key=len)
        z=model.forward_audio(h)
        assert z.shape==(size(h),8192) and torch.isfinite(z).all()
        del z
    save('verified'+stage+'.json',dict(summary,stage=stage,steps=total_steps,short=len(items),parent=hashlib.sha256(path.read_bytes()).hexdigest()))
    if stage=='A':save('contextual.json',contextual(manifest('items.json')))
    # Keep the frozen output projection away from the donor and its optimizer.
    head_device = 'cuda:1' if stage == 'B' else 'cuda:0'
    head=load_lm_head(DEFAULT_LM_HEAD_ST,head_device)
    def audio(h):
        if stage == 'A':
            return model.forward_audio(h)
        # Inputs are cached CPU features. Non-reentrant mode tracks trainable
        # parameters even when the input has no gradient. Replay the same dropout.
        return recompute(model.forward_audio,h,use_reentrant=False,preserve_rng_state=True)
    torch.cuda.empty_cache()
    cl=start_3k_v5() if stage=='A' else start_64k_v51()
    try:
        lora_params = [p for m in model.lora_modules.values() for p in (m.lora_A, m.lora_B)]
        bridge_params = [model.W_full, model.b_full, model.dw_conv.weight, model.dw_conv.bias, model.dw_gate, model.soft]
        opt = torch.optim.AdamW(
            [
                {"params": lora_params, "lr": 1.5e-5, "base_lr": 1.5e-5, "weight_decay": 0.01},
                {"params": bridge_params, "lr": 1.0e-5, "base_lr": 1.0e-5, "weight_decay": 0.0},
            ]
        )
        if stage=='A':
            for pg,rate in zip(opt.param_groups,(2.5e-5,1.5e-5)):pg['base_lr']=rate
        warmup = max(6, int(0.1 * total_steps))
        t0 = time.monotonic()
        model.train()

        parent=hashlib.sha256(path.read_bytes()).hexdigest()
        done=restore(model,opt,parent) if stage=='B' else 0
        # Run the previous failure boundary without optimizer updates. Preserve
        # dropout RNG and leave the original training order intact.
        probes=[34,35] if stage=='B' and not done else []
        if probes:
            cpu_rng=torch.get_rng_state()
            gpu_rng=torch.cuda.get_rng_state_all()
        for index,step in enumerate(probes+list(range(done+1,total_steps+1))):
            probe=index<len(probes)
            kind,payload=schedule[step-1]
            if step <= warmup:
                s = step / float(warmup)
            else:
                p = (step - warmup) / float(max(1, total_steps - warmup))
                s = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * p))
            for pg in opt.param_groups:
                pg["lr"] = pg["base_lr"] * s

            opt.zero_grad(set_to_none=True)
            if stage=='B':torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            if kind == "long":
                toks = payload["toks"]
                cu = [0, len(toks)]
                read = payload["read"]
                targets = payload["targets"]
                pos, vals = [], []
                for st, h_pre in payload["audio_spans"]:
                    z = audio(h_pre)
                    pos.extend(range(st, st + len(z)))
                    vals.append(z)
            else:
                toks, cu, pos, vals, read, targets = [], [0], [], [], [], []
                for it in payload:
                    z = audio(it["h_pre"])
                    L = len(z)
                    toks.extend(it["pre"])
                    st = len(toks)
                    toks.extend([pad]*L)
                    pos.extend(range(st, st + L))
                    vals.append(z)
                    toks.extend(it["suf"])
                    a0 = len(toks)
                    read.extend(range(a0 - 1, a0 - 1 + len(it["tgt_ids"])))
                    targets.extend(it["tgt_ids"])
                    toks.extend(it["tgt_ids"])
                    cu.append(len(toks))

            z_cat = torch.cat(vals, dim=0)
            del z,vals
            # replay is a separate CUDA process. Give it unused allocator blocks
            # before both VJP passes, including after long-to-short transitions.
            if stage=='B':torch.cuda.empty_cache()
            p_arr = np.array(pos)
            ckpt, h, _, _ = cl.grad_forward(
                np.array(toks), np.array(cu), np.array(read), [],
                l0_zero_pos=p_arr,
                hc_replace_injections=[(2, p_arr, z_cat.detach().cpu().numpy())],
                keep_ckpt=True,
            )
            ce, _, _, top = chunked_hidden_ce_kl_and_grad(
                h, np.array(targets), head, head_device, chunk=16 if stage=='B' else 64)
            if stage=='B':torch.cuda.empty_cache()
            grads, _ = cl.grad_backward(ckpt, len(toks), np.array(read), top, [(2, p_arr)], full_hc_taps=True)
            z_cat.backward(tensor(grads[0]))
            g = torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], 1.0, error_if_nonfinite=True
            )
            assert math.isfinite(float(ce)) and float(g)>0
            del z_cat
            if probe:
                print(f'PROBE {step} {kind} toks={len(toks)} ce={ce:.4f} gn={float(g):.2f}',flush=True)
                opt.zero_grad(set_to_none=True)
                if step==probes[-1]:
                    torch.set_rng_state(cpu_rng)
                    torch.cuda.set_rng_state_all(gpu_rng)
                    t0=time.monotonic()
                continue
            opt.step()
            if stage=='B':
                opt.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                print(f"step={step} donor_peak_MiB={torch.cuda.max_memory_allocated()//2**20} "
                      f"free_MiB={[torch.cuda.mem_get_info(d)[0]//2**20 for d in (0,1)]}",flush=True)

            if step<=3 or kind == "long" or step % 10 == 0 or step == total_steps:
                el = (time.monotonic() - t0) / 60.0
                print(
                    f"[v511-{stage} step {step:3d}/{total_steps}] kind={kind:5s} toks={len(toks):5d} "
                    f"loss_toks={len(read):4d} ce={ce:.4f} gn={float(g):.2f} t={el:.1f}m",
                    flush=True,
                )


            if stage=='B' and (step in (1,34) or step%9==0):
                save_resume(model,opt,step,parent)
            if step in (1,total_steps//4,total_steps//2,3*total_steps//4):
                checkpoint(model,f'{stage}{"r2" if stage=="B" else ""}_{step:04d}')
        checkpoint(model,'stage'+stage)
    finally:
        cl.close()
    if stage=='B':save('complete.json',{'stage':'B','steps':total_steps})
if __name__=='__main__':main(sys.argv[1])

