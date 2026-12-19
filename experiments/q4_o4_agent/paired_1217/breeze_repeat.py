"""Replay the first real training batch. No optimizer step, no weight export."""
from pathlib import Path
import os,sys,hashlib,json
R=Path(__file__).resolve().parent
src=(R/'breeze_pilot.py').read_text()
start=src.split("try:\n    model.train()")[0].replace("assert not list(R.glob('pilot_*.npz'))","").replace("R/'plan.json'","R/'repeat_plan.json'")
exec(start)
def metrics(a,b):
    a=a.flatten().double();b=b.flatten().double()
    return [round(float(torch.dot(a,b)/(a.norm()*b.norm())),8),round(float((a-b).norm()/a.norm()),8)]
try:
    assert (R/'plan.json').read_bytes()==(R/'repeat_plan.json').read_bytes()
    pid=cl.proc.pid
    assert Path(f'/proc/{pid}/exe').resolve()==Path('/home/xfh/pg_text_dec15/replay')
    def spread():
        for t in Path(f'/proc/{pid}/task').iterdir():
            try:
                if (t/'comm').read_text().strip() in ('strata-host','strata-stage'):
                    os.sched_setaffinity(int(t.name),set(range(11,20))|set(range(31,40)))
            except (FileNotFoundError,ProcessLookupError):pass
    model.train()
    batch=batches[0]
    block=src.split('        opt.zero_grad(set_to_none=True)\n')[1].split('        ck,h,_,_')[0]
    import textwrap
    exec(textwrap.dedent(block))
    print('SHAPE',len(toks),len(p),len(read),flush=True)
    initial=None
    for i in range(3):
        spread()
        if i!=1:
            ck,h,_,_=cl.grad_forward(np.array(toks),np.array(cu),np.array(read),[],l0_zero_pos=p,hc_replace_injections=[(2,p,z.detach().cpu().numpy())],keep_ckpt=True)
            ce,_,_,current_top=s.chunked_hidden_ce_kl_and_grad(h,np.array(targets),head,'cuda:0')
            if i==0:top=current_top.copy()
        spread()
        grad=cl.grad_backward(ck,len(toks),np.array(read),top,[(2,p)],full_hc_taps=True,release_ckpt=i!=0)[0][0]
        opt.zero_grad(set_to_none=True)
        z.backward(tensor(grad),retain_graph=i<2)
        parts=[torch.from_numpy(t.copy()) for t in (h,current_top,grad)]+[torch.cat([x.grad.detach().cpu().flatten() for x in group if x.grad is not None]) for group in [bridge,lora]]
        if initial is None:initial=parts
        result={k:metrics(a,b) for k,a,b in zip(['hidden','natural_top','injection','bridge','lora'],initial,parts)}
        f=R/f'repeat{i}.npz'
        np.savez(R/'repeat_tmp.npz',h=h,grad=grad,top=current_top,read=read,targets=targets,pos=p)
        (R/'repeat_tmp.npz').replace(f)
        print('REPEAT',i,ce,json.dumps(result),sha(f),flush=True)
finally:cl.close()
