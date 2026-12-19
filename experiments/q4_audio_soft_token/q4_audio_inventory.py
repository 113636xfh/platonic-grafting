import torch,glob
from pathlib import Path
for f in glob.glob('/mnt/ssd2/orth_bridges/*O12_Q08.pt')+glob.glob(str(Path.home()/'platonic_omni25_l12/*eval.pt'))+['/mnt/ssd2/platonic_aut/cache/aut_focused_eval.pt','/mnt/ssd2/platonic_aut/cache/bench_600_aut.pt',str(Path.home()/'platonic_omni25_l12/bench_600_omni25_l12.pt')]:
 d=torch.load(f,map_location='cpu',weights_only=False,mmap=True)
 print(f,type(d),len(d))
 if isinstance(d,dict):
    print([(k,tuple(v.shape) if torch.is_tensor(v) else str(list(v.keys()))[:230] if isinstance(v,dict) else str(v)[:100]) for k,v in d.items()][:18])
    if 'state' in d:print([(k,tuple(v.shape)) for k,v in d['state'].items()][:15])
 else:
    print([(k,str(v)[:90] if not torch.is_tensor(v) else (tuple(v.shape),v.float().std().item())) for k,v in d[0].items()])
    if 'group' in d[0]:
        from collections import Counter
        print(Counter(t['group'] for t in d))
        print([(t['id'],str(t['a'])[:70]) for t in d[0:100:11]])
