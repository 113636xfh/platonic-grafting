import sys,os
os.environ['CUDA_VISIBLE_DEVICES']=''
sys.path.insert(0,'/home/xfh/o4_agent_pilot/stage12')
import stage2_timbre_sft_grpo as m
load=m.torch.load
m.torch.load=lambda path,**kw:load(path,map_location='meta',weights_only=True,mmap=True)
items=m.build_stage2_items()
print(len(m.pack_v4_batches(items,max_toks=2920,seed=20261217)))
