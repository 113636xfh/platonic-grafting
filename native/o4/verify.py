"""Check the actual adapter, GGUF layout and outputs, excluding soft rows from audio metrics."""
from pathlib import Path
import hashlib
import json
import struct
import numpy as np
from native_o4 import Gguf

root = Path(__file__).resolve().parents[2]
base = root / 'weights/o4_1219'
release = base/'release'
ref = base/'original/o4_native_1219/ref32'
checkpoint = root/'results/q4_o4_agent/breeze_1217/pilot1/pilot_32.npz'
adapter = np.load(checkpoint)
soft = adapter['soft']
target = np.load(ref/'ref_sve3_rows.npy')
ids = np.load(ref/'input_ids.npy').flatten()
report = {}

def rows(file):
    with (release/file).open('rb') as f:
        magic,n,layer,flags,width=struct.unpack('<4s4i',f.read(20))
        assert (magic,layer,flags,width)==(b'SVE3',2,3,8192)
        x=np.fromfile(f,'<f4').reshape(n,width)
    assert np.isfinite(x).all()
    np.testing.assert_array_equal(np.concatenate([x[:5],x[-2:]]),soft)
    return x[5:-2]

def compare(key,x,y):
    assert x.shape==y.shape
    a,b=x.astype('d'),y.astype('d')
    norm=np.linalg.norm
    cos=np.sum(a*b)/(norm(a)*norm(b))
    minimum=np.min(np.sum(a*b,1)/(norm(a,axis=1)*norm(b,axis=1)))
    report[key]=dict(audio_rows=len(x),cosine=cos,min_row_cosine=minimum,
                     relative_l2=norm(a-b)/norm(b),max_abs=np.max(np.abs(a-b)))
    print(key, report[key],flush=True)

for line in (release/'SHA256SUMS').read_text().splitlines():
    digest,name=line.split()
    h=hashlib.sha256()
    with (release/name).open('rb') as f:
        for block in iter(lambda:f.read(4194304),b''): h.update(block)
    assert digest==h.hexdigest()
    g=Gguf(str(release/name))
    assert g.n_tensors==552 and 'token_embd.weight' not in g.by_name
    assert g.kv['breeze.adapter_sha256']==hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    for key in 'W_base b_base a b soft dw_w dw_b dw_gate left_ids right_ids inject_layer'.split():
        np.testing.assert_array_equal(g.get('o4.'+key).flatten(),adapter[key].flatten())
    np.testing.assert_array_equal(np.r_[g.get('o4.pre_ids'),g.get('o4.suf_ids')],ids[ids!=151646])
    report[name]=dict(sha256=digest,bytes=(release/name).stat().st_size,tensors=g.n_tensors)
for name in ['f16','q8_0','win-q8','win-000']:
    compare(name+' vs PyTorch FP32',rows(name+'.sve3'),target[5:-2])
for gpu,cpu in [('q8_0','win-q8'),('f16','win-000'),('f16-2','win-003')]:
    compare(gpu+' CUDA vs CPU',rows(gpu+'.sve3'),rows(cpu+'.sve3'))
compare('second clip Q8 vs F16', rows('q8_0-2.sve3'), rows('f16-2.sve3'))
(release/'verification.json').write_text(json.dumps(report,indent=2))
