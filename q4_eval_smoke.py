"""De-risk the CORE evaluation path before committing hours to it.

Builds a provisional artifact from the in-progress Q10 checkpoint, then evaluates one item per
CORE slice: exercises graft loading, batched prefill, generation, and the scorer, and reports
whether cached decoding agrees with a plain full forward.
"""
import torch
from transformers import AutoTokenizer

from ple_disk_table import DiskNGramEmbedding
from q4_eval_core import CoreEval, score_pred
from q4_multi import load_host

prog = torch.load('/content/q4_q10_ep1_progress.pt', map_location='cpu', weights_only=True)
bounds = [tuple(b) for b in prog['boundaries']]
assert bounds == [(10, 'o09', 9)], bounds
assert prog['batch_size'] == 2 and prog['max_len'] == 512 and prog['lr'] == 4e-4 and prog['seed'] == 42
state = {k.split('.', 1)[1]: v for k, v in prog['bridges'].items() if k.startswith('0.')}
art = dict(boundaries=bounds, state=[state], d_in=2048, hc=4, d_stream=2048,
           examples=prog['examples'], step=prog['step'], smoke_from='progress')
torch.save(art, '/content/q4_q10_partial_artifact.pt')
print(f'[artifact] Q10 step={prog["step"]} tensors={len(state)}', flush=True)

model = load_host('/content/q4')
DiskNGramEmbedding('/content/q4_ple_bf16.bin').install(model)
ev = CoreEval(model, AutoTokenizer.from_pretrained('/content/q4', local_files_only=True))
ev.load('/content/q4_q10_partial_artifact.pt')
core = torch.load('/content/core_eval_pack.pt', map_location='cpu', weights_only=False)
first = {}
for it in core:
    first.setdefault(it['slice'], it)
    if len(first) >= 5:
        break
items = ev.prepare(list(first.values()))
print(f'[items] {[(x["item"]["bench"], x["item"]["slice"], x["n"], len(x["ids"])) for x in items]}', flush=True)
cache_ok = ev.check_generate(items, use_cache=True)
print(f'[smoke] cached decode agrees with full forward: {cache_ok}', flush=True)
hits = 0
for start in range(0, len(items), 2):
    batch = items[start:start + 2]
    gen = ev.decode(batch, use_cache=cache_ok)
    for x, toks in zip(batch, gen):
        it = x['item']
        pred = ev.tok.decode(ev.cut(x, toks), skip_special_tokens=True).strip()
        hit = score_pred(it, pred)
        hits += hit
        print(f'  {it["bench"]:14s} {it["slice"]:13s} rows={x["n"]:4d} w={len(x["ids"]):4d} '
              f'GT={it["a"][:34]!r} => {pred[:46]!r} hit={hit}', flush=True)
ev.close()
print(f'[smoke] hits={hits}/{len(items)} '
      f'vram_peak={torch.cuda.max_memory_allocated()/2**30:.2f}GiB', flush=True)
print('Q4_EVAL_SMOKE_DONE', flush=True)
