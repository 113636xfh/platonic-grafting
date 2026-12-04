"""Encode the 631 CORE items once with the frozen Qwen2.5-Omni-3B donor.

Donor cut N is captured at decoder layer index N-1, matching the training packs
(o06 -> layer 5, o07 -> 6, o09 -> 8, o12 -> 11).
"""
import io
import time

import soundfile as sf
import torch
from transformers import Qwen2_5OmniProcessor, Qwen2_5OmniThinkerForConditionalGeneration

CUTS = [6, 7, 9, 12]
OUT = '/content/core_eval_pack.pt'

raw = torch.load('/content/large_eval_pack_core_clean.pt', map_location='cpu', weights_only=False)
print(f'CORE items loaded: {len(raw)}', flush=True)

t0 = time.time()
omni_proc = Qwen2_5OmniProcessor.from_pretrained('Qwen/Qwen2.5-Omni-3B')
omni = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
    'Qwen/Qwen2.5-Omni-3B', dtype=torch.bfloat16, device_map={'': 0})
omni.eval()
for obj in (omni, getattr(omni, 'model', None)):
    if obj is not None and hasattr(obj, 'visual'):
        delattr(obj, 'visual')
torch.cuda.empty_cache()

otok = omni_proc.tokenizer
aud_tok_id = getattr(omni.config, 'audio_token_index', getattr(omni.config, 'audio_token_id', None))
if aud_tok_id is None:
    aud_tok_id = otok.convert_tokens_to_ids('<|AUDIO|>')

layers_mod = getattr(omni.model, 'layers', None)
if layers_mod is None and hasattr(omni.model, 'language_model'):
    layers_mod = omni.model.language_model.layers
print(f'Donor loaded in {time.time()-t0:.1f}s layers={len(layers_mod)} aud_tok={aud_tok_id} '
      f'vram={torch.cuda.memory_allocated()/2**30:.2f}GiB', flush=True)

cap = {}


def _mk_hk(cut):
    def _hk(mod, inp, out):
        hs = out[0] if isinstance(out, tuple) else out
        cap[cut] = hs[0].detach().half().cpu()
    return _hk


handles = [layers_mod[c - 1].register_forward_hook(_mk_hk(c)) for c in CUTS]


@torch.no_grad()
def encode(flac_bytes):
    wav, sr = sf.read(io.BytesIO(flac_bytes), dtype='float32')
    convo = [{'role': 'user', 'content': [{'type': 'audio', 'audio': wav}]}]
    txt = omni_proc.apply_chat_template(convo, add_generation_prompt=False, tokenize=False)
    oi = omni_proc(text=txt, audio=[wav], return_tensors='pt', padding=True)
    pa = torch.nonzero(oi['input_ids'][0] == aud_tok_id, as_tuple=False).view(-1)
    if pa.numel() == 0:
        return None
    cap.clear()
    omni(input_ids=oi['input_ids'].cuda(), attention_mask=oi['attention_mask'].cuda(),
         input_features=oi['input_features'].cuda().to(torch.bfloat16),
         feature_attention_mask=oi['feature_attention_mask'].cuda(), use_cache=False)
    if set(cap) != set(CUTS):
        raise RuntimeError(f'Missing donor cuts: {sorted(cap)}')
    return {c: cap[c][pa].clone() for c in CUTS}


items, t1, skipped = [], time.time(), 0
for i, it in enumerate(raw, 1):
    feats = encode(it['flac'])
    if feats is None:
        skipped += 1
        print(f'[skip] {it["id"]} has no audio placeholder', flush=True)
        continue
    row = {k: it[k] for k in ('bench', 'slice', 'id', 'q', 'a') if k in it}
    for k in ('ans_letter', 'ans_text'):
        if k in it:
            row[k] = it[k]
    for c in CUTS:
        row[f'h{c}'] = feats[c]
    items.append(row)
    if i % 50 == 0 or i == len(raw):
        print(f'  encoded {i}/{len(raw)} kept={len(items)} rows={feats[6].shape[0]} '
              f'({time.time()-t1:.0f}s)', flush=True)
        torch.save(items, OUT + '.partial')
for h in handles:
    h.remove()
torch.save(items, OUT)
rows = [it['h6'].shape[0] for it in items]
print(f'Saved {OUT}: items={len(items)} skipped={skipped} rows min/mean/max='
      f'{min(rows)}/{sum(rows)/len(rows):.0f}/{max(rows)} in {time.time()-t1:.0f}s', flush=True)
print('Q4_CORE_DONER_CACHE_OK', flush=True)
