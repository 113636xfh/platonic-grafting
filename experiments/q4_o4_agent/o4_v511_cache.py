import json,os,time,sys,hashlib,numpy as np
from pathlib import Path
# (the original run used a private venv's site-packages; use your own environment)
from o4_agent_build_data import OMNI_DIR,load_wav_16k
def extract_audio_tower_cache(all_items: list[dict], out_pt: Path) -> None:
    import gguf
    import torch
    import torch.nn as nn
    from transformers import Qwen2_5OmniConfig, Qwen2_5OmniProcessor, Qwen2_5OmniThinkerForConditionalGeneration

    sys.path.insert(0, "/mnt/hdd2/Small-audio_encoder/five_stream")
    from qwen25_omni_q8 import _copy_tensor, _load_linear_into

    existing = {}
    todo = sorted({it["wav_path"] for it in all_items})
    unique_wavs = todo
    dev = torch.device("cuda:0")
    dtype = torch.float16
    print(f"[tower cache] loading frozen audio_tower (pre-proj, 1280-dim) on {dev} for {len(todo)}/{len(unique_wavs)} WAVs...", flush=True)

    proc = Qwen2_5OmniProcessor.from_pretrained(OMNI_DIR)
    cfg = Qwen2_5OmniConfig.from_pretrained(OMNI_DIR)
    tcfg = cfg.thinker_config
    tcfg.text_config.num_hidden_layers = 1
    with torch.device("meta"):
        thinker = Qwen2_5OmniThinkerForConditionalGeneration(tcfg)
    base = thinker.model if hasattr(thinker, "model") and hasattr(thinker.model, "audio_tower") else thinker
    at = base.audio_tower

    mm_reader = gguf.GGUFReader(os.path.join(OMNI_DIR, "mmproj-Qwen2.5-Omni-3B-Q8_0.gguf"))
    mm_map = {t.name: t for t in mm_reader.tensors}
    at.to_empty(device="cpu")
    _copy_tensor(at.positional_embedding.positional_embedding, mm_map["a.position_embd.weight"], dtype)
    _copy_tensor(at.conv1.weight, mm_map["a.conv1d.1.weight"], dtype)
    _copy_tensor(at.conv1.bias, mm_map["a.conv1d.1.bias"], dtype)
    _copy_tensor(at.conv2.weight, mm_map["a.conv1d.2.weight"], dtype)
    _copy_tensor(at.conv2.bias, mm_map["a.conv1d.2.bias"], dtype)
    _copy_tensor(at.ln_post.weight, mm_map["a.post_ln.weight"], dtype)
    _copy_tensor(at.ln_post.bias, mm_map["a.post_ln.bias"], dtype)
    # Replace proj with Identity so we capture EXACT pre-proj 1280-dim features!
    at.proj = nn.Identity()
    for i, blk in enumerate(at.layers):
        pfx = f"a.blk.{i}"
        _copy_tensor(blk.self_attn_layer_norm.weight, mm_map[f"{pfx}.ln1.weight"], dtype)
        _copy_tensor(blk.self_attn_layer_norm.bias, mm_map[f"{pfx}.ln1.bias"], dtype)
        _copy_tensor(blk.final_layer_norm.weight, mm_map[f"{pfx}.ln2.weight"], dtype)
        _copy_tensor(blk.final_layer_norm.bias, mm_map[f"{pfx}.ln2.bias"], dtype)
        _load_linear_into(blk.self_attn, "q_proj", mm_map[f"{pfx}.attn_q.weight"], mm_map[f"{pfx}.attn_q.bias"], dtype)
        _load_linear_into(blk.self_attn, "k_proj", mm_map[f"{pfx}.attn_k.weight"], None, dtype)
        _load_linear_into(blk.self_attn, "v_proj", mm_map[f"{pfx}.attn_v.weight"], mm_map[f"{pfx}.attn_v.bias"], dtype)
        _load_linear_into(blk.self_attn, "out_proj", mm_map[f"{pfx}.attn_out.weight"], mm_map[f"{pfx}.attn_out.bias"], dtype)
        _load_linear_into(blk, "fc1", mm_map[f"{pfx}.ffn_up.weight"], mm_map[f"{pfx}.ffn_up.bias"], dtype)
        _load_linear_into(blk, "fc2", mm_map[f"{pfx}.ffn_down.weight"], mm_map[f"{pfx}.ffn_down.bias"], dtype)
    at.to(device=dev, dtype=dtype).eval()
    del mm_reader, mm_map, thinker

    t0 = time.time()
    with torch.no_grad():
        for idx, wp in enumerate(todo, 1):
            wav = load_wav_16k(wp)
            assert len(wav)>=800 and np.isfinite(wav).all()
            parts = []
            chunks = [wav]
            if len(wav)>416000:
                mid = min(range(len(wav)//2-32000,len(wav)//2+32000,320),key=lambda j:float(np.mean(wav[j-320:j+320]**2)))
                chunks = [wav[:mid],wav[mid:]]
            for wav in chunks:
                assert len(wav)<=416000
                convo = [{"role": "user", "content": [{"type": "audio", "audio": wav}]}]
                txt = proc.apply_chat_template(convo, add_generation_prompt=False, tokenize=False)
                oi = proc(text=txt, audio=[wav], return_tensors="pt", padding=True)
                flen = int(oi["feature_attention_mask"][0].sum().item())
                feat = oi["input_features"][0, :, :flen].to(dev, dtype=dtype)
                out = at(feat, feature_lens=torch.tensor([flen], device=dev))
                h_pre = out.last_hidden_state.detach().half().cpu()
                parts.append(h_pre)
            existing[wp] = torch.cat(parts)
            if idx % 300 == 0 or idx == len(todo):
                print(f"  [tower cache] {idx}/{len(todo)} ({time.time()-t0:.1f}s)", flush=True)

    assert len(existing)==len(todo) and all(v.shape[1]==1280 and torch.isfinite(v).all() for v in existing.values())
    torch.save(existing, str(out_pt)+'.tmp')
    os.replace(str(out_pt)+'.tmp',out_pt)
    print(f"[tower cache] saved {len(existing)} pre-proj features -> {out_pt}", flush=True)


D=Path('v511')
rank=int(sys.argv[1])
a=json.load(open('v51_data/v51_all_items.json'))
b=json.load(open('v51_data/v51_long_codex_trajs_with_wavs.json'))
paths=sorted({i['wav_path'] for i in a}|{e['wav_path'] for t in b for e in t['events'] if e.get('is_voice')})[rank::2]
if rank==2:paths=sorted({i['wav_path'] for i in json.load(open(D/'extra.json'))})
assert paths
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
before={p:digest(p) for p in paths}
extract_audio_tower_cache([dict(wav_path=p) for p in paths],D/f'cache{rank}.pt')
assert all(digest(p)==v for p,v in before.items())
(D/f'keys{rank}.json').write_text(json.dumps(before))

