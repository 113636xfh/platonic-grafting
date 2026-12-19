"""Extract frozen Qwen2.5-Omni-3B Layer-8 (`O08`, first 8 LLM layers) features for 11.6K train, 200 eval, and 600 bench."""

import glob, io, json, os, random, subprocess, sys, time, traceback
from pathlib import Path
import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, "/mnt/hdd2/Small-audio_encoder/five_stream")
sys.path.insert(0, "/mnt/ssd2/platonic_aut")

OMNI_DIR = "/mnt/hdd2/Small-audio_encoder/models/qwen2.5-omni-3b-q8"
OUT_DIR = "/mnt/hdd2/Small-audio_encoder/cache/platonic_omni25_l8"
OUT_TRAIN = f"{OUT_DIR}/omni25_l8_train_11k.pt"
OUT_EVAL = f"{OUT_DIR}/omni25_l8_eval.pt"
OUT_BENCH = f"{OUT_DIR}/bench_600_omni25_l8.pt"


def load_wav_16k(path):
    wav, sr = sf.read(path, dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != 16000:
        n_new = max(1, int(round(len(wav) * 16000.0 / sr)))
        wav = np.interp(np.linspace(0, len(wav) - 1, n_new), np.arange(len(wav)), wav).astype(np.float32)
    return wav[: 16000 * 20]


def decode_audio_dict(ad):
    raw = ad.get("bytes")
    wav, sr = sf.read(io.BytesIO(raw), dtype="float32") if raw is not None else sf.read(ad["path"], dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != 16000:
        n_new = max(1, int(round(len(wav) * 16000.0 / sr)))
        wav = np.interp(np.linspace(0, len(wav) - 1, n_new), np.arange(len(wav)), wav).astype(np.float32)
    return wav[: 16000 * 20]


def build_jobs():
    jobs = []
    with open("/mnt/ssd2/five_stream/focused_v1/focused_train.jsonl", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if os.path.exists(r.get("wav_path", "")):
                jobs.append(("train", {"id": r["id"], "group": r.get("group", "focused"),
                                       "q": r.get("flash_user_turn", ""), "a": r.get("target", ""),
                                       "wav_path": r["wav_path"]}))
    with open("/mnt/ssd2/r8_work/l2_parsed/parsed_meta.jsonl", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if os.path.exists(r.get("wav_path", "")) and r.get("text", "").strip():
                acc = r.get("accent", "English")
                jobs.append(("train", {"id": r["id"], "group": f"l2_{acc}",
                                       "q": "Transcribe the English speech verbatim and note the speaker accent.",
                                       "a": f"Accent: {acc}. Transcript: {r['text'].strip()}",
                                       "wav_path": r["wav_path"]}))
    with open("/mnt/ssd2/five_stream/focused_v1/focused_eval.jsonl", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if os.path.exists(r.get("wav_path", "")):
                jobs.append(("eval", {"id": r["id"], "group": r.get("group", "focused"),
                                      "q": r.get("flash_user_turn", ""), "a": r.get("target", ""),
                                      "wav_path": r["wav_path"]}))
    from eval_aut_benchmarks import load_benchmark_items
    for it in load_benchmark_items(200, 200, 200, seed=42):
        jobs.append(("bench", it))
    return jobs


if len(sys.argv) == 4 and sys.argv[1] == "--worker":
    rank, world = int(sys.argv[2]), int(sys.argv[3])
    from transformers import Qwen2_5OmniProcessor
    from qwen25_omni_q8 import load_qwen25_omni_thinker_q8

    dev = torch.device("cuda:0")
    proc = Qwen2_5OmniProcessor.from_pretrained(OMNI_DIR)
    omni = load_qwen25_omni_thinker_q8(OMNI_DIR, default_device=dev, audio_device=dev, load_lm_head=False, dtype=torch.float16)
    omni.model.layers = omni.model.layers[:8]
    aud_tok_id = getattr(omni.config, "audio_token_index", None) or proc.tokenizer.convert_tokens_to_ids("<|AUDIO|>")

    jobs = build_jobs()[rank::world]
    out = {"train": [], "eval": [], "bench": []}
    t0 = time.time()
    n_err = 0
    for i, (split, it) in enumerate(jobs, 1):
        try:
            wav = decode_audio_dict(it.pop("audio")) if split == "bench" else load_wav_16k(it["wav_path"])
            if len(wav) < 1600:
                continue
            convo = [{"role": "user", "content": [{"type": "audio", "audio": wav}]}]
            txt = proc.apply_chat_template(convo, add_generation_prompt=False, tokenize=False)
            oi = proc(text=txt, audio=[wav], return_tensors="pt", padding=True)
            pa = torch.nonzero(oi["input_ids"][0] == aud_tok_id, as_tuple=False).view(-1)
            if pa.numel() == 0:
                continue
            cap = {}
            hk = omni.model.layers[7].register_forward_hook(
                lambda m, inp, o: (cap.__setitem__("h", (o[0] if isinstance(o, tuple) else o)[0].detach().half().cpu()), None)[1]
            )
            try:
                with torch.no_grad():
                    omni(
                        input_ids=oi["input_ids"].to(dev),
                        attention_mask=oi["attention_mask"].to(dev),
                        input_features=oi["input_features"].to(dev, dtype=torch.float16),
                        feature_attention_mask=oi["feature_attention_mask"].to(dev),
                        use_cache=False,
                    )
            finally:
                hk.remove()
            it["h_aut"] = cap["h"][pa.cpu()]
            out[split].append(it)
        except Exception:
            n_err += 1
            if n_err <= 2:
                traceback.print_exc()
        if i % 500 == 0 or i == len(jobs):
            print(f"[w{rank}] {i}/{len(jobs)} tr={len(out['train'])} ev={len(out['eval'])} bn={len(out['bench'])} err={n_err} ({time.time()-t0:.1f}s)", flush=True)
    Path(OUT_DIR).mkdir(parents=True, exist_ok=True)
    torch.save(out, f"{OUT_DIR}/omni25_l8_shard{rank}.pt")
    sys.exit(0)

Path(OUT_DIR).mkdir(parents=True, exist_ok=True)
t0 = time.time()
procs = []
for r in range(3):
    env = os.environ.copy()
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["CUDA_VISIBLE_DEVICES"] = str(r)
    procs.append(subprocess.Popen([sys.executable, "-u", __file__, "--worker", str(r), "3"], env=env))
for p in procs:
    assert p.wait() == 0
merged = {"train": [], "eval": [], "bench": []}
for r in range(3):
    sp = f"{OUT_DIR}/omni25_l8_shard{r}.pt"
    d = torch.load(sp, map_location="cpu", weights_only=False)
    for k in merged:
        merged[k].extend(d[k])
    os.remove(sp)
torch.save(merged["train"], OUT_TRAIN)
torch.save(merged["eval"], OUT_EVAL)
torch.save(merged["bench"], OUT_BENCH)
print(f"[DONE] train={len(merged['train'])} eval={len(merged['eval'])} bench={len(merged['bench'])} in {time.time()-t0:.1f}s", flush=True)
