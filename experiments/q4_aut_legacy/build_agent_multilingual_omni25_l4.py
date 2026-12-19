"""Build balanced Voice Dialogue / Agent / Bilingual EN-ZH / Minor-Language O04 cache.

Reuses pre-extracted `omni25_l4_train_11k.pt` items (sound/music/clean ASR,
downsampling L2-ARCTIC from 3,599 -> 450) and runs 3-GPU parallel Qwen2.5-Omni-3B
L4 (`O04`) extraction ONLY on:
  1. Unique Voice Dialogue & Spoken Agent items from `pi_full_10h/prep_manifest.pt`
     and `cot_audio_items.json` (`mt_train` multi-turn).
  2. Minor-language clips (15 languages: ja, ko, fr, de, es, ar, ru, th, vi, ...)
     from `FLEURS_other_languages_500.jsonl` + `FLEURS_e5_322.jsonl`.
"""

from __future__ import annotations

import collections
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, "/mnt/hdd2/Small-audio_encoder/five_stream")
sys.path.insert(0, "/mnt/ssd2/platonic_aut")

OMNI_DIR = "/mnt/hdd2/Small-audio_encoder/models/qwen2.5-omni-3b-q8"
OLD_11K = "/mnt/hdd2/Small-audio_encoder/cache/platonic_omni25_l4/omni25_l4_train_11k.pt"
OUT_PT = "/mnt/hdd2/Small-audio_encoder/cache/platonic_omni25_l4/omni25_l4_agent_mix.pt"


def load_wav_16k(path: str) -> np.ndarray:
    wav, sr = sf.read(path, dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != 16000:
        n_new = max(1, int(round(len(wav) * 16000.0 / sr)))
        wav = np.interp(np.linspace(0, len(wav) - 1, n_new), np.arange(len(wav)), wav).astype(np.float32)
    return wav[: 16000 * 20]


def clean_prompt(p: str) -> str:
    for prefix in (
        "[SESSION NOTE] Continue processing user speech task accurately.\n",
        "[PROJECT CONSTRAINT] ",
    ):
        if p.startswith(prefix):
            p = p[len(prefix) :]
    return p.strip()


def build_new_jobs() -> list[dict]:
    jobs: list[dict] = []
    seen = set()

    # 1. pi_full_10h spoken Agent & dialogue trajectories (dedup by wav_path + task)
    pm = torch.load("/mnt/ssd2/five_stream/pi_full_10h/prep_manifest.pt", map_location="cpu", weights_only=False)
    caps = {"mt_qa": 2800, "emotion": 1000, "multi": 700, "rule": 450, "asr": 450, "pron": 200}
    cnts = collections.Counter()
    rng = random.Random(42)
    trajs = list(pm["trajs"])
    rng.shuffle(trajs)
    for t in trajs:
        task = str(t.get("task", "unknown"))
        if cnts[task] >= caps.get(task, 0):
            continue
        wp = str(t.get("wav_path", ""))
        q = clean_prompt(str(t.get("native_oracle_prompt", "")))
        a = str(t.get("target_ans", "")).strip()
        if not wp or not q or not a or not os.path.exists(wp):
            continue
        key = (wp, task)
        if key in seen:
            continue
        seen.add(key)
        cnts[task] += 1
        jobs.append({"id": t["id"], "group": f"agent_{task}", "q": q, "a": a, "wav_path": wp})

    # 2. cot_audio_items multi-turn dialogues
    cot = json.load(open("/mnt/ssd2/five_stream/cot_audio_items.json", encoding="utf-8"))
    for split_k in ("mt_train", "mt_eval"):
        for r in cot.get(split_k, []):
            wp = str(r.get("wav_path", ""))
            if not wp or not os.path.exists(wp):
                continue
            p1, a1 = str(r.get("prompt1", "")).strip(), str(r.get("ans1", "")).strip()
            p2, a2 = str(r.get("prompt2", "")).strip(), str(r.get("ans2", "")).strip()
            if p1 and a1:
                jobs.append({"id": f"{r['id']}_t1", "group": "mt_dialogue", "q": p1, "a": a1, "wav_path": wp})
            if p2 and a2:
                jobs.append({"id": f"{r['id']}_t2", "group": "mt_dialogue", "q": f"User follow-up: {p2}", "a": a2, "wav_path": wp})

    # 3. Minor languages from FLEURS manifests (dedup by wav_path)
    fleurs_seen = set()
    for mp in (
        "/mnt/hdd2/Small-audio_encoder/manifests/FLEURS_other_languages_500.jsonl",
        "/mnt/hdd2/Small-audio_encoder/manifests/FLEURS_e5_322.jsonl",
    ):
        if not os.path.exists(mp):
            continue
        with open(mp, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                wp = str(r.get("path", ""))
                txt = str(r.get("raw_transcript") or r.get("normalized_transcript") or "").strip()
                lang = str(r.get("language", "unknown"))
                if not wp or not txt or wp in fleurs_seen or not os.path.exists(wp):
                    continue
                fleurs_seen.add(wp)
                jobs.append({
                    "id": f"fleurs_{lang}_{r.get('source_id', len(fleurs_seen))}",
                    "group": f"minor_{lang}",
                    "q": "Listen to the speech and transcribe it accurately in its original language.",
                    "a": txt,
                    "wav_path": wp,
                })
    return jobs


if len(sys.argv) == 4 and sys.argv[1] == "--worker":
    rank, world = int(sys.argv[2]), int(sys.argv[3])
    from transformers import Qwen2_5OmniProcessor
    from qwen25_omni_q8 import load_qwen25_omni_thinker_q8

    dev = torch.device("cuda:0")
    proc = Qwen2_5OmniProcessor.from_pretrained(OMNI_DIR)
    omni = load_qwen25_omni_thinker_q8(OMNI_DIR, default_device=dev, audio_device=dev, load_lm_head=False, dtype=torch.float16)
    omni.model.layers = omni.model.layers[:4]
    aud_tok_id = getattr(omni.config, "audio_token_index", None) or proc.tokenizer.convert_tokens_to_ids("<|AUDIO|>")

    jobs = build_new_jobs()[rank::world]
    out = []
    t0 = time.time()
    n_err = 0
    for i, it in enumerate(jobs, 1):
        try:
            wav = load_wav_16k(it["wav_path"])
            if len(wav) < 1600:
                continue
            convo = [{"role": "user", "content": [{"type": "audio", "audio": wav}]}]
            txt = proc.apply_chat_template(convo, add_generation_prompt=False, tokenize=False)
            oi = proc(text=txt, audio=[wav], return_tensors="pt", padding=True)
            pa = torch.nonzero(oi["input_ids"][0] == aud_tok_id, as_tuple=False).view(-1)
            if pa.numel() == 0:
                continue
            cap = {}
            hk = omni.model.layers[3].register_forward_hook(
                lambda m, inp, o: (cap.__setitem__("h", (o[0] if isinstance(o, tuple) else o)[0].detach().half().cpu()), None)[1]
            )
            with torch.no_grad():
                omni.model(
                    input_ids=oi["input_ids"].to(dev),
                    attention_mask=oi["attention_mask"].to(dev),
                    input_features=oi["input_features"].to(dev, dtype=torch.float16),
                    feature_attention_mask=oi["feature_attention_mask"].to(dev),
                    use_cache=False,
                )
            hk.remove()
            it["h_aut"] = cap["h"][pa.cpu()].contiguous()
            out.append(it)
        except Exception as e:
            n_err += 1
            if n_err <= 5:
                print(f"[w{rank} err] {it.get('id')}: {e}", flush=True)
        if i % 300 == 0 or i == len(jobs):
            print(f"[w{rank}] {i}/{len(jobs)} ok={len(out)} err={n_err} ({time.time()-t0:.0f}s)", flush=True)
    torch.save(out, f"/tmp/omni25_agent_w{rank}.pt")
else:
    t0 = time.time()
    Path(OUT_PT).parent.mkdir(parents=True, exist_ok=True)
    jobs = build_new_jobs()
    print(f"[master] new O04 extraction jobs: {len(jobs)} across GPUs 0,1,2", flush=True)
    ps = []
    for r in range(3):
        env = os.environ.copy()
        env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        env["CUDA_VISIBLE_DEVICES"] = str(r)
        ps.append(subprocess.Popen([sys.executable, __file__, "--worker", str(r), "3"], env=env))
    for p in ps:
        rc = p.wait()
        if rc != 0:
            raise SystemExit(f"worker failed rc={rc}")

    new_items = []
    for r in range(3):
        part = torch.load(f"/tmp/omni25_agent_w{r}.pt", map_location="cpu", weights_only=False)
        new_items.extend(part)
        os.remove(f"/tmp/omni25_agent_w{r}.pt")

    # Merge with balanced slice from existing omni25_l4_train_11k.pt
    old = torch.load(OLD_11K, map_location="cpu", weights_only=False)
    rng = random.Random(42)
    rng.shuffle(old)
    keep_caps = {
        "fsd_music": 1200, "fsd_env": 386, "vocalsound": 1004,
        "librispeech": 172, "wenetspeech": 206, "ami": 700,
        "esd": 500, "crema_d": 300, "kespeech": 500,
    }
    kept = []
    k_cnt = collections.Counter()
    l2_cnt = 0
    for it in old:
        wd = str(it.get("wav_path", "")).split("/")[-2]
        if wd in keep_caps:
            if k_cnt[wd] < keep_caps[wd]:
                k_cnt[wd] += 1
                kept.append(it)
        else:
            if l2_cnt < 450:
                l2_cnt += 1
                kept.append(it)

    merged = new_items + kept
    rng.shuffle(merged)
    torch.save(merged, OUT_PT)
    g_cnt = collections.Counter(str(x.get("group", "unknown")).split("_")[0] for x in merged)
    print(f"[done] saved {len(merged)} items (new={len(new_items)}, reused={len(kept)}) -> {OUT_PT} ({os.path.getsize(OUT_PT)/(1024**3):.2f} GB) in {time.time()-t0:.0f}s", flush=True)
    print(f"[mix] {dict(g_cnt.most_common())}", flush=True)
