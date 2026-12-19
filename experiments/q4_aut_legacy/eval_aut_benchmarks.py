"""Zero-overlap benchmark evaluator (MMAU + MMSU + VoiceBench OBQA) for Qwen3-Omni AuT -> Qwen4
original 4-way gate graft, using the 3-GPU Strata VJP forward engine (`output_kind=hidden`).

Compares:
  1. Blind Qwen4 baseline (zero audio injection — measures pure text prior / chance)
  2. Grafted Qwen4 (`--ckpt`, e.g. `q4_aut_11k_distill_32k_ep5.pt`)
Reports both constrained A/B/C/D accuracy and unconstrained greedy first-token accuracy,
broken down by benchmark and task/category.
"""

from __future__ import annotations

import argparse
import glob
import io
import json
import os
import random
import tempfile
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer
from transformers import WhisperFeatureExtractor

from aut_donor import load_aut_encoder
from bridge import OrthogonalBridge
from q4_aut_vjp_train import (
    DEFAULT_LM_HEAD_ST,
    StrataVjpClient,
    forward_bridges,
    load_lm_head,
)
from temporal_group_bridge import TemporalGroupOrthBridge
from vjp_tuner import build_strata_args, build_token_batches, build_vjp_tune_config

AUT_WEIGHTS = "/mnt/hdd2/Small-audio_encoder/models/aut-bf16/audio_tower.safetensors"
AUT_CONFIG = "/home/xfh/.cache/huggingface/hub/models--Qwen--Qwen3-Omni-30B-A3B-Instruct/snapshots/26291f793822fb6be9555850f06dfe95f2d7e695/config.json"


def decode_audio_dict(ad: dict) -> np.ndarray:
    raw = ad.get("bytes")
    if raw is not None:
        wav, sr = sf.read(io.BytesIO(raw), dtype="float32")
    else:
        wav, sr = sf.read(ad["path"], dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != 16000:
        n_new = max(1, int(round(len(wav) * 16000.0 / sr)))
        wav = np.interp(np.linspace(0, len(wav) - 1, n_new), np.arange(len(wav)), wav).astype(np.float32)
    return wav


def load_benchmark_items(n_mmau: int = 200, n_mmsu: int = 200, n_obqa: int = 200, seed: int = 42):
    rng = random.Random(seed)
    items = []

    # 1. MMAU test-mini
    mmau_rows = []
    for f in sorted(glob.glob("/home/xfh/audio_benchmarks/MMAU/data/test_mini-*.parquet")):
        t = pq.read_table(f)
        for i in range(t.num_rows):
            choices = t["choices"][i].as_py()
            ans = t["answer"][i].as_py()
            if not isinstance(choices, list) or len(choices) < 2 or ans not in choices:
                continue
            let = "ABCD"[choices.index(ans)]
            mmau_rows.append(
                {
                    "bench": "MMAU",
                    "slice": str(t["task"][i].as_py() or "unknown"),
                    "id": str(t["id"][i].as_py()),
                    "question": str(t["question"][i].as_py()),
                    "choices": [str(c) for c in choices[:4]],
                    "ans_letter": let,
                    "audio": t["audio"][i].as_py(),
                }
            )
    rng.shuffle(mmau_rows)
    items.extend(mmau_rows[:n_mmau])

    # 2. MMSU
    mmsu_rows = []
    for f in sorted(glob.glob("/home/xfh/audio_benchmarks/MMSU/data/*.parquet")):
        t = pq.read_table(f)
        for i in range(t.num_rows):
            cs = [t[f"choice_{c}"][i].as_py() for c in ("a", "b", "c", "d")]
            cs = [str(x) for x in cs if x is not None and str(x).strip()]
            ans = str(t["answer_gt"][i].as_py()).strip()
            if len(cs) < 2 or ans not in cs:
                continue
            let = "ABCD"[cs.index(ans)]
            mmsu_rows.append(
                {
                    "bench": "MMSU",
                    "slice": str(t["category"][i].as_py() or "unknown"),
                    "id": str(t["id"][i].as_py()),
                    "question": str(t["question"][i].as_py()),
                    "choices": cs[:4],
                    "ans_letter": let,
                    "audio": t["audio"][i].as_py(),
                }
            )
    rng.shuffle(mmsu_rows)
    items.extend(mmsu_rows[:n_mmsu])

    # 3. VoiceBench OBQA
    obqa_rows = []
    for f in sorted(glob.glob("/home/xfh/audio_benchmarks/VoiceBench/openbookqa/*.parquet")):
        t = pq.read_table(f)
        for i in range(t.num_rows):
            ref = str(t["reference"][i].as_py()).strip().upper()
            if ref not in ("A", "B", "C", "D"):
                continue
            obqa_rows.append(
                {
                    "bench": "OBQA",
                    "slice": "spoken_obqa",
                    "id": f"obqa_{i}",
                    "question": "Listen to the spoken question and choose the correct answer.",
                    "choices": [],  # Spoken in audio!
                    "ans_letter": ref,
                    "audio": t["audio"][i].as_py(),
                }
            )
    rng.shuffle(obqa_rows)
    items.extend(obqa_rows[:n_obqa])
    return items


def build_or_load_cache(cache_pt: str, n_mmau: int, n_mmsu: int, n_obqa: int, seed: int):
    if os.path.exists(cache_pt):
        data = torch.load(cache_pt, map_location="cpu", weights_only=False)
        print(f"[cache] loaded {len(data)} encoded benchmark items from {cache_pt}", flush=True)
        return data

    print(f"[cache] encoding {n_mmau} MMAU + {n_mmsu} MMSU + {n_obqa} OBQA clips with Qwen3-Omni AuT...", flush=True)
    t0 = time.time()
    raw_items = load_benchmark_items(n_mmau, n_mmsu, n_obqa, seed)
    enc, _ = load_aut_encoder(AUT_WEIGHTS, AUT_CONFIG, device="cuda:0", dtype=torch.float16)
    fe = WhisperFeatureExtractor(feature_size=128, sampling_rate=16000, hop_length=160, n_fft=400)
    encoded = []
    for i, it in enumerate(raw_items, 1):
        try:
            wav = decode_audio_dict(it.pop("audio"))
            if len(wav) < 1600:
                continue
            if len(wav) > 16000 * 30:
                wav = wav[: 16000 * 30]
            mel = fe(wav, sampling_rate=16000, return_tensors="pt", padding=False)["input_features"][0].to(
                "cuda:0", dtype=torch.float16
            )
            flen = torch.tensor([mel.shape[-1]], device="cuda:0", dtype=torch.long)
            with torch.no_grad():
                h = enc(input_features=mel, feature_lens=flen).last_hidden_state.detach().to(dtype=torch.float16, device="cpu")
            it["h_aut"] = h
            encoded.append(it)
        except Exception as e:
            print(f"[warn] skip {it['id']}: {e}", flush=True)
        if i % 100 == 0 or i == len(raw_items):
            print(f"[encode] {i}/{len(raw_items)} ok={len(encoded)} ({time.time()-t0:.1f}s)", flush=True)
    del enc
    torch.cuda.empty_cache()
    Path(cache_pt).parent.mkdir(parents=True, exist_ok=True)
    torch.save(encoded, cache_pt)
    print(f"[cache] saved {len(encoded)} items to {cache_pt} ({os.path.getsize(cache_pt)/(1024**2):.1f} MB)", flush=True)
    return encoded


def run_eval_pass(
    tag: str,
    client: StrataVjpClient,
    items: list[dict],
    tok: Tokenizer,
    lm_head_w: torch.Tensor,
    bridge_fn,
    sites: tuple[int, ...],
    dev: str,
    blind: bool = False,
    q6_replace_hc: bool = False,
):
    pre = tok.encode("<|im_start|>user\n", add_special_tokens=False).ids
    pad_tok = tok.token_to_id("<|endoftext|>")
    if pad_tok is None:
        pad_tok = tok.encode(" ", add_special_tokens=False).ids[0]

    letter_ids = [tok.encode(ch, add_special_tokens=False).ids[0] for ch in ("A", "B", "C", "D")]
    letter_ids_t = torch.tensor(letter_ids, device=dev, dtype=torch.long)

    prepared = []
    for it in items:
        h = it["h_aut"]
        n_aud = int(h.shape[0])
        if it["choices"]:
            opts = "\n".join(f"({ 'ABCD'[j] }) {c}" for j, c in enumerate(it["choices"]))
            q_body = f"{it['question']}\n{opts}\nAnswer with only the single letter A, B, C, or D."
        else:
            q_body = f"{it['question']}\nAnswer with only the single letter A, B, C, or D."
        suf = tok.encode(
            f"\n{q_body}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
            add_special_tokens=False,
        ).ids
        toks = pre + [pad_tok] * n_aud + suf
        prepared.append((toks, len(pre), n_aud, h, it))

    batches = build_token_batches(prepared, target_tokens=16384, max_samples=256, shuffle=False)
    results = []
    with torch.no_grad():
        for b in batches:
            all_toks, cu, aud_pos, aud_feats, clip_lens, ro_pos = [], [0], [], [], [], []
            offset = 0
            for toks, a0, na, h, _ in b:
                all_toks.extend(toks)
                aud_pos.extend(range(offset + a0, offset + a0 + na))
                aud_feats.append(h.float())
                clip_lens.append(int(na))
                ro_pos.append(offset + len(toks) - 1)
                offset += len(toks)
                cu.append(offset)
            aud_pos_np = np.array(aud_pos, dtype=np.int32)
            if blind:
                gate_injs, hcr_injs, hca_injs = [], None, None
            else:
                bos = bridge_fn(torch.cat(aud_feats, dim=0).to(dev), clip_lens)
                all_injs = [(q, aud_pos_np, bo.detach().cpu().numpy()) for q, bo in zip(sites, bos)]
                del bos
                torch.cuda.empty_cache()
                if q6_replace_hc:
                    gate_injs, hcr_injs, hca_injs = [], [all_injs[0]], all_injs[1:]
                else:
                    gate_injs, hcr_injs, hca_injs = all_injs, None, None
            _, h_np, _, _ = client.grad_forward(
                np.array(all_toks, dtype=np.int32),
                np.array(cu, dtype=np.int32),
                np.array(ro_pos, dtype=np.int32),
                gate_injs,
                l0_zero_pos=None if 0 in sites else aud_pos_np,
                hc_replace_injections=hcr_injs,
                hc_add_injections=hca_injs,
                keep_ckpt=False,
                output_kind="hidden",
            )
            h_t = torch.from_numpy(h_np).to(dev, dtype=torch.float16)
            logits = F.linear(h_t, lm_head_w).float()
            abcd_logits = logits[:, letter_ids_t]
            abcd_preds = abcd_logits.argmax(dim=-1).cpu().tolist()
            free_preds = logits.argmax(dim=-1).cpu().tolist()

            for (_, _, _, _, it), ap, fp in zip(b, abcd_preds, free_preds):
                pred_let = "ABCD"[ap]
                free_tok = tok.decode([fp]).strip()
                hit = int(pred_let == it["ans_letter"])
                results.append(
                    {
                        "bench": it["bench"],
                        "slice": it["slice"],
                        "id": it["id"],
                        "gt": it["ans_letter"],
                        "pred_abcd": pred_let,
                        "pred_free_tok": free_tok,
                        "hit": hit,
                    }
                )

    by_b = defaultdict(lambda: [0, 0])
    by_s = defaultdict(lambda: [0, 0])
    for r in results:
        by_b[r["bench"]][0] += r["hit"]
        by_b[r["bench"]][1] += 1
        by_s[f"{r['bench']}/{r['slice']}"][0] += r["hit"]
        by_s[f"{r['bench']}/{r['slice']}"][1] += 1
    tot_ok = sum(r["hit"] for r in results)
    b_str = " | ".join(f"{k}:{v[0]}/{v[1]}({v[0]/v[1]*100:.1f}%)" for k, v in sorted(by_b.items()))
    print(f"[{tag:24s}] OVERALL={tot_ok}/{len(results)} ({tot_ok/len(results)*100:.1f}%) | {b_str}", flush=True)
    for k, v in sorted(by_s.items()):
        print(f"    {k:28s}: {v[0]:3d}/{v[1]:3d} ({v[0]/v[1]*100:.1f}%)", flush=True)
    return {
        "tag": tag,
        "overall": {"ok": tot_ok, "tot": len(results), "pct": round(tot_ok / len(results) * 100, 2)},
        "by_bench": {k: {"ok": v[0], "tot": v[1], "pct": round(v[0] / v[1] * 100, 2)} for k, v in sorted(by_b.items())},
        "by_slice": {k: {"ok": v[0], "tot": v[1], "pct": round(v[0] / v[1] * 100, 2)} for k, v in sorted(by_s.items())},
        "records": results,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--cache_pt", default="/mnt/ssd2/platonic_aut/cache/bench_600_aut.pt")
    ap.add_argument("--tokenizer", default="/mnt/ssd2/models/Qwen4-35B-A3B-NVFP4/tokenizer-compat")
    ap.add_argument("--lm_head_st", default=DEFAULT_LM_HEAD_ST)
    ap.add_argument("--strata_exe", default="/home/xfh/strata/Strata-vjp-merged/build-q4lite/strata")
    ap.add_argument("--gpus", default="0,1,2")
    ap.add_argument("--n_mmau", type=int, default=200)
    ap.add_argument("--n_mmsu", type=int, default=200)
    ap.add_argument("--n_obqa", type=int, default=200)
    ap.add_argument("--out_json", default="/mnt/ssd2/platonic_aut/eval_bench600_ep5.json")
    ap.add_argument("--scale_sweep", default="1.0", help="Comma-separated injection scale multipliers")
    args = ap.parse_args()

    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpus

    items = build_or_load_cache(args.cache_pt, args.n_mmau, args.n_mmsu, args.n_obqa, seed=42)
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    sites = tuple(ck["sites"])

    dev = "cuda:1" if torch.cuda.device_count() >= 2 else "cuda:0"
    q6_rep = bool(ck.get("q6_replace_trainable_gate", False))
    if ck.get("bridge_type") == "temporal_group":
        model = TemporalGroupOrthBridge(
            n_sites=len(sites),
            d=2048,
            d_mid=int(ck.get("bridge_dim", 512)),
            n_layers=int(ck.get("bridge_layers", 2)),
            n_heads=int(ck.get("bridge_heads", 8)),
            n_groups=int(ck.get("n_groups", 8)),
            trainable_hc_gate=q6_rep,
            conv_only=bool(ck.get("conv_only", False)),
            pure_orth=bool(ck.get("pure_orth", False)),
            device=dev,
        )
        model.load_state_dict(ck["model"])
        model.eval()
        bridge_fn = lambda h, clens: model.forward_clips(h, clens, clip_chunk=48)
    else:
        bridges = torch.nn.ModuleList([OrthogonalBridge(2048, 2048, device=dev) for _ in sites])
        bridges.load_state_dict(ck["bridges"])
        bridges.eval()
        mix_logits = ck["mix_logits"].to(dev) if ck.get("mix_logits") is not None else None
        bridge_fn = lambda h, clens: forward_bridges(bridges, mix_logits, h)

    tok = Tokenizer.from_file(str(Path(args.tokenizer) / "tokenizer.json"))
    lm_head_w = load_lm_head(args.lm_head_st, dev)

    tune = build_vjp_tune_config(args.gpus, n_layers=40, min_tap_layer=min(sites), profile="16k")
    print(tune.summary(), flush=True)
    strata_args, env = build_strata_args(tune)
    shm_dir = tempfile.mkdtemp(prefix="q4_aut_eval_", dir="/dev/shm")
    client = StrataVjpClient(args.strata_exe, strata_args, env, shm_dir)
    scales = [float(x) for x in args.scale_sweep.split(",") if x.strip()]
    sweep_res = {}
    try:
        res_blind = run_eval_pass("Blind Qwen4 (0 audio)", client, items, tok, lm_head_w, bridge_fn, sites, dev, blind=True)
        for sc in scales:
            s_fn = bridge_fn if sc == 1.0 else (lambda h, clens, _sc=sc: [bo.mul_(_sc) for bo in bridge_fn(h, clens)])
            tag = Path(args.ckpt).name if sc == 1.0 else f"{Path(args.ckpt).name}@{sc:g}x"
            sweep_res[f"{sc:g}"] = run_eval_pass(tag, client, items, tok, lm_head_w, s_fn, sites, dev, blind=False, q6_replace_hc=q6_rep)
    finally:
        client.close()

    res_graft = sweep_res.get("1", next(iter(sweep_res.values())))
    out = {"ckpt": args.ckpt, "sites": list(sites), "blind": res_blind, "grafted": res_graft, "scale_sweep": sweep_res}
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[saved] {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
