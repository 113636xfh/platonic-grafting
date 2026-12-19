"""Free autoregressive generation probe for Qwen4-35B-A3B Platonic Grafting.

Runs true multi-step greedy generation (NOT 1-step A/B/C/D argmax) using the
exact Split-Stream path:
  - Audio span: Donor -> TemporalGroupOrth -> Qwen4 frozen 4-way gate [Q6, Q8, Q10, Q13]
                (with L0 zeroing at audio positions)
  - Text span:  Untouched frozen Qwen4 native path
  - Order:      Audio -> Question -> Assistant (both direct & free <think> modes)
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from bridge import OrthogonalBridge
from q4_aut_vjp_train import DEFAULT_LM_HEAD_ST, StrataVjpClient, forward_bridges, load_lm_head
from temporal_group_bridge import TemporalGroupOrthBridge
from vjp_tuner import build_strata_args, build_vjp_tune_config


def greedy_generate_batch(
    client: StrataVjpClient,
    prompts: list[dict],
    tok: Tokenizer,
    lm_head_w: torch.Tensor,
    bridge_fn,
    sites: tuple[int, ...],
    dev: str,
    max_new_tokens: int = 64,
    blind: bool = False,
    scale_mult: float = 1.0,
    q6_replace_hc: bool = False,
) -> list[str]:
    """Batched greedy autoregressive generation via Strata VJP forward."""
    stop_ids = {tok.token_to_id("<|im_end|>"), tok.token_to_id("<|endoftext|>")}
    stop_ids.discard(None)

    # Precompute bridged audio tensors once per prompt (audio prefix never changes!)
    cached_bo = []
    if not blind:
        with torch.no_grad():
            for p in prompts:
                h = p["h_aut"].float().to(dev)
                bos = bridge_fn(h, [int(h.shape[0])])
                if scale_mult != 1.0:
                    bos = [bo * scale_mult for bo in bos]
                cached_bo.append([bo.detach().cpu().numpy() for bo in bos])

    seqs = [list(p["toks"]) for p in prompts]
    gen_ids = [[] for _ in prompts]
    done = [False] * len(prompts)

    with torch.no_grad():
        for _step in range(max_new_tokens):
            active = [i for i, d in enumerate(done) if not d]
            if not active:
                break
            all_toks, cu, aud_pos, ro_pos = [], [0], [], []
            site_chunks = [[] for _ in sites]
            offset = 0
            for i in active:
                t = seqs[i]
                all_toks.extend(t)
                a0 = prompts[i]["aud_start"]
                na = prompts[i]["n_aud"]
                aud_pos.extend(range(offset + a0, offset + a0 + na))
                if not blind:
                    for si in range(len(sites)):
                        site_chunks[si].append(cached_bo[i][si])
                ro_pos.append(offset + len(t) - 1)
                offset += len(t)
                cu.append(offset)
            aud_pos_np = np.array(aud_pos, dtype=np.int32)
            all_injs = [] if blind else [
                (q, aud_pos_np, np.concatenate(site_chunks[si], axis=0))
                for si, q in enumerate(sites)
            ]
            if q6_replace_hc and all_injs:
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
            next_ids = logits.argmax(dim=-1).cpu().tolist()
            for idx_in_batch, i in enumerate(active):
                nid = int(next_ids[idx_in_batch])
                if nid in stop_ids:
                    done[i] = True
                else:
                    gen_ids[i].append(nid)
                    seqs[i].append(nid)

    return [tok.decode(ids, skip_special_tokens=False).strip() for ids in gen_ids]


def pick_diverse_items(bench_items: list[dict], eval_items: list[dict]) -> list[dict]:
    selected = []
    # 1. Two ASR/speech QA items from focused_eval (with ground-truth transcript)
    for it in eval_items[:2]:
        selected.append({
            "tag": f"EVAL_OPEN",
            "question": "Please transcribe or describe what is spoken in the audio.",
            "choices": [],
            "gt": str(it.get("a", "")),
            "h_aut": it["h_aut"],
        })
    # 2. Diverse unseen bench_600 items (2 per slice)
    buckets = [
        ("MMAU", "speech", 2),
        ("MMAU", "sound", 2),
        ("MMAU", "music", 1),
        ("MMSU", "Reasoning", 2),
        ("OBQA", "spoken_obqa", 3),
    ]
    for bname, sub, k in buckets:
        hits = [x for x in bench_items if x["bench"] == bname and x["slice"] == sub][:k]
        for x in hits:
            opts = "\n".join(f"({'ABCD'[j]}) {c}" for j, c in enumerate(x["choices"])) if x["choices"] else ""
            q_body = f"{x['question']}\n{opts}" if opts else x["question"]
            ans = x["ans_letter"]
            selected.append({
                "tag": f"{bname}/{sub}",
                "question": q_body,
                "choices": x["choices"],
                "gt": f"{ans} ({x['choices']['ABCD'.index(ans)]})" if x["choices"] and ans in "ABCD" else str(ans),
                "h_aut": x["h_aut"],
            })
    return selected


def build_prompts(items: list[dict], tok: Tokenizer, with_think: bool = False) -> list[dict]:
    pre = tok.encode("<|im_start|>user\n", add_special_tokens=False).ids
    pad_tok = tok.token_to_id("<|endoftext|>")
    if pad_tok is None:
        pad_tok = tok.encode(" ", add_special_tokens=False).ids[0]
    suffix_end = "<|im_end|>\n<|im_start|>assistant\n<think>\n" if with_think else "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    out = []
    for it in items:
        n_aud = int(it["h_aut"].shape[0])
        suf = tok.encode(f"\n{it['question']}{suffix_end}", add_special_tokens=False).ids
        out.append({
            "toks": pre + [pad_tok] * n_aud + suf,
            "aud_start": len(pre),
            "n_aud": n_aud,
            "h_aut": it["h_aut"],
            "meta": it,
        })
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--bench_pt", required=True)
    ap.add_argument("--eval_pt", required=True)
    ap.add_argument("--scale", type=float, default=0.75)
    ap.add_argument("--max_new_tokens", type=int, default=64)
    ap.add_argument("--think_tokens", type=int, default=96)
    ap.add_argument("--tokenizer", default="/mnt/ssd2/models/Qwen4-35B-A3B-NVFP4/tokenizer-compat")
    ap.add_argument("--lm_head_st", default=DEFAULT_LM_HEAD_ST)
    ap.add_argument("--strata_exe", default="/home/xfh/strata/Strata-vjp-merged/build-q4lite/strata")
    ap.add_argument("--gpus", default="0,1,2")
    ap.add_argument("--out_json", required=True)
    args = ap.parse_args()

    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpus
    dev = "cuda:1" if torch.cuda.device_count() >= 2 else "cuda:0"

    bench_items = torch.load(args.bench_pt, map_location="cpu", weights_only=False)
    eval_items = torch.load(args.eval_pt, map_location="cpu", weights_only=False)
    items = pick_diverse_items(bench_items, eval_items)
    print(f"[probe] selected {len(items)} diverse unseen items", flush=True)

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    sites = tuple(ck["sites"])
    q6_rep = bool(ck.get("q6_replace_trainable_gate", False))
    if ck.get("bridge_type") == "temporal_group":
        model = TemporalGroupOrthBridge(
            n_sites=len(sites), d=2048, d_mid=int(ck.get("bridge_dim", 512)),
            n_layers=int(ck.get("bridge_layers", 2)), n_heads=int(ck.get("bridge_heads", 8)),
            n_groups=int(ck.get("n_groups", 8)), trainable_hc_gate=q6_rep,
            conv_only=bool(ck.get("conv_only", False)), pure_orth=bool(ck.get("pure_orth", False)), device=dev,
        )
        model.load_state_dict(ck["model"])
        model.eval()
        bridge_fn = lambda h, clens: model.forward_clips(h, clens, clip_chunk=16)
    else:
        bridges = torch.nn.ModuleList([OrthogonalBridge(2048, 2048, device=dev) for _ in sites])
        bridges.load_state_dict(ck["bridges"])
        bridges.eval()
        mix_logits = ck["mix_logits"].to(dev) if ck.get("mix_logits") is not None else None
        bridge_fn = lambda h, clens: forward_bridges(bridges, mix_logits, h)

    tok = Tokenizer.from_file(str(Path(args.tokenizer) / "tokenizer.json"))
    lm_head_w = load_lm_head(args.lm_head_st, dev)
    tune = build_vjp_tune_config(args.gpus, n_layers=40, min_tap_layer=min(sites), profile="16k")
    strata_args, env = build_strata_args(tune)
    shm_dir = tempfile.mkdtemp(prefix="q4_probe_", dir="/dev/shm")
    client = StrataVjpClient(args.strata_exe, strata_args, env, shm_dir)
    try:
        p_direct = build_prompts(items, tok, with_think=False)
        t0 = time.time()
        out_blind = greedy_generate_batch(client, p_direct, tok, lm_head_w, bridge_fn, sites, dev, args.max_new_tokens, blind=True)
        out_graft = greedy_generate_batch(client, p_direct, tok, lm_head_w, bridge_fn, sites, dev, args.max_new_tokens, blind=False, scale_mult=args.scale, q6_replace_hc=q6_rep)
        print(f"[direct free-gen] done in {time.time()-t0:.1f}s", flush=True)

        # Also test free <think> mode on 4 items (1 speech, 1 sound, 1 MMSU/Reasoning, 1 OBQA)
        think_subset = [items[0], items[2], items[7], items[9]]
        p_think = build_prompts(think_subset, tok, with_think=True)
        t1 = time.time()
        out_think_blind = greedy_generate_batch(client, p_think, tok, lm_head_w, bridge_fn, sites, dev, args.think_tokens, blind=True)
        out_think_graft = greedy_generate_batch(client, p_think, tok, lm_head_w, bridge_fn, sites, dev, args.think_tokens, blind=False, scale_mult=args.scale, q6_replace_hc=q6_rep)
        print(f"[think free-gen] done in {time.time()-t1:.1f}s", flush=True)
    finally:
        client.close()

    records = []
    print("\n================ DIRECT FREE GENERATION (Blind vs Grafted) ================", flush=True)
    for it, b_txt, g_txt in zip(items, out_blind, out_graft):
        rec = {"tag": it["tag"], "question": it["question"], "gt": it["gt"], "blind": b_txt, "grafted": g_txt}
        records.append(rec)
        print(f"\n[{it['tag']}] GT: {it['gt']}", flush=True)
        print(f"  Q      : {it['question'].replace(chr(10), ' | ')[:160]}", flush=True)
        print(f"  BLIND  : {b_txt.replace(chr(10), ' ')[:220]}", flush=True)
        print(f"  GRAFTED: {g_txt.replace(chr(10), ' ')[:220]}", flush=True)

    think_records = []
    print("\n================ FREE <think> MODE (Blind vs Grafted) ================", flush=True)
    for it, b_txt, g_txt in zip(think_subset, out_think_blind, out_think_graft):
        rec = {"tag": it["tag"], "gt": it["gt"], "blind_think": b_txt, "grafted_think": g_txt}
        think_records.append(rec)
        print(f"\n[THINK {it['tag']}] GT: {it['gt']}", flush=True)
        print(f"  BLIND  : {b_txt.replace(chr(10), ' ')[:260]}", flush=True)
        print(f"  GRAFTED: {g_txt.replace(chr(10), ' ')[:260]}", flush=True)

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"ckpt": args.ckpt, "scale": args.scale, "direct": records, "think": think_records}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[saved] {out_path}", flush=True)


if __name__ == "__main__":
    main()
