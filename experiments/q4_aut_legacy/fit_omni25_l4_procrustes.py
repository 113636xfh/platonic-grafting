"""Closed-form Pure-Text Procrustes SVD initializer: Qwen2.5-Omni-3B L4 (O04) -> Qwen4 [Q6, Q8, Q10, Q13].

Uses exact character-span token alignment between Qwen2.5-Omni-3B and Qwen4 across diverse
English + Chinese text prompts (zero audio needed, zero gradient descent) to obtain a
language-agnostic Platonic rotation `Q_text in SO(2048)` for each injection site.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer

sys.path.insert(0, "/mnt/hdd2/Small-audio_encoder/five_stream")

from bridge import OrthogonalBridge, fit_procrustes_init
from q4_aut_vjp_train import StrataVjpClient
from vjp_tuner import build_strata_args, build_vjp_tune_config

OMNI_DIR = "/mnt/hdd2/Small-audio_encoder/models/qwen2.5-omni-3b-q8"


def build_diverse_text_prompts(n_en: int = 120, n_zh: int = 120, seed: int = 42) -> list[str]:
    rng = random.Random(seed)
    prompts = []
    # Diverse English sentences from L2-ARCTIC transcripts
    l2_path = "/mnt/ssd2/r8_work/l2_parsed/parsed_meta.jsonl"
    if os.path.exists(l2_path):
        en_texts = []
        with open(l2_path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                t = json.loads(line).get("text", "").strip()
                if len(t) >= 35:
                    en_texts.append(t)
        en_texts = list(dict.fromkeys(en_texts))
        rng.shuffle(en_texts)
        for i in range(0, min(len(en_texts) - 2, n_en * 3), 3):
            prompts.append(" ".join(en_texts[i : i + 3]))

    # Diverse Chinese + bilingual prompts from focused_train
    ft_path = "/mnt/ssd2/five_stream/focused_v1/focused_train.jsonl"
    if os.path.exists(ft_path):
        zh_texts = []
        with open(ft_path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                q = r.get("flash_user_turn", "").strip()
                a = r.get("target", "").strip()
                if len(q) + len(a) >= 40:
                    zh_texts.append(f"{q} {a}")
        zh_texts = list(dict.fromkeys(zh_texts))
        rng.shuffle(zh_texts)
        prompts.extend(zh_texts[:n_zh])

    # General English audio/world knowledge prose (no benchmark overlap)
    prompts.extend([
        "A violin plays a slow melancholic melody accompanied by soft piano chords in a resonant concert hall.",
        "Thunder rumbles in the distance while heavy raindrops hit the metal roof and wind howls through the trees.",
        "The speaker sounds excited and speaks rapidly with a rising intonation at the end of each question.",
        "A dog barks sharply twice, followed by footsteps on gravel and the creaking sound of a wooden gate.",
        "In classical music, a cello produces a warm low-pitched tone while a flute plays bright high notes.",
        "During a crowded restaurant conversation, clinking dishes and laughter can be heard in the background.",
        "The alarm clock rings loudly every morning at seven, waking up everyone in the quiet bedroom.",
        "An acoustic guitar strums a steady rhythm while a female vocalist sings softly in English.",
        "Traffic noise from passing cars and occasional honking horns fills the busy city street.",
        "A baby cries briefly before a parent speaks in a gentle, soothing voice to calm them down.",
    ])
    return prompts


def aligned_token_pairs(o_offsets, q_offsets):
    q_map = {tuple(sp): i for i, sp in enumerate(q_offsets) if i >= 4 and sp[1] > sp[0]}
    return [(i, q_map[tuple(sp)]) for i, sp in enumerate(o_offsets) if i >= 4 and sp[1] > sp[0] and tuple(sp) in q_map]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", default="/mnt/ssd2/models/Qwen4-35B-A3B-NVFP4/tokenizer-compat")
    ap.add_argument("--strata_exe", default="/home/xfh/strata/Strata-vjp-merged/build-q4lite/strata")
    ap.add_argument("--gpus", default="0,1,2")
    ap.add_argument("--sites", default="6,8,10,13")
    ap.add_argument("--out", default="/mnt/hdd2/Small-audio_encoder/cache/platonic_omni25_l4/q4_omni25_l4_procrustes_0shot.pt")
    args = ap.parse_args()

    sites = tuple(int(x) for x in args.sites.split(","))
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpus

    prompts = build_diverse_text_prompts(n_en=120, n_zh=120, seed=42)
    q_tok = Tokenizer.from_file(str(Path(args.tokenizer) / "tokenizer.json"))

    # Step 1: Extract O04 text hidden states from frozen Qwen2.5-Omni-3B (first 4 layers only)
    t0 = time.time()
    from transformers import AutoTokenizer
    from qwen25_omni_q8 import load_qwen25_omni_thinker_q8

    o_tok = AutoTokenizer.from_pretrained(OMNI_DIR, use_fast=True)
    dev0 = torch.device("cuda:0")
    omni = load_qwen25_omni_thinker_q8(OMNI_DIR, default_device=dev0, audio_device=dev0, load_lm_head=False, dtype=torch.float16)
    omni.model.layers = omni.model.layers[:4]

    jobs = []
    for p in prompts:
        oe = o_tok(p, add_special_tokens=False, return_offsets_mapping=True)
        qe = q_tok.encode(p, add_special_tokens=False)
        matches = aligned_token_pairs(oe["offset_mapping"], qe.offsets)
        if len(matches) < 6:
            continue
        oi, qi = zip(*matches)
        cap = {}
        hk = omni.model.layers[3].register_forward_hook(
            lambda m, inp, o: (cap.__setitem__("h", (o[0] if isinstance(o, tuple) else o)[0].detach().float().cpu()), None)[1]
        )
        try:
            with torch.no_grad():
                ids = torch.tensor([oe["input_ids"]], device=dev0, dtype=torch.long)
                omni.model(input_ids=ids, use_cache=False)
        finally:
            hk.remove()
        h_o4 = cap["h"][list(oi)]
        jobs.append((qe.ids, list(qi), h_o4))

    del omni
    torch.cuda.empty_cache()
    n_pairs = sum(len(j[1]) for j in jobs)
    print(f"[omni-O04] extracted {len(jobs)} prompts, {n_pairs} aligned token pairs in {time.time()-t0:.1f}s", flush=True)

    # Step 2: Extract Qwen4 Q6/Q8/Q10/Q13 text hidden states via Strata VJP forward_taps
    t1 = time.time()
    tune = build_vjp_tune_config(args.gpus, n_layers=40, min_tap_layer=min(sites), profile="16k")
    strata_args, env = build_strata_args(tune)
    shm_dir = tempfile.mkdtemp(prefix="q4_proc_", dir="/dev/shm")
    client = StrataVjpClient(args.strata_exe, strata_args, env, shm_dir)
    try:
        all_toks, cu, tap_pos = [], [0], []
        offset = 0
        for q_ids, qi, _ in jobs:
            all_toks.extend(q_ids)
            tap_pos.extend(offset + p for p in qi)
            offset += len(q_ids)
            cu.append(offset)
        pos_np = np.array(tap_pos, dtype=np.int32)
        _, _, _, ftaps = client.grad_forward(
            np.array(all_toks, dtype=np.int32),
            np.array(cu, dtype=np.int32),
            np.array([0], dtype=np.int32),
            [],
            forward_taps=[(q, pos_np) for q in sites],
            keep_ckpt=False,
            output_kind="hidden",
        )
    finally:
        client.close()
    print(f"[qwen4-taps] extracted {len(pos_np)} tokens at Q{sites} in {time.time()-t1:.1f}s", flush=True)

    # Step 3: Closed-form SVD Procrustes fit per site
    X = torch.cat([j[2] for j in jobs], dim=0)
    n_te = max(256, len(X) // 10)
    bridges = torch.nn.ModuleList()
    meta = {}
    for q, ft in zip(sites, ftaps):
        Y = torch.from_numpy(ft)
        Q, s, mx, my, cos, r2 = fit_procrustes_init(X[:-n_te], Y[:-n_te], X[-n_te:], Y[-n_te:])
        print(f"[procrustes O04->Q{q:2d}] pairs={len(X)} s={s:.4f} heldout_cos={cos:.4f} R2={r2:.4f}", flush=True)
        bridges.append(OrthogonalBridge(2048, 2048, q_init=Q, s_init=s, mx_init=mx, my_init=my, device="cpu"))
        meta[f"Q{q}"] = {"s": round(s, 4), "heldout_cos": round(cos, 4), "r2": round(r2, 4)}

    mix_logits = torch.zeros(len(sites) - 1) if len(sites) > 1 else None
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "sites": sites,
            "donor": "Qwen2.5-Omni-3B-L4",
            "gate_mode": "original_4way_block_inject",
            "objective": "pure_text_procrustes_0shot",
            "bridge_type": "orth",
            "bridges": bridges.state_dict(),
            "mix_logits": mix_logits,
            "procrustes_meta": meta,
            "epoch": 0,
        },
        out_p,
    )
    print(f"[saved] {out_p} ({out_p.stat().st_size / (1024**2):.1f} MB)", flush=True)


if __name__ == "__main__":
    main()
