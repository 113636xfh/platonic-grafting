"""Stage 2 (Two-Stage JEPA -> Gentle KL-Anchored SFT) for `TemporalGroupOrthBridge`.

Starts from a Pure-JEPA-prealigned `TemporalGroupOrthBridge` checkpoint and applies
1 gentle epoch of low-LR (`3e-4`) KL + hidden-state anchored SFT (`kl_weight=0.3`,
`hidden_weight=0.5`) to sharpen token/QA alignment without collapsing host reasoning.
"""

from __future__ import annotations

import argparse
import os
import random
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from q4_aut_vjp_train import (
    DEFAULT_LM_HEAD_ST,
    StrataVjpClient,
    cache_text_teacher_hidden,
    chunked_hidden_ce_kl_and_grad,
    load_lm_head,
    prepare_examples,
)
from temporal_group_bridge import TemporalGroupOrthBridge
from vjp_tuner import build_strata_args, build_token_batches, build_vjp_tune_config


def pack_batch_with_lens(batch_rows):
    all_toks, cu, aud_pos, aud_feats, clip_lens, ro_pos, targets, teacher_hs = [], [0], [], [], [], [], [], []
    has_teacher = all(r["h_teacher"] is not None for r in batch_rows)
    offset = 0
    for r in batch_rows:
        toks = r["toks"]
        all_toks.extend(toks)
        aud_pos.extend(range(offset + r["aud_start"], offset + r["aud_start"] + r["n_aud"]))
        aud_feats.append(r["h_aut"].float())
        clip_lens.append(int(r["n_aud"]))
        for p in range(r["ans_start"] - 1, len(toks) - 1):
            ro_pos.append(offset + p)
            targets.append(toks[p + 1])
        if has_teacher:
            teacher_hs.append(r["h_teacher"].float())
        offset += len(toks)
        cu.append(offset)
    return (
        np.array(all_toks, dtype=np.int32),
        np.array(cu, dtype=np.int32),
        np.array(aud_pos, dtype=np.int32),
        torch.cat(aud_feats, dim=0),
        clip_lens,
        np.array(ro_pos, dtype=np.int32),
        np.array(targets, dtype=np.int64),
        torch.cat(teacher_hs, dim=0).numpy() if has_teacher else None,
    )


def eval_ce(client, eval_rows, model, sites, lm_head_w, target_tokens, dev):
    tot_loss, tot_tok, first_ok, first_n = 0.0, 0, 0, 0
    packed = build_token_batches([(r["toks"], r) for r in eval_rows], target_tokens=target_tokens, shuffle=False)
    with torch.no_grad():
        for b in packed:
            sub = [r for _, r in b]
            toks, cu, aud_pos, h_aut, clip_lens, ro_pos, targets, _ = pack_batch_with_lens(sub)
            bos = model.forward_clips(h_aut.to(dev), clip_lens, clip_chunk=16)
            injs = [(q, aud_pos, bo.detach().cpu().numpy()) for q, bo in zip(sites, bos)]
            _, h_np, _, _ = client.grad_forward(toks, cu, ro_pos, injs, l0_zero_pos=aud_pos, keep_ckpt=False, output_kind="hidden")
            preds_list = []
            for s in range(0, len(targets), 128):
                e = min(len(targets), s + 128)
                h = torch.from_numpy(h_np[s:e]).to(dev, dtype=torch.float16)
                y = torch.from_numpy(targets[s:e]).to(dev)
                logits = F.linear(h, lm_head_w).float()
                tot_loss += F.cross_entropy(logits, y, reduction="sum").item()
                preds_list.append(logits.argmax(dim=-1).cpu())
            preds = torch.cat(preds_list, dim=0)
            tot_tok += len(targets)
            cur = 0
            for r in sub:
                n_ans = len(r["toks"]) - r["ans_start"]
                if n_ans > 0:
                    first_ok += int(preds[cur].item() == targets[cur])
                    first_n += 1
                    cur += n_ans
    return tot_loss / max(1, tot_tok), first_ok / max(1, first_n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_pt", required=True)
    ap.add_argument("--eval_pt", required=True)
    ap.add_argument("--resume", required=True)
    ap.add_argument("--tokenizer", default="/mnt/ssd2/models/Qwen4-35B-A3B-NVFP4/tokenizer-compat")
    ap.add_argument("--lm_head_st", default=DEFAULT_LM_HEAD_ST)
    ap.add_argument("--strata_exe", default="/home/xfh/strata/Strata-vjp-merged/build-q4lite/strata")
    ap.add_argument("--gpus", default="0,1,2")
    ap.add_argument("--profile", default="32k")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--kl_weight", type=float, default=0.3)
    ap.add_argument("--hidden_weight", type=float, default=0.5)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    random.seed(42)
    torch.manual_seed(42)
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpus
    dev = "cuda:1" if torch.cuda.device_count() >= 2 else "cuda:0"

    ck = torch.load(args.resume, map_location="cpu", weights_only=False)
    sites = tuple(ck["sites"])
    model = TemporalGroupOrthBridge(
        n_sites=len(sites),
        d=2048,
        d_mid=int(ck.get("bridge_dim", 512)),
        n_layers=int(ck.get("bridge_layers", 2)),
        n_heads=int(ck.get("bridge_heads", 8)),
        n_groups=8,
        device=dev,
    )
    model.load_state_dict(ck["model"])
    print(f"[resume] loaded TemporalGroupOrthBridge from {args.resume} sites={sites}", flush=True)

    tune = build_vjp_tune_config(args.gpus, n_layers=40, min_tap_layer=min(sites), profile=args.profile)
    print(tune.summary(), flush=True)
    tok = Tokenizer.from_file(str(Path(args.tokenizer) / "tokenizer.json"))
    train_rows = prepare_examples(torch.load(args.train_pt, map_location="cpu", weights_only=False), tok)
    eval_rows = prepare_examples(torch.load(args.eval_pt, map_location="cpu", weights_only=False), tok)
    lm_head_w = load_lm_head(args.lm_head_st, dev)

    strata_args, env = build_strata_args(tune)
    shm_dir = tempfile.mkdtemp(prefix="q4_j2s_", dir="/dev/shm")
    client = StrataVjpClient(args.strata_exe, strata_args, env, shm_dir)
    try:
        cache_text_teacher_hidden(client, train_rows, target_tokens=tune.target_tokens)
        ev0, acc0 = eval_ce(client, eval_rows, model, sites, lm_head_w, 16384, dev)
        print(f"[eval init] ce={ev0:.4f} first_tok_acc={acc0*100:.2f}%", flush=True)

        params = list(model.parameters())
        opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
        packed0 = build_token_batches([(r["toks"], r) for r in train_rows], target_tokens=tune.target_tokens, max_samples=tune.max_batch_samples, shuffle=True, seed=42)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs * len(packed0)), eta_min=args.lr * 0.1)

        for ep in range(1, args.epochs + 1):
            packed = build_token_batches([(r["toks"], r) for r in train_rows], target_tokens=tune.target_tokens, max_samples=tune.max_batch_samples, shuffle=True, seed=100 + ep)
            ep_ce, ep_kl, n_s = 0.0, 0.0, 0
            t0 = time.time()
            for step, b in enumerate(packed, 1):
                sub = [r for _, r in b]
                toks, cu, aud_pos, h_aut, clip_lens, ro_pos, targets, h_teacher = pack_batch_with_lens(sub)
                opt.zero_grad()
                bos = model.forward_clips(h_aut.to(dev), clip_lens, clip_chunk=16)
                injs = [(q, aud_pos, bo.detach().cpu().numpy()) for q, bo in zip(sites, bos)]
                ckpt_id, h_np, fwd_ms, _ = client.grad_forward(toks, cu, ro_pos, injs, l0_zero_pos=aud_pos, keep_ckpt=True, output_kind="hidden")
                ce_v, kl_v, _, top_grad = chunked_hidden_ce_kl_and_grad(
                    h_np, targets, lm_head_w, dev, h_teacher_np=h_teacher,
                    ce_weight=1.0, kl_weight=args.kl_weight, hidden_weight=args.hidden_weight, chunk=64,
                )
                grads_np, bwd_ms = client.grad_backward(ckpt_id, len(toks), ro_pos, top_grad, [(q, aud_pos) for q in sites], release_ckpt=True, output_kind="hidden")
                torch.cuda.empty_cache()
                grad_tensors = [torch.from_numpy(g).to(dev) for g in grads_np]
                torch.autograd.backward(bos, grad_tensors)
                del bos, grad_tensors, injs, grads_np, h_np, top_grad
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                sched.step()
                ep_ce += ce_v
                ep_kl += kl_v
                n_s += 1
                if step == 1 or step % 10 == 0 or step == len(packed):
                    s_str = ",".join(f"{torch.exp(hd.log_s).mean().item():.3f}" for hd in model.heads)
                    print(f"[j2s ep {ep} step {step}/{len(packed)}] ce={ep_ce/n_s:.4f} kl={ep_kl/n_s:.4f} T={len(toks)} s_mean={s_str} ({time.time()-t0:.0f}s)", flush=True)
            ev, acc = eval_ce(client, eval_rows, model, sites, lm_head_w, 16384, dev)
            print(f"[eval ep={ep}] ce={ev:.4f} first_tok_acc={acc*100:.2f}%", flush=True)
            out_p = Path(args.out)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "sites": sites,
                    "donor": ck.get("donor", "Qwen2.5-Omni-3B-L4"),
                    "gate_mode": "original_4way_block_inject",
                    "objective": "jepa_then_gentle_klsft",
                    "bridge_type": "temporal_group",
                    "bridge_layers": int(ck.get("bridge_layers", 2)),
                    "bridge_dim": int(ck.get("bridge_dim", 512)),
                    "bridge_heads": int(ck.get("bridge_heads", 8)),
                    "model": model.state_dict(),
                    "eval_ce": ev,
                    "eval_first_tok_acc": acc,
                    "epoch": ep,
                },
                out_p,
            )
            print(f"[saved] {out_p} ({out_p.stat().st_size / (1024**2):.1f} MB)", flush=True)
    finally:
        client.close()


if __name__ == "__main__":
    main()
