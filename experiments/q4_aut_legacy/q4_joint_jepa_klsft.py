"""Simultaneous Joint JEPA (L36 4-stream full_hc) + Light KL-Anchored SFT trainer.

Uses a single Strata VJP forward+backward pass per step:
  - L36 full_hc JEPA on the causal prompt suffix (`suf_pos`, zero answer leakage)
    acts as the primary semantic & reasoning anchor (weight 1.0).
  - Light CE + KL on answer tokens (`ans_pos`, weight `sft_weight`, default 0.2)
    breaks text-only refusal and forces token-level ASR/QA fidelity.
  - Uses a simplified Conv-Only TemporalGroupOrthBridge (~3.3M params) to prevent
    memorizing dirty SFT token templates.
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
    chunked_hidden_ce_kl_and_grad,
    load_lm_head,
)
from temporal_group_bridge import TemporalGroupOrthBridge
from vjp_tuner import build_strata_args, build_token_batches, build_vjp_tune_config


def prepare_joint_examples(items: list[dict], tokenizer: Tokenizer, max_seq_len: int = 512):
    pre = tokenizer.encode("<|im_start|>user\n", add_special_tokens=False).ids
    stop = tokenizer.token_to_id("<|im_end|>")
    pad_tok = tokenizer.token_to_id("<|endoftext|>")
    if pad_tok is None:
        pad_tok = tokenizer.encode(" ", add_special_tokens=False).ids[0]

    rows = []
    for it in items:
        h = it["h_aut"]
        n_aud = int(h.shape[0])
        a_txt = str(it.get("a", "")).strip()
        q_txt = str(it.get("q", "")).strip()
        if n_aud == 0 or not a_txt:
            continue
        suf = tokenizer.encode(
            f"\n{q_txt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
            add_special_tokens=False,
        ).ids
        ans = tokenizer.encode(a_txt, add_special_tokens=False).ids
        if stop is not None:
            ans = ans + [stop]
        if not ans:
            continue
        toks = pre + [pad_tok] * n_aud + suf + ans
        txt_desc = tokenizer.encode(f"[音频内容：{a_txt}]", add_special_tokens=False).ids
        txt_toks = pre + txt_desc + suf + ans
        if len(toks) > max_seq_len or len(txt_toks) > max_seq_len:
            continue
        rows.append(
            {
                "toks": toks,
                "aud_start": len(pre),
                "n_aud": n_aud,
                "suf_start": len(pre) + n_aud,
                "suf_len": len(suf),
                "ans_start": len(pre) + n_aud + len(suf),
                "ans_len": len(ans),
                "h_aut": h,
                "txt_toks": txt_toks,
                "txt_suf_start": len(pre) + len(txt_desc),
                "txt_ans_start": len(pre) + len(txt_desc) + len(suf),
                "h_jepa_tgt": None,
                "h_sft_teacher": None,
            }
        )
    return rows


def cache_joint_targets(
    client: StrataVjpClient, rows: list[dict], jepa_layer: int, target_tokens: int = 32768, label: str = "train"
):
    t0 = time.time()
    batches = build_token_batches([(r["txt_toks"], r) for r in rows], target_tokens=target_tokens, shuffle=False)
    tot_tok = 0
    for b in batches:
        all_toks, cu, suf_pos, ans_pos = [], [0], [], []
        suf_counts, ans_counts = [], []
        offset = 0
        for _, r in b:
            t = r["txt_toks"]
            all_toks.extend(t)
            s0, slen = r["txt_suf_start"], r["suf_len"]
            suf_pos.extend(range(offset + s0, offset + s0 + slen))
            suf_counts.append(slen)
            a0, alen = r["txt_ans_start"], r["ans_len"]
            ans_pos.extend(range(offset + a0 - 1, offset + a0 - 1 + alen))
            ans_counts.append(alen)
            offset += len(t)
            cu.append(offset)
        _, h_l39, _, ftaps = client.grad_forward(
            np.array(all_toks, dtype=np.int32),
            np.array(cu, dtype=np.int32),
            np.array(ans_pos, dtype=np.int32),
            [],
            forward_taps=[(jepa_layer, np.array(suf_pos, dtype=np.int32), True)],
            keep_ckpt=False,
            max_layer=-1,
            output_kind="hidden",
        )
        h_l36 = ftaps[0]
        sc, ac = 0, 0
        for (_, r), sl, al in zip(b, suf_counts, ans_counts):
            r["h_jepa_tgt"] = torch.from_numpy(h_l36[sc : sc + sl]).half()
            r["h_sft_teacher"] = torch.from_numpy(h_l39[ac : ac + al]).half()
            sc += sl
            ac += al
        tot_tok += len(all_toks)
    dt = max(1e-3, time.time() - t0)
    print(f"[joint-target:{label}:L{jepa_layer}+L39] cached {len(rows)} rows ({tot_tok} tok in {dt:.1f}s, {tot_tok/dt:.0f} tok/s)", flush=True)


def pack_joint_batch(batch_rows):
    all_toks, cu, aud_pos, aud_feats, clip_lens = [], [0], [], [], []
    suf_pos, ans_pos, targets, jepa_hs, teacher_hs = [], [], [], [], []
    offset = 0
    for r in batch_rows:
        toks = r["toks"]
        all_toks.extend(toks)
        aud_pos.extend(range(offset + r["aud_start"], offset + r["aud_start"] + r["n_aud"]))
        aud_feats.append(r["h_aut"].float())
        clip_lens.append(int(r["n_aud"]))
        suf_pos.extend(range(offset + r["suf_start"], offset + r["suf_start"] + r["suf_len"]))
        for p in range(r["ans_start"] - 1, len(toks) - 1):
            ans_pos.append(offset + p)
            targets.append(toks[p + 1])
        jepa_hs.append(r["h_jepa_tgt"].float())
        teacher_hs.append(r["h_sft_teacher"].float())
        offset += len(toks)
        cu.append(offset)
    return (
        np.array(all_toks, dtype=np.int32),
        np.array(cu, dtype=np.int32),
        np.array(aud_pos, dtype=np.int32),
        torch.cat(aud_feats, dim=0),
        clip_lens,
        np.array(suf_pos, dtype=np.int32),
        np.array(ans_pos, dtype=np.int32),
        np.array(targets, dtype=np.int64),
        torch.cat(jepa_hs, dim=0).numpy(),
        torch.cat(teacher_hs, dim=0).numpy(),
    )


def eval_joint(client, eval_rows, model, sites, jepa_layer, lm_head_w, target_tokens, dev):
    packed = build_token_batches([(r["toks"], r) for r in eval_rows], target_tokens=target_tokens, shuffle=False)
    tot_cos, tot_last_cos, tot_n, tot_clips = 0.0, 0.0, 0, 0
    tot_ce, tot_tok, first_ok, first_n = 0.0, 0, 0, 0
    with torch.no_grad():
        for b in packed:
            sub = [r for _, r in b]
            toks, cu, aud_pos, h_aut, clip_lens, suf_pos, ans_pos, targets, h_jepa_tgt, _ = pack_joint_batch(sub)
            bos = model.forward_clips(h_aut.to(dev), clip_lens, clip_chunk=16)
            all_injs = [(q, aud_pos, bo.detach().cpu().numpy()) for q, bo in zip(sites, bos)]
            _, h_l39, _, ftaps = client.grad_forward(
                toks, cu, ans_pos, [], l0_zero_pos=aud_pos,
                forward_taps=[(jepa_layer, suf_pos, True)],
                hc_replace_injections=[all_injs[0]], hc_add_injections=all_injs[1:],
                keep_ckpt=False, max_layer=-1, output_kind="hidden",
            )
            hs = torch.from_numpy(ftaps[0]).view(-1, 4, 2048)
            hts = torch.from_numpy(h_jepa_tgt).view(-1, 4, 2048)
            cos_v = F.cosine_similarity(hs, hts, dim=-1).mean(dim=-1)
            tot_cos += cos_v.sum().item()
            tot_n += len(cos_v)
            cur = 0
            for r in sub:
                cur += r["suf_len"]
                tot_last_cos += cos_v[cur - 1].item()
                tot_clips += 1

            preds_list = []
            for s in range(0, len(targets), 128):
                e = min(len(targets), s + 128)
                h = torch.from_numpy(h_l39[s:e]).to(dev, dtype=torch.float16)
                y = torch.from_numpy(targets[s:e]).to(dev)
                logits = F.linear(h, lm_head_w).float()
                tot_ce += F.cross_entropy(logits, y, reduction="sum").item()
                preds_list.append(logits.argmax(dim=-1).cpu())
            preds = torch.cat(preds_list, dim=0)
            tot_tok += len(targets)
            cur = 0
            for r in sub:
                if r["ans_len"] > 0:
                    first_ok += int(preds[cur].item() == targets[cur])
                    first_n += 1
                    cur += r["ans_len"]
    return tot_cos / max(1, tot_n), tot_last_cos / max(1, tot_clips), tot_ce / max(1, tot_tok), first_ok / max(1, first_n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_pt", required=True)
    ap.add_argument("--eval_pt", required=True)
    ap.add_argument("--tokenizer", default="/mnt/ssd2/models/Qwen4-35B-A3B-NVFP4/tokenizer-compat")
    ap.add_argument("--lm_head_st", default=DEFAULT_LM_HEAD_ST)
    ap.add_argument("--strata_exe", default="/home/xfh/strata/Strata-vjp-merged/build-q4lite/strata")
    ap.add_argument("--gpus", default="0,1,2")
    ap.add_argument("--profile", default="32k")
    ap.add_argument("--sites", default="6,8,10,13")
    ap.add_argument("--jepa_layer", type=int, default=36)
    ap.add_argument("--bridge_layers", type=int, default=1)
    ap.add_argument("--bridge_dim", type=int, default=256)
    ap.add_argument("--bridge_heads", type=int, default=8)
    ap.add_argument("--n_groups", type=int, default=16)
    ap.add_argument("--conv_only", action="store_true")
    ap.add_argument("--pure_orth", action="store_true")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--last_tok_weight", type=float, default=2.0)
    ap.add_argument("--sft_weight", type=float, default=0.2)
    ap.add_argument("--kl_weight", type=float, default=0.35)
    ap.add_argument("--hidden_weight", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    sites = tuple(int(x) for x in args.sites.split(","))
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpus
    dev = "cuda:1" if torch.cuda.device_count() >= 2 else "cuda:0"

    tune = build_vjp_tune_config(args.gpus, n_layers=40, min_tap_layer=min(sites), profile=args.profile)
    print(tune.summary(), flush=True)
    tok = Tokenizer.from_file(str(Path(args.tokenizer) / "tokenizer.json"))
    train_rows = prepare_joint_examples(torch.load(args.train_pt, map_location="cpu", weights_only=False), tok)
    eval_rows = prepare_joint_examples(torch.load(args.eval_pt, map_location="cpu", weights_only=False), tok)
    print(f"[data] joint train={len(train_rows)} eval={len(eval_rows)} sites={sites} jepa_L={args.jepa_layer}", flush=True)

    aut_sample = torch.cat([r["h_aut"].float() for r in train_rows[:256]], dim=0)
    mx_init = aut_sample.mean(dim=0)
    aut_norm = (aut_sample - mx_init).norm(dim=-1).mean().item()
    lm_head_w = load_lm_head(args.lm_head_st, dev)

    strata_args, env = build_strata_args(tune)
    shm_dir = tempfile.mkdtemp(prefix="q4_joint_", dir="/dev/shm")
    client = StrataVjpClient(args.strata_exe, strata_args, env, shm_dir)
    try:
        cal_toks = np.array(train_rows[0]["txt_toks"], dtype=np.int32)
        cal_cu = np.array([0, len(cal_toks)], dtype=np.int32)
        txt_pos = np.arange(min(64, len(cal_toks)), dtype=np.int32)
        _, _, _, ftaps = client.grad_forward(
            cal_toks, cal_cu, np.array([0], dtype=np.int32), [], forward_taps=[(q, txt_pos) for q in sites],
            keep_ckpt=False, output_kind="hidden"
        )
        s_inits = []
        for idx_s, (q, ft) in enumerate(zip(sites, ftaps)):
            h_norm = float(np.linalg.norm(ft, axis=-1).mean())
            mult = 1.0 if idx_s == 0 else 0.35
            s0 = max(0.01, (h_norm / max(aut_norm, 1e-4)) * mult)
            s_inits.append(s0)
            print(f"[calib] Q{q}: host_text_norm={h_norm:.2f} aut_norm={aut_norm:.2f} -> s_init={s0:.4f}", flush=True)

        model = TemporalGroupOrthBridge(
            n_sites=len(sites), d=2048, d_mid=args.bridge_dim, n_layers=args.bridge_layers,
            n_heads=args.bridge_heads, n_groups=args.n_groups, s_inits=s_inits, mx_init=mx_init,
            trainable_hc_gate=True, conv_only=args.conv_only, pure_orth=args.pure_orth, device=dev,
        )
        q_params = [p for n, p in model.named_parameters() if n.split(".")[-1] not in ("log_s", "mix_logits")]
        s_params = [p for n, p in model.named_parameters() if n.split(".")[-1] in ("log_s", "mix_logits")]
        params = q_params + s_params
        print(
            f"[model] Simplified GroupOrth G={args.n_groups} pure_orth={args.pure_orth} conv_only={args.conv_only} "
            f"params={sum(p.numel() for p in params)/1e6:.2f}M on {dev}",
            flush=True,
        )

        cache_joint_targets(client, train_rows, args.jepa_layer, target_tokens=tune.target_tokens, label="train")
        cache_joint_targets(client, eval_rows, args.jepa_layer, target_tokens=min(16384, tune.target_tokens), label="eval")

        c0, lc0, ce0, acc0 = eval_joint(client, eval_rows, model, sites, args.jepa_layer, lm_head_w, 16384, dev)
        print(f"[eval init] all_cos={c0:.4f} last_cos={lc0:.4f} ce={ce0:.4f} acc={acc0*100:.2f}%", flush=True)

        packed0 = build_token_batches([(r["toks"], r) for r in train_rows], target_tokens=tune.target_tokens, max_samples=tune.max_batch_samples, shuffle=True, seed=args.seed)
        opt = torch.optim.AdamW([{"params": q_params, "lr": args.lr}, {"params": s_params, "lr": args.lr * 3.0}], weight_decay=0.0)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs * len(packed0)), eta_min=args.lr * 0.1)

        for ep in range(1, args.epochs + 1):
            packed = build_token_batches([(r["toks"], r) for r in train_rows], target_tokens=tune.target_tokens, max_samples=tune.max_batch_samples, shuffle=True, seed=args.seed + ep)
            ep_jepa, ep_ce, ep_kl, n_s = 0.0, 0.0, 0.0, 0
            t0 = time.time()
            for step, b in enumerate(packed, 1):
                sub = [r for _, r in b]
                toks, cu, aud_pos, h_aut, clip_lens, suf_pos, ans_pos, targets, h_jepa_tgt, h_teacher = pack_joint_batch(sub)
                opt.zero_grad()
                with torch.no_grad():
                    bos_ng = model.forward_clips(h_aut.to(dev), clip_lens, clip_chunk=16)
                    all_injs = [(q, aud_pos, bo.detach().cpu().numpy()) for q, bo in zip(sites, bos_ng)]
                    del bos_ng
                ckpt_id, h_l39, fwd_ms, ftaps = client.grad_forward(
                    toks, cu, ans_pos, [], l0_zero_pos=aud_pos,
                    forward_taps=[(args.jepa_layer, suf_pos, True)],
                    hc_replace_injections=[all_injs[0]], hc_add_injections=all_injs[1:],
                    keep_ckpt=True, max_layer=-1, output_kind="hidden",
                )
                # 1. JEPA L36 full_hc loss on CPU (0 VRAM)
                w = torch.ones(len(suf_pos), dtype=torch.float32)
                cur = 0
                for r in sub:
                    sl = r["suf_len"]
                    w[cur + max(0, sl - 4) : cur + sl] = float(args.last_tok_weight)
                    cur += sl
                w = w / w.mean()
                h_t = torch.from_numpy(ftaps[0]).requires_grad_(True)
                ht_t = torch.from_numpy(h_jepa_tgt)
                hs, hts = h_t.view(-1, 4, 2048), ht_t.view(-1, 4, 2048)
                cos_v = F.cosine_similarity(hs, hts, dim=-1).mean(dim=-1)
                l1_v = F.smooth_l1_loss(hs, hts, reduction="none").mean(dim=(-1, -2))
                loss_j = (w * ((1.0 - cos_v) + 0.25 * l1_v)).mean()
                loss_j.backward()
                j_val, grad_jepa = loss_j.item(), h_t.grad.detach().numpy()
                del w, h_t, ht_t, hs, hts, cos_v, l1_v, loss_j

                # 2. Light KL-anchored SFT loss on L39 answer tokens
                ce_v, kl_v, _, top_grad_sft = chunked_hidden_ce_kl_and_grad(
                    h_l39, targets, lm_head_w, dev, h_teacher_np=h_teacher,
                    ce_weight=1.0, kl_weight=args.kl_weight, hidden_weight=args.hidden_weight, chunk=64,
                )

                # 3. Single combined VJP backward pass
                grads_np, bwd_ms = client.grad_backward(
                    ckpt_id, len(toks), ans_pos, top_grad_sft * float(args.sft_weight),
                    [(q, aud_pos) for q in sites],
                    grad_injections=[(args.jepa_layer, suf_pos, grad_jepa, True)],
                    full_hc_taps=True, release_ckpt=True, output_kind="hidden",
                )
                tok_off = 0
                for c0 in range(0, len(clip_lens), 32):
                    sub_clens = clip_lens[c0 : c0 + 32]
                    n_ct = sum(sub_clens)
                    bos_c = model.forward_clips(h_aut[tok_off : tok_off + n_ct].to(dev), sub_clens, clip_chunk=16)
                    gt_c = [torch.from_numpy(g[tok_off : tok_off + n_ct]).to(dev) for g in grads_np]
                    torch.autograd.backward(bos_c, gt_c)
                    del bos_c, gt_c
                    tok_off += n_ct
                del all_injs, grads_np, h_l39, top_grad_sft, grad_jepa

                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                sched.step()
                ep_jepa += j_val
                ep_ce += ce_v
                ep_kl += kl_v
                n_s += 1
                if step == 1 or step % 10 == 0 or step == len(packed):
                    s_str = ",".join(f"{torch.exp(hd.log_s).mean().item():.3f}" for hd in model.heads)
                    print(f"[joint ep {ep} step {step}/{len(packed)}] jepa={ep_jepa/n_s:.4f} ce={ep_ce/n_s:.4f} kl={ep_kl/n_s:.4f} T={len(toks)} s_mean={s_str} ({time.time()-t0:.0f}s)", flush=True)

            c_ev, lc_ev, ce_ev, acc_ev = eval_joint(client, eval_rows, model, sites, args.jepa_layer, lm_head_w, 16384, dev)
            print(f"[eval ep={ep}] all_cos={c_ev:.4f} last_cos={lc_ev:.4f} ce={ce_ev:.4f} acc={acc_ev*100:.2f}%", flush=True)
            out_p = Path(args.out)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "sites": sites,
                    "donor": "Qwen2.5-Omni-3B-L8",
                    "gate_mode": "q6_replace_trainable_4way_gate",
                    "q6_replace_trainable_gate": True,
                    "n_groups": args.n_groups,
                    "conv_only": bool(args.conv_only),
                    "pure_orth": bool(args.pure_orth),
                    "objective": "joint_jepa_and_light_klsft",
                    "jepa_layer": args.jepa_layer,
                    "sft_weight": args.sft_weight,
                    "bridge_type": "temporal_group",
                    "bridge_layers": args.bridge_layers,
                    "bridge_dim": args.bridge_dim,
                    "bridge_heads": args.bridge_heads,
                    "model": model.state_dict(),
                    "eval_all_cos": c_ev,
                    "eval_last_tok_cos": lc_ev,
                    "eval_ce": ce_ev,
                    "eval_first_tok_acc": acc_ev,
                    "epoch": ep,
                },
                out_p,
            )
            print(f"[saved] {out_p} ({out_p.stat().st_size / (1024**2):.1f} MB)", flush=True)
    finally:
        client.close()


if __name__ == "__main__":
    main()
