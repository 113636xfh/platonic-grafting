"""Minimal Split-Stream cross-architecture SFT trainer (Qwen2.5-Omni-3B ear -> frozen Qwen3.5-2B / Qwen3.8-27B)."""

import argparse
import gc
import json
import math
import random
import time
import torch
import torch.nn.functional as F

from bridge import OrthogonalBridge, TokenDynOrthBridge, fit_procrustes_init
from graft_models import (
    DEPTH_PRESETS,
    DONOR_DEFAULT_ID,
    extract_donor_audio,
    extract_donor_text,
    load_frozen_donor,
    load_frozen_host,
    load_wav_16k,
    run_host_posterior,
    run_host_prefix,
)

DEFAULT_TEXT_ANCHORS = [
    f"<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n{a}"
    for q, a in [
        ("What is the capital of France?", "The capital of France is Paris."),
        ("What sound does a thunderstorm make?", "Low rolling thunder accompanied by heavy rain and wind."),
        ("Identify the instrument playing a slow legato melody.", "A solo cello accompanied softly by an acoustic piano."),
        ("用一句话解释什么是回声。", "回声是声波遇到障碍物后反射回来并被耳朵再次听到的物理现象。"),
        ("Transcribe cleanly: The quick brown fox jumps over the lazy dog.", "The quick brown fox jumps over the lazy dog."),
        ("Describe the emotion in a calm, steady breathing voice.", "The speaker sounds relaxed, composed, and unhurried."),
        ("What makes a violin sound different from a flute?", "Bowed strings produce bright harmonics while air columns yield pure overtones."),
        ("请判断下面音频中主要的环境声源。", "背景中可以听到持续的城市交通车流声与清脆的鸟鸣。"),
        ("Explain why preserving angles matters for residual streams.", "Orthogonal maps keep unit norms and relative dot products intact."),
        ("How do musical tempo and pitch affect perceived mood?", "Faster tempos and major intervals generally convey higher energy or brightness."),
        ("Convert thirty-six layers divided by three into exact depth.", "Twelve layers correspond to one-third depth in a thirty-six-layer transformer."),
        ("总结这段对话的主要意图和说话人语气。", "说话人以温和且确定的语气向听众确认最终的执行方案。"),
    ]
] * 4  # Repeat only if no --text_jsonl; supply --text_jsonl (>=150 docs) for full-rank Procrustes.


def read_jsonl(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_text_anchors(path: str = None):
    if not path:
        return DEFAULT_TEXT_ANCHORS
    rows = read_jsonl(path)
    out = []
    for r in rows:
        if "text" in r:
            out.append(r["text"])
        else:
            out.append(f"<|im_start|>user\n{r['prompt']}<|im_end|>\n<|im_start|>assistant\n{r['answer']}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", choices=["2b", "27b"], default="27b")
    ap.add_argument("--depth", choices=["1/6", "1/5", "1/4", "1/3"], default="1/3")
    ap.add_argument("--donor_id", default=DONOR_DEFAULT_ID)
    ap.add_argument("--host_id", default=None)
    ap.add_argument("--train_jsonl", required=True, help="JSONL with audio_path, question, answer")
    ap.add_argument("--eval_jsonl", required=True, help="JSONL with audio_path, question, answer")
    ap.add_argument("--text_jsonl", default=None, help="Optional JSONL of pure-text prompts for full-rank Procrustes")
    ap.add_argument("--dynrot", action="store_true", help="Enable rank-64 TokenDynOrthBridge gate")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--grad_accum", type=int, default=8)
    ap.add_argument("--max_sec", type=float, default=9.6)
    ap.add_argument("--max_seq", type=int, default=360)
    ap.add_argument("--out", required=True, help="Output bridge checkpoint .pt path")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    ol, ql = DEPTH_PRESETS[(args.host, args.depth)]
    print(f"Split-Stream Graft | donor={args.donor_id} O{ol:02d} -> host={args.host} Q{ql:02d} ({args.depth})")

    tr_rows = read_jsonl(args.train_jsonl)
    ev_rows = read_jsonl(args.eval_jsonl)
    text_anchors = load_text_anchors(args.text_jsonl)

    # Phase 1: Extract donor hidden states on CPU, then free donor VRAM before loading host.
    t0 = time.time()
    omni, omni_proc = load_frozen_donor(args.donor_id, dev)
    donor_texts = [extract_donor_text(omni, omni_proc, pt, ol, dev) for pt in text_anchors]

    def cache_audio(rows):
        out = []
        for r in rows:
            wav = load_wav_16k(r["audio_path"], max_sec=args.max_sec)
            ha = extract_donor_audio(omni, omni_proc, wav, ol, dev)
            if ha is not None:
                out.append({**r, "h_aud": ha, "Na": int(ha.shape[0])})
        return out

    tr_aud = cache_audio(tr_rows)
    ev_aud = cache_audio(ev_rows)
    print(f"Phase 1 done in {time.time()-t0:.1f}s: cached audio tr={len(tr_aud)}, ev={len(ev_aud)}")
    del omni, omni_proc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Phase 2: Load frozen host LLM, fit Procrustes pure-text initializer, cache Split-Stream text slices.
    model, proc, compute_dtype = load_frozen_host(args.host, args.host_id, dev)
    lm, qtok = model.model.language_model, proc.tokenizer
    d_in, d_out = tr_aud[0]["h_aud"].shape[-1], lm.config.hidden_size
    q_im_end = qtok.convert_tokens_to_ids("<|im_end|>")
    pre_ids = qtok("<|im_start|>user\n", add_special_tokens=False).input_ids

    X_tr_l, Y_tr_l, X_te_l, Y_te_l = [], [], [], []
    for idx, (pt, (o_off, h_o)) in enumerate(zip(text_anchors, donor_texts)):
        eq = qtok(pt, add_special_tokens=False, return_offsets_mapping=True)
        q_ids, q_off = eq["input_ids"], eq["offset_mapping"]
        if len(q_ids) > 280:
            continue
        q_map = {q_off[qi]: qi for qi in range(4, len(q_ids) - 1) if q_off[qi][1] > q_off[qi][0]}
        oi_idx, qi_idx = [], []
        for oi in range(4, len(o_off) - 1):
            qi = q_map.get(o_off[oi])
            if qi is not None:
                oi_idx.append(oi)
                qi_idx.append(qi)
        if len(oi_idx) < 8:
            continue
        hq = run_host_prefix(lm, q_ids, ql, dev).float().cpu()
        xm, ym = h_o[oi_idx], hq[qi_idx]
        if idx % 5 == 0:
            X_te_l.append(xm); Y_te_l.append(ym)
        else:
            X_tr_l.append(xm); Y_tr_l.append(ym)

    Q_pre, s_pre, mx_pre, my_pre, te_cos, te_r2 = fit_procrustes_init(
        torch.cat(X_tr_l, 0).to(dev), torch.cat(Y_tr_l, 0).to(dev),
        torch.cat(X_te_l, 0).to(dev) if X_te_l else None,
        torch.cat(Y_te_l, 0).to(dev) if Y_te_l else None,
    )
    print(f"Pure-text Procrustes init: s={s_pre:.4f}" + (f", held-out cos={te_cos*100:.2f}%, R2={te_r2*100:.2f}%" if te_cos is not None else ""))

    def cache_host(items):
        out = []
        for it in items:
            Na = it["Na"]
            ans_ids = qtok(it["answer"].strip(), add_special_tokens=False).input_ids + [q_im_end]
            suf_ids = qtok(f"\n{it['question']}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", add_special_tokens=False).input_ids
            if len(pre_ids) + Na + len(suf_ids) + len(ans_ids) > args.max_seq:
                continue
            h_txt = run_host_prefix(lm, pre_ids + suf_ids + ans_ids, ql, dev, len(pre_ids), Na).cpu()
            tgt = [-100] * (len(pre_ids) + Na + len(suf_ids) - 1) + ans_ids
            out.append({"h_aud": it["h_aud"], "h_pre": h_txt[: len(pre_ids)], "h_rest": h_txt[len(pre_ids) : -1], "tgt": torch.tensor(tgt)})
        return out

    tr_c, ev_c = cache_host(tr_aud), cache_host(ev_aud)
    print(f"Cached host splits: tr={len(tr_c)}, ev={len(ev_c)}")

    if args.dynrot:
        br = TokenDynOrthBridge(d_in, d_out, r=64, K=16, q_init=Q_pre, s_init=s_pre, mx_init=mx_pre, my_init=my_pre, device=dev)
    else:
        br = OrthogonalBridge(d_in, d_out, q_init=Q_pre, s_init=s_pre, mx_init=mx_pre, my_init=my_pre, device=dev)

    @torch.no_grad()
    def eval_ce():
        br.eval()
        tot_l, tot_ok, tot_n = 0.0, 0, 0
        for c in ev_c:
            ha_m = br(c["h_aud"].to(dev)).to(compute_dtype)
            h_mix = torch.cat([c["h_pre"].to(dev), ha_m, c["h_rest"].to(dev)], dim=0).unsqueeze(0)
            lg = run_host_posterior(model, lm, h_mix, ql, use_ckpt=False)[0].float()
            tg = c["tgt"].to(dev)
            m = tg != -100
            tot_l += F.cross_entropy(lg[m], tg[m], reduction="sum").item()
            tot_ok += int((lg[m].argmax(-1) == tg[m]).sum())
            tot_n += int(m.sum())
        return tot_l / max(1, tot_n), tot_ok / max(1, tot_n) * 100.0

    ce0, acc0 = eval_ce()
    print(f"[Zero-SFT] Eval CE={ce0:.4f}, Acc={acc0:.2f}%")

    # Phase 3: Train ONLY the geometric bridge.
    rng = random.Random(args.seed)
    opt = torch.optim.AdamW(br.parameters(), lr=args.lr, weight_decay=0.0)
    total_steps = max(1, (len(tr_c) * args.epochs) // args.grad_accum)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=args.lr * 0.1)
    use_ckpt = args.host == "27b"
    step = 0
    for ep in range(args.epochs):
        order = list(range(len(tr_c)))
        rng.shuffle(order)
        br.train()
        opt.zero_grad()
        acc_loss, acc_n = 0.0, 0
        for bi, idx in enumerate(order):
            c = tr_c[idx]
            ha_m = br(c["h_aud"].to(dev)).to(compute_dtype)
            h_mix = torch.cat([c["h_pre"].to(dev), ha_m, c["h_rest"].to(dev)], dim=0).unsqueeze(0)
            lg = run_host_posterior(model, lm, h_mix, ql, use_ckpt=use_ckpt)
            loss = F.cross_entropy(lg.view(-1, lg.shape[-1]).float(), c["tgt"].view(-1).to(dev), ignore_index=-100)
            (loss / args.grad_accum).backward()
            acc_loss += loss.item()
            acc_n += 1
            if acc_n == args.grad_accum or bi == len(order) - 1:
                torch.nn.utils.clip_grad_norm_(br.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad()
                step += 1
                if step % 10 == 0 or step == total_steps:
                    print(f"  [ep={ep+1} step={step}/{total_steps}] loss={acc_loss/acc_n:.4f}")
                acc_loss, acc_n = 0.0, 0
        ce, acc = eval_ce()
        print(f"[Epoch {ep+1}] Eval CE={ce:.4f}, Acc={acc:.2f}%")

    torch.save({
        "ol": ol, "ql": ql, "depth": args.depth, "host": args.host, "order": "A",
        "tag": "TokenDynRot" if args.dynrot else "StaticOrth",
        "state": {k: v.detach().cpu() for k, v in br.state_dict().items()},
    }, args.out)
    print(f"Saved bridge checkpoint -> {args.out}")


if __name__ == "__main__":
    main()
