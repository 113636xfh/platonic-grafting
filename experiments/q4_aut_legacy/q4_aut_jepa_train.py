"""Controlled Pure-JEPA ablation for Qwen3-Omni AuT -> Qwen4 [Q6, Q8, Q10, Q13].

Strict 1-variable ablation vs SFT:
  - Bridge architecture is 100% UNCHANGED: 4x `OrthogonalBridge(2048, 2048)` + 3 `mix_logits`
    writing through Qwen4's frozen original 4-way `block_inject` gate (`16.79M` params).
  - Context Encoder: frozen AuT + trainable bridges (injected at Q6, Q8, Q10, Q13; L0 zeroed).
  - Predictor: frozen Qwen4 layers Q6 -> L39 (`output_kind=hidden`).
  - Target Encoder: frozen Qwen4 layers L0 -> L39 reading `[音频内容：{desc}] + Question + Prefix`
    (stop-grad, ZERO collapse, ZERO answer tokens `{a}` in assistant turn!).
  - Readout positions: ALL tokens of `Question + Assistant Prefix` (`suf`), which causally attend
    back to the audio frames and represent Qwen4's pre-answer mental state.
  - Loss: Pure latent JEPA `(1 - cos(h_aud, h_text)) + 0.25 * smooth_l1(h_aud, h_text)`.
    Zero CE, zero `lm_head`, zero template memorization!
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

from bridge import OrthogonalBridge
from q4_aut_vjp_train import (
    StrataVjpClient,
    forward_bridges,
    hidden_self_distill_loss_and_grad,
)
from temporal_group_bridge import TemporalGroupOrthBridge
from vjp_tuner import build_strata_args, build_token_batches, build_vjp_tune_config


DIVERSE_JEPA_PROMPTS = [
    "Listen carefully to the audio and describe what you hear.",
    "What is being spoken or heard in this audio clip? Explain clearly.",
    "Analyze the audio content, speaker intent, and acoustic details.",
    "Based on the audio, identify the key facts, sounds, or spoken words.",
    "Summarize the meaning and acoustic scene of this audio clip.",
    "What can be inferred from the audio above? Think carefully.",
    "Identify the main topic, emotion, and details present in this audio.",
    "请仔细听这段音频并准确总结其中的核心内容与细节。",
]


def prepare_jepa_examples(
    items: list[dict], tokenizer: Tokenizer, max_seq_len: int = 512, diverse_prompts: bool = False, seed: int = 42
):
    pre = tokenizer.encode("<|im_start|>user\n", add_special_tokens=False).ids
    pad_tok = tokenizer.token_to_id("<|endoftext|>")
    if pad_tok is None:
        pad_tok = tokenizer.encode(" ", add_special_tokens=False).ids[0]
    rng = random.Random(seed)
    rows = []
    for it in items:
        h = it["h_aut"]
        n_aud = int(h.shape[0])
        a_txt = str(it.get("a", "")).strip()
        q_txt = str(it.get("q", "")).strip()
        if n_aud == 0 or not a_txt:
            continue
        q_use = rng.choice(DIVERSE_JEPA_PROMPTS) if (diverse_prompts and rng.random() < 0.65) else q_txt
        # Prompt-only suffix (ZERO answer tokens!)
        suf = tokenizer.encode(
            f"\n{q_use}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
            add_special_tokens=False,
        ).ids
        toks = pre + [pad_tok] * n_aud + suf
        if diverse_prompts and rng.random() < 0.65:
            txt_desc = tokenizer.encode(f"[Audio content: {a_txt}]", add_special_tokens=False).ids
        else:
            txt_desc = tokenizer.encode(f"[音频内容：{a_txt}]", add_special_tokens=False).ids
        txt_toks = pre + txt_desc + suf
        if len(toks) > max_seq_len or len(txt_toks) > max_seq_len:
            continue
        rows.append(
            {
                "toks": toks,
                "aud_start": len(pre),
                "n_aud": n_aud,
                "suf_start": len(pre) + n_aud,
                "suf_len": len(suf),
                "h_aut": h,
                "txt_toks": txt_toks,
                "txt_suf_start": len(pre) + len(txt_desc),
                "h_target": None,
            }
        )
    return rows


def forward_jepa_readout(
    client: StrataVjpClient,
    toks: np.ndarray,
    cu: np.ndarray,
    ro_pos: np.ndarray,
    injs: list,
    l0_zero_pos: np.ndarray | None,
    keep_ckpt: bool,
    jepa_layer: int,
    readout_mode: str = "hc_gate",
    q6_replace_hc: bool = False,
):
    if q6_replace_hc and injs:
        gate_injs = []
        hcr_injs = [injs[0]]
        hca_injs = injs[1:]
    else:
        gate_injs = injs
        hcr_injs = None
        hca_injs = None
    if jepa_layer >= 0 and readout_mode in ("mean_tap", "full_hc"):
        full_hc = (readout_mode == "full_hc")
        ckpt_id, _, fwd_ms, ftaps = client.grad_forward(
            toks,
            cu,
            np.array([0], dtype=np.int32),
            gate_injs,
            l0_zero_pos=l0_zero_pos,
            forward_taps=[(jepa_layer, ro_pos, full_hc)],
            hc_replace_injections=hcr_injs,
            hc_add_injections=hca_injs,
            keep_ckpt=keep_ckpt,
            max_layer=jepa_layer,
            output_kind="hidden",
        )
        return ckpt_id, ftaps[0], fwd_ms
    ckpt_id, h_out, fwd_ms, _ = client.grad_forward(
        toks,
        cu,
        ro_pos,
        gate_injs,
        l0_zero_pos=l0_zero_pos,
        hc_replace_injections=hcr_injs,
        hc_add_injections=hca_injs,
        keep_ckpt=keep_ckpt,
        max_layer=jepa_layer,
        output_kind="hidden",
    )
    return ckpt_id, h_out, fwd_ms


def cache_jepa_targets(
    client: StrataVjpClient,
    rows: list[dict],
    target_tokens: int = 32768,
    label: str = "train",
    jepa_layer: int = -1,
    readout_mode: str = "hc_gate",
):
    """Target Encoder: run frozen Qwen4 on text-view prompts and cache `suf` hidden states."""
    t0 = time.time()
    batches = build_token_batches([(r["txt_toks"], r) for r in rows], target_tokens=target_tokens, shuffle=False)
    tot_tok = 0
    for b in batches:
        all_toks, cu, ro_pos, counts = [], [0], [], []
        offset = 0
        for _, r in b:
            t = r["txt_toks"]
            all_toks.extend(t)
            s0 = r["txt_suf_start"]
            slen = r["suf_len"]
            ro_pos.extend(range(offset + s0, offset + s0 + slen))
            counts.append(slen)
            offset += len(t)
            cu.append(offset)
        _, h_out, _ = forward_jepa_readout(
            client,
            np.array(all_toks, dtype=np.int32),
            np.array(cu, dtype=np.int32),
            np.array(ro_pos, dtype=np.int32),
            [],
            l0_zero_pos=None,
            keep_ckpt=False,
            jepa_layer=jepa_layer,
            readout_mode=readout_mode,
        )
        cur = 0
        for (_, r), c in zip(b, counts):
            r["h_target"] = torch.from_numpy(h_out[cur : cur + c]).half()
            cur += c
        tot_tok += len(all_toks)
    dt = max(1e-3, time.time() - t0)
    ly_tag = f"L{jepa_layer}:{readout_mode}" if jepa_layer >= 0 else "L39(final)"
    print(f"[jepa-target:{label}:{ly_tag}] cached {len(rows)} prompts ({tot_tok} tok in {dt:.1f}s, {tot_tok/dt:.0f} tok/s)", flush=True)


def pack_jepa_batch(batch_rows):
    all_toks, cu, aud_pos, aud_feats, clip_lens, ro_pos, target_hs = [], [0], [], [], [], [], []
    offset = 0
    for r in batch_rows:
        toks = r["toks"]
        all_toks.extend(toks)
        aud_pos.extend(range(offset + r["aud_start"], offset + r["aud_start"] + r["n_aud"]))
        aud_feats.append(r["h_aut"].float())
        clip_lens.append(int(r["n_aud"]))
        ro_pos.extend(range(offset + r["suf_start"], offset + r["suf_start"] + r["suf_len"]))
        target_hs.append(r["h_target"].float())
        offset += len(toks)
        cu.append(offset)
    return (
        np.array(all_toks, dtype=np.int32),
        np.array(cu, dtype=np.int32),
        np.array(aud_pos, dtype=np.int32),
        torch.cat(aud_feats, dim=0),
        clip_lens,
        np.array(ro_pos, dtype=np.int32),
        torch.cat(target_hs, dim=0).numpy(),
    )


def eval_jepa(
    client: StrataVjpClient,
    eval_rows: list[dict],
    bridge_fn,
    sites,
    target_tokens: int,
    dev: str,
    jepa_layer: int = -1,
    readout_mode: str = "hc_gate",
    q6_replace_hc: bool = False,
):
    packed = build_token_batches([(r["toks"], r) for r in eval_rows], target_tokens=target_tokens, shuffle=False)
    tot_loss, tot_cos, tot_last_cos, tot_n, tot_clips = 0.0, 0.0, 0.0, 0, 0
    with torch.no_grad():
        for b in packed:
            sub = [r for _, r in b]
            toks, cu, aud_pos, h_aut, clip_lens, ro_pos, h_tgt = pack_jepa_batch(sub)
            bos = bridge_fn(h_aut.to(dev), clip_lens)
            injs = [(q, aud_pos, bo.detach().cpu().numpy()) for q, bo in zip(sites, bos)]
            _, h_np, _ = forward_jepa_readout(
                client,
                toks,
                cu,
                ro_pos,
                injs,
                l0_zero_pos=None if 0 in sites else aud_pos,
                keep_ckpt=False,
                jepa_layer=jepa_layer,
                readout_mode=readout_mode,
                q6_replace_hc=q6_replace_hc,
            )
            h = torch.from_numpy(h_np).to(dev)
            ht = torch.from_numpy(h_tgt).to(dev)
            if h.shape[-1] == 8192:
                h_s = h.view(-1, 4, 2048)
                ht_s = ht.view(-1, 4, 2048)
                cos_vec = F.cosine_similarity(h_s, ht_s, dim=-1).mean(dim=-1)
                l1 = F.smooth_l1_loss(h_s, ht_s, reduction="mean").item()
            else:
                cos_vec = F.cosine_similarity(h, ht, dim=-1)
                l1 = F.smooth_l1_loss(h, ht, reduction="mean").item()
            tot_cos += cos_vec.sum().item()
            tot_loss += ((1.0 - cos_vec).mean().item() + 0.25 * l1) * len(cos_vec)
            tot_n += len(cos_vec)
            cur = 0
            for r in sub:
                cur += r["suf_len"]
                tot_last_cos += cos_vec[cur - 1].item()
                tot_clips += 1
    return tot_loss / max(1, tot_n), tot_cos / max(1, tot_n), tot_last_cos / max(1, tot_clips)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_pt", required=True)
    ap.add_argument("--eval_pt", required=True)
    ap.add_argument("--tokenizer", default="/mnt/ssd2/models/Qwen4-35B-A3B-NVFP4/tokenizer-compat")
    ap.add_argument("--strata_exe", default="/home/xfh/strata/Strata-vjp-merged/build-q4lite/strata")
    ap.add_argument("--gpus", default="0,1,2")
    ap.add_argument("--profile", default="32k", choices=["8k", "16k", "32k", "64k"])
    ap.add_argument("--sites", default="6,8,10,13")
    ap.add_argument("--bridge_type", default="orth", choices=["orth", "temporal_group"])
    ap.add_argument("--bridge_layers", type=int, default=2)
    ap.add_argument("--bridge_dim", type=int, default=512)
    ap.add_argument("--bridge_heads", type=int, default=8)
    ap.add_argument("--n_groups", type=int, default=8)
    ap.add_argument("--pure_orth", action="store_true", help="Use 1-Linear + GroupOrth (no conv/attn/FFN)")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--resume", default="", help="Optional checkpoint (e.g. Procrustes 0-shot) to initialize from")
    ap.add_argument("--anchor_reg", type=float, default=0.0, help="L2 anchor weight toward resumed/Procrustes weights")
    ap.add_argument("--last_tok_weight", type=float, default=1.0, help="Extra weight on final 4 synthesis tokens per clip")
    ap.add_argument("--jepa_layer", type=int, default=-1, help="Host layer for JEPA alignment (-1=final L39, e.g. 31=-8, 35=-4)")
    ap.add_argument("--jepa_readout_mode", default="hc_gate", choices=["hc_gate", "mean_tap", "full_hc"], help="4-stream collapse/full mode for intermediate jepa_layer")
    ap.add_argument("--q6_replace_trainable_gate", action="store_true", help="Q6 direct 4-stream replace + Q8/10/13 add using trainable 4-way write gate")
    ap.add_argument("--diverse_prompts", action="store_true", help="Randomize JEPA suffix prompts & bilingual audio wrappers")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="/mnt/ssd2/platonic_aut/q4_aut_jepa_11k.pt")
    args = ap.parse_args()

    sites = tuple(int(x) for x in args.sites.split(","))
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    tune = build_vjp_tune_config(args.gpus, n_layers=40, min_tap_layer=min(sites), profile=args.profile)
    print(tune.summary(), flush=True)

    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpus
    dev = "cuda:1" if torch.cuda.device_count() >= 2 else "cuda:0"
    print(f"[torch] bridges on {dev} (unchanged 4x OrthogonalBridge + original 4-way gate)", flush=True)

    tok = Tokenizer.from_file(str(Path(args.tokenizer) / "tokenizer.json"))
    train_rows = prepare_jepa_examples(
        torch.load(args.train_pt, map_location="cpu", weights_only=False),
        tok,
        diverse_prompts=args.diverse_prompts,
        seed=args.seed,
    )
    eval_rows = prepare_jepa_examples(torch.load(args.eval_pt, map_location="cpu", weights_only=False), tok)
    print(f"[data] jepa train={len(train_rows)} eval={len(eval_rows)} sites={sites}", flush=True)

    aut_sample = torch.cat([r["h_aut"].float() for r in train_rows[:256]], dim=0)
    mx_init = aut_sample.mean(dim=0)
    aut_norm = (aut_sample - mx_init).norm(dim=-1).mean().item()

    strata_args, env = build_strata_args(tune)
    shm_dir = tempfile.mkdtemp(prefix="q4_aut_jepa_", dir="/dev/shm")
    client = StrataVjpClient(args.strata_exe, strata_args, env, shm_dir)
    try:
        # Calibrate s_init to host text residual norm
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
            mult = (1.0 if idx_s == 0 else 0.35) if args.q6_replace_trainable_gate else 0.5
            s0 = max(0.01, (h_norm / max(aut_norm, 1e-4)) * mult)
            s_inits.append(s0)
            print(f"[calib] Q{q}: host_text_norm={h_norm:.2f} aut_norm={aut_norm:.2f} -> s_init={s0:.4f}", flush=True)

        if args.bridge_type == "temporal_group":
            model = TemporalGroupOrthBridge(
                n_sites=len(sites), d=2048, d_mid=args.bridge_dim, n_layers=args.bridge_layers,
                n_heads=args.bridge_heads, n_groups=args.n_groups, s_inits=s_inits, mx_init=mx_init,
                trainable_hc_gate=args.q6_replace_trainable_gate, pure_orth=args.pure_orth, device=dev,
            )
            clip_chunk = 16
            bridge_fn = lambda h, clens: model.forward_clips(h, clens, clip_chunk=clip_chunk)
            q_params = [p for n, p in model.named_parameters() if n.split(".")[-1] not in ("log_s", "mix_logits")]
            s_params = [p for n, p in model.named_parameters() if n.split(".")[-1] in ("log_s", "mix_logits")]
            params = q_params + s_params
            print(
                f"[model] TemporalGroupOrthBridge L={args.bridge_layers} d={args.bridge_dim} H={args.bridge_heads} "
                f"params={sum(p.numel() for p in params)/1e6:.2f}M on {dev}",
                flush=True,
            )
        else:
            bridges = torch.nn.ModuleList([
                OrthogonalBridge(2048, 2048, s_init=s0, mx_init=mx_init, device=dev) for s0 in s_inits
            ])
            mix_logits = torch.nn.Parameter(torch.zeros(len(sites) - 1, device=dev)) if len(sites) > 1 else None
            model = None
            bridge_fn = lambda h, clens: forward_bridges(bridges, mix_logits, h)
            q_params = [p for n, p in bridges.named_parameters() if n.split(".")[-1] != "log_s"]
            s_params = [p for n, p in bridges.named_parameters() if n.split(".")[-1] == "log_s"]
            if mix_logits is not None:
                s_params.append(mix_logits)
            params = q_params + s_params

        if args.resume:
            ck = torch.load(args.resume, map_location=dev, weights_only=False)
            if model is not None and "model" in ck:
                model.load_state_dict(ck["model"])
            elif model is None and "bridges" in ck:
                bridges.load_state_dict(ck["bridges"])
                if mix_logits is not None and ck.get("mix_logits") is not None:
                    with torch.no_grad():
                        mix_logits.copy_(ck["mix_logits"].to(dev))
            print(f"[resume] loaded weights from {args.resume}", flush=True)

        anchor_refs = [p.detach().to("cpu", dtype=torch.float16) for p in q_params] if (args.anchor_reg > 0.0) else None
        if anchor_refs is not None:
            print(f"[anchor] Procrustes L2 anchor_reg={args.anchor_reg:g} on {len(anchor_refs)} tensors (cpu fp16)", flush=True)

        cache_jepa_targets(
            client, train_rows, target_tokens=tune.target_tokens, label="train",
            jepa_layer=args.jepa_layer, readout_mode=args.jepa_readout_mode,
        )
        cache_jepa_targets(
            client, eval_rows, target_tokens=min(16384, tune.target_tokens), label="eval",
            jepa_layer=args.jepa_layer, readout_mode=args.jepa_readout_mode,
        )

        def make_batches(seed_i: int):
            packed = build_token_batches(
                [(r["toks"], r) for r in train_rows],
                target_tokens=tune.target_tokens,
                max_samples=tune.max_batch_samples,
                shuffle=True,
                seed=seed_i,
            )
            return [[r for _, r in b] for b in packed]

        est_steps = len(make_batches(args.seed))
        opt = torch.optim.AdamW(
            [{"params": q_params, "lr": args.lr}, {"params": s_params, "lr": args.lr * 3.0}],
            weight_decay=0.0,
        )
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs * est_steps), eta_min=args.lr * 0.1)

        ev_l0, ev_c0, ev_lc0 = eval_jepa(
            client, eval_rows, bridge_fn, sites, min(16384, tune.target_tokens), dev,
            jepa_layer=args.jepa_layer, readout_mode=args.jepa_readout_mode,
            q6_replace_hc=args.q6_replace_trainable_gate,
        )
        print(f"[eval init] jepa_loss={ev_l0:.4f} all_cos={ev_c0:.4f} last_tok_cos={ev_lc0:.4f}", flush=True)
        best_loss = ev_l0

        for ep in range(1, args.epochs + 1):
            batches = make_batches(args.seed + ep)
            ep_loss, ep_cos, ep_steps = 0.0, 0.0, 0
            t0 = time.time()
            for step, sub in enumerate(batches, 1):
                t_s0 = time.time()
                toks, cu, aud_pos, h_aut, clip_lens, ro_pos, h_tgt = pack_jepa_batch(sub)
                opt.zero_grad()
                with torch.no_grad():
                    bos_ng = bridge_fn(h_aut.to(dev), clip_lens)
                    injs = [(q, aud_pos, bo.detach().cpu().numpy()) for q, bo in zip(sites, bos_ng)]
                    del bos_ng
                ckpt_id, h_np, fwd_ms = forward_jepa_readout(
                    client, toks, cu, ro_pos, injs, l0_zero_pos=None if 0 in sites else aud_pos, keep_ckpt=True,
                    jepa_layer=args.jepa_layer, readout_mode=args.jepa_readout_mode,
                    q6_replace_hc=args.q6_replace_trainable_gate,
                )
                if args.last_tok_weight != 1.0 or h_np.shape[-1] == 8192:
                    loss_dev = "cpu" if h_np.shape[-1] == 8192 else dev
                    w = torch.ones(len(h_np), device=loss_dev, dtype=torch.float32)
                    if args.last_tok_weight != 1.0:
                        cur = 0
                        for r in sub:
                            sl = r["suf_len"]
                            w[cur + max(0, sl - 4) : cur + sl] = float(args.last_tok_weight)
                            cur += sl
                        w = w / w.mean()
                    h_t = torch.from_numpy(h_np).to(loss_dev).requires_grad_(True)
                    ht_t = torch.from_numpy(h_tgt).to(loss_dev)
                    if h_t.shape[-1] == 8192:
                        hs = h_t.view(-1, 4, 2048)
                        hts = ht_t.view(-1, 4, 2048)
                        cos_v = F.cosine_similarity(hs, hts, dim=-1).mean(dim=-1)
                        l1_v = F.smooth_l1_loss(hs, hts, reduction="none").mean(dim=(-1, -2))
                    else:
                        cos_v = F.cosine_similarity(h_t, ht_t, dim=-1)
                        l1_v = F.smooth_l1_loss(h_t, ht_t, reduction="none").mean(dim=-1)
                    loss_t = (w * ((1.0 - cos_v) + 0.25 * l1_v)).mean()
                    loss_t.backward()
                    loss_val, cos_val, top_grad = loss_t.item(), cos_v.mean().item(), h_t.grad.detach().cpu().numpy()
                    del w, h_t, ht_t, cos_v, l1_v, loss_t
                else:
                    loss_val, cos_val, top_grad = hidden_self_distill_loss_and_grad(h_np, h_tgt, dev=dev)
                taps = [(q, aud_pos) for q in sites]
                if args.jepa_layer >= 0 and args.jepa_readout_mode in ("mean_tap", "full_hc"):
                    full_hc = (args.jepa_readout_mode == "full_hc")
                    gin_data = top_grad if full_hc else (top_grad * 0.25)
                    grads_np, bwd_ms = client.grad_backward(
                        ckpt_id,
                        len(toks),
                        np.array([0], dtype=np.int32),
                        np.zeros((1, 2048), dtype=np.float32),
                        taps,
                        grad_injections=[(args.jepa_layer, ro_pos, gin_data, full_hc)],
                        full_hc_taps=args.q6_replace_trainable_gate,
                        release_ckpt=True,
                        output_kind="hidden",
                    )
                else:
                    grads_np, bwd_ms = client.grad_backward(
                        ckpt_id, len(toks), ro_pos, top_grad, taps,
                        full_hc_taps=args.q6_replace_trainable_gate,
                        release_ckpt=True, output_kind="hidden",
                    )
                # Micro-chunked bridge backward (bit-identical, <0.6 GiB VRAM on 32K batches)
                tok_off = 0
                for c0 in range(0, len(clip_lens), 32):
                    sub_clens = clip_lens[c0 : c0 + 32]
                    n_ct = sum(sub_clens)
                    bos_c = bridge_fn(h_aut[tok_off : tok_off + n_ct].to(dev), sub_clens)
                    gt_c = [torch.from_numpy(g[tok_off : tok_off + n_ct]).to(dev) for g in grads_np]
                    torch.autograd.backward(bos_c, gt_c)
                    del bos_c, gt_c
                    tok_off += n_ct
                del injs, grads_np, h_np, top_grad
                if anchor_refs is not None:
                    with torch.no_grad():
                        for p, p0_cpu in zip(q_params, anchor_refs):
                            if p.grad is not None:
                                p.grad.add_(p - p0_cpu.to(dev, dtype=p.dtype), alpha=args.anchor_reg)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                sched.step()
                ep_loss += loss_val
                ep_cos += cos_val
                ep_steps += 1
                step_s = max(1e-3, time.time() - t_s0)
                if step == 1 or step % 5 == 0 or step == len(batches):
                    eng_tps = len(toks) / max(1e-3, (fwd_ms + bwd_ms) / 1000.0)
                    bwd_tps = len(toks) / max(1e-3, bwd_ms / 1000.0)
                    wall_tps = len(toks) / step_s
                    if model is not None:
                        s_str = " s_mean=" + ",".join(f"{torch.exp(hd.log_s).mean().item():.2f}" for hd in model.heads)
                        mix_str = " mix=" + ",".join(f"{x:.3f}" for x in model.mix_logits.detach().sigmoid().tolist())
                    else:
                        s_str = " s=" + ",".join(f"{torch.exp(b.log_s).item():.2f}" for b in bridges)
                        mix_str = " mix=" + ",".join(f"{x:.3f}" for x in mix_logits.detach().sigmoid().tolist())
                    print(
                        f"[jepa ep {ep} step {step}/{len(batches)}] loss={ep_loss/ep_steps:.4f} cos={ep_cos/ep_steps:.4f} "
                        f"B={len(sub)} T={len(toks)} fwd={fwd_ms:.0f}ms bwd={bwd_ms:.0f}ms "
                        f"(bwd={bwd_tps:.0f} eng={eng_tps:.0f} wall={wall_tps:.0f} tok/s){s_str}{mix_str} ({time.time()-t0:.0f}s)",
                        flush=True,
                    )

            ev_l, ev_c, ev_lc = eval_jepa(
                client, eval_rows, bridge_fn, sites, min(16384, tune.target_tokens), dev,
                jepa_layer=args.jepa_layer, readout_mode=args.jepa_readout_mode,
                q6_replace_hc=args.q6_replace_trainable_gate,
            )
            print(f"[eval ep={ep}] jepa_loss={ev_l:.4f} all_cos={ev_c:.4f} last_tok_cos={ev_lc:.4f}", flush=True)
            if ev_l < best_loss or ep == args.epochs:
                best_loss = min(best_loss, ev_l)
                out_p = Path(args.out)
                out_p.parent.mkdir(parents=True, exist_ok=True)
                payload = {
                    "sites": sites,
                    "donor": "Qwen3-Omni-AuT-last",
                    "gate_mode": "q6_replace_trainable_4way_gate" if args.q6_replace_trainable_gate else "original_4way_block_inject",
                    "q6_replace_trainable_gate": bool(args.q6_replace_trainable_gate),
                    "objective": "pure_jepa_prompt_only",
                    "jepa_layer": args.jepa_layer,
                    "bridge_type": args.bridge_type,
                    "bridge_layers": args.bridge_layers,
                    "bridge_dim": args.bridge_dim,
                    "bridge_heads": args.bridge_heads,
                    "n_groups": args.n_groups,
                    "pure_orth": bool(args.pure_orth),
                    "eval_jepa_loss": ev_l,
                    "eval_all_cos": ev_c,
                    "eval_last_tok_cos": ev_lc,
                    "epoch": ep,
                }
                if model is not None:
                    payload["model"] = model.state_dict()
                else:
                    payload["bridges"] = bridges.state_dict()
                    payload["mix_logits"] = None if mix_logits is None else mix_logits.detach().cpu()
                torch.save(payload, out_p)
                print(f"[saved] {out_p} ({out_p.stat().st_size / (1024**2):.1f} MB)", flush=True)
    finally:
        client.close()


if __name__ == "__main__":
    main()
