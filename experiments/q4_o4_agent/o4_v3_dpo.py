"""Stage 2: On-Policy Length-Normalized DPO + NLL Anchor for O4 Audio-Agent (v3-dpo).

Trains the 0.51M-param O4 bridge + 18 soft tokens on ~500 real on-policy preference
pairs (chosen vs rejected from v3-sft) through frozen Qwen4-35B via Strata VJP.

Exact analytical DPO gradient using chunked_hidden_ce_kl_and_grad:
  Let pi_ce_w = mean NLL(chosen), pi_ce_l = mean NLL(rejected),
      ref_ce_w, ref_ce_l = frozen v3-sft reference mean NLLs.
  margin = beta * ((ref_ce_w - pi_ce_w) - (ref_ce_l - pi_ce_l))
  L = softplus(-margin) + alpha * pi_ce_w
  dL / d(pi_ce_w) =  beta * sigmoid(-margin) + alpha
  dL / d(pi_ce_l) = -beta * sigmoid(-margin)

Auto-exports o4_agent_v3_dpo.npz and o4_agent_bundle_v3_dpo.npz.
"""

from __future__ import annotations

import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "/home/xfh/pg_text_dec15")
sys.path.insert(0, "/home/xfh/o4_agent_pilot")

from o4_agent_inc_sft import start_3k
from o4_agent_train_eval import (
    BASE_BRIDGE_PATH,
    O4AgentBridge,
    PILOT_DIR,
    SOFT_LEFT_IDS,
    SOFT_RIGHT_IDS,
    make_agent_prefix,
    make_analysis_prefix,
    make_user_suffix,
)
from o4_v3_sft import export_bundle
from q4_audio_direct import DEFAULT_LM_HEAD_ST, enc, load_lm_head, pad, tensor
from q4_audio_soft import END
from q4_aut_vjp_train import chunked_hidden_ce_kl_and_grad

V3_DIR = PILOT_DIR / "v3_data"


def load_dpo_pairs() -> list[dict]:
    pairs_raw = json.load(open(V3_DIR / "v3_dpo_500_pairs.json", encoding="utf-8"))
    dpo_feats = torch.load(V3_DIR / "o4_v3_dpo_features.pt", map_location="cpu", weights_only=False)
    an_pre_off = make_analysis_prefix(effort="off")
    an_pre_low = make_analysis_prefix(effort="low")

    pairs = []
    for p in pairs_raw:
        pid = p["id"]
        if pid not in dpo_feats:
            continue
        h = dpo_feats[pid]
        if len(h) > 700:
            h = h[:700]
        thinking = bool(p.get("thinking", True))
        effort = p.get("effort", "low" if thinking else "off")
        if p.get("tools"):
            pre = make_agent_prefix(p["sys_prompt"], p["tools"], effort=effort)
        else:
            pre = an_pre_low if thinking else an_pre_off
        up = p.get("user_prompt", "")
        suf = make_user_suffix(("\n" + up) if up else "", thinking_on=thinking)
        w_ids = enc(p["chosen"]) + [END]
        l_ids = enc(p["rejected"]) + [END]
        base_len = len(pre) + len(SOFT_LEFT_IDS) + len(h) + len(SOFT_RIGHT_IDS) + len(suf)
        if base_len + len(w_ids) > 1500 or base_len + len(l_ids) > 1500:
            continue
        if len(w_ids) < 2 or len(l_ids) < 2:
            continue
        pairs.append(dict(id=pid, source=p.get("source", "dpo"), pre=pre, suf=suf, w_ids=w_ids, l_ids=l_ids, h=h))
    print(f"[v3-dpo] loaded {len(pairs)} valid preference pairs", flush=True)
    return pairs


def pack_single_pair(pair: dict, model: O4AgentBridge):
    """Pack [chosen_seq, rejected_seq] into one 2-sequence Strata VJP batch."""
    z = model(pair["h"], use_delta=True)
    n_z = len(z)
    toks, cu, pos, vals = [], [0], [], []

    # Sequence 0: chosen
    sp0 = len(toks) + len(pair["pre"])
    pos.extend(range(sp0, sp0 + n_z))
    vals.append(z)
    toks.extend(pair["pre"] + [pad] * n_z + pair["suf"])
    read_w = list(range(len(toks) - 1, len(toks) + len(pair["w_ids"]) - 1))
    toks.extend(pair["w_ids"])
    cu.append(len(toks))

    # Sequence 1: rejected
    sp1 = len(toks) + len(pair["pre"])
    pos.extend(range(sp1, sp1 + n_z))
    vals.append(z)
    toks.extend(pair["pre"] + [pad] * n_z + pair["suf"])
    read_l = list(range(len(toks) - 1, len(toks) + len(pair["l_ids"]) - 1))
    toks.extend(pair["l_ids"])
    cu.append(len(toks))

    assert len(toks) <= 3072, f"dpo pair overflow {len(toks)}"
    return (
        np.array(toks),
        np.array(cu),
        np.array(pos),
        torch.cat(vals, dim=0),
        np.array(read_w),
        np.array(pair["w_ids"]),
        np.array(read_l),
        np.array(pair["l_ids"]),
    )


def main():
    os.chdir("/home/xfh/pg_text_dec15")
    torch.manual_seed(20261219)
    pairs = load_dpo_pairs()
    assert len(pairs) >= 50, f"too few DPO pairs: {len(pairs)}"

    bp = np.load(BASE_BRIDGE_PATH)
    ck = np.load(PILOT_DIR / "o4_agent_v3_sft.npz")
    model = O4AgentBridge(
        torch.as_tensor(ck["soft"], dtype=torch.float32, device="cuda"),
        torch.as_tensor(bp["W"], dtype=torch.float32),
        torch.as_tensor(bp["bias"], dtype=torch.float32),
        rank=ck["a"].shape[1],
    )
    with torch.no_grad():
        model.a.copy_(torch.as_tensor(ck["a"], device="cuda"))
        model.b.copy_(torch.as_tensor(ck["b"], device="cuda"))
        model.dw_conv.weight.copy_(torch.as_tensor(ck["dw_w"], device="cuda"))
        model.dw_conv.bias.copy_(torch.as_tensor(ck["dw_b"], device="cuda"))
        model.dw_gate.copy_(torch.as_tensor(ck["dw_gate"], device="cuda"))

    head = load_lm_head(DEFAULT_LM_HEAD_ST, "cuda")
    cl = start_3k()
    try:
        # 1. Precompute frozen reference mean NLLs (ref_ce_w, ref_ce_l) with v3-sft
        print(f"[v3-dpo] precomputing reference log-probs for {len(pairs)} pairs...", flush=True)
        t0 = time.monotonic()
        ref_ces = {}
        with torch.no_grad():
            for idx, pair in enumerate(pairs, 1):
                toks, cu, p, z, read_w, w_ids, read_l, l_ids = pack_single_pair(pair, model)
                read_all = np.concatenate([read_w, read_l])
                _, h, _, _ = cl.grad_forward(
                    toks,
                    cu,
                    read_all,
                    [],
                    l0_zero_pos=p,
                    hc_replace_injections=[(2, p, z.detach().cpu().numpy())],
                    keep_ckpt=False,
                )
                nw = len(read_w)
                ce_w, _, _, _ = chunked_hidden_ce_kl_and_grad(h[:nw], w_ids, head, "cuda")
                ce_l, _, _, _ = chunked_hidden_ce_kl_and_grad(h[nw:], l_ids, head, "cuda")
                ref_ces[pair["id"]] = (float(ce_w), float(ce_l))
                if idx % 100 == 0 or idx == len(pairs):
                    print(f"  [ref] {idx}/{len(pairs)} ({time.monotonic()-t0:.1f}s)", flush=True)

        # 2. DPO training (2 epochs over 500 pairs, grad_accum=4 -> 250 opt steps)
        beta = 2.0      # length-normalized beta (equivalent to standard beta~0.1 over ~20 tok)
        alpha = 0.15    # chosen NLL anchor to preserve fluency & prevent drift
        grad_accum = 4
        epochs = 2
        rng = random.Random(20261219)
        schedule = []
        for ep in range(epochs):
            shuf = list(pairs)
            rng.shuffle(shuf)
            schedule.extend(shuf)
        total_pairs = len(schedule)

        opt = torch.optim.AdamW(
            [
                {"params": [model.soft], "lr": 1.2e-4, "base_lr": 1.2e-4},
                {"params": [model.a, model.b, model.dw_conv.weight, model.dw_conv.bias, model.dw_gate], "lr": 3.0e-5, "base_lr": 3.0e-5},
            ],
            weight_decay=0.0,
        )
        opt.zero_grad(set_to_none=True)
        t0 = time.monotonic()
        loss_ema, margin_ema, acc_ema = None, None, None

        for step, pair in enumerate(schedule, 1):
            prog = (step - 1) / max(1, total_pairs - 1)
            scale = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
            for pg in opt.param_groups:
                pg["lr"] = pg["base_lr"] * scale

            toks, cu, p, z, read_w, w_ids, read_l, l_ids = pack_single_pair(pair, model)
            read_all = np.concatenate([read_w, read_l])
            ckpt, h, _, _ = cl.grad_forward(
                toks,
                cu,
                read_all,
                [],
                l0_zero_pos=p,
                hc_replace_injections=[(2, p, z.detach().cpu().numpy())],
                keep_ckpt=True,
            )
            nw = len(read_w)
            ce_w, _, _, top_w = chunked_hidden_ce_kl_and_grad(h[:nw], w_ids, head, "cuda")
            ce_l, _, _, top_l = chunked_hidden_ce_kl_and_grad(h[nw:], l_ids, head, "cuda")

            ref_w, ref_l = ref_ces[pair["id"]]
            margin = beta * ((ref_w - ce_w) - (ref_l - ce_l))
            # Numerically stable softplus(-margin) and sigmoid(-margin)
            if margin >= 0:
                dpo_loss = math.log1p(math.exp(-margin))
                sig_neg = 1.0 / (1.0 + math.exp(margin))
            else:
                dpo_loss = -margin + math.log1p(math.exp(margin))
                sig_neg = 1.0 / (1.0 + math.exp(margin))
            tot_loss = dpo_loss + alpha * ce_w

            # Analytical chain rule weights (divided by grad_accum)
            w_scale = (beta * sig_neg + alpha) / grad_accum
            l_scale = (-beta * sig_neg) / grad_accum
            top_all = np.concatenate([top_w * w_scale, top_l * l_scale], axis=0)

            grads, _ = cl.grad_backward(ckpt, len(toks), read_all, top_all, [(2, p)], full_hc_taps=True)
            z.backward(tensor(grads[0]))

            if step % grad_accum == 0 or step == total_pairs:
                g = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                opt.step()
                opt.zero_grad(set_to_none=True)
            else:
                g = 0.0

            win = 1.0 if margin > 0 else 0.0
            loss_ema = tot_loss if loss_ema is None else 0.95 * loss_ema + 0.05 * tot_loss
            margin_ema = margin if margin_ema is None else 0.95 * margin_ema + 0.05 * margin
            acc_ema = win if acc_ema is None else 0.95 * acc_ema + 0.05 * win

            if step % 40 == 0 or step in (1, total_pairs // 2, total_pairs):
                el = time.monotonic() - t0
                eta = el / step * (total_pairs - step)
                print(
                    f"[v3-dpo {step:4d}/{total_pairs}] loss={tot_loss:.4f} ema={loss_ema:.4f} "
                    f"margin={margin_ema:+.3f} pref_acc={100*acc_ema:.1f}% ce_w={ce_w:.3f} "
                    f"t={el/60:.1f}m eta={eta/60:.1f}m",
                    flush=True,
                )

        dpo_ckpt = PILOT_DIR / "o4_agent_v3_dpo.npz"
        model.save_ckpt(dpo_ckpt)
        print(f"[ckpt] saved {dpo_ckpt}", flush=True)
        export_bundle(bp, model, ck, PILOT_DIR / "o4_agent_bundle_v3_dpo.npz")
    finally:
        cl.close()


if __name__ == "__main__":
    main()
