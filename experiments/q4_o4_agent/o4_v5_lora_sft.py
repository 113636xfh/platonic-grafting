"""v5 Warm-Start Sound/Music + Fresh Anti-Forgetting LoRA (r=64) SFT (4,000 Brand-New Items).

Warm-starts directly from o4_agent_bundle_v4_lora64.npz (loading ALL 29 trained LoRA r=64
layers + full W_base bridge + Conv1d + 18 Soft Tokens!) and gently adapts on 4,000
100%-fresh balanced items (2,000 real FSD50K Sound/Music + 2,000 brand-new anti-forgetting)
with conservative low LRs:
  - 29-layer LoRA r=64: lr = 2.5e-5, weight_decay = 0.01
  - Full Bridge + Conv1d + 18 Soft Tokens: lr = 1.5e-5

Auto-exports o4_agent_bundle_v5_mid.npz and o4_agent_bundle_v5_sound_music.npz.
"""

from __future__ import annotations

import json
import math
import os
import random
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "/home/xfh/pg_text_dec15")
sys.path.insert(0, "/home/xfh/o4_agent_pilot")

from q4_text_engine import build_strata_args, build_vjp_tune_config, StrataVjpClient


def start_3k_v5():
    c = build_vjp_tune_config(
        "1,2", profile="8k", resident_cpu_experts="off", pipe_chunk_override=256
    )
    c.prefill_chunk = 128
    c.max_context = 3072
    c.kv_resident = 512
    c.ple_row_cache = 65536
    c.vram_reserve_mib = c.vram_reserve_later_mib = 4800
    a, e = build_strata_args(c)
    e.update(STRATA_VJP_CKPT_INT8="0", STRATA_VJP_PIPELINE="0")
    e["STRATA_VJP_FFN_CHUNK"] = "2048"
    return StrataVjpClient("./replay", a, e, tempfile.mkdtemp(dir="/dev/shm"))
from o4_agent_train_eval import (
    PILOT_DIR,
    SOFT_LEFT_IDS,
    SOFT_RIGHT_IDS,
    make_agent_prefix,
    make_analysis_prefix,
    make_user_suffix,
)
from o4_v4_lora_sft import O4LoRAFullBridge, pack_v4_batches, validate_sft_target
from q4_audio_direct import DEFAULT_LM_HEAD_ST, enc, load_lm_head, pad, tensor
from q4_audio_soft import END
from q4_aut_vjp_train import chunked_hidden_ce_kl_and_grad

V5_DIR = PILOT_DIR / "v5_data"


def load_v5_items():
    raw_items = json.load(open(V5_DIR / "v5_all_items.json", encoding="utf-8"))
    tower_cache = torch.load(V5_DIR / "o4_v5_tower_preproj.pt", map_location="cpu", weights_only=False)
    an_pre_off = make_analysis_prefix(effort="off")
    an_pre_low = make_analysis_prefix(effort="low")
    tool_pre_cache = {}
    items = []
    skipped_bad = {}
    for it in raw_items:
        wp = it.get("wav_path", "")
        if wp not in tower_cache:
            continue
        h_pre = tower_cache[wp]
        if len(h_pre) > 650:
            h_pre = h_pre[:650]
        thinking = bool(it.get("thinking", False))
        err = validate_sft_target(it.get("target", ""), thinking)
        if err:
            skipped_bad[err] = skipped_bad.get(err, 0) + 1
            continue
        effort = it.get("effort", "low" if thinking else "off")
        if it.get("tools"):
            k = (it["sys_prompt"], json.dumps(it["tools"], sort_keys=True), effort)
            if k not in tool_pre_cache:
                tool_pre_cache[k] = make_agent_prefix(it["sys_prompt"], it["tools"], effort=effort)
            pre = tool_pre_cache[k]
        else:
            pre = an_pre_low if thinking else an_pre_off
        up = it.get("user_prompt", "")
        suf = make_user_suffix(("\n" + up) if up else "", thinking_on=thinking)
        tgt_ids = enc(it["target"]) + [END]
        tot = len(pre) + len(SOFT_LEFT_IDS) + len(h_pre) + len(SOFT_RIGHT_IDS) + len(suf) + len(tgt_ids)
        if tot > 2920:
            continue
        items.append(dict(id=it["id"], bucket=it["bucket"], pre=pre, suf=suf, tgt_ids=tgt_ids, h_pre=h_pre, tot_len=tot))
    print(f"[v5 train] ready items={len(items)} (from {len(raw_items)} raw, skipped_bad={skipped_bad})", flush=True)
    return items


def main():
    os.chdir("/home/xfh/pg_text_dec15")
    torch.manual_seed(20261228)
    items = load_v5_items()
    batches = pack_v4_batches(items, max_toks=2920, seed=20261228)
    total_steps = len(batches)
    print(f"[v5-sft] items={len(items)} total_steps={total_steps} (warm-start from v4-lora64)", flush=True)

    b4_path = PILOT_DIR / "o4_agent_bundle_v4_lora64.npz"
    model = O4LoRAFullBridge(b4_path, r=64, alpha=64.0, dropout=0.05)
    # Warm-start ALL 29 LoRA A/B weights from v4-lora64!
    b4 = np.load(b4_path)
    loaded_lora = 0
    with torch.no_grad():
        for name, mod in model.lora_modules.items():
            key = name.replace(".", "_")
            ak, bk = f"lora_{key}_A", f"lora_{key}_B"
            if ak in b4 and bk in b4:
                mod.lora_A.copy_(torch.as_tensor(b4[ak], dtype=torch.float32, device=mod.lora_A.device))
                mod.lora_B.copy_(torch.as_tensor(b4[bk], dtype=torch.float32, device=mod.lora_B.device))
                loaded_lora += 1
    print(f"[v5-sft] warm-started {loaded_lora}/29 LoRA r=64 layers from v4-lora64!", flush=True)

    head = load_lm_head(DEFAULT_LM_HEAD_ST, "cuda")
    cl = start_3k_v5()
    try:
        lora_params = [p for m in model.lora_modules.values() for p in (m.lora_A, m.lora_B)]
        bridge_params = [model.W_full, model.b_full, model.dw_conv.weight, model.dw_conv.bias, model.dw_gate, model.soft]
        opt = torch.optim.AdamW(
            [
                {"params": lora_params, "lr": 2.5e-5, "base_lr": 2.5e-5, "weight_decay": 0.01},
                {"params": bridge_params, "lr": 1.5e-5, "base_lr": 1.5e-5, "weight_decay": 0.0},
            ]
        )

        warmup = max(15, int(0.05 * total_steps))
        t0 = time.monotonic()
        loss_ema = None
        model.train()

        for step, batch in enumerate(batches, 1):
            if step <= warmup:
                scale = step / float(warmup)
            else:
                prog = (step - warmup) / max(1, total_steps - warmup)
                scale = 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * prog))
            for pg in opt.param_groups:
                pg["lr"] = pg["base_lr"] * scale

            opt.zero_grad(set_to_none=True)
            toks, cu, pos, vals, read, targets = [], [0], [], [], [], []
            for it in batch:
                z = model.forward_audio(it["h_pre"])
                sp = len(toks) + len(it["pre"])
                pos.extend(range(sp, sp + len(z)))
                vals.append(z)
                toks.extend(it["pre"] + [pad] * len(z) + it["suf"])
                read.extend(range(len(toks) - 1, len(toks) + len(it["tgt_ids"]) - 1))
                targets.extend(it["tgt_ids"])
                toks.extend(it["tgt_ids"])
                cu.append(len(toks))

            z_cat = torch.cat(vals, dim=0)
            p_arr = np.array(pos)
            ckpt, h, _, _ = cl.grad_forward(
                np.array(toks), np.array(cu), np.array(read), [],
                l0_zero_pos=p_arr,
                hc_replace_injections=[(2, p_arr, z_cat.detach().cpu().numpy())],
                keep_ckpt=True,
            )
            ce, _, _, top = chunked_hidden_ce_kl_and_grad(h, np.array(targets), head, "cuda")
            grads, _ = cl.grad_backward(ckpt, len(toks), np.array(read), top, [(2, p_arr)], full_hc_taps=True)
            z_cat.backward(tensor(grads[0]))
            g = torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], 1.0, error_if_nonfinite=True
            )
            opt.step()

            loss_ema = ce if loss_ema is None else 0.95 * loss_ema + 0.05 * ce
            if step % 25 == 0 or step in (1, total_steps // 2, total_steps):
                el = time.monotonic() - t0
                eta = el / step * (total_steps - step)
                print(
                    f"[v5-sft step {step:4d}/{total_steps}] bs={len(batch)} toks={len(toks):4d} "
                    f"loss={ce:.4f} ema={loss_ema:.4f} gn={float(g):.2f} lr_lora={opt.param_groups[0]['lr']:.2e} "
                    f"t={el/60:.1f}m eta={eta/60:.1f}m",
                    flush=True,
                )
            if step == total_steps // 2:
                model.export_bundle(PILOT_DIR / "o4_agent_bundle_v5_mid.npz")

        model.export_bundle(PILOT_DIR / "o4_agent_bundle_v5_sound_music.npz")
    finally:
        cl.close()


if __name__ == "__main__":
    main()
