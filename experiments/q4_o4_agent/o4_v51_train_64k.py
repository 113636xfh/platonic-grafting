"""v5.1 Stage B — True 64K Real Multi-Turn Voice-Agent Long-Context SFT (Strata VJP profile='64k').

Warm-starts from v5.1 Stage A bundle (o4_agent_bundle_v51_stageA.npz) and trains on:
  - 10 authentic 55K-58K token multi-turn Codex Agent trajectories (60 real degraded voice commands
    injected simultaneously across deep RoPE positions pos = 1K .. 57K via hc_replace_injections!)
  - Interleaved 2:1 with short clean v5.1 anchor batches (safety, disambig, slot-binding, MusicBench,
    FSD50K Sound, L2 ASR) to prevent any short-context drift.
  - Loss is computed ONLY on assistant responses/tool-calls following spoken user commands
    (all 50K+ of system prompt & tool outputs are masked out of `read`, keeping PyTorch VRAM tiny).

Auto-exports o4_agent_bundle_v51_64k.npz.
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
from q4_text_engine import build_strata_args, build_vjp_tune_config, StrataVjpClient

V51_DIR = PILOT_DIR / "v51_data"
MAX_CTX_64K = 62000  # headroom inside 65536
MAX_LOSS_TOKS_PER_LONG = 2400


def start_64k_v51():
    c = build_vjp_tune_config(
        "1,2", profile="64k", resident_cpu_experts="off"
    )
    c.max_context = 65536
    c.vram_reserve_mib = c.vram_reserve_later_mib = 4800
    a, e = build_strata_args(c)
    e["STRATA_VJP_CKPT_INT8"] = "1"
    e["STRATA_VJP_FFN_CHUNK"] = "2048"
    print(c.summary(), flush=True)
    return StrataVjpClient("./replay", a, e, tempfile.mkdtemp(dir="/dev/shm"))


def build_long_codex_sequences(tower_cache: dict) -> list[dict]:
    """Convert the 10 real 55K-58K Codex trajectories into tokenized multi-audio-span sequences."""
    raw = json.loads((V51_DIR / "v51_long_codex_trajs_with_wavs.json").read_text(encoding="utf-8"))
    sys_hdr = enc(
        "<|im_start|>system\nYou are an autonomous coding, research, and operations Agent working in a long multi-turn session. "
        "Follow the user's spoken and text instructions accurately across the entire conversation history.<|im_end|>\n"
    )
    user_open = enc("<|im_start|>user\n")
    asst_open = enc("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    im_end_nl = [END] + enc("\n")

    seqs = []
    for tr in raw:
        toks = list(sys_hdr)
        audio_spans = []  # (start_pos, h_pre)
        read_pos = []
        targets = []
        after_voice = False

        for ev in tr["events"]:
            role = ev["role"]
            if role == "user":
                wp = ev.get("wav_path", "")
                if ev.get("is_voice") and wp in tower_cache:
                    h_pre = tower_cache[wp]
                    if len(h_pre) > 650:
                        h_pre = h_pre[:650]
                    L = len(SOFT_LEFT_IDS) + len(h_pre) + len(SOFT_RIGHT_IDS)
                    if len(toks) + len(user_open) + L + len(im_end_nl) + 256 > MAX_CTX_64K:
                        break
                    toks.extend(user_open)
                    st = len(toks)
                    toks.extend(pad(L))
                    audio_spans.append((st, h_pre))
                    toks.extend(im_end_nl)
                    after_voice = True
                else:
                    chunk = user_open + enc(ev.get("text", "")[:4000]) + im_end_nl
                    if len(toks) + len(chunk) + 256 > MAX_CTX_64K:
                        break
                    toks.extend(chunk)
                    after_voice = False
            elif role == "assistant":
                body = enc(ev.get("text", "")[:2400]) + [END]
                if len(toks) + len(asst_open) + len(body) + 16 > MAX_CTX_64K:
                    break
                toks.extend(asst_open)
                if after_voice and len(read_pos) < MAX_LOSS_TOKS_PER_LONG:
                    a0 = len(toks)
                    rem = MAX_LOSS_TOKS_PER_LONG - len(read_pos)
                    take = min(len(body), rem)
                    read_pos.extend(range(a0 - 1, a0 - 1 + take))
                    targets.extend(body[:take])
                toks.extend(body)
                toks.extend(enc("\n"))
                after_voice = False
            elif role == "tool_call":
                tc_txt = f"<tool_call>\n<function={ev.get('name', 'tool')}>\n<parameter=input>\n{ev.get('arguments', '')[:1200]}\n</parameter>\n</function>\n</tool_call>"
                body = enc(tc_txt) + [END]
                if len(toks) + len(asst_open) + len(body) + 16 > MAX_CTX_64K:
                    break
                toks.extend(asst_open)
                if after_voice and len(read_pos) < MAX_LOSS_TOKS_PER_LONG:
                    a0 = len(toks)
                    rem = MAX_LOSS_TOKS_PER_LONG - len(read_pos)
                    take = min(len(body), rem)
                    read_pos.extend(range(a0 - 1, a0 - 1 + take))
                    targets.extend(body[:take])
                toks.extend(body)
                toks.extend(enc("\n"))
                after_voice = False
            elif role == "tool_output":
                chunk = user_open + enc("<tool_response>\n" + ev.get("text", "")[:3000] + "\n</tool_response>") + im_end_nl
                if len(toks) + len(chunk) + 256 > MAX_CTX_64K:
                    break
                toks.extend(chunk)

        if audio_spans and read_pos:
            seqs.append(dict(
                id=tr["id"],
                toks=toks,
                audio_spans=audio_spans,
                read=read_pos,
                targets=targets,
            ))
            print(
                f"  [64k seq] {tr['id']}: total_toks={len(toks):,} audio_spans={len(audio_spans)} "
                f"span_pos={[s for s, _ in audio_spans]} loss_toks={len(read_pos)}",
                flush=True,
            )
    return seqs


def load_short_anchors(tower_cache: dict, max_n: int = 800) -> list[list[dict]]:
    raw_items = json.loads((V51_DIR / "v51_all_items.json").read_text(encoding="utf-8"))
    rng = random.Random(20261229)
    rng.shuffle(raw_items)
    an_pre_off = make_analysis_prefix(effort="off")
    an_pre_low = make_analysis_prefix(effort="low")
    tool_pre_cache = {}
    items = []
    for it in raw_items:
        wp = it.get("wav_path", "")
        if wp not in tower_cache:
            continue
        thinking = bool(it.get("thinking", False))
        if validate_sft_target(it.get("target", ""), thinking) is not None:
            continue
        h_pre = tower_cache[wp]
        if len(h_pre) > 650:
            h_pre = h_pre[:650]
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
        if len(items) >= max_n:
            break
    return pack_v4_batches(items, max_toks=2920, seed=20261229)


def main():
    os.chdir("/home/xfh/pg_text_dec15")
    torch.manual_seed(20261229)
    tower_cache = torch.load(V51_DIR / "o4_v51_tower_preproj.pt", map_location="cpu", weights_only=False)
    long_seqs = build_long_codex_sequences(tower_cache)
    anchor_batches = load_short_anchors(tower_cache, max_n=800)
    assert long_seqs, "No 64K long sequences built!"

    # Build interleaved schedule: 3 epochs of long_seqs (30 steps) + 2 anchor batches per long step (60 steps) = 90 steps
    schedule = []
    a_idx = 0
    for ep in range(3):
        rng = random.Random(20261229 + ep)
        order = list(long_seqs)
        rng.shuffle(order)
        for seq in order:
            schedule.append(("long", seq))
            for _ in range(2):
                schedule.append(("short", anchor_batches[a_idx % len(anchor_batches)]))
                a_idx += 1

    total_steps = len(schedule)
    print(f"[v5.1-64k] total_steps={total_steps} ({len(long_seqs)*3} 64K-long + {total_steps - len(long_seqs)*3} short-anchor)", flush=True)

    stage_a_path = PILOT_DIR / "o4_agent_bundle_v51_stageA.npz"
    model = O4LoRAFullBridge(stage_a_path, r=64, alpha=64.0, dropout=0.05)
    bA = np.load(stage_a_path)
    with torch.no_grad():
        for name, mod in model.lora_modules.items():
            key = name.replace(".", "_")
            mod.lora_A.copy_(torch.as_tensor(bA[f"lora_{key}_A"], dtype=torch.float32, device=mod.lora_A.device))
            mod.lora_B.copy_(torch.as_tensor(bA[f"lora_{key}_B"], dtype=torch.float32, device=mod.lora_B.device))
    print(f"[v5.1-64k] warm-started 29/29 LoRA r=64 layers from {stage_a_path.name}", flush=True)

    head = load_lm_head(DEFAULT_LM_HEAD_ST, "cuda")
    cl = start_64k_v51()
    try:
        lora_params = [p for m in model.lora_modules.values() for p in (m.lora_A, m.lora_B)]
        bridge_params = [model.W_full, model.b_full, model.dw_conv.weight, model.dw_conv.bias, model.dw_gate, model.soft]
        opt = torch.optim.AdamW(
            [
                {"params": lora_params, "lr": 1.5e-5, "base_lr": 1.5e-5, "weight_decay": 0.01},
                {"params": bridge_params, "lr": 1.0e-5, "base_lr": 1.0e-5, "weight_decay": 0.0},
            ]
        )
        warmup = max(6, int(0.1 * total_steps))
        t0 = time.monotonic()
        model.train()

        for step, (kind, payload) in enumerate(schedule, 1):
            if step <= warmup:
                s = step / float(warmup)
            else:
                p = (step - warmup) / float(max(1, total_steps - warmup))
                s = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * p))
            for pg in opt.param_groups:
                pg["lr"] = pg["base_lr"] * s

            opt.zero_grad(set_to_none=True)
            if kind == "long":
                toks = payload["toks"]
                cu = [0, len(toks)]
                read = payload["read"]
                targets = payload["targets"]
                pos, vals = [], []
                for st, h_pre in payload["audio_spans"]:
                    z = model(h_pre.to("cuda"))
                    pos.extend(range(st, st + len(z)))
                    vals.append(z)
            else:
                toks, cu, pos, vals, read, targets = [], [0], [], [], [], []
                for it in payload:
                    z = model(it["h_pre"].to("cuda"))
                    L = len(z)
                    toks.extend(it["pre"])
                    st = len(toks)
                    toks.extend(pad(L))
                    pos.extend(range(st, st + L))
                    vals.append(z)
                    toks.extend(it["suf"])
                    a0 = len(toks)
                    read.extend(range(a0 - 1, a0 - 1 + len(it["tgt_ids"])))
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

            if kind == "long" or step % 10 == 0 or step == total_steps:
                el = (time.monotonic() - t0) / 60.0
                print(
                    f"[v5.1-64k step {step:3d}/{total_steps}] kind={kind:5s} toks={len(toks):5d} "
                    f"loss_toks={len(read):4d} ce={ce:.4f} gn={float(g):.2f} t={el:.1f}m",
                    flush=True,
                )

        model.export_bundle(PILOT_DIR / "o4_agent_bundle_v51_64k.npz")
    finally:
        cl.close()


if __name__ == "__main__":
    main()
