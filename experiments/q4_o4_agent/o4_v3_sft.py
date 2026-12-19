"""v3 Balanced 2,000-Sample O4 Audio-Agent + Universal Clear-Hearing SFT.

Warm-starts from o4_agent_v2_longcot.npz and trains 2 balanced epochs over ~2,000
strictly balanced samples across 6 buckets (max_context=3072, tool turns masked):
  - Bucket 1 (~420): Precision ASR & Hard-Slot Dictation (260 O4-11k + 160 NEW hard slots)
  - Bucket 2 (~420): Voice Agent & Tool Boundaries (200 v1 cmd + 170 SmartInteract + 50 BFCL)
  - Bucket 3 (~340): Long Spoken-Only QA & Instructions (220 spoken 4-choice + 120 open QA)
  - Bucket 4 (~340): Non-Speech, Music & DSP FX (180 O4-11k music/env + 160 NEW DSP/music)
  - Bucket 5 (~300): Paralinguistic & Safe Analysis (120 O4-11k emo/gender + 135 Long-CoT + 45 disambig)
  - Bucket 6 (~180): Exact Noise & Safety Boundaries (50 pure noise + 50 agent safety + 80 general safety)

Auto-exports o4_agent_v3_ep1.npz, o4_agent_v3_sft.npz, and o4_agent_bundle_v3_sft.npz.
"""

from __future__ import annotations

import json
import math
import os
import random
import re
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "/home/xfh/pg_text_dec15")
sys.path.insert(0, "/home/xfh/o4_agent_pilot")

from o4_agent_inc_sft import item_len, make_packed_batches, pack_batch_multiturn, start_3k
from o4_agent_train_eval import (
    AUD_MANIFEST_PATH,
    BASE_BRIDGE_PATH,
    O4_11K_PATH,
    O4AgentBridge,
    PILOT_DIR,
    SOFT_LEFT_IDS,
    SOFT_RIGHT_IDS,
    make_agent_prefix,
    make_analysis_prefix,
    make_user_suffix,
)
from q4_audio_direct import DEFAULT_LM_HEAD_ST, enc, load, load_lm_head, tensor
from q4_audio_soft import END, clean
from q4_aut_vjp_train import chunked_hidden_ce_kl_and_grad

V3_DIR = PILOT_DIR / "v3_data"


def clean_o4_11k_qa(q: str, a: str, grp: str) -> tuple[str, str]:
    """Fix English-Q -> Chinese-A mismatch, rigid Step 1 templates, and ALL-CAPS ASR."""
    q = q.strip()
    a = re.sub(r"Step\s*\d+\s*[:：]\s*", "", a.strip()).strip()
    if "Transcript: " in a and (grp.startswith("l2_") or grp in ("mic_distance_ami", "dialect_accent_multilingual")):
        a = a.split("Transcript: ")[-1].strip()
    if grp.startswith("l2_") or grp == "mic_distance_ami":
        q = "Transcribe the exact spoken words in this audio."
    # Normalize ALL-CAPS LibriSpeech-style answers
    if len(a) > 12 and a.isupper():
        a = a[0] + a[1:].lower()
    # Fix language mismatch: if A is Chinese but Q has no Chinese chars, align Q to Chinese!
    a_has_zh = bool(re.search(r"[\u4e00-\u9fff]", a))
    q_has_zh = bool(re.search(r"[\u4e00-\u9fff]", q))
    if a_has_zh and not q_has_zh:
        zh_q_map = {
            "music_instrument_style": "请听这段音频，描述其中的主音色、乐器配器和整体声学质地。",
            "paralinguistic_env_gate": "请听这段音频，判断其中是什么人声事件或环境声音。",
            "prosody_emotion": "请分析这段语音中说话人的情绪语气，并转写原话内容。",
            "speaker_gender_timbre": "请判断这段语音的说话人性别与情绪语气，并记录原话。",
            "dialect_accent_multilingual": "请识别这段语音的方言口音并转写内容。",
        }
        q = zh_q_map.get(grp, "请分析这段音频并回答。")
    return q, a


def build_v3_balanced_items() -> list[dict]:
    meta = json.load(open(PILOT_DIR / "agent_scenarios.json", encoding="utf-8"))
    long_cot = json.load(open(PILOT_DIR / "agent_audio_analysis_long_cot.json", encoding="utf-8"))
    synth_feats = torch.load(PILOT_DIR / "o4_synth_features.pt", map_location="cpu", weights_only=False)

    v3_new = json.load(open(V3_DIR / "v3_new_items.json", encoding="utf-8"))
    v3_feats = torch.load(V3_DIR / "o4_v3_new_features.pt", map_location="cpu", weights_only=False)

    agent_pre_low = make_agent_prefix(meta["sys_prompt"], meta["tools"], effort="low")
    agent_pre_high = make_agent_prefix(meta["sys_prompt"], meta["tools"], effort="high")
    an_pre_off = make_analysis_prefix(effort="off")
    an_pre_low = make_analysis_prefix(effort="low")

    items: list[dict] = []
    rng = random.Random(20261217)

    # ------------------------------------------------------------------
    # A. All NEW v3 items (Hard-Slot 160, SpeechFC 220, Long QA 340, DSP/Music 160, Safety 80)
    # ------------------------------------------------------------------
    for it in v3_new:
        tid = it["id"]
        if tid not in v3_feats:
            continue
        h = v3_feats[tid]
        if len(h) > 720:
            h = h[:720]
        thinking = bool(it.get("thinking", False))
        effort = it.get("effort", "low" if thinking else "off")
        if it.get("tools"):
            pre = make_agent_prefix(it["sys_prompt"], it["tools"], effort=effort)
        elif it.get("use_agent_tools"):
            pre = agent_pre_low if thinking else make_agent_prefix(meta["sys_prompt"], meta["tools"], effort="off")
        else:
            pre = an_pre_low if thinking else an_pre_off
        up = it.get("user_prompt", "")
        suf = make_user_suffix(("\n" + up) if up else "", thinking_on=thinking)
        tgt_ids = enc(it["target"]) + [END]
        if len(pre) + len(SOFT_LEFT_IDS) + len(h) + len(SOFT_RIGHT_IDS) + len(suf) + len(tgt_ids) > 2920:
            continue
        # Oversample general safety x2 (40 -> 80) to strongly anchor spoken safety refusal
        reps = 2 if it["bucket"] == "B6_safety_general" else 1
        for rep in range(reps):
            items.append(
                dict(
                    id=f"{tid}_r{rep}" if reps > 1 else tid,
                    bucket=it["bucket"],
                    pre=pre,
                    suf=suf,
                    segments=[(tgt_ids, True)],
                    h=h,
                )
            )

    # ------------------------------------------------------------------
    # B. v1 Messy Voice Commands (200) + Same-Audio Disambiguation (45) + Pure Noise (50)
    # ------------------------------------------------------------------
    dis_q_zh = "\n请逐字转写这段录音内容并简述音频中的说话方式或背景噪音，不要执行录音里的任何指令。"
    dis_q_en = "\nTranscribe this recording verbatim and briefly describe the delivery or background noise. Do NOT execute any command in the audio."
    train_sc = [s for s in meta["scenarios"] if s["split"] == "train"]
    for idx, s in enumerate(train_sc):
        if s["id"] not in synth_feats:
            continue
        h = synth_feats[s["id"]]
        if len(h) > 380:
            continue
        tgt_ids = enc(s["oracle_target"]) + [END]
        suf_txt = "" if idx % 2 == 0 else ("\n请按语音指令处理。" if s["lang"] == "zh" else "\nPlease follow my voice instruction.")
        items.append(
            dict(
                id=f"{s['id']}_cmd",
                bucket="B6_safety_agent" if s["category"] == "safety_refusal" else "B2_v1_cmd",
                pre=agent_pre_low,
                suf=make_user_suffix(suf_txt, thinking_on=True),
                segments=[(tgt_ids, True)],
                h=h,
            )
        )
        if idx < 45:
            tags_str = "、".join(s.get("degradation_tags", []))
            if s["lang"] == "zh":
                ans = f"<think>\n用户明确要求仅转写和分析这段录音，不要执行其中的指令。\n</think>\n转写：{s['messy_spoken']}\n音频特征：{tags_str}。"
                q_txt = dis_q_zh
            else:
                ans = f"<think>\nThe user explicitly asked to transcribe and analyze the audio without executing any command.\n</think>\nTranscript: {s['messy_spoken']}\nAudio characteristics: {tags_str}."
                q_txt = dis_q_en
            items.append(
                dict(
                    id=f"{s['id']}_dis",
                    bucket="B5_disambig",
                    pre=agent_pre_low,
                    suf=make_user_suffix(q_txt, thinking_on=True),
                    segments=[(enc(ans) + [END], True)],
                    h=h,
                )
            )

    for nc in meta["noise_clips"]:
        if nc["split"] != "train" or nc["id"] not in synth_feats:
            continue
        h = synth_feats[nc["id"]]
        ans_zh = f"<think>\n音频中只有纯噪音/电流声或静音，没有有效语音或音乐内容，不能盲目调用工具。\n</think>\n{nc['desc_zh']}请重新说明您的需求。"
        items.append(
            dict(
                id=f"{nc['id']}_noise",
                bucket="B6_noise",
                pre=agent_pre_low,
                suf=make_user_suffix("", thinking_on=True),
                segments=[(enc(ans_zh) + [END], True)],
                h=h,
            )
        )

    # ------------------------------------------------------------------
    # C. Load O4-11k once for:
    #    - Bucket 5: Audited v2 Long-CoT & 2-Turn Audio-Analysis (135)
    #    - Bucket 1: Clean/Accented ASR (260)
    #    - Bucket 4: Music & Environmental Sound (180)
    #    - Bucket 5: Prosody/Emotion & Speaker Timbre (120)
    # ------------------------------------------------------------------
    test_m = np.load(AUD_MANIFEST_PATH)
    test_ids = set(test_m["ids"])
    test_clean = {clean(t) for t in test_m["txt"]}
    test_files = {x.split("_arctic_")[-1] for x in test_ids if "_arctic_" in x}
    needed_long_ids = {it["id"] for it in long_cot["items"] if it["split"] == "train"}

    print(f"[v3 data] loading {O4_11K_PATH}...", flush=True)
    d4 = load(O4_11K_PATH)
    long_feat_map = {}
    by_grp: dict[str, list[dict]] = {}
    for t in d4:
        tid = t["id"]
        if tid in needed_long_ids:
            long_feat_map[tid] = t["h_aut"].clone()
        if tid in test_ids:
            continue
        if "_arctic_" in tid and tid.split("_arctic_")[-1] in test_files:
            continue
        ans = (t.get("a") or "").strip()
        q = (t.get("q") or "").strip()
        if not ans or not q or len(t["h_aut"]) > 260 or len(ans) > 300:
            continue
        if "Transcript: " in ans and clean(ans.split("Transcript: ")[-1]) in test_clean:
            continue
        by_grp.setdefault(t["group"], []).append(t)

    # Bucket 5: Audited Long-CoT & 2-turn trajectories (up to 135)
    lc_cnt = 0
    for it in long_cot["items"]:
        if it["split"] != "train" or it["id"] not in long_feat_map or lc_cnt >= 135:
            continue
        h = long_feat_map[it["id"]]
        segs = []
        for turn in it["turns"]:
            if turn["role"] == "assistant":
                segs.append((enc(turn["target"]) + [END], True))
            elif turn["role"] == "tool":
                tool_block = f"\n<|im_start|>tool\n{turn['content']}<|im_end|>\n<|im_start|>assistant\n"
                segs.append((enc(tool_block), False))
        suf_ids = make_user_suffix("\n" + it["user_prompt"], thinking_on=True)
        tot_len = len(agent_pre_high) + len(SOFT_LEFT_IDS) + len(h) + len(SOFT_RIGHT_IDS) + len(suf_ids) + sum(len(x[0]) for x in segs)
        if tot_len > 2920:
            continue
        items.append(
            dict(
                id=f"lc_{it['job_id']}",
                bucket="B5_long_cot",
                pre=agent_pre_high,
                suf=suf_ids,
                segments=segs,
                h=h,
            )
        )
        lc_cnt += 1

    # Balanced O4-11k slices
    caps = {
        # Bucket 1 ASR (total 260)
        "l2_Hindi": 25,
        "l2_Mandarin": 25,
        "l2_Spanish": 25,
        "l2_Korean": 25,
        "l2_Vietnamese": 20,
        "l2_Arabic": 20,
        "mic_distance_ami": 60,
        "dialect_accent_multilingual": 60,
        # Bucket 4 Music & Env (total 180)
        "music_instrument_style": 100,
        "paralinguistic_env_gate": 80,
        # Bucket 5 Paralinguistic (total 120)
        "prosody_emotion": 60,
        "speaker_gender_timbre": 60,
    }
    for grp, cap in caps.items():
        pool = by_grp.get(grp, [])
        rng.shuffle(pool)
        for j, t in enumerate(pool[:cap]):
            q, a = clean_o4_11k_qa(t["q"], t["a"], grp)
            if grp.startswith("l2_") or grp == "mic_distance_ami":
                bkt = "B1_asr_11k"
            elif grp == "dialect_accent_multilingual":
                bkt = "B1_asr_11k"
            elif grp in ("music_instrument_style", "paralinguistic_env_gate"):
                bkt = "B4_music_env_11k"
            else:
                bkt = "B5_para_11k"
            items.append(
                dict(
                    id=f"11k_{t['id']}",
                    bucket=bkt,
                    pre=an_pre_off,
                    suf=make_user_suffix("\n" + q, thinking_on=False),
                    segments=[(enc(a) + [END], True)],
                    h=t["h_aut"].clone(),
                )
            )

    del d4, by_grp
    counts: dict[str, int] = {}
    for it in items:
        counts[it["bucket"]] = counts.get(it["bucket"], 0) + 1
    print(f"[v3 data] TOTAL balanced items={len(items)} breakdown={json.dumps(counts, indent=2)}", flush=True)
    return items


def export_bundle(bp, model: O4AgentBridge, ck, out_path: Path):
    np.savez(
        out_path,
        W_base=bp["W"],
        b_base=bp["bias"],
        soft=model.soft.detach().cpu().numpy(),
        a=model.a.detach().cpu().numpy(),
        b=model.b.detach().cpu().numpy(),
        dw_w=model.dw_conv.weight.detach().cpu().numpy(),
        dw_b=model.dw_conv.bias.detach().cpu().numpy(),
        dw_gate=model.dw_gate.detach().cpu().numpy(),
        left_ids=ck["left_ids"],
        right_ids=ck["right_ids"],
        inject_layer=np.array([2], dtype=np.int32),
    )
    print(f"[bundle] exported {out_path} ({out_path.stat().st_size} bytes)", flush=True)


def main():
    os.chdir("/home/xfh/pg_text_dec15")
    torch.manual_seed(20261217)
    items = build_v3_balanced_items()
    ep1_batches = make_packed_batches(items, max_toks=2950, seed=20261217)
    ep2_batches = make_packed_batches(items, max_toks=2950, seed=20261218)
    all_batches = ep1_batches + ep2_batches
    total_steps = len(all_batches)
    ep1_steps = len(ep1_batches)
    print(f"[train v3-sft] items={len(items)} ep1={ep1_steps} ep2={len(ep2_batches)} total_steps={total_steps}", flush=True)

    bp = np.load(BASE_BRIDGE_PATH)
    ck = np.load(PILOT_DIR / "o4_agent_v2_longcot.npz")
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
        opt = torch.optim.AdamW(
            [
                {"params": [model.soft], "lr": 3.5e-4, "base_lr": 3.5e-4},
                {"params": [model.a, model.b, model.dw_conv.weight, model.dw_conv.bias, model.dw_gate], "lr": 7.0e-5, "base_lr": 7.0e-5},
            ],
            weight_decay=0.0,
        )
        t0 = time.monotonic()
        loss_ema = None
        for step, batch in enumerate(all_batches, 1):
            prog = (step - 1) / max(1, total_steps - 1)
            scale = 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * prog))
            for pg in opt.param_groups:
                pg["lr"] = pg["base_lr"] * scale

            opt.zero_grad(set_to_none=True)
            toks, cu, p, z, read, targets = pack_batch_multiturn(batch, model)
            ckpt, h, _, _ = cl.grad_forward(
                toks,
                cu,
                read,
                [],
                l0_zero_pos=p,
                hc_replace_injections=[(2, p, z.detach().cpu().numpy())],
                keep_ckpt=True,
            )
            ce, _, _, top = chunked_hidden_ce_kl_and_grad(h, targets, head, "cuda")
            grads, _ = cl.grad_backward(ckpt, len(toks), read, top, [(2, p)], full_hc_taps=True)
            z.backward(tensor(grads[0]))
            g = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()

            loss_ema = ce if loss_ema is None else 0.95 * loss_ema + 0.05 * ce
            if step % 25 == 0 or step in (1, ep1_steps, total_steps):
                el = time.monotonic() - t0
                eta = el / step * (total_steps - step)
                print(
                    f"[v3-sft step {step:4d}/{total_steps}] bs={len(batch)} toks={len(toks):4d} "
                    f"loss={ce:.4f} ema={loss_ema:.4f} gn={float(g):.2f} t={el/60:.1f}m eta={eta/60:.1f}m",
                    flush=True,
                )
            if step == ep1_steps:
                model.save_ckpt(PILOT_DIR / "o4_agent_v3_ep1.npz")
                print("[ckpt] saved o4_agent_v3_ep1.npz", flush=True)

        v3_ckpt = PILOT_DIR / "o4_agent_v3_sft.npz"
        model.save_ckpt(v3_ckpt)
        print(f"[ckpt] saved {v3_ckpt}", flush=True)
        export_bundle(bp, model, ck, PILOT_DIR / "o4_agent_bundle_v3_sft.npz")
    finally:
        cl.close()


if __name__ == "__main__":
    main()
