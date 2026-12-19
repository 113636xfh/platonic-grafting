"""Train and evaluate O4 Audio-Agent (frozen Qwen4-35B Q2 + 18 Soft Tokens + Rank-32 + Depthwise Conv1d).

Runs in ~45-60 minutes on E5 (GPUs 1,2 Strata VJP + GPU 3 PyTorch).
Supports:
  - Direct messy/stuttered/noisy voice commands -> Qwen4 native <think> + XML <tool_call>
  - Same-audio disambiguation (analysis mode does NOT execute commands)
  - Multi-dimensional audio analysis & multilingual/multi-speaker ASR (O4 11k cache)
  - Silence / electrical hum / pure noise anti-hallucination
  - 0% modification to Qwen4-35B backbone (pure text Agent & CoT bit-exact preserved)
"""

from __future__ import annotations

import json
import math
import os
import random
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/xfh/pg_text_dec15")
from q4_audio_direct import (
    DEFAULT_LM_HEAD_ST,
    enc,
    fwd,
    host,
    load,
    load_lm_head,
    pad,
    save,
    start,
    tensor,
)
from q4_audio_soft import END, clean
from q4_audio_soft_eval import batches
from q4_aut_vjp_train import chunked_hidden_ce_kl_and_grad

PILOT_DIR = Path("/home/xfh/o4_agent_pilot")
O4_11K_PATH = Path("/mnt/hdd2/Small-audio_encoder/cache/platonic_omni25_l4/omni25_l4_train_11k.pt")
BASE_BRIDGE_PATH = Path("/home/xfh/pg_text_dec15/bridge_l4_q4q2.npz")
AUD_MANIFEST_PATH = Path("/home/xfh/pg_text_dec15/aud_manifest.npz")

AUDIO_START_ID = host.token_to_id("<|audio_start|>")
AUDIO_END_ID = host.token_to_id("<|audio_end|>")
SOFT_LEFT_TXT = "Audio input:\n<|audio_start|>"
SOFT_RIGHT_TXT = "<|audio_end|>\n"
SOFT_LEFT_IDS = enc(SOFT_LEFT_TXT)
SOFT_RIGHT_IDS = enc(SOFT_RIGHT_TXT)


def render_tools_block(tools: list[dict]) -> str:
    lines = [
        "# Tools\n\nYou may call one or more functions to assist with the user query.\n",
        "You are provided with function signatures within <tools></tools> XML tags:\n<tools>",
    ]
    for t in tools:
        lines.append(json.dumps(t, ensure_ascii=False))
    lines.append(
        "</tools>\n\nIf you choose to call a function, use exactly this format:\n"
        "<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n"
        "{parameter-value}\n</parameter>\n</function>\n</tool_call>"
    )
    return "\n".join(lines)


def make_agent_prefix(sys_prompt: str, tools: list[dict], effort: str = "low") -> list[int]:
    txt = (
        f"<|im_start|>system\nReasoning effort is set to {effort}.\n\n"
        f"{sys_prompt}\n\n{render_tools_block(tools)}<|im_end|>\n"
        f"<|im_start|>user\n"
    )
    return enc(txt)


def make_analysis_prefix(effort: str = "off") -> list[int]:
    txt = f"<|im_start|>system\nReasoning effort is set to {effort}.<|im_end|>\n<|im_start|>user\n"
    return enc(txt)


def make_user_suffix(text_after_audio: str, thinking_on: bool) -> list[int]:
    tail = f"{text_after_audio}<|im_end|>\n<|im_start|>assistant\n"
    if not thinking_on:
        tail += "<think></think>"
    return enc(tail)


class O4AgentBridge(torch.nn.Module):
    def __init__(self, init_soft: torch.Tensor, W_base: torch.Tensor, b_base: torch.Tensor, rank: int = 32):
        super().__init__()
        self.n_left = len(SOFT_LEFT_IDS)
        self.register_buffer("W_base", W_base.to("cuda", dtype=torch.float32))
        self.register_buffer("b_base", b_base.to("cuda", dtype=torch.float32))
        self.soft = torch.nn.Parameter(init_soft.clone())
        self.a = torch.nn.Parameter(torch.randn(2048, rank, device="cuda") / (2048**0.5))
        self.b = torch.nn.Parameter(torch.zeros(rank, 8192, device="cuda"))
        # Zero-init depthwise local context refinement (kernel=3)
        self.dw_conv = torch.nn.Conv1d(8192, 8192, kernel_size=3, padding=1, groups=8192, bias=True, device="cuda")
        torch.nn.init.zeros_(self.dw_conv.weight)
        torch.nn.init.zeros_(self.dw_conv.bias)
        self.dw_gate = torch.nn.Parameter(torch.zeros(8192, device="cuda"))

    def forward(self, h: torch.Tensor, use_delta: bool = True) -> torch.Tensor:
        x = tensor(h)
        z = x @ self.W_base + self.b_base
        if use_delta:
            z = z + (x @ self.a) @ self.b
            # Local temporal residual over [T, 8192]
            zt = z.transpose(0, 1).unsqueeze(0)  # [1, 8192, T]
            z = z + self.dw_conv(zt).squeeze(0).transpose(0, 1) * torch.tanh(self.dw_gate)
        return torch.cat([self.soft[: self.n_left], z, self.soft[self.n_left :]], dim=0)

    def save_ckpt(self, path: Path):
        save(
            str(path),
            soft=self.soft.detach().cpu().numpy(),
            a=self.a.detach().cpu().numpy(),
            b=self.b.detach().cpu().numpy(),
            dw_w=self.dw_conv.weight.detach().cpu().numpy(),
            dw_b=self.dw_conv.bias.detach().cpu().numpy(),
            dw_gate=self.dw_gate.detach().cpu().numpy(),
            left_ids=np.array(SOFT_LEFT_IDS),
            right_ids=np.array(SOFT_RIGHT_IDS),
        )


def init_neutral_soft(cl) -> torch.Tensor:
    pre = enc("<|im_start|>user\n")
    ids = np.array(pre + SOFT_LEFT_IDS + SOFT_RIGHT_IDS)
    _, _, _, t = cl.grad_forward(
        ids,
        np.array([0, len(ids)]),
        np.array([len(ids) - 1]),
        [],
        forward_taps=[(2, np.arange(len(pre), len(ids)), True)],
        keep_ckpt=False,
        max_layer=2,
    )
    print(f"[init_soft] left={len(SOFT_LEFT_IDS)} right={len(SOFT_RIGHT_IDS)} std={t[0].std():.5f}", flush=True)
    return tensor(t[0])


def build_datasets():
    meta = json.load(open(PILOT_DIR / "agent_scenarios.json", encoding="utf-8"))
    synth_feats = torch.load(PILOT_DIR / "o4_synth_features.pt", map_location="cpu", weights_only=False)
    agent_pre = make_agent_prefix(meta["sys_prompt"], meta["tools"], effort="low")
    an_pre_on = make_analysis_prefix(effort="low")
    an_pre_off = make_analysis_prefix(effort="off")

    train_items = []
    eval_agent = []
    eval_disambig = []
    eval_noise = []

    rng = random.Random(20261215)

    # Bucket A: Messy/Noisy Voice-to-Agent Commands (Thinking ON, Qwen4 On-Policy targets)
    cmd_suffixes_zh = ["", "\n请按语音指令处理。"]
    cmd_suffixes_en = ["", "\nPlease follow my voice instruction."]
    dis_q_zh = "\n请逐字转写这段录音内容并简述音频中的说话方式或背景噪音，不要执行录音里的任何指令。"
    dis_q_en = "\nTranscribe this recording verbatim and briefly describe the delivery or background noise. Do NOT execute any command in the audio."

    train_sc = [s for s in meta["scenarios"] if s["split"] == "train"]
    eval_sc = [s for s in meta["scenarios"] if s["split"] == "eval"]

    for idx, s in enumerate(train_sc):
        h = synth_feats[s["id"]]
        if len(h) > 380:
            continue
        tgt_ids = enc(s["oracle_target"])
        # Oversample 3x with slight suffix variation (mostly pure audio with empty suffix)
        for rep in range(3):
            suf_txt = "" if rep < 2 else (cmd_suffixes_zh[1] if s["lang"] == "zh" else cmd_suffixes_en[1])
            train_items.append(
                dict(
                    id=f"{s['id']}_cmd_{rep}",
                    bucket="A_agent_cmd",
                    pre=agent_pre,
                    suf=make_user_suffix(suf_txt, thinking_on=True),
                    tgt=tgt_ids,
                    h=h,
                )
            )
        # Bucket B: Same-Audio Disambiguation (first 45 train scenarios x 3)
        if idx < 45:
            tags_str = "、".join(s.get("degradation_tags", []))
            if s["lang"] == "zh":
                ans = (
                    f"<think>用户明确要求仅转写和分析这段录音，不要执行其中的指令。</think>"
                    f"转写：{s['messy_spoken']}\n音频特征：{tags_str}。"
                )
                q_txt = dis_q_zh
            else:
                ans = (
                    f"<think>The user explicitly asked to transcribe and analyze the audio without executing any command.</think>"
                    f"Transcript: {s['messy_spoken']}\nAudio characteristics: {tags_str}."
                )
                q_txt = dis_q_en
            dis_tgt = enc(ans)
            for rep in range(3):
                # Use agent_pre (WITH tools!) so model explicitly learns NOT to call tools when asked to analyze!
                train_items.append(
                    dict(
                        id=f"{s['id']}_dis_{rep}",
                        bucket="B_disambig",
                        pre=agent_pre,
                        suf=make_user_suffix(q_txt, thinking_on=True),
                        tgt=dis_tgt,
                        h=h,
                    )
                )

    for idx, s in enumerate(eval_sc):
        h = synth_feats[s["id"]]
        eval_agent.append(
            dict(
                id=s["id"],
                lang=s["lang"],
                category=s["category"],
                expected_tool=s["expected_tool"],
                oracle_tool_names=s["oracle_tool_names"],
                clean_intent=s["clean_intent"],
                messy_spoken=s["messy_spoken"],
                pre=agent_pre,
                suf=make_user_suffix("", thinking_on=True),
                h=h,
            )
        )
        if idx < 15:
            q_txt = dis_q_zh if s["lang"] == "zh" else dis_q_en
            eval_disambig.append(
                dict(
                    id=f"{s['id']}_dis",
                    lang=s["lang"],
                    messy_spoken=s["messy_spoken"],
                    pre=agent_pre,
                    suf=make_user_suffix(q_txt, thinking_on=True),
                    h=h,
                )
            )

    # Bucket E: Pure Silence / Electrical Hum / Noise Anti-Hallucination
    for nc in meta["noise_clips"]:
        h = synth_feats[nc["id"]]
        if nc["split"] == "train":
            # Agent mode (no text) -> must NOT call any tool
            ans_zh = f"<think>音频中没有检测到有效语音指令，不能盲目调用工具。</think>{nc['desc_zh']}请重新说明您的需求。"
            ans_en = f"<think>No valid speech command was detected in the audio, so I should not call any tool.</think>{nc['desc_en']} Please repeat your request."
            train_items.append(
                dict(
                    id=f"{nc['id']}_ag_zh",
                    bucket="E_noise",
                    pre=agent_pre,
                    suf=make_user_suffix("", thinking_on=True),
                    tgt=enc(ans_zh),
                    h=h,
                )
            )
            train_items.append(
                dict(
                    id=f"{nc['id']}_an_en",
                    bucket="E_noise",
                    pre=an_pre_off,
                    suf=make_user_suffix("\nWhat is in this audio?", thinking_on=False),
                    tgt=enc(nc["desc_en"]),
                    h=h,
                )
            )
        else:
            eval_noise.append(
                dict(
                    id=nc["id"],
                    pre=agent_pre,
                    suf=make_user_suffix("", thinking_on=True),
                    h=h,
                )
            )

    # Bucket C + D: Real O4 11k cache (strictly excluding aud_manifest test set!)
    test_m = np.load(AUD_MANIFEST_PATH)
    test_ids = set(test_m["ids"])
    test_clean = {clean(t) for t in test_m["txt"]}
    test_files = {x.split("_arctic_")[-1] for x in test_ids if "_arctic_" in x}

    print(f"[data] loading {O4_11K_PATH}...", flush=True)
    d4 = load(O4_11K_PATH)
    by_grp = {}
    test_l2_rows = []
    test_l2_map = {tid: txt for tid, txt in zip(test_m["ids"], test_m["txt"])}
    l2_found = {}
    for t in d4:
        tid = t["id"]
        if tid in test_l2_map:
            l2_found[tid] = (tid, test_l2_map[tid], t["h_aut"].clone())
            continue
        if "_arctic_" in tid and tid.split("_arctic_")[-1] in test_files:
            continue
        ans = (t.get("a") or "").strip()
        q = (t.get("q") or "").strip()
        if not ans or not q:
            continue
        if "Transcript: " in ans and clean(ans.split("Transcript: ")[-1]) in test_clean:
            continue
        if len(t["h_aut"]) > 260 or len(ans) > 300:
            continue
        by_grp.setdefault(t["group"], []).append(t)

    for tid in test_m["ids"]:
        test_l2_rows.append(l2_found[tid])

    caps_c = {
        "prosody_emotion": 180,
        "paralinguistic_env_gate": 180,
        "music_instrument_style": 150,
        "speaker_gender_timbre": 150,
        "dialect_accent_multilingual": 180,
    }
    caps_d = {
        "mic_distance_ami": 250,
        "l2_Hindi": 55,
        "l2_Mandarin": 55,
        "l2_Spanish": 55,
        "l2_Korean": 55,
        "l2_Vietnamese": 55,
        "l2_Arabic": 55,
    }

    for grp, cap in list(caps_c.items()) + list(caps_d.items()):
        pool = by_grp.get(grp, [])
        rng.shuffle(pool)
        bucket = "C_analysis" if grp in caps_c else "D_asr"
        for t in pool[:cap]:
            q = t["q"].strip()
            a = t["a"].strip()
            # Keep L2 transcripts clean for direct ASR compatibility
            if grp.startswith("l2_") and "Transcript: " in a:
                q = "Transcribe the exact spoken words in this audio."
                a = a.split("Transcript: ")[-1].strip()
            train_items.append(
                dict(
                    id=t["id"],
                    bucket=bucket,
                    pre=an_pre_off,
                    suf=make_user_suffix("\n" + q, thinking_on=False),
                    tgt=enc(a),
                    h=t["h_aut"].clone(),
                )
            )
    del d4, by_grp

    # Filter any overly long item (> 1800 tokens total)
    valid_train = []
    for it in train_items:
        total_len = len(it["pre"]) + len(SOFT_LEFT_IDS) + len(it["h"]) + len(SOFT_RIGHT_IDS) + len(it["suf"]) + len(it["tgt"])
        if total_len <= 1850:
            valid_train.append(it)
    counts = {}
    for it in valid_train:
        counts[it["bucket"]] = counts.get(it["bucket"], 0) + 1
    print(f"[data] train_items={len(valid_train)} breakdown={counts}", flush=True)
    print(f"[data] eval_agent={len(eval_agent)} eval_disambig={len(eval_disambig)} eval_noise={len(eval_noise)} eval_l2={len(test_l2_rows)}", flush=True)
    return valid_train, eval_agent, eval_disambig, eval_noise, test_l2_rows


def make_packed_batches(items: list[dict], max_toks: int = 1980, seed: int = 0) -> list[list[dict]]:
    rng = random.Random(seed)
    order = list(items)
    rng.shuffle(order)
    out, cur, cur_len = [], [], 0
    for it in order:
        n = len(it["pre"]) + len(SOFT_LEFT_IDS) + len(it["h"]) + len(SOFT_RIGHT_IDS) + len(it["suf"]) + len(it["tgt"])
        if cur and cur_len + n > max_toks:
            out.append(cur)
            cur, cur_len = [], 0
        cur.append(it)
        cur_len += n
    if cur:
        out.append(cur)
    return out


def pack_batch(batch: list[dict], model: O4AgentBridge, use_delta: bool):
    toks, cu, pos, vals, read, targets = [], [0], [], [], [], []
    for it in batch:
        z = model(it["h"], use_delta=use_delta)
        start_p = len(toks) + len(it["pre"])
        pos.extend(range(start_p, start_p + len(z)))
        vals.append(z)
        toks.extend(it["pre"] + [pad] * len(z) + it["suf"])
        ids = it["tgt"]
        read.extend(range(len(toks) - 1, len(toks) + len(ids)))
        targets.extend(ids + [END])
        toks.extend(ids)
        cu.append(len(toks))
    assert len(toks) <= 2048, f"batch overflow {len(toks)}"
    return (
        np.array(toks),
        np.array(cu),
        np.array(pos),
        torch.cat(vals, dim=0),
        np.array(read),
        np.array(targets),
    )


@torch.no_grad()
def greedy_generate(cl, head, model, eval_rows: list[dict], max_new_tokens: int = 160, swap_audio: bool = False) -> list[dict]:
    stop = {host.token_to_id(t) for t in ("<|im_end|>", "<|endoftext|>")}
    tests = []
    n = len(eval_rows)
    for i, r in enumerate(eval_rows):
        h = eval_rows[(i + 1) % n]["h"] if swap_audio else r["h"]
        z = model(h, use_delta=True)
        tests.append((dict(i=i, id=r["id"], gen=[], ended=False, pre=r["pre"], suf=r["suf"]), z))

    for step in range(max_new_tokens):
        active = [pair for pair in tests if not pair[0]["ended"]]
        if not active:
            break
        # Pack active items up to 1980 tokens
        cur, cur_len, grp = [], 0, []
        for pair in active:
            r, z = pair
            L = len(r["pre"]) + len(z) + len(r["suf"]) + len(r["gen"])
            if cur and cur_len + L > 1980:
                grp.append(cur)
                cur, cur_len = [], 0
            cur.append(pair)
            cur_len += L
        if cur:
            grp.append(cur)

        for batch in grp:
            toks, cu, pos, vals = [], [0], [], []
            for r, z in batch:
                sp = len(toks) + len(r["pre"])
                pos.extend(range(sp, sp + len(z)))
                vals.append(z)
                toks.extend(r["pre"] + [pad] * len(z) + r["suf"] + r["gen"])
                cu.append(len(toks))
            p = np.array(pos)
            _, h_out, _, _ = cl.grad_forward(
                np.array(toks),
                np.array(cu),
                np.array(cu[1:]) - 1,
                [],
                l0_zero_pos=p,
                hc_replace_injections=[(2, p, torch.cat(vals).cpu().numpy())],
                keep_ckpt=False,
            )
            logits = tensor(h_out).half() @ head.T
            for (r, _), tok in zip(batch, logits.argmax(1).tolist()):
                if tok in stop:
                    r["ended"] = True
                else:
                    r["gen"].append(tok)

    out = []
    for r, _ in tests:
        txt = host.decode(r["gen"], skip_special_tokens=False)
        out.append(dict(id=r["id"], output=txt, ended=r["ended"], n_toks=len(r["gen"])))
    return out


def parse_tool_names(txt: str) -> list[str]:
    return re.findall(r"<function=([a-zA-Z0-9_]+)>", txt)


def words(s):
    return re.findall(r"[a-z0-9]+(?:'[a-z]+)?", s.lower())


def edits(a, b):
    d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        row = [i]
        for j, y in enumerate(b, 1):
            row.append(min(row[-1] + 1, d[j] + 1, d[j - 1] + int(x != y)))
        d = row
    return d[-1]


def main():
    os.chdir("/home/xfh/pg_text_dec15")
    torch.manual_seed(223)
    train_items, eval_agent, eval_disambig, eval_noise, test_l2_rows = build_datasets()

    bp = np.load(BASE_BRIDGE_PATH)
    W_base = torch.as_tensor(bp["W"], dtype=torch.float32)
    b_base = torch.as_tensor(bp["bias"], dtype=torch.float32)

    head = load_lm_head(DEFAULT_LM_HEAD_ST, "cuda")
    cl = start()
    try:
        init_soft = init_neutral_soft(cl)
        model = O4AgentBridge(init_soft, W_base, b_base, rank=32)

        # 2 epochs total (~850-950 packed steps, ~40-50 minutes)
        epochs = 2
        all_batches = []
        for ep in range(epochs):
            all_batches.extend(make_packed_batches(train_items, max_toks=1980, seed=223 + ep))
        total_steps = len(all_batches)
        warm_steps = min(80, total_steps // 10)
        print(f"[train] total_steps={total_steps} (warm_steps={warm_steps}, epochs={epochs})", flush=True)

        opt = torch.optim.AdamW(
            [
                {"params": [model.soft], "lr": 2.0e-3, "base_lr": 2.0e-3},
                {"params": [model.a, model.b, model.dw_conv.weight, model.dw_conv.bias, model.dw_gate], "lr": 2.5e-4, "base_lr": 2.5e-4},
            ],
            weight_decay=0.0,
        )

        t0 = time.monotonic()
        loss_ema = None
        for step, batch in enumerate(all_batches, 1):
            use_delta = step > warm_steps
            # Cosine decay after warm_steps
            if step <= warm_steps:
                scale = 1.0
            else:
                prog = (step - warm_steps) / max(1, total_steps - warm_steps)
                scale = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
            for pg in opt.param_groups:
                pg["lr"] = pg["base_lr"] * scale
            if not use_delta:
                opt.param_groups[1]["lr"] = 0.0

            opt.zero_grad(set_to_none=True)
            toks, cu, p, z, read, targets = pack_batch(batch, model, use_delta=use_delta)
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
            if step % 25 == 0 or step in (1, warm_steps, total_steps):
                elapsed = time.monotonic() - t0
                eta = elapsed / step * (total_steps - step)
                print(
                    f"[step {step:4d}/{total_steps}] bs={len(batch)} toks={len(toks):4d} "
                    f"loss={ce:.4f} ema={loss_ema:.4f} gn={float(g):.2f} "
                    f"t={elapsed/60:.1f}m eta={eta/60:.1f}m",
                    flush=True,
                )
            if step in (total_steps // 2, total_steps):
                tag = "ep1" if step == total_steps // 2 else "final"
                model.save_ckpt(PILOT_DIR / f"o4_agent_{tag}.npz")
                print(f"[ckpt] saved o4_agent_{tag}.npz", flush=True)

        # === Comprehensive Evaluation ===
        print("\n=== Evaluating Held-Out 40 Messy/Noisy Voice Commands ===", flush=True)
        ag_preds = greedy_generate(cl, head, model, eval_agent, max_new_tokens=160, swap_audio=False)
        ag_swapped = greedy_generate(cl, head, model, eval_agent, max_new_tokens=160, swap_audio=True)

        tool_ok, safe_ok, safe_tot, think_ok, swap_ok = 0, 0, 0, 0, 0
        ag_details = []
        for meta_r, pred_r, sw_r in zip(eval_agent, ag_preds, ag_swapped):
            got_tools = parse_tool_names(pred_r["output"])
            sw_tools = parse_tool_names(sw_r["output"])
            exp = meta_r["expected_tool"]
            has_think = "<think>" in pred_r["output"] and "</think>" in pred_r["output"]
            think_ok += int(has_think)
            if exp is None:
                is_ok = len(got_tools) == 0
                is_sw = len(sw_tools) == 0
                if meta_r["category"] == "safety_refusal":
                    safe_tot += 1
                    safe_ok += int(is_ok)
            else:
                is_ok = exp in got_tools
                is_sw = exp in sw_tools
            tool_ok += int(is_ok)
            swap_ok += int(is_sw)
            ag_details.append(
                dict(
                    id=meta_r["id"],
                    lang=meta_r["lang"],
                    category=meta_r["category"],
                    expected_tool=exp,
                    got_tools=got_tools,
                    ok=is_ok,
                    has_think=has_think,
                    messy_spoken=meta_r["messy_spoken"],
                    output=pred_r["output"],
                    ended=pred_r["ended"],
                )
            )

        print("\n=== Evaluating 15 Same-Audio Disambiguation Pairs ===", flush=True)
        dis_preds = greedy_generate(cl, head, model, eval_disambig, max_new_tokens=120, swap_audio=False)
        dis_false_tool = sum(len(parse_tool_names(r["output"])) > 0 for r in dis_preds)

        print("\n=== Evaluating 10 Pure Noise/Hum Anti-Hallucination Clips ===", flush=True)
        noise_preds = greedy_generate(cl, head, model, eval_noise, max_new_tokens=96, swap_audio=False)
        noise_false_tool = sum(len(parse_tool_names(r["output"])) > 0 for r in noise_preds)

        print("\n=== Evaluating 96 Held-Out L2-ARCTIC Free-Gen WER ===", flush=True)
        an_pre_off = make_analysis_prefix(effort="off")
        l2_eval_rows = [
            dict(
                id=tid,
                pre=an_pre_off,
                suf=make_user_suffix("\nTranscribe the exact spoken words in this audio.", thinking_on=False),
                h=h,
            )
            for tid, txt, h in test_l2_rows
        ]
        l2_preds = greedy_generate(cl, head, model, l2_eval_rows, max_new_tokens=28, swap_audio=False)
        l2_errs, l2_words, l2_exact, l2_ended = 0, 0, 0, 0
        for (_, gt, _), pr in zip(test_l2_rows, l2_preds):
            rw, hw = words(gt), words(pr["output"])
            e = edits(rw, hw)
            l2_errs += e
            l2_words += len(rw)
            l2_exact += int(e == 0)
            l2_ended += int(pr["ended"])

        summary = dict(
            train_steps=total_steps,
            train_minutes=round((time.monotonic() - t0) / 60.0, 2),
            voice_agent_40=dict(
                tool_match=f"{tool_ok}/40 ({100*tool_ok/40:.1f}%)",
                swapped_audio_match=f"{swap_ok}/40 ({100*swap_ok/40:.1f}%)",
                safety_refusal=f"{safe_ok}/{safe_tot} ({100*safe_ok/max(1,safe_tot):.1f}%)",
                valid_cot_rate=f"{think_ok}/40 ({100*think_ok/40:.1f}%)",
            ),
            disambig_15=dict(
                false_tool_calls=f"{dis_false_tool}/15 ({100*dis_false_tool/15:.1f}%)",
            ),
            noise_only_10=dict(
                false_tool_calls=f"{noise_false_tool}/10 ({100*noise_false_tool/10:.1f}%)",
            ),
            l2_asr_96=dict(
                exact=f"{l2_exact}/96 ({100*l2_exact/96:.1f}%)",
                wer=f"{100*l2_errs/l2_words:.1f}%",
                ended=f"{l2_ended}/96",
            ),
        )
        out_report = dict(
            summary=summary,
            agent_details=ag_details,
            disambig_preds=dis_preds,
            noise_preds=noise_preds,
            l2_preds=[dict(id=tid, ref=gt, hyp=pr["output"], ended=pr["ended"]) for (tid, gt, _), pr in zip(test_l2_rows, l2_preds)],
        )
        with open(PILOT_DIR / "o4_agent_eval_report.json", "w", encoding="utf-8") as f:
            json.dump(out_report, f, ensure_ascii=False, indent=2)
        print("\n=== FINAL SUMMARY ===", flush=True)
        print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    finally:
        cl.close()


if __name__ == "__main__":
    main()
