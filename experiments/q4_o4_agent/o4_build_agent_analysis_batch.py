"""Synthesize 200 high-quality, long-CoT & multi-turn Agent Audio-Analysis trajectories
using real E5 O4 audio clips and On-Policy Qwen4-35B (:8100) distillation.

Designed for complex Agent reasoning (500-2000+ token trajectories, ready for expanded SFT or DPO):
  - 60 Multi-Turn Tool-Use Audio Analysis trajectories (Audio -> high-effort <think> -> <tool_call> -> tool result -> <think> -> comprehensive report)
  - 70 Single-Turn Audio Analysis + Tool Call (write_note / web_search, reasoning_effort="high", max_tokens=1536)
  - 70 Single-Turn Deep Multi-Dimensional Audio Analysis Reports (0 tools, reasoning_effort="high", max_tokens=1536)

Throughput optimization: max_workers=4 to saturate :8100 (--batch 2 + --batch-mtp) with zero idle gaps,
using Qwen4 native thinking sampling (temperature=0.6, top_p=0.95).
"""

from __future__ import annotations

import concurrent.futures
import json
import os
import random
import re
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "/home/xfh/o4_agent_pilot")
from o4_agent_build_data import QWEN4_MODEL, QWEN4_URL, SYS_PROMPT, TOOLS, render_qwen4_tool_calls

O4_11K_PATH = Path("/mnt/hdd2/Small-audio_encoder/cache/platonic_omni25_l4/omni25_l4_train_11k.pt")
AUD_MANIFEST_PATH = Path("/home/xfh/pg_text_dec15/aud_manifest.npz")
OUT_PATH = Path("/home/xfh/o4_agent_pilot/agent_audio_analysis_long_cot.json")

LEAK_PATTERNS = [
    r"provided transcript",
    r"given transcript",
    r"given metadata",
    r"audio metadata",
    r"ground truth",
    r"参考标注",
    r"提供的标注",
    r"提供的文本",
    r"根据标注",
    r"元数据",
]


def clean_txt(t: str) -> str:
    return re.sub("[^a-z]", "", t.lower())


def has_meta_leak(text: str) -> bool:
    low = text.lower()
    return any(re.search(p, low) for p in LEAK_PATTERNS)


def call_qwen4(messages: list[dict], max_tokens: int = 1536, effort: str = "high") -> dict:
    payload = {
        "model": QWEN4_MODEL,
        "messages": messages,
        "tools": TOOLS,
        "reasoning_effort": effort,
        "max_tokens": max_tokens,
        "temperature": 0.6,
        "top_p": 0.95,
    }
    req = urllib.request.Request(
        QWEN4_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=180) as r:
        res = json.loads(r.read().decode("utf-8"))
    return res["choices"][0]["message"], res.get("usage", {})


def select_real_clips(seed: int = 20261216) -> list[dict]:
    rng = random.Random(seed)
    test_m = np.load(AUD_MANIFEST_PATH)
    test_ids = set(test_m["ids"])
    test_clean = {clean_txt(t) for t in test_m["txt"]}
    test_files = {x.split("_arctic_")[-1] for x in test_ids if "_arctic_" in x}

    print(f"[load] loading {O4_11K_PATH}...", flush=True)
    d4 = torch.load(O4_11K_PATH, map_location="cpu", weights_only=False, mmap=True)
    by_grp = {}
    for t in d4:
        tid = t["id"]
        if tid in test_ids:
            continue
        if "_arctic_" in tid and tid.split("_arctic_")[-1] in test_files:
            continue
        ans = (t.get("a") or "").strip()
        q = (t.get("q") or "").strip()
        if not ans or len(ans) < 12 or len(ans) > 260:
            continue
        if "Transcript: " in ans and clean_txt(ans.split("Transcript: ")[-1]) in test_clean:
            continue
        if not (25 <= len(t["h_aut"]) <= 240):
            continue
        by_grp.setdefault(t["group"], []).append(
            dict(id=tid, group=t["group"], orig_q=q, orig_a=ans, n_frames=len(t["h_aut"]))
        )
    del d4

    for grp in by_grp:
        rng.shuffle(by_grp[grp])

    jobs = []

    # 1. Multi-Turn Agent Audio Investigation (72 candidates -> keep 60)
    mt_pool = (
        by_grp.get("paralinguistic_env_gate", [])[:25]
        + by_grp.get("music_instrument_style", [])[:25]
        + by_grp.get("mic_distance_ami", [])[:25]
    )
    rng.shuffle(mt_pool)
    for i, c in enumerate(mt_pool[:72]):
        lang = "zh" if i % 2 == 0 else "en"
        if lang == "zh":
            up = (
                "请先深入分析这段音频的内容、环境/声学特征和潜在异常点，调用 web_search 查询相关专业背景或排查方法，"
                "拿到检索结果后再给我一份完整的结构化分析与行动建议报告。"
            )
        else:
            up = (
                "Deeply analyze this audio clip's content, acoustic/environmental characteristics, and notable cues. "
                "Call web_search to look up relevant technical context or diagnostic guidance, and then synthesize a thorough structured report."
            )
        jobs.append(
            dict(
                job_id=f"mt_ana_{i:03d}",
                family="multiturn_investigate",
                lang=lang,
                expected_tool="web_search",
                multiturn=True,
                user_prompt=up,
                **c,
            )
        )

    # 2. Single-Turn Audio Memo / QA + write_note (84 candidates -> keep 70)
    st_tool_pool = (
        by_grp.get("mic_distance_ami", [])[25:55]
        + by_grp.get("dialect_accent_multilingual", [])[:30]
        + by_grp.get("prosody_emotion", [])[:30]
    )
    rng.shuffle(st_tool_pool)
    for i, c in enumerate(st_tool_pool[:84]):
        lang = "zh" if i % 2 == 0 else "en"
        if lang == "zh":
            up = (
                "请对这段录音进行多维度音频分析（核心内容、说话人情绪/口音、声学环境与可信度），"
                "经过充分思考后调用 write_note 把结构化纪要与质检结论归档。"
            )
        else:
            up = (
                "Perform a multi-dimensional analysis of this recording (key content, speaker emotion/accent, acoustic conditions, and reliability), "
                "reason carefully, and archive a structured summary using write_note."
            )
        jobs.append(
            dict(
                job_id=f"st_note_{i:03d}",
                family="analysis_write_note",
                lang=lang,
                expected_tool="write_note",
                multiturn=False,
                user_prompt=up,
                **c,
            )
        )

    # 3. Single-Turn Deep 3D Audio Analysis Report (NO tool, 84 candidates -> keep 70)
    l2_all = []
    for g in ("l2_Hindi", "l2_Mandarin", "l2_Spanish", "l2_Korean", "l2_Vietnamese", "l2_Arabic"):
        l2_all.extend(by_grp.get(g, [])[:10])
    st_pure_pool = (
        l2_all
        + by_grp.get("speaker_gender_timbre", [])[:25]
        + by_grp.get("prosody_emotion", [])[30:55]
    )
    rng.shuffle(st_pure_pool)
    for i, c in enumerate(st_pure_pool[:84]):
        lang = "zh" if i % 2 == 0 else "en"
        if lang == "zh":
            up = (
                "作为专业音频分析 Agent，请从【内容转写/概要】【声学与韵律特征】【口音/说话人画像】【潜在使用建议】四个维度"
                "深入分析这段音频并给出详尽报告。注意：仅做分析，不要调用任何工具。"
            )
        else:
            up = (
                "As an expert audio-analysis Agent, provide a thorough multi-section report covering "
                "(1) Content/Transcript, (2) Acoustic & Prosodic Cues, (3) Speaker/Accent Profile, and (4) Actionable Assessment. "
                "Do NOT call any tools."
            )
        jobs.append(
            dict(
                job_id=f"st_rep_{i:03d}",
                family="deep_pure_report",
                lang=lang,
                expected_tool=None,
                multiturn=False,
                user_prompt=up,
                **c,
            )
        )

    print(f"[select] prepared {len(jobs)} long-CoT candidate jobs across 3 families", flush=True)
    return jobs


def distill_one(job: dict) -> dict | None:
    teacher_sys = (
        SYS_PROMPT
        + "\nYou are listening directly to an audio clip. Respond naturally as if you heard the audio yourself. "
        "Never mention any 'provided text', 'transcript metadata', or 'annotations'. "
        "Think thoroughly and systematically before acting or answering."
    )
    teacher_user = (
        f"[Audio perception — treat as what you directly heard in the audio clip]\n"
        f"- Acoustic domain: {job['group']}\n"
        f"- Perceived content & characteristics: {job['orig_a']}\n\n"
        f"[User request]\n{job['user_prompt']}"
    )
    messages = [
        {"role": "system", "content": teacher_sys},
        {"role": "user", "content": teacher_user},
    ]
    try:
        msg1, u1 = call_qwen4(messages, max_tokens=1536, effort="high")
        r1 = (msg1.get("reasoning_content") or "").strip()
        c1 = (msg1.get("content") or "").strip()
        tcs1 = msg1.get("tool_calls") or []
        got1 = [tc["function"]["name"] for tc in tcs1]

        if len(r1) < 20:
            return None
        exp = job["expected_tool"]
        if exp is None and len(got1) > 0:
            return None
        if exp is not None and exp not in got1:
            return None
        if exp is None and len(c1) < 80:
            return None

        body1 = "\n".join([x for x in [c1, render_qwen4_tool_calls(tcs1) if tcs1 else ""] if x]).strip()
        turn1_target = f"<think>{r1}</think>{body1}"
        if has_meta_leak(turn1_target):
            return None

        turns = [dict(role="assistant", target=turn1_target, reasoning=r1, content=c1, tool_calls=tcs1)]
        total_completion_tokens = int(u1.get("completion_tokens", 0))

        # Turn 2 for multi-turn investigation trajectories!
        if job["multiturn"] and tcs1:
            tc0 = tcs1[0]
            q_arg = tc0["function"].get("arguments", "{}")
            sim_result = (
                f"Search results for {q_arg}:\n"
                f"1. Acoustic & signal reference: Features consistent with {job['group']} ({job['orig_a'][:120]}). "
                f"Recommended checks: verify SNR, mic distance, spectral clarity, and contextual intent before downstream automation.\n"
                f"2. Best practice: Combine acoustic cue verification with structured logging and human-in-the-loop confirmation for ambiguous audio."
            )
            messages.append(
                {
                    "role": "assistant",
                    "reasoning_content": r1,
                    "content": c1 or None,
                    "tool_calls": tcs1,
                }
            )
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc0.get("id", "call_1"),
                    "name": tc0["function"]["name"],
                    "content": sim_result,
                }
            )
            msg2, u2 = call_qwen4(messages, max_tokens=1536, effort="high")
            r2 = (msg2.get("reasoning_content") or "").strip()
            c2 = (msg2.get("content") or "").strip()
            if len(c2) < 80 or has_meta_leak(r2 + c2):
                return None
            turn2_target = f"<think>{r2}</think>{c2}"
            turns.append(dict(role="tool", name=tc0["function"]["name"], content=sim_result))
            turns.append(dict(role="assistant", target=turn2_target, reasoning=r2, content=c2, tool_calls=[]))
            total_completion_tokens += int(u2.get("completion_tokens", 0))

        out = dict(job)
        out["turns"] = turns
        out["total_completion_tokens"] = total_completion_tokens
        out["oracle_target"] = turn1_target
        out["oracle_tool_names"] = got1
        return out
    except Exception:
        return None


def main():
    jobs = select_real_clips()
    t0 = time.time()
    kept = []
    rejected = 0
    stream_path = OUT_PATH.with_suffix(".jsonl")
    print(f"[distill] running single-stream Qwen4-35B (:8100, workers=1, high effort, max_tokens=1536) on {len(jobs)} jobs...", flush=True)
    with open(stream_path, "w", encoding="utf-8") as sf_out:
        for idx, job in enumerate(jobs, 1):
            res = distill_one(job)
            if res is not None:
                kept.append(res)
                sf_out.write(json.dumps(res, ensure_ascii=False) + "\n")
                sf_out.flush()
            else:
                rejected += 1
            if idx % 5 == 0 or idx == len(jobs):
                avg_tok = sum(x["total_completion_tokens"] for x in kept) / max(1, len(kept))
                max_tok = max((x["total_completion_tokens"] for x in kept), default=0)
                print(
                    f"[distill] {idx}/{len(jobs)} kept={len(kept)} rejected={rejected} "
                    f"avg_tok={avg_tok:.0f} max_tok={max_tok} ({time.time()-t0:.1f}s)",
                    flush=True,
                )

    by_fam = {}
    for r in kept:
        by_fam.setdefault(r["family"], []).append(r)

    caps = {"multiturn_investigate": 60, "analysis_write_note": 70, "deep_pure_report": 70}
    final_items, stats = [], {}
    for fam, cap in caps.items():
        pool = by_fam.get(fam, [])[:cap]
        n_ev = max(1, round(len(pool) * 0.15))
        for i, item in enumerate(pool):
            item["split"] = "eval" if i < n_ev else "train"
            final_items.append(item)
        toks = [x["total_completion_tokens"] for x in pool]
        stats[fam] = dict(
            total=len(pool),
            train=len(pool) - n_ev,
            eval=n_ev,
            avg_tokens=round(sum(toks) / max(1, len(toks)), 1),
            max_tokens=max(toks, default=0),
        )

    report = dict(
        total=len(final_items),
        rejected_by_quality_gate=rejected,
        family_breakdown=stats,
        tools=TOOLS,
        sys_prompt=SYS_PROMPT,
        items=final_items,
    )
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print("\n=== LONG-COT QUALITY AUDIT SUMMARY ===", flush=True)
    print(json.dumps({"total": len(final_items), "rejected": rejected, "families": stats}, indent=2), flush=True)
    print(f"[saved] {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
