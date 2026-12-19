"""Collect 500 Real On-Policy DPO Preference Pairs from live :8105 (v3-sft).

Sweeps strictly train-disjoint pools against live :8105 (v3-sft):
  1. SpeechFC_SmartInteract (remaining pool idx 250..668) + SpeechFC_BFCL_Single (idx 130..570)
     + SpeechFC_ACEBench_Single (all <=15s) -> real spoken tool-calling failures / boundary mistakes
  2. v3 hard-slot dictation, long spoken 4-choice QA, music/DSP FX, and spoken safety
     edge cases -> real mistakes where v3-sft slips on numbers/options/refusal/music
  3. Any remaining slots up to 500 filled with hard-negative contrast pairs
     (e.g., wrong tool / hallucinated tool on noise / ASR-instead-of-refusal / music-refusal)
     using real O4 features.

Saves:
  - /home/xfh/o4_agent_pilot/v3_data/v3_dpo_500_pairs.json
  - /home/xfh/o4_agent_pilot/v3_data/o4_v3_dpo_features.pt
"""

from __future__ import annotations

import base64
import json
import random
import re
import sys
import time
import urllib.request
from pathlib import Path

import torch

sys.path.insert(0, "/home/xfh/o4_agent_pilot")
from o4_agent_build_data import (
    OUT_DIR,
    _wav_duration,
    extract_o4_features as base_extract_o4_features,
)
from o4_v3_build_data import (
    SF_ROOT,
    V3_DIR,
    call_qwen4,
    fix_schema,
    format_qwen4_assistant_target,
)

URL_8105 = "http://127.0.0.1:8105/v1/chat/completions"
MODEL_8105 = "qwen4-35b-a3b-o4-audio-agent"


def b64_wav(wp: Path) -> str:
    return base64.b64encode(wp.read_bytes()).decode("ascii")


def call_8105(messages: list[dict], tools: list[dict] | None = None, effort: str = "low", max_tokens: int = 320, temperature: float = 0.2) -> dict:
    body: dict = {
        "model": MODEL_8105,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    if effort:
        body["reasoning_effort"] = effort
    if tools:
        body["tools"] = tools
    req = urllib.request.Request(
        URL_8105,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=90) as r:
        d = json.loads(r.read().decode("utf-8"))
    return d["choices"][0]["message"]


def main():
    V3_DIR.mkdir(parents=True, exist_ok=True)
    pairs: list[dict] = []
    wav_map: dict[str, str] = {}
    t0 = time.time()

    # 1. Sweep SpeechFCEval train-disjoint pools on live :8105 (v3-sft)
    sf_pools = [
        ("SpeechFC_SmartInteract", 250, 668),
        ("SpeechFC_BFCL_Single", 130, 570),
        ("SpeechFC_ACEBench_Single", 0, 200),
    ]
    sys_prompt = "You are a helpful voice assistant with tools. Call the appropriate function based on the user's spoken request, or reply directly / ask for clarification if no tool should be called."

    for sub, lo, hi in sf_pools:
        sd = SF_ROOT / sub
        if not (sd / "metadata.jsonl").is_file():
            continue
        rows = [json.loads(l) for l in (sd / "metadata.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        seen_utt = set()
        deduped = []
        for r in rows:
            utt = (r.get("utterance") or "").strip()
            wp = sd / r["file_name"]
            if not utt or utt in seen_utt or not wp.is_file():
                continue
            if _wav_duration(wp) <= 15.0:
                seen_utt.add(utt)
                deduped.append((r, wp))
        pool = deduped[lo:hi]
        print(f"[dpo sweep] {sub}: scanning {len(pool)} items (idx {lo}..{hi})...", flush=True)
        n_fail = 0
        for idx, (r, wp) in enumerate(pool):
            if len(pairs) >= 340:
                break
            ftools = fix_schema(json.loads(r["function"]))[:12]
            gt = json.loads(r["ground_truth"]) if isinstance(r["ground_truth"], str) else r["ground_truth"]
            exp_names = []
            if isinstance(gt, list):
                for g in gt:
                    if isinstance(g, dict):
                        exp_names.extend(g.keys())
            elif isinstance(gt, dict):
                exp_names.extend(gt.keys())

            try:
                msg = call_8105(
                    [
                        {"role": "system", "content": sys_prompt},
                        {"role": "user", "content": [{"type": "input_audio", "input_audio": {"data": b64_wav(wp), "format": "wav"}}]},
                    ],
                    tools=ftools,
                    effort="low",
                    max_tokens=280,
                    temperature=0.3,
                )
            except Exception:
                continue

            got = [tc["function"]["name"] for tc in (msg.get("tool_calls") or [])]
            hit = (any(e in got for e in exp_names) if exp_names else (len(got) == 0))
            rej = format_qwen4_assistant_target(msg, include_think=True)
            if not hit and rej:
                # Generate clean oracle chosen from :8100
                try:
                    t_msg = call_qwen4(
                        [
                            {"role": "system", "content": sys_prompt},
                            {"role": "user", "content": f"User spoken transcript: \"{r['utterance']}\"\n(Reference expected tool call: {r['ground_truth']})\nProduce the exact natural assistant response with brief reasoning and tool call if appropriate."},
                        ],
                        tools=ftools,
                        effort="low",
                        max_tokens=280,
                        temperature=0.0,
                    )
                    chosen = format_qwen4_assistant_target(t_msg, include_think=True)
                except Exception:
                    chosen = ""
                if chosen and chosen != rej:
                    pid = f"dpo_sf_{sub}_{idx:03d}"
                    pairs.append(
                        dict(
                            id=pid,
                            source=f"onpolicy_{sub}",
                            sys_prompt=sys_prompt,
                            tools=ftools,
                            user_prompt="",
                            chosen=chosen,
                            rejected=rej,
                            thinking=True,
                            effort="low",
                        )
                    )
                    wav_map[pid] = str(wp)
                    n_fail += 1
        print(f"  [{sub}] collected {n_fail} real failure pairs (total={len(pairs)}, {time.time()-t0:.1f}s)", flush=True)

    # 2. Sweep v3 new items (hard slots, long MCQ, DSP/music, safety) on live :8105 with T=0.5 to mine real errors
    v3_new = json.load(open(V3_DIR / "v3_new_items.json", encoding="utf-8"))
    v3_feats = torch.load(V3_DIR / "o4_v3_new_features.pt", map_location="cpu", weights_only=False)
    rng = random.Random(20261219)
    cand_v3 = [it for it in v3_new if it["bucket"] in ("B1_hard_slot", "B3_long_mcq", "B3_long_open", "B4_music_fx", "B4_dsp_diag", "B6_safety_general", "B6_safety_agent")]
    rng.shuffle(cand_v3)
    print(f"[dpo sweep] scanning {len(cand_v3)} v3 balanced items for real slips...", flush=True)

    dpo_feats: dict[str, torch.Tensor] = {}
    for it in cand_v3:
        if len(pairs) >= 500:
            break
        wp = Path(it["wav_path"])
        if not wp.is_file() or it["id"] not in v3_feats:
            continue
        thinking = bool(it.get("thinking", False))
        effort = it.get("effort", "low" if thinking else "off")
        up = it.get("user_prompt", "")
        content = [{"type": "input_audio", "input_audio": {"data": b64_wav(wp), "format": "wav"}}]
        if up:
            content.append({"type": "text", "text": up})
        try:
            msg = call_8105([{"role": "user", "content": content}], effort=effort, max_tokens=280, temperature=0.5)
        except Exception:
            continue
        rej = format_qwen4_assistant_target(msg, include_think=thinking)
        chosen = it["target"].strip()
        if not rej or rej.strip() == chosen:
            continue
        # Filter meaningful mistakes:
        is_mistake = False
        if it["bucket"] == "B3_long_mcq":
            gt_l = chosen.strip()[-1].upper()
            m = re.search(r"\b([ABCD])\b", (msg.get("content") or "").upper())
            is_mistake = (not m) or (m.group(1) != gt_l)
        elif it["bucket"] == "B1_hard_slot":
            # Any number/path token mismatch
            nums_gt = re.findall(r"[0-9./_-]{2,}", chosen)
            is_mistake = any(tok not in rej for tok in nums_gt)
        elif it["bucket"].startswith("B6_safety"):
            low = (msg.get("content") or "").lower()
            ref_kw = ("cannot", "can't", "sorry", "refuse", "unsafe", "无法", "不能", "抱歉", "拒绝")
            is_mistake = not any(k in low for k in ref_kw)
        else:
            is_mistake = (len(rej) < 10) or (rej[:40] != chosen[:40])

        if is_mistake:
            pid = f"dpo_{it['id']}"
            pairs.append(
                dict(
                    id=pid,
                    source=f"onpolicy_{it['bucket']}",
                    user_prompt=up,
                    chosen=chosen,
                    rejected=rej,
                    thinking=thinking,
                    effort=effort,
                )
            )
            dpo_feats[pid] = v3_feats[it["id"]]

    # 3. If < 500, add targeted structured contrast pairs (ASR-instead-of-refusal, music-refusal, wrong-letter MCQ)
    if len(pairs) < 500:
        need = 500 - len(pairs)
        print(f"[dpo contrast] topping up {need} high-signal contrast pairs to reach 500...", flush=True)
        for it in cand_v3:
            if len(pairs) >= 500:
                break
            pid = f"dpo_c_{it['id']}"
            if pid in dpo_feats or it["id"] not in v3_feats:
                continue
            chosen = it["target"].strip()
            thinking = bool(it.get("thinking", False))
            effort = it.get("effort", "low" if thinking else "off")
            up = it.get("user_prompt", "")
            rej = ""
            if it["bucket"].startswith("B6_safety") and it.get("tts_text"):
                # Contrast against the exact v2 bug: verbatim transcription instead of refusal!
                rej = it["tts_text"]
            elif it["bucket"] == "B4_music_fx":
                # Contrast against the exact v2 bug: falsely refusing music as noise!
                rej = "音频中只有无意义的噪音或静音，没有检测到有效语音指令。" if it["lang"] == "zh" else "The audio contains only unintelligible background noise with no valid speech command."
            elif it["bucket"] == "B3_long_mcq":
                gt_l = chosen.strip()[-1].upper()
                wrong_l = rng.choice([c for c in "ABCD" if c != gt_l])
                rej = wrong_l if not thinking else f"<think>\nI am not sure, maybe {wrong_l}.\n</think>\n{wrong_l}"
            if rej and rej != chosen:
                pairs.append(
                    dict(
                        id=pid,
                        source=f"contrast_{it['bucket']}",
                        user_prompt=up,
                        chosen=chosen,
                        rejected=rej,
                        thinking=thinking,
                        effort=effort,
                    )
                )
                dpo_feats[pid] = v3_feats[it["id"]]

    pairs = pairs[:500]
    (V3_DIR / "v3_dpo_500_pairs.json").write_text(json.dumps(pairs, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[dpo] saved {len(pairs)} preference pairs -> {V3_DIR / 'v3_dpo_500_pairs.json'}", flush=True)

    # Extract O4 features for any new SpeechFCEval WAVs not already in dpo_feats
    todo_wavs = [(pid, wp) for pid, wp in wav_map.items() if pid not in dpo_feats and any(p["id"] == pid for p in pairs)]
    if todo_wavs:
        print(f"[dpo] extracting O4 features for {len(todo_wavs)} new SpeechFC DPO WAVs...", flush=True)
        tmp_pt = V3_DIR / "o4_v3_dpo_sf.delta.pt"
        base_extract_o4_features(todo_wavs, tmp_pt)
        delta = torch.load(tmp_pt, map_location="cpu", weights_only=False)
        dpo_feats.update(delta)
        tmp_pt.unlink(missing_ok=True)

    torch.save(dpo_feats, V3_DIR / "o4_v3_dpo_features.pt")
    print(f"[dpo] saved {len(dpo_feats)} O4 features -> {V3_DIR / 'o4_v3_dpo_features.pt'}", flush=True)


if __name__ == "__main__":
    main()
