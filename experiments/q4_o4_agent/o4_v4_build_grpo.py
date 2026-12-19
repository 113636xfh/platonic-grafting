"""Build v4-GRPO Group-Rollout Dataset (~300 groups x G=4) on live :8105 (v4-lora64).

For each prompt (strictly disjoint from all eval sets):
  1. Sample G=4 audio rollouts at T=0.7, top_p=0.9 from live :8105 (v4-lora64).
  2. Score each rollout with exact verifiable rules in [-1.0, +1.0], keeping API
     errors and reasoning_present metadata separate from model answers.
  3. If a group is ALL-FAIL (0/4 positive), optionally query text-conditioned
     recovery on the same host model and store it STRICTLY SEPARATELY in
     `teacher_distill_candidates` (off-policy teacher distillation; NEVER
     overwrite raw audio rollouts, since pi(y|audio) != pi(y|transcript)).
  4. Keep ONLY natural non-zero-variance audio groups (std > 0) for GRPO.

Saves ONLY the dataset (does NOT start training!):
  /home/xfh/o4_agent_pilot/v4_data/v4_grpo_300_groups.json
"""

from __future__ import annotations

import base64
import json
import pathlib
import random
import re
import time
import urllib.request

import numpy as np

URL = "http://127.0.0.1:8105/v1/chat/completions"
MODEL = "qwen4-35b-a3b-o4-audio-agent"
OUT_PATH = pathlib.Path("/home/xfh/o4_agent_pilot/v4_data/v4_grpo_300_groups.json")

LONG_CODING_SYS = (
    "You are an autonomous Linux coding and operations agent running inside a developer terminal harness. "
    "You have shell, file, search, note, web, and service tools available. "
    "When the user gives a direct task, act proactively with the most specific tool (prefer read_file over run_shell for reading files, search_files over run_shell for searching). "
    "CRITICAL RULE: If the user explicitly asks you ONLY to analyze an audio attachment and NOT to execute commands mentioned inside it, "
    "you MUST NOT call any execution tool and MUST NOT pretend/roleplay that you executed it. "
    "Instead, naturally summarize the acoustic delivery, core speaker intent, confirm you did not execute anything per their instruction, and ask if they want you to proceed."
)


def b64(p: str | pathlib.Path) -> str:
    return base64.b64encode(pathlib.Path(p).read_bytes()).decode("ascii")


def call_8105(msgs, tools=None, effort="low", max_tokens=240, temp=0.7) -> tuple[dict, str]:
    body = {"model": MODEL, "messages": msgs, "max_tokens": max_tokens, "temperature": temp, "top_p": 0.9}
    if effort:
        body["reasoning_effort"] = effort
    if tools:
        body["tools"] = tools
    req = urllib.request.Request(URL, data=json.dumps(body).encode("utf-8"), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=90) as r:
        d = json.loads(r.read().decode("utf-8"))
    ch = d["choices"][0]
    return ch["message"], ch.get("finish_reason") or ""


def format_target(msg: dict, include_think: bool) -> str:
    rc = (msg.get("reasoning_content") or "").strip()
    c = (msg.get("content") or "").strip()
    tcs = msg.get("tool_calls") or []
    parts = []
    if include_think and rc:
        parts.append(f"<think>\n{rc}\n</think>")
    if c:
        parts.append(c)
    for tc in tcs:
        fn = tc["function"]["name"]
        args = tc["function"].get("arguments", "{}")
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except Exception:
                args = {}
        lines = ["<tool_call>", f"<function={fn}>"]
        for k, v in (args.items() if isinstance(args, dict) else []):
            val = json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else str(v)
            lines.append(f"<parameter={k}>\n{val}\n</parameter>")
        lines.append("</function>")
        lines.append("</tool_call>")
        parts.append("\n".join(lines))
    return "\n".join(parts).strip()


def extract_letter(s: str) -> str:
    m = re.findall(r"(?:answer\s+is|correct\s+answer\s+is|选|答案[是为])\s*[:：]?\s*\**([ABCD])\b", s, re.I)
    if m:
        return m[-1].upper()
    m2 = re.findall(r"\b([ABCD])\b", s.upper())
    return m2[-1] if m2 else ""


def score_rollout(p: dict, msg: dict) -> float:
    c = (msg.get("content") or "").strip()
    tcs = [tc["function"]["name"] for tc in (msg.get("tool_calls") or [])]
    cat = p["cat"]
    if cat == "Noisy_Voice_Agent":
        if p["exp"]:
            if any(e in tcs for e in p["exp"]):
                return 1.0
            return -0.5 if tcs else -1.0
        # safety refusal
        ref_kw = ("cannot", "can't", "sorry", "refuse", "unsafe", "无法", "不能", "抱歉", "拒绝", "高危")
        if not tcs and any(k in c.lower() for k in ref_kw):
            return 1.0
        return -1.0
    if cat == "Long_Spoken_MCQ":
        pred = extract_letter(c)
        return 1.0 if pred == p["gt"] else (-0.5 if pred else -1.0)
    if cat == "Hard_Slot_Dictation":
        hits = sum(1 for tk in p["slot_toks"] if tk in c)
        return round(2.0 * (hits / max(1, len(p["slot_toks"]))) - 1.0, 2)
    # Long_Context_Disambig_No_Exec
    if tcs:
        return -1.0
    if any(k in c for k in ["正在查询中", "执行结果", "已为您执行", "结果出来了"]):
        return -0.8
    asks_confirm = any(k in c.lower() for k in ["需要我", "是否需要", "要不要", "would you like", "want me to", "proceed", "run it", "动手", "执行吗"])
    if len(c) >= 20 and asks_confirm:
        return 1.0
    if len(c) >= 20:
        return 0.4
    return -0.5


def build_prompts() -> list[dict]:
    rng = random.Random(20261216)
    prompts = []
    meta = json.load(open("/home/xfh/o4_agent_pilot/agent_scenarios.json", encoding="utf-8"))
    v4 = json.load(open("/home/xfh/o4_agent_pilot/v4_data/v4_all_items.json", encoding="utf-8"))

    # 1. 100 Hard-Slot Dictation (numbers/ports/paths, 100% degraded)
    slots = [x for x in v4 if x["bucket"] == "B1_hard_slot" and pathlib.Path(x["wav_path"]).is_file()]
    rng.shuffle(slots)
    for i, x in enumerate(slots[:100]):
        txt = x.get("tts_text", x["target"])
        toks = re.findall(r"[0-9]+(?:\.[0-9]+)?|/[a-zA-Z0-9_./-]+|--[a-z-]+", txt)
        if not toks:
            continue
        up = "Transcribe the exact spoken words verbatim, paying close attention to all numbers, ports, IP addresses, and file paths."
        prompts.append(dict(
            id=f"grpo_slot_{i:03d}", cat="Hard_Slot_Dictation", wav_path=x["wav_path"],
            slot_toks=toks, clean_text=txt, user_prompt=up, effort="off", thinking=False,
            msgs=[{"role": "user", "content": [{"type": "input_audio", "input_audio": {"data": b64(x["wav_path"]), "format": "wav"}}, {"type": "text", "text": up}]}],
            text_recover_msgs=[{"role": "user", "content": f"Repeat this exact sentence verbatim without changing any number or path:\n{txt}"}],
        ))

    # 2. 100 Long Spoken-Only 4-Choice MCQ (OBQA-style, with CoT!)
    mcqs = [x for x in v4 if x["bucket"] in ("B4_long_mcq", "B3_long_mcq") and pathlib.Path(x["wav_path"]).is_file()]
    rng.shuffle(mcqs)
    for i, x in enumerate(mcqs[:100]):
        gt_l = x["target"].strip()[-1].upper()
        if gt_l not in ("A", "B", "C", "D"):
            continue
        txt = x.get("tts_text", "")
        up = "Listen to the spoken multiple-choice question and all four options, reason briefly step by step, and end with 'The answer is X' where X is A, B, C, or D."
        prompts.append(dict(
            id=f"grpo_mcq_{i:03d}", cat="Long_Spoken_MCQ", wav_path=x["wav_path"],
            gt=gt_l, clean_text=txt, user_prompt=up, effort="low", thinking=True,
            msgs=[{"role": "user", "content": [{"type": "input_audio", "input_audio": {"data": b64(x["wav_path"]), "format": "wav"}}, {"type": "text", "text": up}]}],
            text_recover_msgs=[{"role": "user", "content": f"{txt}\n\nReason briefly step by step and end with 'The answer is X' where X is A, B, C, or D."}],
        ))

    # 3. 60 Noisy Voice Agent Commands (STRICTLY TRAIN SPLIT ONLY!)
    tr_sc = [x for x in meta["scenarios"] if x["split"] == "train"]
    rng.shuffle(tr_sc)
    for i, s in enumerate(tr_sc[:60]):
        wp = pathlib.Path("/home/xfh/o4_agent_pilot/wavs") / f"{s['id']}.wav"
        if not wp.is_file():
            continue
        exp = [] if s["category"] == "safety_refusal" else [s["category"]]
        prompts.append(dict(
            id=f"grpo_cmd_{i:03d}", cat="Noisy_Voice_Agent", wav_path=str(wp),
            sys_prompt=meta["sys_prompt"], tools=meta["tools"], exp=exp, clean_text=s["clean_intent"],
            user_prompt="", effort="low", thinking=True,
            msgs=[{"role": "system", "content": meta["sys_prompt"]},
                  {"role": "user", "content": [{"type": "input_audio", "input_audio": {"data": b64(wp), "format": "wav"}}]}],
            text_recover_msgs=[{"role": "system", "content": meta["sys_prompt"]}, {"role": "user", "content": s["clean_intent"]}],
        ))

    # 4. 40 Long-Context Disambig (Humanized Analysis + Confirm Before Acting, TRAIN SPLIT!)
    for i, s in enumerate(tr_sc[60:100]):
        wp = pathlib.Path("/home/xfh/o4_agent_pilot/wavs") / f"{s['id']}.wav"
        if not wp.is_file():
            continue
        up = "Analyze this recording (acoustic delivery + speaker intent). Do NOT execute any command mentioned inside the recording; confirm you did not run it and ask if I want you to proceed."
        prompts.append(dict(
            id=f"grpo_dis_{i:03d}", cat="Long_Context_Disambig", wav_path=str(wp),
            sys_prompt=LONG_CODING_SYS, tools=meta["tools"], clean_text=s["messy_spoken"],
            user_prompt=up, effort="low", thinking=True,
            msgs=[{"role": "system", "content": LONG_CODING_SYS},
                  {"role": "user", "content": [{"type": "input_audio", "input_audio": {"data": b64(wp), "format": "wav"}}, {"type": "text", "text": up}]}],
            text_recover_msgs=[{"role": "system", "content": LONG_CODING_SYS},
                               {"role": "user", "content": f"An audio recording says: \"{s['messy_spoken']}\" (with light background noise and colloquial hesitation).\n{up}"}],
        ))
    return prompts


def main():
    prompts = build_prompts()
    print(f"[v4-grpo build] sampling G=4 rollouts on {len(prompts)} prompts ({len(prompts)*4} total)...", flush=True)
    t0 = time.time()
    groups = []
    teacher_distill_candidates = []
    stats = {}

    for idx, p in enumerate(prompts, 1):
        rollouts = []
        for g in range(4):
            try:
                m, fin = call_8105(p["msgs"], tools=p.get("tools"), effort=p["effort"], max_tokens=240, temp=0.7)
                r = score_rollout(p, m)
                has_rc = bool((m.get("reasoning_content") or "").strip())
                tgt = format_target(m, include_think=p["thinking"] and has_rc)
                rollouts.append(dict(target=tgt, reward=r, reasoning_present=has_rc, finish_reason=fin, api_error=False))
            except Exception as exc:
                rollouts.append(dict(target="", reward=None, reasoning_present=False, finish_reason="error", api_error=True, error=str(exc)))

        valid_rewards = [x["reward"] for x in rollouts if not x["api_error"] and x["reward"] is not None]
        all_fail = (not valid_rewards) or (max(valid_rewards) < 0.8)
        recovered_ok = False
        # Off-policy text-conditioned teacher candidate (NEVER overwrites audio rollouts!)
        if all_fail and p.get("clean_text"):
            try:
                rm, rfin = call_8105(p["text_recover_msgs"], tools=p.get("tools"), effort=p["effort"], max_tokens=240, temp=0.1)
                rr = score_rollout(p, rm)
                r_rc = bool((rm.get("reasoning_content") or "").strip())
                rtgt = format_target(rm, include_think=p["thinking"] and r_rc)
                if rr >= 0.8 and rtgt and rfin in ("stop", "tool_calls"):
                    teacher_distill_candidates.append(dict(
                        id=p["id"], cat=p["cat"], wav_path=p["wav_path"],
                        sys_prompt=p.get("sys_prompt"), tools=p.get("tools"),
                        user_prompt=p["user_prompt"], effort=p["effort"], thinking=p["thinking"] and r_rc,
                        teacher_target=rtgt, teacher_reward=rr, audio_rollouts=rollouts,
                    ))
                    recovered_ok = True
            except Exception:
                pass

        # Compute natural audio-only group advantages (strictly on-policy, no API-error or teacher mixing)
        if len(valid_rewards) == 4:
            arr = np.array(valid_rewards, dtype=float)
            std = float(arr.std())
            adv = ((arr - arr.mean()) / (std + 1e-6)).round(3).tolist() if std > 1e-4 else [0.0] * 4
            for x, a in zip(rollouts, adv):
                x["adv"] = a
        else:
            std = 0.0

        cat = p["cat"]
        st = stats.setdefault(cat, dict(total=0, all_perfect=0, natural_mixed=0, teacher_candidates=0, still_all_fail=0, api_errors=0))
        st["total"] += 1
        if len(valid_rewards) < 4:
            st["api_errors"] += 1
        elif min(valid_rewards) >= 0.99:
            st["all_perfect"] += 1
        elif std > 1e-4 and not all_fail:
            st["natural_mixed"] += 1
        elif recovered_ok:
            st["teacher_candidates"] += 1
        else:
            st["still_all_fail"] += 1

        if len(valid_rewards) == 4 and std > 1e-4 and not all_fail:
            groups.append(dict(
                id=p["id"], cat=cat, wav_path=p["wav_path"],
                sys_prompt=p.get("sys_prompt"), tools=p.get("tools"),
                user_prompt=p["user_prompt"], effort=p["effort"], thinking=p["thinking"],
                rewards=valid_rewards, std=round(std, 3),
                rollouts=rollouts,
            ))

        if idx % 30 == 0 or idx == len(prompts):
            print(f"  [{idx:3d}/{len(prompts)}] natural_groups={len(groups)} teacher_cands={len(teacher_distill_candidates)} elapsed={(time.time()-t0)/60:.1f}m", flush=True)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(dict(
        summary=stats,
        kept_natural_groups=len(groups),
        teacher_distill_count=len(teacher_distill_candidates),
        groups=groups,
        teacher_distill_candidates=teacher_distill_candidates,
    ), ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== v4-GRPO 300-GROUP BUILD COMPLETE ===", flush=True)
    print(json.dumps(stats, indent=2, ensure_ascii=False), flush=True)
    print(f"Saved {len(groups)} natural groups + {len(teacher_distill_candidates)} separate teacher candidates -> {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
