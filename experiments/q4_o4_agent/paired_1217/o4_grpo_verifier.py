"""Shared exact verifier, OpenAI caller, and Qwen4 target serializer for 6h Online GRPO."""
from __future__ import annotations

import base64
import json
import re
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

from strict import extract_letter, strict_args_match, extract_tool_calls, score_response

def serialize_target(msg: dict, effort: str) -> str:
    """Reconstruct exact Qwen4 training target string matching o4_v5_lora_sft.py."""
    content = (msg.get("content") or "").strip()
    reasoning = (msg.get("reasoning_content") or "").strip()
    tcs = extract_tool_calls(msg)

    parts = []
    if effort == "low":
        parts.append(f"<think>\n{reasoning}\n</think>")
    if content:
        parts.append(content)
    if tcs and "<tool_call>" not in content:
        for fn, args in tcs:
            tc_lines = ["<tool_call>", f"<function={fn}>"]
            for k, v in (args or {}).items():
                val_s = json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else str(v)
                tc_lines.append(f"<parameter={k}>\n{val_s}\n</parameter>")
            tc_lines.append("</function>")
            tc_lines.append("</tool_call>")
            parts.append("\n".join(tc_lines))
    return "\n".join(parts).strip()


def call_chat(
    url: str,
    item: dict,
    *,
    temperature: float = 0.0,
    top_p: float = 0.95,
    max_tokens: int | None = None,
    text_only: bool = False,
    timeout: int = 90,
) -> tuple[dict, str]:
    msgs = []
    if item.get("sys_prompt"):
        msgs.append({"role": "system", "content": item["sys_prompt"]})

    if text_only:
        tr = item.get("transcript", "")
        up = item.get("user_prompt", "")
        txt = f"[Spoken user audio transcript]: {tr}" + (f"\n{up}" if up else "")
        msgs.append({"role": "user", "content": txt})
    else:
        b64 = base64.b64encode(open(item["wav_path"], "rb").read()).decode("ascii")
        user_content: list[dict] = [
            {"type": "input_audio", "input_audio": {"data": b64, "format": "wav"}}
        ]
        if item.get("user_prompt"):
            user_content.append({"type": "text", "text": item["user_prompt"]})
        msgs.append({"role": "user", "content": user_content})

    mt = max_tokens or item.get("max_tokens") or (24 if item.get("effort") == "off" else 220)
    payload: dict[str, Any] = {
        "model": "qwen4-35b-a3b-ud-q4_k_xl",
        "messages": msgs,
        "reasoning_effort": item.get("effort", "low"),
        "max_tokens": mt,
        "temperature": temperature,
    }
    if temperature > 0:
        payload["top_p"] = top_p
    if item.get("tools"):
        payload["tools"] = item["tools"]

    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        d = json.loads(resp.read().decode("utf-8"))
    ch = d["choices"][0]
    return ch["message"], ch.get("finish_reason", "")


def eval_canary(url: str, canary_items: list[dict], max_workers: int = 4) -> dict:
    """Run the 6-direction canary in parallel (~55s on :18101 p=4)."""
    by_grp: dict[str, list[bool]] = {}
    errors = 0

    def _one(it):
        try:
            msg, fr = call_chat(url, it, temperature=0.0, max_tokens=it.get("max_tokens", 192), timeout=150)
            _, ok, _ = score_response(it, msg, fr)
            return it["group"], ok, None
        except Exception as e:
            return it["group"], False, str(e)

    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = [ex.submit(_one, it) for it in canary_items]
        for f in as_completed(futs):
            grp, ok, err = f.result()
            if err:
                errors += 1
            by_grp.setdefault(grp, []).append(ok)

    summary = {}
    for g, vals in sorted(by_grp.items()):
        c = sum(vals)
        n = len(vals)
        summary[g] = {"ok": c, "n": n, "pct": round(100.0 * c / max(1, n), 1)}
    summary["_errors"] = errors
    # Composite score = mean percentage across all active groups
    pcts = [v["pct"] for k, v in summary.items() if isinstance(v, dict)]
    summary["_composite"] = round(sum(pcts) / max(1, len(pcts)), 2)
    return summary
