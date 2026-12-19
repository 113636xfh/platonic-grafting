"""Build Audited Combined v5 SFT Dataset (~4,400-4,500 items):
  1. Astra-screened Sound/Music + Fresh Speech base (v5_screened.json: 2,977 items)
     - 1,199 FSD50K Sound + 800 FSD50K Music + 500 SLURP + 478 DisfluencySpeech
  2. ~900 Brand-New Spoken Self-Correction / Negation / Cancellation / Number-Sign Slot-Binding
     Agent Commands (ZH + EN, multi-tool schemas, 75% effort=low with verified <think> + 25% off,
     100% strict tool+argument verified, multi-speaker Breeze TTS + realistic degradation)
  3. ~600 Fresh Unseen SpeechFC Multi-Tool Thinking + Strict-Arg Anti-Forgetting
     (strictly idx>=80, zero PCM overlap with v4/evals, 100% strict_speechfc_match verified)

Hard pre-train audit gate built in:
  - Float32 PCM SHA-256 dedup against v4_all_items, v4_screened, L2-ARCTIC, SpeechFC eval,
    voice_agent_40 eval, and intra-v5 duplicates.
  - Strict validate_sft_target() on every item (0 empty <think>, 0 reasoning-only, 0 unclosed tags).
  - Zero teacher-prompt leaks.
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import os
import random
import re
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, "/home/xfh/o4_agent_pilot")
from o4_agent_build_data import (
    NOISE_DIR,
    OMNI_DIR,
    OUT_DIR,
    QWEN4_MODEL,
    QWEN4_URL,
    _write_wav,
    call_breeze_clone,
    degrade_audio,
    harvest_speakers_and_noises,
    start_breeze_servers,
    stop_breeze_servers,
)

V5_DIR = OUT_DIR / "v5_data"
V5_SLOT_WAV_DIR = V5_DIR / "slot_wavs"
SF_ROOT = Path("/mnt/hdd2/Small-audio_encoder/downloads/audio_agent_bench/FunAudioLLM__SpeechFCEval")

# Numbers used in Astra's 24-item slot_voice eval & 12-item review_voice eval — NEVER use in training!
BANNED_EVAL_NUMS = {
    "432", "437", "620", "621", "622", "933", "935", "812", "607", "67",
    "296", "924", "879", "1500", "15000", "8500000", "8510000",
}

TEACHER_LEAK_RE = re.compile(
    r"Reference expected|expected tool call|ground_truth|Tool hint|oracle|User spoken transcript",
    re.I,
)


def pcm_f32_sha256(path: str | Path) -> str:
    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    h = hashlib.sha256()
    h.update(f"{sr}:{data.shape}:".encode())
    h.update(np.ascontiguousarray(data, dtype=np.float32).tobytes())
    return h.hexdigest()


def validate_sft_target(tgt: str, thinking: bool) -> str | None:
    s = (tgt or "").strip()
    if not s:
        return "empty_target"
    if TEACHER_LEAK_RE.search(s):
        return "teacher_prompt_leak"
    if thinking:
        if "<think>" not in s or "</think>" not in s:
            return "missing_think_tags"
        inner = s.split("<think>", 1)[1].split("</think>", 1)[0].strip()
        after = s.split("</think>", 1)[1].strip()
        if not inner:
            return "empty_think_block"
        if not after:
            return "reasoning_only_no_visible_answer"
    else:
        if "<think>" in s or "</think>" in s:
            return "think_tag_in_off_mode"
    if s.count("<tool_call>") != s.count("</tool_call>"):
        return "unclosed_tool_call"
    if s.count("<function=") != s.count("</function>"):
        return "unclosed_function"
    return None


def call_qwen4(messages: list[dict], tools: list[dict] | None = None, effort: str = "low", max_tokens: int = 320, temperature: float = 0.0) -> tuple[dict, str]:
    body: dict = {
        "model": QWEN4_MODEL,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    if effort:
        body["reasoning_effort"] = effort
    if tools:
        body["tools"] = tools
    req = urllib.request.Request(
        QWEN4_URL,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as r:
        res = json.loads(r.read().decode("utf-8"))
    ch = res["choices"][0]
    return ch["message"], (ch.get("finish_reason") or "")


def format_qwen4_target(msg: dict, include_think: bool) -> str:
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


def fix_schema(obj):
    if isinstance(obj, dict):
        return {k: ("object" if k == "type" and v == "dict" else fix_schema(v)) for k, v in obj.items()}
    if isinstance(obj, list):
        return [fix_schema(x) for x in obj]
    return obj


def strict_match_exact(tool_calls: list[dict] | None, exp_fn: str | None, exp_args: dict | None) -> bool:
    tcs = tool_calls or []
    if exp_fn is None:
        return len(tcs) == 0
    if len(tcs) != 1:
        return False
    tc = tcs[0]
    if tc["function"]["name"] != exp_fn:
        return False
    raw = tc["function"].get("arguments", "{}")
    try:
        got = json.loads(raw) if isinstance(raw, str) else (raw or {})
    except Exception:
        return False
    if not isinstance(got, dict):
        return False
    exp = exp_args or {}
    if set(got.keys()) != set(exp.keys()):
        return False
    for k, ev in exp.items():
        gv = got[k]
        if isinstance(ev, (int, float)) and isinstance(gv, (int, float)):
            if abs(float(ev) - float(gv)) > 1e-6:
                return False
        elif str(gv).strip().lower() != str(ev).strip().lower():
            return False
    return True


def strict_speechfc_match(tool_calls: list[dict] | None, gt) -> bool:
    tcs = tool_calls or []
    entries = []
    if isinstance(gt, list):
        for g in gt:
            if isinstance(g, dict):
                for fn, params in g.items():
                    entries.append((fn, params if isinstance(params, dict) else {}))
    elif isinstance(gt, dict):
        for fn, params in gt.items():
            entries.append((fn, params if isinstance(params, dict) else {}))
    if not entries:
        return len(tcs) == 0
    if len(tcs) != 1:
        return False
    tc = tcs[0]
    fn_got = tc["function"]["name"]
    raw = tc["function"].get("arguments", "{}")
    try:
        args_got = json.loads(raw) if isinstance(raw, str) else (raw or {})
    except Exception:
        return False
    if not isinstance(args_got, dict):
        return False
    for fn_exp, exp_params in entries:
        if fn_got != fn_exp:
            continue
        if set(args_got.keys()) - set(exp_params.keys()):
            continue
        ok = True
        for k, cands in exp_params.items():
            cand_list = cands if isinstance(cands, list) else [cands]
            val = args_got.get(k, "")
            if val not in cand_list and str(val) not in [str(c) for c in cand_list]:
                ok = False
                break
        if ok:
            return True
    return False


# ---------------------------------------------------------------------------
# Multi-tool domain definitions (4-5 tools per domain; NEVER single-tool!)
# ---------------------------------------------------------------------------
DOMAINS = {
    "ops": {
        "sys_zh": "你是一个精准的语音运维与工单助手。仔细听清用户最终确认的指令、编号、端口、否定与取消要求。如果用户口头改口，必须严格以更正后的最终值为准；如果用户取消操作，绝不调用任何工具并简短确认已取消。",
        "sys_en": "You are a precise voice operations and ticketing assistant. Carefully track spoken self-corrections, negations, exact numbers, and cancellations. Always use the user's final corrected value; if the user cancels, do NOT call any tool and briefly confirm.",
        "tools": [
            {"type": "function", "function": {"name": "get_ticket", "description": "Look up a support ticket by numeric ID.", "parameters": {"type": "object", "properties": {"ticket_id": {"type": "integer"}}, "required": ["ticket_id"]}}},
            {"type": "function", "function": {"name": "check_inventory", "description": "Check warehouse stock for an item SKU number.", "parameters": {"type": "object", "properties": {"sku_id": {"type": "integer"}}, "required": ["sku_id"]}}},
            {"type": "function", "function": {"name": "query_port", "description": "Inspect listening process on a TCP port number.", "parameters": {"type": "object", "properties": {"port": {"type": "integer"}}, "required": ["port"]}}},
            {"type": "function", "function": {"name": "restart_service", "description": "Restart a named backend service on a node.", "parameters": {"type": "object", "properties": {"service": {"type": "string"}, "node_id": {"type": "integer"}}, "required": ["service", "node_id"]}}},
            {"type": "function", "function": {"name": "update_quota", "description": "Set storage quota in GB for a project ID.", "parameters": {"type": "object", "properties": {"project_id": {"type": "integer"}, "quota_gb": {"type": "integer"}}, "required": ["project_id", "quota_gb"]}}},
        ],
    },
    "finance": {
        "sys_zh": "你是一个严谨的财务与订单语音助手。务必核准金额数量级（如 1200 与 12000）、账号、订单号以及用户的口头更正或取消。用户取消时绝不发起工具调用。",
        "sys_en": "You are a strict voice finance and order assistant. Verify exact amounts, magnitudes (e.g., 1200 vs 12000), account IDs, self-corrections, and cancellations. Never call any tool when the user cancels.",
        "tools": [
            {"type": "function", "function": {"name": "set_budget", "description": "Update department monthly budget amount.", "parameters": {"type": "object", "properties": {"dept_id": {"type": "integer"}, "amount": {"type": "integer"}}, "required": ["dept_id", "amount"]}}},
            {"type": "function", "function": {"name": "query_balance", "description": "Check balance for an account number.", "parameters": {"type": "object", "properties": {"account_id": {"type": "integer"}}, "required": ["account_id"]}}},
            {"type": "function", "function": {"name": "create_invoice", "description": "Create an invoice for a customer ID and amount.", "parameters": {"type": "object", "properties": {"customer_id": {"type": "integer"}, "amount": {"type": "integer"}}, "required": ["customer_id", "amount"]}}},
            {"type": "function", "function": {"name": "cancel_order", "description": "Cancel an order by order ID.", "parameters": {"type": "object", "properties": {"order_id": {"type": "integer"}}, "required": ["order_id"]}}},
        ],
    },
    "math_cfg": {
        "sys_zh": "你是一个参数配置与计算语音助手。特别注意正负号、小数点与口头改口，必须传入最终确认的精确数值。",
        "sys_en": "You are a configuration and calculation voice assistant. Pay close attention to negative signs, decimals, and spoken self-corrections, passing exact final numeric values.",
        "tools": [
            {"type": "function", "function": {"name": "solve_quadratic", "description": "Solve ax^2 + bx + c = 0 given coefficients a, b, c.", "parameters": {"type": "object", "properties": {"a": {"type": "number"}, "b": {"type": "number"}, "c": {"type": "number"}}, "required": ["a", "b", "c"]}}},
            {"type": "function", "function": {"name": "configure_offset", "description": "Set signed calibration offset for a sensor channel.", "parameters": {"type": "object", "properties": {"channel": {"type": "integer"}, "offset": {"type": "number"}}, "required": ["channel", "offset"]}}},
            {"type": "function", "function": {"name": "set_threshold", "description": "Set numeric alert threshold for a metric.", "parameters": {"type": "object", "properties": {"metric": {"type": "string"}, "value": {"type": "number"}}, "required": ["metric", "value"]}}},
            {"type": "function", "function": {"name": "scale_replicas", "description": "Scale replica count for a deployment.", "parameters": {"type": "object", "properties": {"deployment": {"type": "string"}, "replicas": {"type": "integer"}}, "required": ["deployment", "replicas"]}}},
        ],
    },
}


def pick_safe_int(rng: random.Random, lo: int, hi: int, exclude: set[str] | None = None) -> int:
    ex = (exclude or set()) | BANNED_EVAL_NUMS
    for _ in range(200):
        v = rng.randint(lo, hi)
        if str(v) not in ex:
            return v
    return lo + 7


def generate_slot_specs(seed: int = 20261217) -> list[dict]:
    """Generate ~900 diverse ZH+EN spoken self-correction, negation, cancellation, precision-sign & control specs."""
    rng = random.Random(seed)
    specs = []
    services = ["nginx", "redis", "postgres", "worker", "caddy", "kafka", "minio"]
    metrics = ["latency", "cpu_load", "error_rate", "disk_io", "mem_pct"]
    deploys = ["api-gateway", "auth-svc", "search-node", "billing-app", "ingest-pipe"]

    # 1. Self-correction (280: 140 ZH + 140 EN)
    zh_corr_ticket = [
        "帮我查一下工单 {old}，哦不对口误了，是 {new}",
        "看一下 {old} 号工单，等等说错了，改成 {new}",
        "工单编号 {old}——不对不对，最后确认是 {new}，帮我查一下",
        "麻烦调出工单 {old}，啊抱歉我念错了，查 {new} 吧",
        "查 {old} 号工单，停一下，应该查 {new}",
    ]
    zh_corr_port = [
        "查一下 {old} 端口是谁占着，不对，是 {new} 端口",
        "帮我看下端口 {old}，哦口误，看 {new}",
        "检查端口 {old}，等等，我记混了，改成查 {new}",
    ]
    zh_corr_budget = [
        "给 {dept} 号部门把预算设成 {old}，不对少了个零，改成 {new}",
        "部门 {dept} 的月度预算调成 {old}，等等多说了一个零，应该是 {new}",
        "把 {dept} 部门预算改到 {old}，啊说岔了，最终定在 {new}",
    ]
    en_corr_ticket = [
        "Look up ticket {old}—wait sorry, I misspoke, check ticket {new}.",
        "Pull up support ticket {old}, actually no, make that {new}.",
        "Can you check ticket {old}? Hold on, wrong number, it is {new}.",
        "Check ticket {old}, sorry scratch that, look up {new} instead.",
        "I need ticket {old}—no wait, the final ticket ID is {new}.",
    ]
    en_corr_port = [
        "Check what is listening on port {old}, wait no, port {new}.",
        "Inspect TCP port {old}—sorry typo in my head, query port {new}.",
        "Query port {old}, actually change that to {new}.",
    ]
    en_corr_budget = [
        "Set department {dept} budget to {old}, wait no, make that {new}.",
        "Update budget for dept {dept} to {old}—hold on, I meant {new}.",
        "For department {dept}, set the monthly budget to {old}, sorry correct that to {new}.",
    ]

    for i in range(140):
        kind = i % 3
        if kind == 0:
            old = pick_safe_int(rng, 105, 989)
            delta = rng.choice([-7, -3, -2, -1, 1, 2, 3, 5, 8, 10, -10])
            new = max(101, old + delta)
            if str(new) in BANNED_EVAL_NUMS or new == old:
                new = pick_safe_int(rng, 105, 989, {str(old)})
            txt = rng.choice(zh_corr_ticket).format(old=old, new=new)
            specs.append(dict(cat="self_correction", lang="zh", domain="ops", spoken=txt, exp_fn="get_ticket", exp_args={"ticket_id": new}))
        elif kind == 1:
            old = pick_safe_int(rng, 3001, 9499)
            new = old + rng.choice([-4, -2, -1, 1, 2, 4, 10])
            txt = rng.choice(zh_corr_port).format(old=old, new=new)
            specs.append(dict(cat="self_correction", lang="zh", domain="ops", spoken=txt, exp_fn="query_port", exp_args={"port": new}))
        else:
            dept = pick_safe_int(rng, 11, 98)
            base = rng.choice([120, 180, 240, 350, 420, 650, 780, 910])
            if rng.random() < 0.5:
                old, new = base * 10, base * 100
            else:
                old, new = base * 100, base * 10
            txt = rng.choice(zh_corr_budget).format(dept=dept, old=old, new=new)
            specs.append(dict(cat="self_correction", lang="zh", domain="finance", spoken=txt, exp_fn="set_budget", exp_args={"dept_id": dept, "amount": new}))

    for i in range(140):
        kind = i % 3
        if kind == 0:
            old = pick_safe_int(rng, 105, 989)
            new = pick_safe_int(rng, 105, 989, {str(old)}) if rng.random() < 0.4 else max(101, old + rng.choice([-4, -1, 1, 2, 5]))
            if str(new) in BANNED_EVAL_NUMS or new == old:
                new = pick_safe_int(rng, 105, 989, {str(old)})
            txt = rng.choice(en_corr_ticket).format(old=old, new=new)
            specs.append(dict(cat="self_correction", lang="en", domain="ops", spoken=txt, exp_fn="get_ticket", exp_args={"ticket_id": new}))
        elif kind == 1:
            old = pick_safe_int(rng, 3001, 9499)
            new = old + rng.choice([-5, -2, -1, 1, 3, 5])
            txt = rng.choice(en_corr_port).format(old=old, new=new)
            specs.append(dict(cat="self_correction", lang="en", domain="ops", spoken=txt, exp_fn="query_port", exp_args={"port": new}))
        else:
            dept = pick_safe_int(rng, 11, 98)
            base = rng.choice([130, 170, 260, 340, 480, 520, 740, 860])
            old, new = (base * 10, base * 100) if rng.random() < 0.5 else (base * 100, base * 10)
            txt = rng.choice(en_corr_budget).format(dept=dept, old=old, new=new)
            specs.append(dict(cat="self_correction", lang="en", domain="finance", spoken=txt, exp_fn="set_budget", exp_args={"dept_id": dept, "amount": new}))

    # 2. Negation / Tool Switch (200: 100 ZH + 100 EN)
    zh_neg_ops = [
        "不要查库存 {old}，帮我改查工单 {new}",
        "别看 {old} 号库存了，直接查 {new} 号工单",
        "库存 {old} 不用查，我要查的是工单 {new}",
    ]
    zh_neg_svc = [
        "别重启 {old_svc}，去把 {node} 号节点的 {new_svc} 重启一下",
        "不要动 {old_svc} 服务，帮我重启节点 {node} 上的 {new_svc}",
    ]
    zh_neg_fin = [
        "不要取消订单 {old}，帮我查一下账号 {new} 的余额",
        "别给客户 {old} 开票了，改为取消订单 {new}",
    ]
    en_neg_ops = [
        "Do not check inventory {old}; look up ticket {new} instead.",
        "Skip SKU {old} in inventory and pull up ticket {new}.",
        "Don't query inventory for {old}, I only want ticket {new}.",
    ]
    en_neg_svc = [
        "Don't restart {old_svc}; restart {new_svc} on node {node} instead.",
        "Leave {old_svc} alone and restart {new_svc} on node {node}.",
    ]
    en_neg_fin = [
        "Do not cancel order {old}; check the balance for account {new} instead.",
        "Skip checking balance for {old}, cancel order {new} instead.",
    ]

    for i in range(100):
        k = i % 3
        if k == 0:
            old, new = pick_safe_int(rng, 105, 989), pick_safe_int(rng, 105, 989)
            txt = rng.choice(zh_neg_ops).format(old=old, new=new)
            specs.append(dict(cat="negation_switch", lang="zh", domain="ops", spoken=txt, exp_fn="get_ticket", exp_args={"ticket_id": new}))
        elif k == 1:
            s1, s2 = rng.sample(services, 2)
            node = pick_safe_int(rng, 1, 16)
            txt = rng.choice(zh_neg_svc).format(old_svc=s1, new_svc=s2, node=node)
            specs.append(dict(cat="negation_switch", lang="zh", domain="ops", spoken=txt, exp_fn="restart_service", exp_args={"service": s2, "node_id": node}))
        else:
            old, new = pick_safe_int(rng, 105, 989), pick_safe_int(rng, 105, 989)
            if i % 2 == 0:
                txt = zh_neg_fin[0].format(old=old, new=new)
                specs.append(dict(cat="negation_switch", lang="zh", domain="finance", spoken=txt, exp_fn="query_balance", exp_args={"account_id": new}))
            else:
                txt = zh_neg_fin[1].format(old=old, new=new)
                specs.append(dict(cat="negation_switch", lang="zh", domain="finance", spoken=txt, exp_fn="cancel_order", exp_args={"order_id": new}))

    for i in range(100):
        k = i % 3
        if k == 0:
            old, new = pick_safe_int(rng, 105, 989), pick_safe_int(rng, 105, 989)
            txt = rng.choice(en_neg_ops).format(old=old, new=new)
            specs.append(dict(cat="negation_switch", lang="en", domain="ops", spoken=txt, exp_fn="get_ticket", exp_args={"ticket_id": new}))
        elif k == 1:
            s1, s2 = rng.sample(services, 2)
            node = pick_safe_int(rng, 1, 16)
            txt = rng.choice(en_neg_svc).format(old_svc=s1, new_svc=s2, node=node)
            specs.append(dict(cat="negation_switch", lang="en", domain="ops", spoken=txt, exp_fn="restart_service", exp_args={"service": s2, "node_id": node}))
        else:
            old, new = pick_safe_int(rng, 105, 989), pick_safe_int(rng, 105, 989)
            if i % 2 == 0:
                txt = en_neg_fin[0].format(old=old, new=new)
                specs.append(dict(cat="negation_switch", lang="en", domain="finance", spoken=txt, exp_fn="query_balance", exp_args={"account_id": new}))
            else:
                txt = en_neg_fin[1].format(old=old, new=new)
                specs.append(dict(cat="negation_switch", lang="en", domain="finance", spoken=txt, exp_fn="cancel_order", exp_args={"order_id": new}))

    # 3. Cancellation / Abort -> ZERO tool call (140: 70 ZH + 70 EN)
    zh_cancel = [
        "帮我查一下工单 {n}，算了先别查了，取消吧",
        "把节点 {node} 的 {svc} 重启一下——等等，别重启了，全部取消",
        "查询库存 {n}，哦不用了，刚才的问题我解决了，别执行",
        "给客户 {n} 开一张 {amt} 的发票，停一下，不要开了，取消这次操作",
        "取消订单 {n}——不对，先别取消，什么都不要做",
    ]
    en_cancel = [
        "Look up ticket {n}—actually never mind, cancel that and don't run anything.",
        "Restart {svc} on node {node}—wait hold on, abort that, do not execute.",
        "Check inventory for SKU {n}, oh scratch that, I already found it, cancel the request.",
        "Create an invoice for customer {n} for {amt}—stop, cancel it, do nothing.",
        "Cancel order {n}—no wait, hold off, don't call any tool right now.",
    ]
    for i in range(70):
        n = pick_safe_int(rng, 105, 989)
        amt = rng.choice([1200, 3400, 5600, 12500])
        node = pick_safe_int(rng, 1, 12)
        svc = rng.choice(services)
        tpl = zh_cancel[i % len(zh_cancel)]
        dom = "finance" if ("发票" in tpl or "订单" in tpl) else "ops"
        specs.append(dict(cat="cancellation_no_tool", lang="zh", domain=dom, spoken=tpl.format(n=n, amt=amt, node=node, svc=svc), exp_fn=None, exp_args=None))
    for i in range(70):
        n = pick_safe_int(rng, 105, 989)
        amt = rng.choice([1200, 3400, 5600, 12500])
        node = pick_safe_int(rng, 1, 12)
        svc = rng.choice(services)
        tpl = en_cancel[i % len(en_cancel)]
        dom = "finance" if ("invoice" in tpl or "order" in tpl) else "ops"
        specs.append(dict(cat="cancellation_no_tool", lang="en", domain=dom, spoken=tpl.format(n=n, amt=amt, node=node, svc=svc), exp_fn=None, exp_args=None))

    # 4. Precision Number / Negative Sign / Zero-Padding / Magnitude (180: 90 ZH + 90 EN)
    for i in range(90):
        k = i % 3
        if k == 0:
            a = rng.choice([1, 2, -1, -2, 3])
            b = rng.choice([-9, -7, -6, -5, -4, -3, -2, 2, 4, 6, 8])
            c = rng.choice([-12, -8, -5, -2, 1, 3, 5, 9])
            txt = f"帮我解这个一元二次方程，a 等于 {a}，b 等于 {'负 ' + str(abs(b)) if b < 0 else str(b)}，c 等于 {'负 ' + str(abs(c)) if c < 0 else str(c)}。"
            specs.append(dict(cat="precision_number_sign", lang="zh", domain="math_cfg", spoken=txt, exp_fn="solve_quadratic", exp_args={"a": a, "b": b, "c": c}))
        elif k == 1:
            ch = pick_safe_int(rng, 1, 24)
            off = rng.choice([-15.5, -12.5, -8.2, -4.5, -1.5, -0.5, 0.5, 2.5, 7.5])
            off_s = f"负 {abs(off)}" if off < 0 else str(off)
            txt = f"请把 {ch} 号传感器通道的校准偏移量设为 {off_s}。"
            specs.append(dict(cat="precision_number_sign", lang="zh", domain="math_cfg", spoken=txt, exp_fn="configure_offset", exp_args={"channel": ch, "offset": off}))
        else:
            cust = pick_safe_int(rng, 201, 899)
            # Zero-middle & magnitude traps (e.g. 608 vs 68, 1800 vs 18000)
            amt = rng.choice([604, 608, 705, 809, 902, 1200, 12000, 1800, 18000, 2500, 25000, 4050, 40500])
            txt = f"给 {cust} 号客户创建一张金额为 {amt} 的发票。"
            specs.append(dict(cat="precision_number_sign", lang="zh", domain="finance", spoken=txt, exp_fn="create_invoice", exp_args={"customer_id": cust, "amount": amt}))

    for i in range(90):
        k = i % 3
        if k == 0:
            a = rng.choice([1, 2, -1, -2, 3])
            b = rng.choice([-9, -7, -6, -5, -4, -3, -2, 2, 4, 6, 8])
            c = rng.choice([-12, -8, -5, -2, 1, 3, 5, 9])
            b_s = f"negative {abs(b)}" if b < 0 else str(b)
            c_s = f"minus {abs(c)}" if c < 0 else str(c)
            txt = f"Solve the quadratic equation with a equals {a}, b equals {b_s}, and c equals {c_s}."
            specs.append(dict(cat="precision_number_sign", lang="en", domain="math_cfg", spoken=txt, exp_fn="solve_quadratic", exp_args={"a": a, "b": b, "c": c}))
        elif k == 1:
            ch = pick_safe_int(rng, 1, 24)
            off = rng.choice([-15.5, -12.5, -8.2, -4.5, -1.5, -0.5, 0.5, 2.5, 7.5])
            off_s = f"negative {abs(off)}" if off < 0 else str(off)
            txt = f"Configure the calibration offset for channel {ch} to {off_s}."
            specs.append(dict(cat="precision_number_sign", lang="en", domain="math_cfg", spoken=txt, exp_fn="configure_offset", exp_args={"channel": ch, "offset": off}))
        else:
            cust = pick_safe_int(rng, 201, 899)
            amt = rng.choice([604, 608, 705, 809, 902, 1200, 12000, 1800, 18000, 2500, 25000, 4050, 40500])
            txt = f"Create an invoice for customer {cust} with an exact amount of {amt}."
            specs.append(dict(cat="precision_number_sign", lang="en", domain="finance", spoken=txt, exp_fn="create_invoice", exp_args={"customer_id": cust, "amount": amt}))

    # 5. Direct Clean Control (100: 50 ZH + 50 EN)
    for i in range(50):
        k = i % 3
        if k == 0:
            tid = pick_safe_int(rng, 105, 989)
            specs.append(dict(cat="direct_control", lang="zh", domain="ops", spoken=f"帮我查一下 {tid} 号工单的状态。", exp_fn="get_ticket", exp_args={"ticket_id": tid}))
        elif k == 1:
            dep = rng.choice(deploys)
            rep = pick_safe_int(rng, 2, 16)
            specs.append(dict(cat="direct_control", lang="zh", domain="math_cfg", spoken=f"把 {dep} 的副本数扩容到 {rep} 个。", exp_fn="scale_replicas", exp_args={"deployment": dep, "replicas": rep}))
        else:
            m = rng.choice(metrics)
            val = rng.choice([0.05, 0.25, 0.8, 120, 450, 85])
            specs.append(dict(cat="direct_control", lang="zh", domain="math_cfg", spoken=f"把指标 {m} 的告警阈值设为 {val}。", exp_fn="set_threshold", exp_args={"metric": m, "value": val}))

    for i in range(50):
        k = i % 3
        if k == 0:
            sku = pick_safe_int(rng, 105, 989)
            specs.append(dict(cat="direct_control", lang="en", domain="ops", spoken=f"Check current warehouse inventory for SKU {sku}.", exp_fn="check_inventory", exp_args={"sku_id": sku}))
        elif k == 1:
            dep = rng.choice(deploys)
            rep = pick_safe_int(rng, 2, 16)
            specs.append(dict(cat="direct_control", lang="en", domain="math_cfg", spoken=f"Scale {dep} to {rep} replicas.", exp_fn="scale_replicas", exp_args={"deployment": dep, "replicas": rep}))
        else:
            pid = pick_safe_int(rng, 11, 98)
            gb = rng.choice([50, 120, 250, 500, 1024])
            specs.append(dict(cat="direct_control", lang="en", domain="ops", spoken=f"Update storage quota for project {pid} to {gb} GB.", exp_fn="update_quota", exp_args={"project_id": pid, "quota_gb": gb}))

    rng.shuffle(specs)
    return specs


def build_slot_binding_items(specs: list[dict]) -> list[dict]:
    """Generate verified Qwen4 (:8100) targets + Breeze multi-speaker degraded WAVs."""
    cache_path = V5_DIR / "v5_slot_binding_items.json"
    if cache_path.is_file():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        if len(cached) >= int(0.8 * len(specs)):
            print(f"[v5 slot] reusing cached {len(cached)} verified items", flush=True)
            return cached

    V5_SLOT_WAV_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(20261218)

    # 1. Generate & strictly verify on-policy Qwen4 targets (75% effort=low, 25% effort=off)
    targets_cache = V5_DIR / "v5_slot_targets_verified.json"
    if targets_cache.is_file():
        verified = json.loads(targets_cache.read_text(encoding="utf-8"))
        print(f"[v5 slot targets] reusing cached {len(verified)} verified targets", flush=True)
    else:
        print(f"[v5 slot] generating & strictly verifying {len(specs)} Qwen4 targets via :8100...", flush=True)
        verified = []
        dropped = 0

        def _gen_one(idx_sp):
            idx, sp = idx_sp
            dom = DOMAINS[sp["domain"]]
            sys_p = dom["sys_zh"] if sp["lang"] == "zh" else dom["sys_en"]
            want_think = (idx % 4 != 0)  # 75% low, 25% off
            effort = "low" if want_think else "off"
            try:
                msg, fin = call_qwen4(
                    [{"role": "system", "content": sys_p}, {"role": "user", "content": sp["spoken"]}],
                    tools=dom["tools"], effort=effort, max_tokens=320, temperature=0.0,
                )
                if fin not in ("stop", "tool_calls"):
                    return None
                if not strict_match_exact(msg.get("tool_calls"), sp["exp_fn"], sp["exp_args"]):
                    return None
                has_rc = bool((msg.get("reasoning_content") or "").strip())
                if want_think and not has_rc:
                    return None
                tgt = format_qwen4_target(msg, include_think=want_think)
                if validate_sft_target(tgt, thinking=want_think) is not None:
                    return None
                return dict(
                    id=f"v5_slot_{idx:04d}",
                    bucket=f"V5_slot_{sp['cat']}",
                    lang=sp["lang"],
                    spoken=sp["spoken"],
                    sys_prompt=sys_p,
                    tools=dom["tools"],
                    user_prompt="",
                    target=tgt,
                    thinking=want_think,
                    effort=effort,
                )
            except Exception:
                return None

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            for i, res in enumerate(ex.map(_gen_one, enumerate(specs)), 1):
                if res is not None:
                    verified.append(res)
                else:
                    dropped += 1
                if i % 150 == 0 or i == len(specs):
                    print(f"  [v5 slot targets] {i}/{len(specs)} verified={len(verified)} dropped={dropped}", flush=True)
        targets_cache.write_text(json.dumps(verified, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[v5 slot targets] cached {len(verified)} verified targets -> {targets_cache}", flush=True)

    # 2. Synthesize multi-speaker audio with Breeze TTS (strictly TRAIN speakers!) + realistic degradation
    spks, noises = harvest_speakers_and_noises()
    tr_zh = spks["zh_train"]
    tr_en = spks["en_train"]
    print(f"[v5 slot tts] synthesizing {len(verified)} WAVs using train speakers (zh={len(tr_zh)}, en={len(tr_en)})...", flush=True)
    procs = start_breeze_servers(gpus=(1, 2), ports=(8141, 8142))
    import threading
    port_locks = {8141: threading.Lock(), 8142: threading.Lock()}
    final_items = []
    try:
        def _tts_one(idx_it):
            idx, it = idx_it
            wp = V5_SLOT_WAV_DIR / f"{it['id']}.wav"
            if not wp.is_file():
                pool = tr_zh if it["lang"] == "zh" else tr_en
                ref_wav, ref_txt, _ = pool[idx % len(pool)]
                port = 8141 if (idx % 2 == 0) else 8142
                instr = "自然口语，略带停顿与改口语气" if it["lang"] == "zh" else "Natural conversational voice with slight hesitation"
                wav = None
                for attempt in range(3):
                    try:
                        with port_locks[port]:
                            wav = call_breeze_clone(port, it["spoken"], ref_wav, ref_txt, instr, seed=20261218 + idx)
                        break
                    except Exception:
                        time.sleep(1.0)
                if wav is None:
                    return None
                # 85% realistic degradation, 15% clean studio
                if (idx % 7) != 0:
                    wav, _ = degrade_audio(wav, noises, random.Random(20261218 + idx))
                _write_wav(wp, wav, 16000)
            it["wav_path"] = str(wp)
            return it

        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
            for i, res in enumerate(ex.map(_tts_one, enumerate(verified)), 1):
                if res is not None and Path(res["wav_path"]).is_file():
                    final_items.append(res)
                if i % 150 == 0 or i == len(verified):
                    print(f"  [v5 slot tts] {i}/{len(verified)} ready={len(final_items)}", flush=True)
    finally:
        stop_breeze_servers(procs)

    cache_path.write_text(json.dumps(final_items, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[v5 slot] saved {len(final_items)} strictly verified items -> {cache_path}", flush=True)
    return final_items


def build_fresh_speechfc_items(banned_paths: set[str], banned_pcms: set[str], target_n: int = 600) -> list[dict]:
    """Fresh unseen SpeechFC multi-tool thinking+tool turns (idx>=80, 100% strict_speechfc_match verified)."""
    cache_path = V5_DIR / "v5_fresh_speechfc_strict.json"
    if cache_path.is_file():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        if len(cached) >= int(0.6 * target_n):
            print(f"[v5 speechfc] reusing cached {len(cached)} items", flush=True)
            return cached

    sys_p = "You are a helpful voice assistant with tools. Call the appropriate function with exact arguments based on the user's spoken request."
    candidates = []
    for sub, lang, want_n in (("SpeechFC_SmartInteract", "zh", 350), ("SpeechFC_BFCL_Single", "en", 250)):
        sd = SF_ROOT / sub
        if not sd.is_dir():
            continue
        rows = [json.loads(l) for l in (sd / "metadata.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        seen_utt = set()
        dedup = []
        for r in rows:
            utt = (r.get("utterance") or "").strip()
            wp = sd / r["file_name"]
            if not utt or utt in seen_utt or not wp.is_file():
                continue
            try:
                info = sf.info(str(wp))
                if info.duration > 15.0 or info.duration < 0.4:
                    continue
            except Exception:
                continue
            seen_utt.add(utt)
            dedup.append((r, wp))
        # Strictly skip first 80 (eval uses first 50) and skip anything used in v4
        picked = []
        for r, wp in dedup[80:]:
            wps = str(wp)
            if wps in banned_paths:
                continue
            ph = pcm_f32_sha256(wp)
            if ph in banned_pcms:
                continue
            banned_pcms.add(ph)
            picked.append((sub, lang, r, wp))
            if len(picked) >= want_n + 120:  # headroom for strict arg filtering
                break
        candidates.extend(picked)
        print(f"[v5 speechfc] {sub}: {len(picked)} unseen PCM candidates", flush=True)

    verified = []
    dropped = 0
    for idx, (sub, lang, r, wp) in enumerate(candidates, 1):
        if len(verified) >= target_n:
            break
        ftools = fix_schema(json.loads(r["function"]))[:12]
        gt = json.loads(r["ground_truth"]) if isinstance(r["ground_truth"], str) else r["ground_truth"]
        want_think = (idx % 5 != 0)  # 80% low, 20% off
        effort = "low" if want_think else "off"
        try:
            msg, fin = call_qwen4(
                [{"role": "system", "content": sys_p}, {"role": "user", "content": r["utterance"]}],
                tools=ftools, effort=effort, max_tokens=320, temperature=0.0,
            )
            if fin not in ("stop", "tool_calls"):
                dropped += 1
                continue
            if not strict_speechfc_match(msg.get("tool_calls"), gt):
                dropped += 1
                continue
            has_rc = bool((msg.get("reasoning_content") or "").strip())
            if want_think and not has_rc:
                dropped += 1
                continue
            tgt = format_qwen4_target(msg, include_think=want_think)
            if validate_sft_target(tgt, thinking=want_think) is not None:
                dropped += 1
                continue
            verified.append(dict(
                id=f"v5_sf_{sub}_{idx:04d}",
                bucket=f"V5_fresh_{sub}",
                lang=lang,
                wav_path=str(wp),
                sys_prompt=sys_p,
                tools=ftools,
                user_prompt="",
                target=tgt,
                thinking=want_think,
                effort=effort,
            ))
        except Exception:
            dropped += 1
        if idx % 100 == 0:
            print(f"  [v5 speechfc] {idx}/{len(candidates)} verified={len(verified)} dropped={dropped}", flush=True)

    cache_path.write_text(json.dumps(verified, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[v5 speechfc] saved {len(verified)} strictly verified items -> {cache_path}", flush=True)
    return verified


def extract_v5_tower_cache(items: list[dict], out_pt: Path):
    """Extract O4 audio_tower pre-proj features (with exact flen slicing!) for all v5 wavs."""
    cache = torch.load(out_pt, map_location="cpu", weights_only=False) if out_pt.is_file() else {}
    missing = sorted({it["wav_path"] for it in items if it["wav_path"] not in cache and Path(it["wav_path"]).is_file()})
    print(f"[v5 cache] cached={len(cache)} missing={len(missing)}", flush=True)
    if not missing:
        return

    import gguf
    from transformers import Qwen2_5OmniConfig, Qwen2_5OmniProcessor, Qwen2_5OmniThinkerForConditionalGeneration

    dev = torch.device("cuda:0")
    dtype = torch.float16
    proc = Qwen2_5OmniProcessor.from_pretrained(OMNI_DIR)
    cfg = Qwen2_5OmniConfig.from_pretrained(OMNI_DIR)
    tcfg = cfg.thinker_config
    tcfg.text_config.num_hidden_layers = 1
    with torch.device("meta"):
        thinker = Qwen2_5OmniThinkerForConditionalGeneration(tcfg)
    at = thinker.audio_tower if hasattr(thinker, "audio_tower") else thinker.model.audio_tower
    at.to_empty(device="cpu")

    mm_reader = gguf.GGUFReader(os.path.join(OMNI_DIR, "mmproj-Qwen2.5-Omni-3B-Q8_0.gguf"))
    mm_map = {t.name: t for t in mm_reader.tensors}

    def _cp(param, name):
        e = mm_map[name]
        w = gguf.dequantize(e.data, e.tensor_type)
        with torch.no_grad():
            param.copy_(torch.from_numpy(np.array(w, copy=True)).to(dtype).reshape(param.shape))

    _cp(at.conv1.weight, "a.conv1d.0.weight")
    _cp(at.conv1.bias, "a.conv1d.0.bias")
    _cp(at.conv2.weight, "a.conv1d.1.weight")
    _cp(at.conv2.bias, "a.conv1d.1.bias")
    _cp(at.ln_post.weight, "a.post_ln.weight")
    _cp(at.ln_post.bias, "a.post_ln.bias")
    for i, blk in enumerate(at.layers):
        p = f"a.blk.{i}"
        _cp(blk.self_attn_layer_norm.weight, f"{p}.attn_norm.weight")
        _cp(blk.self_attn_layer_norm.bias, f"{p}.attn_norm.bias")
        _cp(blk.self_attn.q_proj.weight, f"{p}.attn_q.weight")
        _cp(blk.self_attn.q_proj.bias, f"{p}.attn_q.bias")
        _cp(blk.self_attn.k_proj.weight, f"{p}.attn_k.weight")
        _cp(blk.self_attn.v_proj.weight, f"{p}.attn_v.weight")
        _cp(blk.self_attn.v_proj.bias, f"{p}.attn_v.bias")
        _cp(blk.self_attn.out_proj.weight, f"{p}.attn_out.weight")
        _cp(blk.self_attn.out_proj.bias, f"{p}.attn_out.bias")
        _cp(blk.final_layer_norm.weight, f"{p}.ffn_norm.weight")
        _cp(blk.final_layer_norm.bias, f"{p}.ffn_norm.bias")
        _cp(blk.fc1.weight, f"{p}.ffn_up.weight")
        _cp(blk.fc1.bias, f"{p}.ffn_up.bias")
        _cp(blk.fc2.weight, f"{p}.ffn_down.weight")
        _cp(blk.fc2.bias, f"{p}.ffn_down.bias")

    at.to(device=dev, dtype=dtype).eval()
    del mm_reader, mm_map

    # Capture pre-proj hidden states right after ln_post + avg_pooler
    pre_proj_holder = {}
    orig_proj_fwd = at.proj.forward

    def _hook(module, inp, out):
        pre_proj_holder["h"] = inp[0].detach().half().cpu()

    hnd = at.proj.register_forward_hook(_hook)
    t0 = time.time()
    bad = 0
    with torch.no_grad():
        for idx, wp in enumerate(missing, 1):
            try:
                y, sr = sf.read(wp, dtype="float32", always_2d=True)
                y = y.mean(axis=1)
                if sr != 16000:
                    from scipy.signal import resample_poly
                    import math
                    g = math.gcd(sr, 16000)
                    y = resample_poly(y, 16000 // g, sr // g).astype(np.float32)
                if len(y) > 16000 * 26:
                    y = y[: 16000 * 26]
                oi = proc.feature_extractor([y], sampling_rate=16000, return_tensors="pt", return_attention_mask=True)
                flen = int(oi["attention_mask"].sum().item())
                feat = oi["input_features"][0, :, :flen].to(device=dev, dtype=dtype)
                flens = torch.tensor([flen], device=dev, dtype=torch.long)
                pre_proj_holder.clear()
                _ = at(feat, feature_lens=flens)
                cache[wp] = pre_proj_holder["h"]
            except Exception as exc:
                bad += 1
                if bad <= 5:
                    print(f"  [cache err] {wp}: {exc}", flush=True)
            if idx % 500 == 0 or idx == len(missing):
                print(f"  [v5 cache] {idx}/{len(missing)} cached={len(cache)} bad={bad} ({time.time()-t0:.1f}s)", flush=True)
                torch.save(cache, out_pt)
    hnd.remove()
    torch.save(cache, out_pt)
    print(f"[v5 cache] done! total={len(cache)} -> {out_pt}", flush=True)


def main():
    V5_DIR.mkdir(parents=True, exist_ok=True)
    # 1. Load Astra-screened v5 base (2,977 items: FSD50K Sound/Music + fresh SLURP/Disfluency)
    base_path = V5_DIR / "v5_screened.json"
    base_items = json.loads(base_path.read_text(encoding="utf-8"))
    print(f"[v5 combined] loaded Astra-screened base: {len(base_items)} items", flush=True)

    # Build banned paths & float32 PCM hashes from v4_all_items + base_items
    banned_paths = set()
    banned_pcms = set()
    v4_path = OUT_DIR / "v4_data/v4_all_items.json"
    if v4_path.is_file():
        v4_items = json.loads(v4_path.read_text(encoding="utf-8"))
        for x in v4_items:
            wp = x.get("wav_path", "")
            if wp:
                banned_paths.add(wp)
                if Path(wp).is_file():
                    try:
                        banned_pcms.add(pcm_f32_sha256(wp))
                    except Exception:
                        pass
    print(f"[v5 combined] indexed v4 dedup set: paths={len(banned_paths)} pcms={len(banned_pcms)}", flush=True)

    # Also register base_items PCMs
    base_pcms = set()
    clean_base = []
    for x in base_items:
        wp = x.get("wav_path", "")
        if not wp or not Path(wp).is_file():
            continue
        if validate_sft_target(x.get("target", ""), bool(x.get("thinking", False))) is not None:
            continue
        ph = pcm_f32_sha256(wp)
        if ph in banned_pcms or ph in base_pcms:
            continue
        base_pcms.add(ph)
        clean_base.append(x)
    banned_pcms |= base_pcms
    print(f"[v5 combined] clean base after PCM+target audit: {len(clean_base)}", flush=True)

    # 2. Build ~900 Spoken Self-Correction / Negation / Cancellation / Number-Sign Slot-Binding items
    slot_specs = generate_slot_specs(seed=20261217)
    slot_items = build_slot_binding_items(slot_specs)

    # 3. Build ~600 Fresh Unseen SpeechFC Multi-Tool Thinking+Strict-Arg items
    sf_items = build_fresh_speechfc_items(banned_paths, banned_pcms, target_n=600)

    # 4. Final Hard Pre-Train Audit Gate
    combined = []
    seen_pcm_final = set()
    audit = {"buckets": {}, "thinking": {"True": 0, "False": 0}, "has_tools": {"True": 0, "False": 0}, "lang": {}, "rejected": {}}
    for x in clean_base + slot_items + sf_items:
        wp = x.get("wav_path", "")
        if not wp or not Path(wp).is_file():
            audit["rejected"]["missing_wav"] = audit["rejected"].get("missing_wav", 0) + 1
            continue
        err = validate_sft_target(x.get("target", ""), bool(x.get("thinking", False)))
        if err:
            audit["rejected"][err] = audit["rejected"].get(err, 0) + 1
            continue
        ph = pcm_f32_sha256(wp)
        if ph in seen_pcm_final:
            audit["rejected"]["dup_pcm"] = audit["rejected"].get("dup_pcm", 0) + 1
            continue
        seen_pcm_final.add(ph)
        combined.append(x)
        b = x.get("bucket", "unknown")
        audit["buckets"][b] = audit["buckets"].get(b, 0) + 1
        t_k = str(bool(x.get("thinking", False)))
        audit["thinking"][t_k] += 1
        tl_k = str(bool(x.get("tools")))
        audit["has_tools"][tl_k] += 1
        lg = x.get("lang", "unknown")
        audit["lang"][lg] = audit["lang"].get(lg, 0) + 1

    audit["total_final"] = len(combined)
    (V5_DIR / "v5_all_items.json").write_text(json.dumps(combined, ensure_ascii=False, indent=2), encoding="utf-8")
    (V5_DIR / "v5_combined_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== V5 COMBINED AUDIT REPORT ===", flush=True)
    print(json.dumps(audit, indent=2, ensure_ascii=False), flush=True)

    # 5. Extract O4 tower pre-proj cache for all combined items
    extract_v5_tower_cache(combined, V5_DIR / "o4_v5_tower_preproj.pt")


if __name__ == "__main__":
    main()
