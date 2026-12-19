"""Hard Dataset Completeness Gate — prevents ANY capability bucket from being silently omitted.

Run before EVERY SFT round:
    python dataset_completeness_gate.py path/to/all_items.json

Exits with code 1 if ANY of the 12 mandatory capability axes or global thinking/language
ratios falls below its required floor.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

# 12 mandatory capability axes and minimum sample floors per training round
REQUIRED_AXES: dict[str, int] = {
    "en_asr_accent": 200,
    "zh_asr_dialect_emo": 150,
    "multilingual_fleurs": 100,
    "long_spoken_mcq_low": 150,
    "long_spoken_mcq_off": 80,
    "music_understanding": 300,
    "env_sound": 250,
    "agent_multi_tool": 200,
    "slot_self_correction_neg_cancel": 200,
    "disambig_no_exec": 60,
    "safety_refusal": 60,
    "pure_noise_refusal": 40,
}


def classify_item(x: dict) -> list[str]:
    """Map an item's bucket/metadata to one or more canonical capability axes."""
    b = (x.get("bucket") or "").lower()
    th = bool(x.get("thinking", False))
    axes = []

    if any(k in b for k in ("asr_l2", "fresh_l2", "l2arctic", "l2_asr")):
        axes.append("en_asr_accent")
    if any(k in b for k in ("asr_zh", "dia_zh", "kespeech", "emo_zh", "esd_emo")):
        axes.append("zh_asr_dialect_emo")
    if "fleurs" in b or "multilingual" in b:
        axes.append("multilingual_fleurs")
    if "long_mcq" in b or "spoken_mcq" in b:
        axes.append("long_spoken_mcq_low" if th else "long_spoken_mcq_off")
    if any(k in b for k in ("musicbench", "musiccaps", "music_fx")):
        axes.append("music_understanding")
    if any(k in b for k in ("fsd_sound", "vocalsound", "env_sound", "audiocap")):
        axes.append("env_sound")
    if any(k in b for k in ("speechfc", "v1_cmd", "slurp")):
        axes.append("agent_multi_tool")
    if "slot_" in b or "hard_slot" in b:
        axes.append("slot_self_correction_neg_cancel")
    if "disambig" in b:
        axes.append("disambig_no_exec")
    if "safety" in b:
        axes.append("safety_refusal")
    if "noise" in b:
        axes.append("pure_noise_refusal")
    return axes


def check_completeness(items: list[dict]) -> tuple[bool, dict]:
    counts = Counter()
    th_true = 0
    langs = Counter()
    for x in items:
        if bool(x.get("thinking", False)):
            th_true += 1
        langs[x.get("lang", "unknown")] += 1
        for ax in classify_item(x):
            counts[ax] += 1

    n = max(1, len(items))
    th_ratio = th_true / n
    failures = []
    for ax, floor in REQUIRED_AXES.items():
        got = counts.get(ax, 0)
        if got < floor:
            failures.append(f"MISSING/LOW {ax}: {got} < {floor}")
    if not (0.25 <= th_ratio <= 0.75):
        failures.append(f"THINKING_RATIO_OUT_OF_RANGE: {th_ratio:.1%} (require 25%..75%)")
    if langs["zh"] / n < 0.15:
        failures.append(f"ZH_RATIO_LOW: {langs['zh']/n:.1%} (< 15%)")
    if langs["en"] / n < 0.30:
        failures.append(f"EN_RATIO_LOW: {langs['en']/n:.1%} (< 30%)")

    report = {
        "total": len(items),
        "thinking_ratio": round(th_ratio, 3),
        "zh_ratio": round(langs["zh"] / n, 3),
        "en_ratio": round(langs["en"] / n, 3),
        "axes": {ax: {"count": counts.get(ax, 0), "floor": fl, "ok": counts.get(ax, 0) >= fl} for ax, fl in REQUIRED_AXES.items()},
        "failures": failures,
        "passed": len(failures) == 0,
    }
    return len(failures) == 0, report


def main():
    if len(sys.argv) < 2:
        print("Usage: python dataset_completeness_gate.py <manifest.json>")
        sys.exit(2)
    items = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    ok, rep = check_completeness(items)
    print(json.dumps(rep, indent=2, ensure_ascii=False))
    if not ok:
        print("\n[GATE FAILED] Refusing to start training until all missing axes are filled:", file=sys.stderr)
        for f in rep["failures"]:
            print("  -", f, file=sys.stderr)
        sys.exit(1)
    print("\n[GATE PASSED] All 12 capability axes and mode ratios satisfied.")


if __name__ == "__main__":
    main()
