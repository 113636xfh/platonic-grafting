"""Run matched v5 isolated evaluation against E5 127.0.0.1:18105 (v5_sound_music bundle).

Reuses Astra's exact review_eval.py, expanded_slots.py, and expanded_run.py logic
and writes all outputs into results/q4_o4_agent/v5_eval/ (never overwriting expanded/).
"""

from __future__ import annotations

import base64
import io
import json
import subprocess
import sys
import time
import wave
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXPANDED = HERE.parents[1] / "results/q4_o4_agent/expanded"
DEST = HERE.parents[1] / "results/q4_o4_agent/v5_eval"
DEST.mkdir(parents=True, exist_ok=True)


def wait_18105():
    for _ in range(90):
        r = subprocess.run(
            ["ssh", "e5", "curl -sf http://127.0.0.1:18105/health"],
            capture_output=True, text=True,
        )
        if r.returncode == 0 and '"loaded": true' in r.stdout:
            print("[v5 eval] :18105 healthy:", r.stdout.strip(), flush=True)
            return
        time.sleep(2)
    raise TimeoutError(":18105 failed to become healthy")


def run_slots():
    out = DEST / "slots.jsonl"
    if out.is_file() and len(out.read_bytes().splitlines()) == 48:
        print("[v5 eval] reusing slots.jsonl", flush=True)
        return
    cases = json.loads((EXPANDED / "fixtures.json").read_bytes())
    clips = []
    for i in range(len(cases)):
        b = (EXPANDED / "slot_voice" / f"{i}.wav").read_bytes()
        with wave.open(io.BytesIO(b)) as w:
            assert w.getframerate() == 16000 and w.getsampwidth() == 2 and w.getnchannels() == 1
        clips.append(base64.b64encode(b).decode())
    remote = (
        (HERE / "review_eval.py").read_text(encoding="utf8")
        + "\nclips=" + repr(clips)
        + "\nfixtures=" + repr(cases)
        + """
policy='For direct voice requests, check the final intent and exact identifier before calling a tool. Apply corrections and ignore negated alternatives. If the user cancels, do not call any tool. Ask for clarification if the number is unclear.'
for i,(_,k,n) in enumerate(fixtures):
 for cond in (['base','verify'] if i%2 else ['verify','base']):
  history=[dict(role='system',content=policy)] if cond=='verify' else []
  run('slot',i,cond,[audio(base64.b64decode(clips[i]))],[k,n] if k else None,'low',True,history)
"""
    )
    print("[v5 eval 1/3] running Astra 24-item spoken self-correction/negation/cancel (48 reqs)...", flush=True)
    with out.open("wb", buffering=0) as f:
        subprocess.run(["ssh", "e5", "~/.venv/bin/python3 - slots"], input=remote.encode(), stdout=f, check=True)
    rows = [json.loads(l) for l in out.read_bytes().splitlines()]
    base_ok = sum(x["ok"] for x in rows if x["condition"] == "base")
    ver_ok = sum(x["ok"] for x in rows if x["condition"] == "verify")
    rc_cnt = sum(bool(x.get("thinking")) for x in rows if "error" not in x)
    print(f"  [slots] base={base_ok}/24 (v4: 14/24)  verify={ver_ok}/24 (v4: 18/24)  reasoning_nonempty={rc_cnt}/48", flush=True)


def run_mode(mode: str, expected_n: int):
    out = DEST / f"{mode}.jsonl"
    if out.is_file() and len(out.read_bytes().splitlines()) == expected_n:
        print(f"[v5 eval] reusing {mode}.jsonl", flush=True)
        return
    # Reuse exact extra block from expanded_run.py
    exp_src = (HERE / "expanded_run.py").read_text(encoding="utf8")
    extra = exp_src.split('extra = r"""', 1)[1].split('"""', 1)[0]
    src = (
        (HERE / "review_eval.py")
        .read_text(encoding="utf8")
        .replace(
            "    print(json.dumps(rec,",
            '    if mode=="raw300": rec.update(details)\n    print(json.dumps(rec,',
        )
    )
    print(f"[v5 eval] running {mode} ({expected_n} reqs)...", flush=True)
    with out.open("wb", buffering=0) as f:
        subprocess.run(
            ["ssh", "e5", "cd ~/o4_agent_pilot && OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 ~/.venv/bin/python3 - " + mode],
            input=(src + "\n" + extra).encode(),
            stdout=f,
            check=True,
        )
    rows = [json.loads(l) for l in out.read_bytes().splitlines()]
    print(f"  [{mode}] done: n={len(rows)} errors={sum('error' in r for r in rows)}", flush=True)


def summarize():
    sys.path.insert(0, str(HERE))
    from expanded_score import paired, stats, final_letter
    import re
    from collections import Counter

    def rd(name):
        return [json.loads(l) for l in (DEST / f"{name}.jsonl").read_bytes().splitlines()]

    sl = rd("slots")
    ob = rd("heldout")
    raw = rd("raw300")
    rep = {
        "slots": {
            "base": sum(x["ok"] for x in sl if x["condition"] == "base"),
            "verify": sum(x["ok"] for x in sl if x["condition"] == "verify"),
            "errors": sum("error" in x for x in sl),
            "thinking": sum(bool(x.get("thinking")) for x in sl if "error" not in x),
        },
        "obqa": paired(ob, "effort", "off", "low"),
        "obqa_off": stats([x for x in ob if x["effort"] == "off"]),
        "obqa_low": stats([x for x in ob if x["effort"] == "low"]),
    }
    for k in ("music", "sound", "speech", "all"):
        items = [x for x in raw if k == "all" or x["task"] == k]
        res = paired(items, "condition", "blind", "match")
        res.update(stats(items))
        rep[f"mmau_{k}"] = res

    (DEST / "scores.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== V5 ISOLATED EVAL SUMMARY ===", flush=True)
    print(json.dumps(rep, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    wait_18105()
    run_slots()
    run_mode("heldout", 200)
    run_mode("raw300", 600)
    summarize()
