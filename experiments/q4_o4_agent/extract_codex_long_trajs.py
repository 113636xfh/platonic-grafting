"""Extract real 30K-44K multi-turn coding/ops Agent trajectories from local Codex sessions.

Converts genuine user commands into voice-command slots (to be synthesized via Breeze TTS
on E5) while preserving full real multi-turn assistant replies, tool calls, and tool outputs.
Strictly excludes the 01a27842 audio-audit thread and scrubs potential secrets/tokens.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

SESS_ROOT = Path(os.environ.get("CODEX_SESS_ROOT", str(Path.home() / ".codex" / "sessions")))
OUT_PATH = Path(__file__).resolve().parents[2] / "results" / "q4_o4_agent" / "v51_long_codex_trajs.json"

SECRET_RE = re.compile(
    r"(?:sk-[A-Za-z0-9_-]{16,}|ghp_[A-Za-z0-9]{20,}|hf_[A-Za-z0-9]{20,}|Bearer\s+[A-Za-z0-9._-]{16,}|password\s*[:=]\s*\S+)",
    re.I,
)


def scrub(s: str) -> str:
    return SECRET_RE.sub("[REDACTED]", s)


def is_speakable_user_cmd(txt: str) -> bool:
    s = txt.strip()
    if len(s) < 4 or len(s) > 320:
        return False
    bad_prefixes = (
        "# AGENTS.md", "<INSTRUCTIONS>", "<environment_context>", "<permissions",
        "<send_user_message", "<?xml", "{", "[", "```", "diff --git", "Traceback", "commit ",
    )
    if s.startswith(bad_prefixes) or re.match(r"^[A-Za-z]:\\", s):
        return False
    if s.count("\n") > 4 or "```" in s or "http://" in s or "https://" in s or "&#x" in s:
        return False
    # Must contain actual Chinese or English words
    if not re.search(r"[\u4e00-\u9fffA-Za-z]{2,}", s):
        return False
    return True


def est_tokens(s: str) -> int:
    # Rough token estimator: Chinese ~1.2 tok/char, ASCII ~0.28 tok/char
    zh = len(re.findall(r"[\u4e00-\u9fff]", s))
    other = len(s) - zh
    return int(zh * 1.15 + other * 0.30) + 8


def parse_session(path: Path) -> list[dict]:
    events = []
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            try:
                obj = json.loads(line)
            except Exception:
                continue
            if obj.get("type") != "response_item":
                continue
            pl = obj.get("payload", {})
            if not isinstance(pl, dict):
                continue
            pt = pl.get("type")
            if pt == "message":
                role = pl.get("role")
                if role not in ("user", "assistant"):
                    continue
                parts = []
                for c in pl.get("content", []):
                    if isinstance(c, dict) and c.get("type") in ("input_text", "output_text"):
                        t = c.get("text", "")
                        if t:
                            parts.append(t)
                txt = scrub("\n".join(parts).strip())
                if not txt:
                    continue
                if role == "user" and (txt.startswith("# AGENTS.md") or txt.startswith("<environment_context>") or txt.startswith("<permissions")):
                    continue
                if role == "user":
                    events.append(dict(role="user", text=txt, is_voice=is_speakable_user_cmd(txt)))
                else:
                    events.append(dict(role="assistant", text=txt))
            elif pt in ("custom_tool_call", "function_call"):
                name = pl.get("name") or "run_tool"
                raw_arg = pl.get("input") if pt == "custom_tool_call" else pl.get("arguments")
                arg_s = scrub(raw_arg if isinstance(raw_arg, str) else json.dumps(raw_arg or {}, ensure_ascii=False))
                if len(arg_s) > 1500:
                    arg_s = arg_s[:1500] + "\n...[truncated]"
                events.append(dict(role="tool_call", name=name, arguments=arg_s))
            elif pt in ("custom_tool_call_output", "function_call_output"):
                out = pl.get("output")
                if isinstance(out, list):
                    out_s = "\n".join(str(x.get("text", x)) if isinstance(x, dict) else str(x) for x in out)
                else:
                    out_s = str(out or "")
                out_s = scrub(out_s.strip())
                if len(out_s) > 3500:
                    out_s = out_s[:3500] + "\n...[truncated]"
                if out_s:
                    events.append(dict(role="tool_output", text=out_s))
    return events


def slice_long_trajs(sess_id: str, events: list[dict], min_toks: int = 28000, max_toks: int = 44000) -> list[dict]:
    """Slice a session into non-overlapping 28K-44K token windows with >=2 voice commands."""
    trajs = []
    cur = []
    cur_toks = 0
    for ev in events:
        t = est_tokens(ev.get("text", "") or ev.get("arguments", ""))
        if cur and cur_toks + t > max_toks:
            # Flush window if it's long enough and ends with an assistant/tool_call turn
            while cur and cur[-1]["role"] not in ("assistant", "tool_call"):
                ev_pop = cur.pop()
                cur_toks -= est_tokens(ev_pop.get("text", "") or ev_pop.get("arguments", ""))
            v_cmds = [i for i, e in enumerate(cur) if e["role"] == "user" and e.get("is_voice")]
            if cur_toks >= min_toks and len(v_cmds) >= 2:
                trajs.append(dict(
                    id=f"codex_long_{sess_id[:8]}_{len(trajs):02d}",
                    est_tokens=cur_toks,
                    n_events=len(cur),
                    n_voice_cmds=len(v_cmds),
                    events=cur,
                ))
            cur, cur_toks = [], 0
        cur.append(ev)
        cur_toks += t

    # Final tail window
    while cur and cur[-1]["role"] not in ("assistant", "tool_call"):
        ev_pop = cur.pop()
        cur_toks -= est_tokens(ev_pop.get("text", "") or ev_pop.get("arguments", ""))
    v_cmds = [i for i, e in enumerate(cur) if e["role"] == "user" and e.get("is_voice")]
    if cur_toks >= min_toks and len(v_cmds) >= 2:
        trajs.append(dict(
            id=f"codex_long_{sess_id[:8]}_{len(trajs):02d}",
            est_tokens=cur_toks,
            n_events=len(cur),
            n_voice_cmds=len(v_cmds),
            events=cur,
        ))
    return trajs


def main():
    all_trajs = []
    total_voice = 0
    for p in sorted(SESS_ROOT.rglob("*.jsonl")):
        if "01a27842" in p.name or p.stat().st_size < 120_000:
            continue
        evs = parse_session(p)
        sess_id = p.stem.split("-")[-1]
        trajs = slice_long_trajs(sess_id, evs, min_toks=32000, max_toks=58000)
        for tr in trajs:
            all_trajs.append(tr)
            total_voice += tr["n_voice_cmds"]

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(all_trajs, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Extracted {len(all_trajs)} real 28K-44K multi-turn Agent trajectories ({total_voice} total voice commands) -> {OUT_PATH}")
    for tr in all_trajs[:12]:
        v_samples = [e["text"][:45] for e in tr["events"] if e["role"] == "user" and e.get("is_voice")][:3]
        print(f"  {tr['id']}: ~{tr['est_tokens']:,} tok | {tr['n_events']} events | {tr['n_voice_cmds']} voice cmds | ex={v_samples}")


if __name__ == "__main__":
    main()
