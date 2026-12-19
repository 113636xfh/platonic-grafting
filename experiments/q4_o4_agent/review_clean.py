"""Build separate review manifests. No trainer or weight access."""

import json
import re
import collections
from pathlib import Path

R = Path(__file__).resolve().parents[2] / "results/q4_o4_agent"
P = R / "retest"


def read(f):
    return json.loads(f.read_bytes())


def save(name, x):
    p = P / (name + ".json")
    p.write_text(json.dumps(x, ensure_ascii=False, indent=1), encoding="utf8")
    assert p.stat().st_size and read(p) == x


def norm(s):
    return re.sub(r"[\W_]+", "", s.casefold())


def decode(s):
    try:
        return json.loads(s)
    except (ValueError, TypeError):
        return s


def calls(s):
    out = []
    for body in re.findall(r"<tool_call>(.*?)</tool_call>", s, re.S):
        m = re.search(r"<function=([^>]+)>(.*?)</function>", body, re.S)
        if not m:
            return None
        pairs = re.findall(r"<parameter=([^>]+)>(.*?)</parameter>", m[2], re.S)
        args = {k: v.strip() for k, v in pairs}
        if len(args) != len(pairs):
            return None
        out.append((m[1], args))
    if s.count("<tool_call>") != len(out) or s.count("</tool_call>") != len(out):
        return None
    return out


def sf_ok(gt, cs):
    if not cs or len(cs) != 1:
        return False
    fn, args = cs[0]
    for g in gt if isinstance(gt, list) else [gt]:
        if fn not in g:
            continue
        opts = g[fn]
        if (
            isinstance(opts, dict)
            and all(isinstance(v, list) for v in opts.values())
            and set(args) <= set(opts)
            and all(
                args.get(k, "") in vals or decode(args.get(k, "")) in vals
                for k, vals in opts.items()
            )
        ):
            return True
    return False


def main():
    inv = [
        json.loads(line)
        for line in (P / "inventory_f32.jsonl").read_bytes().splitlines()
    ]
    assert len(inv) == 12778, len(inv)
    audio = {x["path"]: x for x in inv if x["kind"] == "audio"}
    sf = {x["path"]: x for x in inv if x["kind"] == "sf"}
    labels = read(P / "fsd_labels.json")
    sc = {x["id"]: x for x in read(R / "agent_scenarios.json")["scenarios"]}
    forbidden = {
        x["path"]
        for x in inv
        if x["kind"] == "eval" or x.get("split", "train") != "train"
    }
    forbidden.update(x["wav_path"] for x in sc.values() if x["split"] != "train")
    block = {audio[p]["h"] for p in forbidden if p in audio and "h" in audio[p]}
    e = read(R / "o4_agent_v4_lora64_live_eval_report.json")
    eval_text = {norm(x["ref"]) for x in e["l2_asr"]} | {
        norm(x["utt"]) for x in e["speechfc_100"]
    }
    v4 = read(R / "v4_all_items.json")
    v5 = read(R / "v5_fresh_disf_slurp.json") + read(R / "v5_fsd50k_2000.json")
    used = {audio[x["wav_path"]].get("h") for x in v4}
    used_text = {
        norm(x["target"].split("</think>")[-1])
        for x in v4
        if x["bucket"] == "B2_real_disfluency"
    }
    report = {}
    for version, rows in [("v4", v4), ("v5", v5)]:
        seen = set()
        kept = []
        drop = []
        for x in rows:
            x = x.copy()
            p = x["wav_path"]
            a = audio[p]
            h = a.get("h")
            b = x["bucket"]
            why = []
            if p in forbidden or h in block:
                why.append("held_out")
            if not h or a["sec"] < 0.2 or (a["rms"] < 1e-5 and b != "B3_noise"):
                why.append("bad_signal")
            if version == "v5" and h in used:
                why.append("v4_pcm")
            if b == "V5_fresh_disfluency" and norm(x["target"]) in used_text:
                why.append("v4_text")
            if b.startswith("V5_fsd"):
                tags = labels[x["id"].split("_")[-1]]
                tags = [t.replace("_", " ") for t in tags]
                if "Question:" in x["user_prompt"]:
                    opts = re.findall(r"^[A-D]\. (.*)$", x["user_prompt"], re.M)
                    letter = x["target"].strip()[-1]
                    if (
                        len(opts) != 4
                        or letter not in "ABCD"
                        or [
                            i
                            for i, o in enumerate(opts)
                            if norm(o) in {norm(t) for t in tags}
                        ]
                        != ["ABCD".index(letter)]
                    ):
                        why.append("ambiguous_label")
                    x.update(
                        user_prompt="Which option is a labeled sound in this recording? Reply with one letter.\n"
                        + "\n".join("ABCD"[j] + ". " + o for j, o in enumerate(opts)),
                        target=letter,
                        thinking=False,
                        effort="off",
                    )
                else:
                    zh = x["user_prompt"].startswith("请")
                    x.update(
                        user_prompt=(
                            "列出录音中可辨认的声音类别，用英文标签回答。"
                            if zh
                            else "List the labeled sound categories in this recording."
                        ),
                        target=", ".join(tags),
                        thinking=False,
                        effort="off",
                        lang="zh" if zh else "en",
                    )
            if x["thinking"] and re.match(r"^\s*<think>\s*</think>", x["target"]):
                x.update(
                    thinking=False,
                    effort="off",
                    target=x["target"].split("</think>", 1)[-1].strip(),
                    review_edit="empty_reasoning_to_off",
                )
            t = x["target"]
            visible = t.split("</think>")[-1].strip()
            if not visible:
                why.append("empty_final")
            if (
                t.count("<think>") != int(x["thinking"])
                or t.count("</think>") != int(x["thinking"])
                or x["thinking"] != (x["effort"] != "off")
            ):
                why.append("mode")
            if re.search(
                r"tool hint|reference expected|ground truth|user spoken transcript",
                t,
                re.I,
            ):
                why.append("teacher_leak")
            cs = calls(visible)
            if cs is None or (
                cs
                and (
                    not x.get("tools")
                    or b in ["B3_noise", "B3_disambig", "B3_safety_agent"]
                )
            ):
                why.append("tool_format")
            schema = {
                tool["function"]["name"]: tool["function"].get("parameters", {})
                for tool in x.get("tools") or []
            }
            for fn, arguments in cs or []:
                if (
                    fn not in schema
                    or not set(schema[fn].get("required", [])) <= set(arguments)
                    or (
                        schema[fn].get("additionalProperties") is False
                        and not set(arguments) <= set(schema[fn].get("properties", {}))
                    )
                ):
                    why.append("tool_schema")
                    break
            if "SpeechFC" in b:
                if norm(sf[p]["utt"]) in eval_text:
                    why.append("eval_text")
                if not sf_ok(decode(sf[p]["gt"]), cs):
                    why.append("arguments")
            if b == "B2_asr_l2" and norm(visible) in eval_text:
                why.append("eval_text")
            if b == "B1_v1_cmd":
                expected = sc[Path(p).stem]["expected_tool"]
                if [k for k, _ in cs or []] != ([expected] if expected else []):
                    why.append("routing")
                if not expected:
                    why.append("direct_qa_manual_review")
            sig = (h, x.get("user_prompt", ""), x.get("sys_prompt", ""), x["effort"])
            if sig in seen:
                why.append("repeat_input")
            if why:
                drop.append(dict(id=x["id"], reason=why))
            else:
                seen.add(sig)
                kept.append(dict(x, pcm_sha256=h))
        assert len({x["id"] for x in kept}) == len(kept)
        save(version + "_screened", kept)
        save(version + "_excluded", drop)
        report[version] = dict(
            raw=len(rows),
            kept=len(kept),
            empty_reasoning_to_off=sum(bool(t.get("review_edit")) for t in kept),
            unique_pcm=len({x["pcm_sha256"] for x in kept}),
            excluded=len(drop),
            reasons=collections.Counter(s for x in drop for s in x["reason"]),
        )
    g = read(R / "v4_grpo_300_groups.json")["groups"]
    natural = [x for x in g if not x["has_text_recovery"]]
    teachers = [
        dict(
            id=x["id"],
            wav_path=x["wav_path"],
            target=y["target"],
            source="text",
            review_required=True,
        )
        for x in g
        for y in x["rollouts"]
        if y["recovered"]
    ]
    assert len(natural) + len(teachers) == len(g)
    save("natural_review_only", natural)
    save("teacher_review_only", teachers)
    save("screening", report)
    print(report)


if __name__ == "__main__":
    main()
