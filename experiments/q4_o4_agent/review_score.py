"""Offline report. Keep transport errors separate and pair by identity."""

from collections import Counter, defaultdict
import json
import re
from review_clean import P, save


def load(name):
    return [
        json.loads(line) for line in (P / (name + ".jsonl")).read_bytes().splitlines()
    ]


def final_letter(s):
    s = s.strip().strip("*. ")
    if s in ("A", "B", "C", "D"):
        return s
    m = re.search(r"(?:answer is|answer:|option)\s*\**([a-d])\b[\s*.!)]*$", s, re.I)
    return m[1].upper() if m else ""


def group(rows):
    return dict(
        n=len(rows),
        errors=sum("error" in x for x in rows),
        passed=sum(x["ok"] for x in rows),
        thinking=sum(bool(x.get("thinking")) for x in rows),
        truncated=sum(x.get("finish") == "length" for x in rows),
        calls=sum(bool(x.get("calls")) for x in rows),
    )


def main():
    report = {}
    expected = dict(
        old=34,
        off=34,
        on=34,
        after=34,
        voice=48,
        obqa=100,
        high=50,
        deliberate=100,
        mmau=144,
        pcm=144,
        external=80,
        long=36,
    )
    if (P / "external_fixed.jsonl").exists():
        expected.update(fixed_obqa=100, voice_fixed=48, external_fixed=80)
    for name, n in expected.items():
        rows = load(name)
        if name in ("fixed_obqa", "voice_fixed", "external_fixed"):
            baseline = load(name.replace("fixed_", "").replace("_fixed", ""))
            assert [x["request"] for x in rows] == [x["request"] for x in baseline]
            report[name + "_comparison"] = dict(
                Counter(f"{int(a['ok'])}{int(b['ok'])}" for a, b in zip(baseline, rows))
            )

        assert (
            len(rows) == n
            and len({(x["task"], x["i"], x["condition"], x["effort"]) for x in rows})
            == n
        ), name
        assert name == "mmau" or all("error" not in x for x in rows), name
        if name in ("obqa", "deliberate", "fixed_obqa"):
            for x in rows:
                x["ok"] = (
                    final_letter(x["answer"]) == x["gt"] and x["finish"] != "length"
                )
            assert all(
                a["i"] == b["i"] and a["gt"] == b["gt"]
                for a, b in zip(rows[::2], rows[1::2])
            )
            report[name + "_paired"] = dict(
                Counter(
                    f"{int(a['ok'])}{int(b['ok'])}"
                    for a, b in zip(rows[::2], rows[1::2])
                )
            )
        if name in ["off", "on", "after"]:
            for base in ["old", "off", "on"]:
                if base == name:
                    continue
                pairs = list(zip(load(base), rows))
                assert all(x["request"] == y["request"] for x, y in pairs)
                report[base + "_" + name] = dict(
                    same_calls=sum(a["calls"] == b["calls"] for a, b in pairs),
                    same_visible=sum(
                        (a["calls"], a["answer"]) == (b["calls"], b["answer"])
                        for a, b in pairs
                    ),
                    same_prompt_length=sum(
                        a["usage"]["prompt_tokens"] == b["usage"]["prompt_tokens"]
                        for a, b in pairs
                    ),
                    same_pass=sum(a["ok"] == b["ok"] for a, b in pairs),
                )
        if name == "high":
            off = load("obqa")[::2]
            assert [(a["i"], a["gt"]) for a in off] == [(a["i"], a["gt"]) for a in rows]
            for x in rows:
                x["ok"] = (
                    final_letter(x["answer"]) == x["gt"] and x["finish"] != "length"
                )
            report["high_vs_off"] = dict(
                Counter(f"{int(a['ok'])}{int(b['ok'])}" for a, b in zip(off, rows))
            )
        if name in ("high", "deliberate", "obqa", "fixed_obqa"):
            save(
                name + "_graded",
                [
                    dict(
                        i=x["i"],
                        effort=x["effort"],
                        answer=final_letter(x["answer"]),
                        gt=x["gt"],
                        passed=x["ok"],
                    )
                    for x in rows
                ],
            )
        groups = defaultdict(list)
        for x in rows:
            groups["/".join((x["task"], x["condition"], x["effort"]))].append(x)
        report[name] = {k: group(v) for k, v in groups.items()}
        if name in ("external", "external_fixed"):
            report[name + "_paired"] = dict(
                Counter(
                    f"{int(a['ok'])}{int(b['ok'])}"
                    for a, b in zip(rows[::2], rows[1::2])
                )
            )
        if name == "long":
            report["long_prompt_tokens"] = [
                min(x["usage"]["prompt_tokens"] for x in rows if x["task"] == "long"),
                max(x["usage"]["prompt_tokens"] for x in rows if x["task"] == "long"),
            ]
    assert [(x["i"], x["gt"], x["condition"]) for x in load("mmau")] == [
        (x["i"], x["gt"], x["condition"]) for x in load("pcm")
    ]
    save("scores", report)
    for name, d in report.items():
        print(
            name,
            (
                [
                    (k, v["passed"], v["n"], v["errors"], v["thinking"])
                    for k, v in d.items()
                ]
                if isinstance(d, dict) and all(isinstance(v, dict) for v in d.values())
                else d
            ),
        )


if __name__ == "__main__":
    main()
