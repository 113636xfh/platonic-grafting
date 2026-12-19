"""Score matched requests without silently counting transport failures."""

from pathlib import Path
import json
import math
import re
from collections import Counter, defaultdict
from review_score import final_letter

P = Path(__file__).resolve().parents[2] / "results/q4_o4_agent/expanded"


def read(name):
    return list(map(json.loads, (P / (name + ".jsonl")).read_bytes().splitlines()))


def correct(x):
    return (
        "error" not in x
        and x["finish"] != "length"
        and not x["calls"]
        and final_letter(x["answer"]) == x["gt"]
    )


def paired(rows, key, first, second):
    pairs = defaultdict(dict)
    for x in rows:
        pair = pairs[x["task"], x["i"]]
        assert x[key] not in pair
        pair[x[key]] = x
    s = Counter()
    for pair in pairs.values():
        if set(pair) != {first, second}:
            s["incomplete"] += 1
            continue
        a, b = pair[first], pair[second]
        assert a["gt"] == b["gt"]
        if "error" in a or "error" in b:
            s["failed_pairs"] += 1
            continue
        s["pairs"] += 1
        s[first] += correct(a)
        s[second] += correct(b)
        s["second_only"] += correct(b) and not correct(a)
        s["first_only"] += correct(a) and not correct(b)
        s["both"] += correct(a) and correct(b)
        s["neither"] += not correct(a) and not correct(b)
    d = s["second_only"] + s["first_only"]
    s["paired_exact_p"] = min(
        1.0,
        2
        * sum(
            math.comb(d, i) for i in range(min(s["first_only"], s["second_only"]) + 1)
        )
        / 2**d,
    )
    return dict(s)


def stats(rows):
    valid = [x for x in rows if "error" not in x]
    return dict(
        n=len(rows),
        errors=len(rows) - len(valid),
        thinking=sum(x["thinking"] for x in valid),
        truncated=sum(x["finish"] == "length" for x in valid),
        invalid=sum(not final_letter(x["answer"]) for x in valid),
        reasoning_tokens=sum(
            x["usage"]["completion_tokens_details"]["reasoning_tokens"] for x in valid
        ),
    )


def summarize():
    ob = read("heldout")
    assert {x["i"] for x in ob} == set(range(50, 150)) and len(ob) == 200
    rep = {"obqa": paired(ob, "effort", "off", "low")}
    for mode in ["off", "low"]:
        rep[mode] = stats([x for x in ob if x["effort"] == mode])
    raw = read("raw300")
    assert len(raw) == 600
    for k in ["music", "sound", "speech", "all"]:
        items = [x for x in raw if k == "all" or x["task"] == k]
        result = paired(items, "condition", "blind", "match")
        result.update(stats(items))
        # Keep the strict score above. Report the old leading-letter behavior separately.
        for condition in ("match", "blind"):
            selected = [x for x in items if x["condition"] == condition]
            result[condition + "_leading_letter"] = sum(
                bool(
                    re.match(
                        r"^" + x["gt"] + r"(?:[.)\s,:*]|$)", x.get("answer", "").strip()
                    )
                )
                for x in selected
            )
            result[condition + "_errors"] = sum("error" in x for x in selected)
        result["formats"] = dict(
            Counter(
                x["codec"] + "_" + x["subtype"]
                for x in items
                if x["condition"] == "match"
            )
        )
        assert all(a["sha"] == b["sha"] for a, b in zip(items[::2], items[1::2]))
        rep[k] = result
    after = read("after")
    base = read("../retest/after")
    assert len(after) == 34 and all(
        x["request"] == y["request"] for x, y in zip(after, base)
    )
    rep["text"] = dict(
        correct=sum(x["ok"] for x in after),
        same_calls=sum(x.get("calls") == y["calls"] for x, y in zip(after, base)),
        same_visible=sum(
            (x.get("answer"), x.get("calls")) == (y["answer"], y["calls"])
            for x, y in zip(after, base)
        ),
        errors=sum("error" in x for x in after),
    )
    (P / "scores.json").write_text(json.dumps(rep, indent=2), encoding="utf8")
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    summarize()
