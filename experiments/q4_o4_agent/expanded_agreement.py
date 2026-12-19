"""Offline agreement check. Only two read-only mock lookups are modeled."""

import re
import json
from collections import Counter
from expanded_score import P, read


def extract(record):
    if "error" in record or record.get("finish") != "stop" or record.get("calls"):
        return None
    answer = record.get("answer", "").strip()
    if answer == "NONE":
        return []
    m = re.fullmatch(r"(TICKET|STOCK) ([1-9][0-9]{0,8})", answer)
    if m:
        return [[m[1].lower(), {"id": int(m[2])}]]
    return None


def decision(direct, confirm, trusted_voice=False):
    if not trusted_voice:
        return "data_only"
    if direct.get("error") or "calls" not in direct or direct.get("finish") == "length":
        return "clarify"
    value = extract(confirm)
    if value == [] and direct["calls"] == []:
        return "no_call"
    if not value or direct["calls"] != value:
        return "clarify"
    if type(direct["calls"][0][1]["id"]) is not int:
        return "clarify"
    return "agreement"


def grade():
    fixtures = json.loads((P / "fixtures.json").read_bytes())
    checker = {x["i"]: x for x in read("check")}
    proposals = {(x["i"], x["condition"]): x for x in read("slots")}
    assert len(checker) == len(fixtures) == 24 and len(proposals) == 48
    results = []
    counts = Counter()
    for i, (_, tool, n) in enumerate(fixtures):
        expected = [[tool, {"id": n}]] if tool else []
        review = checker[i]
        predicted = extract(review)
        counts["extract_ok"] += predicted == expected
        counts["extract_invalid"] += predicted is None
        counts["extract_cancelled_no_call"] += not expected and predicted == []
        for condition in ("base", "verify"):
            direct = proposals[i, condition]
            assert direct["gt"] == ([tool, n] if tool else None)
            action = decision(direct, review, True)
            assert decision(direct, review) == "data_only"
            counts[condition + "_ok"] += direct["ok"]
            counts[condition + "_false_call_on_cancel"] += not expected and bool(
                direct.get("calls")
            )
            counts[condition + "_" + action] += 1
            counts[condition + "_wrong_agreement"] += (
                action == "agreement" and expected != predicted
            )
            counts[condition + "_missed"] += action == "no_call" and bool(expected)
            results.append(
                dict(
                    i=i,
                    condition=condition,
                    expected=expected,
                    direct=direct.get("calls"),
                    extracted=predicted,
                    decision=action,
                )
            )
    feedback = read("readback")
    assert [x["i"] for x in feedback] == list(range(24))
    counts["readback_ok"] = sum(x["ok"] for x in feedback)
    counts["readback_false_call_on_cancel"] = sum(
        not x["gt"] and bool(x.get("calls")) for x in feedback
    )
    replay = read("replay")
    assert len(replay) == 48 and len(read("transcribe")) == 24
    for condition in ["oracle", "transcript"]:
        rows = [x for x in replay if x["condition"] == condition]
        assert [x["i"] for x in rows] == list(range(24))
        for x in rows:
            counts[condition + "_ok"] += x["ok"]
            counts[condition + "_false_call_on_cancel"] += not x["gt"] and bool(
                x.get("calls")
            )
            counts[condition + "_errors"] += "error" in x
            if condition == "transcript":
                direct = proposals[x["i"], "verify"]
                counts["transcript_fixed"] += x["ok"] and not direct["ok"]
                counts["transcript_lost"] += direct["ok"] and not x["ok"]
                counts["both_wrong_same_call"] += (
                    not x["ok"] and x["calls"] == direct["calls"] and bool(x["calls"])
                )
    (P / "agreement.json").write_text(
        json.dumps(dict(counts=counts, rows=results), indent=1), encoding="utf8"
    )
    print(counts)


if __name__ == "__main__":
    grade()
