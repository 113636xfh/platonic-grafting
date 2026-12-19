from review_clean import R, P, read, save, decode, sf_ok, calls
from collections import Counter
import json
import re


def main():
    dpo = read(R / "v3_dpo_500_pairs.json")
    sf = {
        x["id"]: x
        for x in map(json.loads, (P / "pair_sources.jsonl").read_bytes().splitlines())
    }
    v3 = {x["id"]: x for x in read(R / "v3_new_items.json")}
    v4 = {x["wav_path"] for x in read(P / "v4_screened.json")}
    keep = []
    excluded = []
    seen = set()
    for x in dpo:
        reasons = []
        a = x["chosen"].split("</think>")[-1].strip()
        b = x["rejected"].split("</think>")[-1].strip()
        if not a or not b:
            reasons.append("no_visible_comparison")
        if a == b:
            reasons.append("same_answer")
        if re.search(
            "tool hint|reference expected|ground truth|user spoken transcript",
            x["chosen"],
            re.I,
        ):
            reasons.append("teacher_leak")
        if x["id"] in sf:
            row = sf[x["id"]]
            wp = row["path"]
            gt = decode(row["gt"])
            if not sf_ok(gt, calls(a)):
                reasons.append("unverified_chosen")
            if sf_ok(gt, calls(b)):
                reasons.append("rejected_matches")
        else:
            row = v3[x["id"][4:]]
            wp = row["wav_path"]
            if wp not in v4:
                reasons.append("source_not_screened")
            if row["target"] != x["chosen"]:
                reasons.append("different_reference")
            if "mcq" in row["bucket"]:
                if (
                    a not in ["A", "B", "C", "D"]
                    or b not in ["A", "B", "C", "D"]
                    or a == b
                ):
                    reasons.append("not_distinct_choices")
            elif row["bucket"] == "B1_hard_slot":

                def extract(t):
                    return re.findall(
                        r"/[a-zA-Z0-9_.\-/]+|[+-]?\d+(?:\.\d+)*|--[a-z-]+", t
                    )

                if not extract(a) or extract(a) == extract(b):
                    reasons.append("same_slots")
            else:
                reasons.append("needs_semantic_review")
        key = (wp, a, b)
        if key in seen:
            reasons.append("duplicate")
        if reasons:
            excluded.append(dict(id=x["id"], reasons=reasons))
        else:
            seen.add(key)
            keep.append(dict(x, wav_path=wp, review_required=True))
    assert len(keep) + len(excluded) == 500
    save("dpo_review_only", keep)
    save("dpo_excluded", excluded)
    save(
        "dpo_screening",
        dict(
            kept=len(keep),
            excluded=len(excluded),
            reasons=Counter(s for x in excluded for s in x["reasons"]),
        ),
    )
    print(len(keep), Counter(x["source"] for x in keep))


if __name__ == "__main__":
    main()
