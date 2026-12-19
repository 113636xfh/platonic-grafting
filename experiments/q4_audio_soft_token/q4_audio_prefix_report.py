"""Summarize audio-prefix experiments without credit for teacher-supplied tokens."""

from pathlib import Path
import json, re, csv
import numpy as np
from math import comb

root = Path(__file__).parent / "results/q4_text/audio/prefix"
modes = ("matched", "wrong", "blank")


def read(name):
    return [json.loads(s) for s in np.load(root / (name + ".npz"))["records"]]


def paired(a, b):
    w = int((a & ~b).sum())
    l = int((b & ~a).sum())
    n = w + l
    return dict(
        wins=w,
        losses=l,
        p=min(1.0, 2 * sum(comb(n, i) for i in range(min(l, w) + 1)) / 2**n),
    )


def words(s):
    return re.findall(r"[a-z0-9]+(?:'[a-z]+)?", s.lower())


def distance(a, b):
    d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        row = [i]
        for j, y in enumerate(b, 1):
            row.append(min(row[-1] + 1, d[j] + 1, d[j - 1] + int(x != y)))
        d = row
    return d[-1]


summary = {}
examples = []
details = []
for k in range(4):
    name = ["0", "1", "2", "half"][k]
    table = {}
    ex = read(f"exact_{k}")
    free = read(f"greedy_{k}")
    valid = {}
    for mode in modes:
        rec = [r for r in ex if r["mode"] == mode]
        gr = [r for r in free if r["mode"] == mode]
        refs = read("prefix_" + mode)
        assert len(rec) == len(refs) == 96 and len(gr) == 12
        assert len({r["source"] for r in rec}) == (1 if mode == "blank" else 96)
        for r, t in zip(rec, refs):
            assert (r["id"], r["ids"]) == (t["id"], t["ids"])
            assert r["gen"][: r["hits"]] == r["ids"][r["cut"] : r["cut"] + r["hits"]]
            if mode == "wrong":
                assert r["source"] != r["id"]
            details.append(
                [
                    name,
                    mode,
                    r["id"],
                    r["source"],
                    r["prefix"],
                    r["rest"],
                    r["hits"],
                    r["output"],
                ]
            )
        hits = np.array([r["hits"] for r in rec])
        valid[mode] = hits >= 1
        wer = sum(distance(words(r["rest"]), words(r["output"])) for r in gr) / sum(
            len(words(r["rest"])) for r in gr
        )
        for r in gr:
            examples.append(
                [
                    name,
                    mode,
                    r["id"],
                    r["source"],
                    r["prefix"],
                    r["rest"],
                    r["output"],
                    r["ended"],
                ]
            )
        table[mode] = dict(
            first=int(sum(hits >= 1)),
            two=int(sum(hits >= 2)),
            three=int(sum(hits >= 3)),
            exact_content=sum(r["hits"] == len(r["ids"]) - r["cut"] for r in rec),
            free_word_exact12=sum(words(r["rest"]) == words(r["output"]) for r in gr),
            free_wer12=wer,
            terminated12=sum(r["ended"] for r in gr),
            mean_teacher_forced_next_nll=float(
                np.mean([t["nll"][r["cut"]] for t, r in zip(refs, rec)])
            ),
        )
        print(name, mode, table[mode])
    for mode in modes[1:]:
        table["matched_vs_" + mode] = paired(valid["matched"], valid[mode])
    print(table["matched_vs_wrong"], table["matched_vs_blank"])
    summary[name] = table
(root / "summary.json").write_text(json.dumps(summary, indent=2))
for fn, header, rows in [
    ("generations", ["generated", "ended"], examples),
    ("runs", ["correct_run", "generated_to_first_error"], details),
]:
    with (root / (fn + ".csv")).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "prefix_tokens",
                "mode",
                "target_id",
                "audio_id",
                "prefix",
                "reference_suffix",
            ]
            + header
        )
        w.writerows(rows)
