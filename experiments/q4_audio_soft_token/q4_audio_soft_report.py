"""Report WER, exact strings and paired controls. Run on locally verified files."""

from pathlib import Path
import json, re, csv
import numpy as np

root = Path(__file__).parent / "results/q4_text/audio/soft"


def read(name):
    return [json.loads(s) for s in np.load(root / (name + ".npz"))["records"]]


def words(s):
    return re.findall(r"[a-z0-9]+(?:'[a-z]+)?", s.lower())


def edits(a, b):
    d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        row = [i]
        for j, y in enumerate(b, 1):
            row.append(min(row[-1] + 1, d[j] + 1, d[j - 1] + int(x != y)))
        d = row
    return d[-1]


def metrics(rows):
    ref = [words(r["text"]) for r in rows]
    hyp = [words(r["output"]) for r in rows]
    errors = [edits(a, b) for a, b in zip(ref, hyp)]
    count = sum(map(len, ref))
    return dict(
        n=len(rows),
        literal=sum(r["text"] == r["output"] for r in rows),
        exact=errors.count(0),
        ended=sum(r["ended"] for r in rows),
        words=count,
        errors=sum(errors),
        wer=sum(errors) / count,
    )


def main():
    summary = {}
    for name in ["baseline", "only", "joint"]:
        data = read("../prefix/greedy_0" if name == "baseline" else f"soft_free_{name}")
        for mode in ("matched", "wrong", "blank"):
            rows = [r for r in data if r["mode"] == mode]
            assert len(rows) == 12
            summary[name + "_" + mode] = metrics(rows)
    print(summary)
    for tag in ("init", "only", "joint"):
        data = read("soft_score_" + tag)
        assert len(data) == 96
        summary["teacher_forced_" + tag] = dict(
            first=sum(r["pred"][0] == r["ids"][0] for r in data),
            nll=float(np.mean([v for r in data for v in r["nll"][:-1]])),
        )
    if not (root / "soft_full_joint.npz").exists():
        return
    both = []
    for tag in ("only", "joint"):
        rows = read("soft_full_" + tag)
        assert len(rows) == 96
        both.append(rows)
        summary["full_" + tag] = metrics(rows)
        wrong = [
            dict(r, output=rows[r["wrong"]]["output"], ended=rows[r["wrong"]]["ended"])
            for r in rows
        ]
        summary["swapped_" + tag] = metrics(wrong)
        print(tag, metrics(rows), metrics(wrong))
    train = np.load(root / "soft_train.npz")

    def speakers(key):
        return key.split("_arctic_")[0]

    # Resample whole speakers, preserving the paired comparison across recordings.
    cluster = {}
    for a, b in zip(*both):
        ref = words(a["text"])
        counts = cluster.setdefault(speakers(a["id"]), np.zeros(3))
        counts += [
            len(ref),
            edits(ref, words(a["output"])),
            edits(ref, words(b["output"])),
        ]
    counts = np.stack(list(cluster.values()))
    indices = np.random.default_rng(223).integers(
        len(counts), size=(10000, len(counts))
    )
    sampled = counts[indices].sum(axis=1)
    gain = 100 * (sampled[:, 1] - sampled[:, 2]) / sampled[:, 0]
    summary["joint_wer_gain_pp_speaker_bootstrap_95"] = np.quantile(
        gain, [0.025, 0.975]
    ).tolist()
    summary["overlap_speakers"] = len(
        {speakers(x) for x in train["ids"]} & {speakers(r["id"]) for r in both[0]}
    )
    summary["test_speakers"] = len({speakers(r["id"]) for r in both[0]})
    with (root / "generations.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "id",
                "reference",
                "soft_only",
                "soft_and_bridge",
                "swapped_audio_output_joint",
            ]
        )
        for a, b in zip(*both):
            assert a["text"] == b["text"] and a["id"] == b["id"]
            w.writerow(
                [
                    a["id"],
                    a["text"],
                    a["output"],
                    b["output"],
                    both[1][b["wrong"]]["output"],
                ]
            )
    (root / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
