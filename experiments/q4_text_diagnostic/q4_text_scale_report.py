"""Summarize paired scale comparisons on the local copies."""

from pathlib import Path
from math import comb
import json
import numpy as np

p = Path(__file__).parent / "results/q4_text/scale"
words = "orange purple gray gold silver grey violet cyan".split()
rows = np.load(p / "scale_inputs.npz")["rows"]
gold = rows[-768:, 3].astype(int)
summary = {}
correct = {}
for f in sorted(p.glob("scores_*.npz")):
    k = f.stem[7:]
    with np.load(f) as data:
        assert np.array_equal(gold, data["gold"])
        logits = data["logits"]
        assert np.isfinite(logits).all() and logits.shape == (768, 8)
    ok = logits.argmax(1) == gold
    correct[k] = ok[256:]
    summary[k] = dict(
        seen256=int(ok[:256].sum()),
        novel512=int(ok[256:].sum()),
        old_novel64=int(ok[256:320].sum()),
        added_novel448=int(ok[320:].sum()),
        by_word64={
            word: int(ok[256:][gold[256:] == i].sum()) for i, word in enumerate(words)
        },
    )
    print(k, *list(summary[k].values())[:4], list(summary[k]["by_word64"].values()))
pairs = {}
for q in (2, 6):
    for left, right in [
        ("narrow_512", "narrow_8192"),
        ("narrow_8192", "wide_8192"),
        ("wide_2048", "wide_8192"),
    ]:
        a, b = correct[f"{left}_q{q}"], correct[f"{right}_q{q}"]
        wins, losses = int((~a & b).sum()), int((a & ~b).sum())
        n = wins + losses
        key = f"{left} to {right} Q{q}"
        pairs[key] = dict(
            wins=wins,
            losses=losses,
            exact_mcnemar=min(
                1, 2 * sum(comb(n, i) for i in range(min(wins, losses) + 1)) / 2**n
            ),
        )
        print(key, pairs[key])
(p / "summary.json").write_text(
    json.dumps(dict(scores=summary, paired_novel=pairs), indent=2)
)
