"""Paired evaluation for the pre-orthogonal rank correction."""

import json
from math import comb
from pathlib import Path
import numpy as np

root = Path(__file__).parent / "results/q4_text/geometry"


def read(file, gold):
    with np.load(file) as a:
        assert np.array_equal(a["gold"], gold) and np.isfinite(a["logits"]).all()
        return a["logits"].argmax(-1) == gold


def compare(x, y):
    win, lose = int(sum(x & ~y)), int(sum(~x & y))
    n = win + lose
    return dict(
        wins=win,
        losses=lose,
        exact_p=min(1, 2 * sum(comb(n, i) for i in range(min(win, lose) + 1)) / 2**n),
    )


results = {}
gold = np.load(root.parent / "scale/scale_inputs.npz")["rows"][-768:, 3].astype(int)
for q in [2, 6]:
    base = read(root.parent / "orth" / f"scores_orth_fixed_bias_q{q}.npz", gold)
    ridge = read(root.parent / "scale" / f"scores_wide_8192_q{q}.npz", gold)
    table = {"base": base, "ridge": ridge}
    for f in sorted(root.glob(f"geo_scores_*_q{q}.npz")):
        table[f.stem[len("geo_scores_") : -3]] = read(f, gold)
    results[str(q)] = {
        k: dict(
            seen256=int(v[:256].sum()),
            novel512=int(v[256:].sum()),
            novel_vs_ridge=compare(v[256:], ridge[256:]),
        )
        for k, v in table.items()
    }
    print(q, results[str(q)]["rank64"])
gold = np.load(root / "geo_holdout.npz")["rows"][:, 3].astype(int)
fresh = {
    k: read(root / f"geo_fresh_{k}.npz", gold)
    for k in ("teacher", "base", "ridge", "rank64")
}
results["fresh"] = {
    k: dict(
        total768=int(v.sum()),
        banks256=v.reshape(3, 256).sum(1).tolist(),
        versus_ridge=compare(v, fresh["ridge"]),
    )
    for k, v in fresh.items()
}
print(results["fresh"])
print("fresh vs base", compare(fresh["rank64"], fresh["base"]))
(root / "summary.json").write_text(json.dumps(results, indent=2))
