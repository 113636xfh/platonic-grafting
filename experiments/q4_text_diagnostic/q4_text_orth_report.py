from pathlib import Path
import numpy as np
from math import comb
import json

p = Path(__file__).parent / "results/q4_text/orth"
summary = {}
for q in (2, 6):
    with np.load(p.parent / "scale" / f"scores_wide_8192_q{q}.npz") as ref:
        gold = ref["gold"]
        ridge = ref["logits"].argmax(1) == gold
    for f in sorted(p.glob(f"scores_orth_*q{q}.npz")):
        with np.load(f) as data:
            assert (
                np.array_equal(gold, data["gold"]) and np.isfinite(data["logits"]).all()
            )
            pred = data["logits"].argmax(1)
        ok = pred == gold
        key = f.stem[7:]
        with np.load(p / (key + ".npz")) as w:
            if "strict" in key:
                assert not w["mx"].any() and not w["my"].any()
            assert w["error"].max() < 1e-6
            s = w["s"].tolist()
            err = float(w["error"].max())
        a, b = ok[256:], ridge[256:]
        win, loss = int((a & ~b).sum()), int((~a & b).sum())
        n = win + loss
        prob = min(1, 2 * sum(comb(n, i) for i in range(min(win, loss) + 1)) / 2**n)
        summary[key] = dict(
            seen256=int(ok[:256].sum()),
            novel512=int(a.sum()),
            ridge_seen256=int(ridge[:256].sum()),
            ridge_novel512=int(b.sum()),
            wins=win,
            losses=loss,
            paired_p=prob,
            scale=s,
            max_error=err,
        )
        print(key, list(summary[key].values())[:7])
assert all(
    f"orth_{mode}_q{q}" in summary
    for q in (2, 6)
    for mode in ("joint", "strict", "streams", "strict_streams")
)
(p / "summary.json").write_text(json.dumps(summary, indent=2))
