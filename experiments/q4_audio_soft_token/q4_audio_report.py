"""Compare matched and cyclically mismatched recordings with identical answer sets."""

from pathlib import Path
import numpy as np
import json

p = Path(__file__).parent / "results/q4_text/audio"
summary = {}
for key in [
    "raw",
    "norm",
    "zero",
    "pre",
    "post",
    "fused",
    "no_rank",
    "obqa_pre",
    "obqa_zero",
    "obqa_raw",
]:
    with np.load(p / f"aud_{key}.npz") as a:
        assert np.isfinite(a["logits"]).all()
        pred = a["pred"]
        obs = key.startswith("obqa")
        gold = a["gold" if obs else "labels"]
        rec = dict(correct=int((pred == gold).sum()), n=len(pred))
        if not obs:
            rec["wrong_shifts"] = [
                int((pred == (gold + k) % 4).sum()) for k in (1, 2, 3)
            ]
        summary[key] = rec
        print(key, rec)
for key in ["no_rank", "pre"]:
    a = np.load(p / "aud_fused.npz")
    b = np.load(p / f"aud_{key}.npz")
    print("agreement with fused", key, int((a["pred"] == b["pred"]).sum()))
(p / "summary.json").write_text(json.dumps(summary, indent=2))
