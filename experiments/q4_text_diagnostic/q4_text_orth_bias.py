"""Fit only the intercept of the uncentered joint Procrustes bridge."""

import numpy as np
from q4_text_donor import save
from q4_text_orth_eval import load_orth
from q4_text_scale_eval import evaluate


def fit_intercepts():
    with np.load("orth_stats.npz") as stats:
        xm = stats["xm"]
        ym = stats["total"] / stats["n"]
    for j, layer in enumerate((2, 6)):
        with np.load(f"orth_strict_q{layer}.npz") as base:
            Q, s = base["Q"], base["s"]
            assert not base["mx"].any() and not base["my"].any()
            bias = (ym[j] - (xm @ Q) * s.item()).astype(np.float32)
            assert np.isfinite(bias).all()
            print(layer, "bias norm", np.linalg.norm(bias))
            save(
                f"orth_fixed_bias_q{layer}.npz",
                Q=Q,
                s=s,
                mx=base["mx"],
                my=bias,
                bias=bias,
                error=base["error"],
            )


if __name__ == "__main__":
    fit_intercepts()
    evaluate(
        (f"scores_orth_fixed_bias_q{q}", q, load_orth(f"orth_fixed_bias_q{q}.npz"))
        for q in (2, 6)
    )
