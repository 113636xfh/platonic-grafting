"""Run matrix interventions with common training means, natural routing and fixed test inputs."""

import torch
import numpy as np
from q4_text_geometry import mat
from q4_text_scale_eval import evaluate


def models():
    for q in (2, 6):
        p = np.load(f"geo_polar_q{q}.npz")
        xm, my, R, u, d = [mat(p[k]) for k in ("mx", "my", "rot", "u", "d")]
        H = (u * d) @ u.T
        base = np.load(f"orth_fixed_bias_q{q}.npz")
        Q = mat(base["Q"])
        s = float(base["s"][0])
        fit = np.load(f"geo_fit_q{q}.npz")
        stream, ig, og, sr, A, B, V, pc = [
            mat(fit[k])
            for k in ("stream", "in_gain", "out_gain", "sr", "A", "B", "V", "pc")
        ]

        def variant(name, w):
            return f"geo_scores_{name}_q{q}", q, (w.float(), (my - xm @ w).float())

        yield variant("stream", Q * stream.repeat_interleave(2048))
        yield variant("input", ig[:, None] * Q)
        yield variant("output", Q * og)
        yield variant("pca", (V * pc) @ (V.T @ Q))
        yield variant("polar", sr * R)
        yield variant("stretch", H @ Q)
        if q == 2:
            yield variant("polar_same_scale", s * R)
            yield variant("joint_stretch", H @ mat(np.load("orth_joint_q2.npz")["Q"]))
            yield variant("diag_stretch", H.diag()[:, None] * Q)
        for k in [16, 64, 256, 512, 2048] if q == 2 else [64, 256]:
            yield variant(f"rank{k}", s * Q + A[:, :k] @ (B[:k] @ Q))


if __name__ == "__main__":
    evaluate(models())
