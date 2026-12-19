"""Left polar decomposition for row-vector maps. All geometry is computed on training data."""

import torch
import numpy as np
from q4_text_donor import save


def mat(x):
    return torch.as_tensor(x, device="cuda", dtype=torch.float64)


def norm(x):
    return x.norm().item()


def analyze(q):
    r = np.load("scale_wide_8192.npz")
    w, b = mat(r[f"w{q}"]), mat(r[f"b{q}"])
    joint = np.load(f"orth_joint_q{q}.npz")
    xm, my = mat(joint["mx"]), mat(joint["my"])
    ev, u = torch.linalg.eigh(w @ w.T)
    assert ev.min() > 0
    d = ev.sqrt()
    h = (u * d) @ u.T
    rot = torch.linalg.solve(h, w)
    I = torch.eye(len(w), device="cuda")
    assert norm(rot @ rot.T - I) < 1e-5
    gain = d.mean()
    p = d.square() / d.square().sum()
    print(
        "Q",
        q,
        "singular min/p01/p10/p25/p50/p75/p90/p99/max",
        torch.quantile(d, mat([0, 0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 1])).tolist(),
    )
    print(
        "condition",
        float(d[-1] / d[0]),
        "energy rank",
        [
            (float(f), int((p.flip(0).cumsum(0) < f).sum() + 1))
            for f in (0.5, 0.9, 0.99)
        ],
        "mean",
        gain.item(),
        "relative distance nearest scaled isometry",
        norm(h - gain * I) / norm(h),
        "offdiag fraction of stretch deviations",
        (norm(h - h.diag().diag()) / norm(h - gain * I)) ** 2,
    )
    print("ridge bias", norm(b), "mean residual", norm(xm @ w + b - my))
    stats = dict(d=d, u=u, rot=rot, mx=xm, my=my)
    for kind in ["fixed_bias", "joint"]:
        a = np.load(f"orth_{kind}_q{q}.npz")
        Q = mat(a["Q"])
        s = float(a["s"][0])
        bo = mat(a["my"]) - s * mat(a["mx"]) @ Q
        c = w @ Q.T
        proj = c @ Q
        print(
            kind,
            "scale",
            s,
            "bias norm/diff",
            norm(bo),
            norm(bo - b),
            "rel delta",
            norm(w - s * Q) / norm(w),
            "polar cosine",
            float((rot * Q).sum() / len(w)),
            "subspace overlap",
            float((rot @ Q.T).square().sum() / len(w)),
            "relative projection residual",
            norm(w - proj) / norm(w),
        )
        print(
            kind,
            "stream Frobenius ratios",
            [norm(t) / norm(v) for t, v in zip(w.chunk(4, 1), (s * Q).chunk(4, 1))],
        )
        print(kind, "delta energy: outside,scalar,diag,symmetric offdiag,skew")
        delta = w - s * Q
        m = c - s * I
        vals = [
            w - proj,
            m.diag().mean() * I,
            (m.diag() - m.diag().mean()).diag(),
            (m + m.T) * 0.5 - m.diag().diag(),
            (m - m.T) * 0.5,
        ]
        frac = [(norm(t) / norm(delta)) ** 2 for t in vals]
        assert abs(sum(frac) - 1) < 1e-5
        print(frac)
        stats[kind + "_fractions"] = mat(frac)
    save(f"geo_polar_q{q}.npz", **{k: v.cpu().numpy() for k, v in stats.items()})


if __name__ == "__main__":
    for q in (2, 6):
        analyze(q)
