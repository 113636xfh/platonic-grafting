"""Training-only fits on top of the existing fixed-bias orthogonal base."""

import numpy as np
import torch
from q4_text_geometry import mat, norm
from q4_text_donor import save


def fit(q):
    stats = np.load("orth_stats.npz")
    gram = np.load("geo_gram.npz")
    g = mat(gram["gram"])
    p = np.load(f"geo_polar_q{q}.npz")
    xm, my, R, u, d = [mat(p[k]) for k in ("mx", "my", "rot", "u", "d")]
    assert norm(xm - mat(gram["xm"])) < 1e-5
    c = mat(stats["cross"][q // 4]) - xm[:, None] * mat(stats["total"][q // 4])[None, :]
    base = np.load(f"orth_fixed_bias_q{q}.npz")
    Q = mat(base["Q"])
    s = float(base["s"][0])
    ridge = mat(np.load("scale_wide_8192.npz")[f"w{q}"])
    eye = torch.eye(len(Q), device="cuda")
    greg = g + 0.1 * g.diag().mean() * eye
    print(q, "ridge normal equation relative error", norm(greg @ ridge - c) / norm(c))
    assert norm(greg @ ridge - c) / norm(c) < 1e-4
    # Least squares gains for a fixed orthogonal map. Its rows are orthonormal.
    in_gain = (c * Q).sum(1) / g.diag()
    out_gain = (c * Q).sum(0) / (Q * (g @ Q)).sum(0)
    stream = (c * Q).reshape(2048, 4, -1).sum((0, 2)) / (Q * (g @ Q)).reshape(
        2048, 4, -1
    ).sum((0, 2))
    sr = (c * R).sum() / g.trace()
    print(
        "scales",
        s,
        "polar optimum",
        float(sr),
        "streams",
        stream.tolist(),
        "in gain quintiles",
        torch.quantile(in_gain, mat([0, 0.1, 0.5, 0.9, 1])).tolist(),
    )
    # Best rank-k correction to sI before fixed Q, under the original ridge objective.
    # W=(sI+AB)Q. Complete the square in the metric G+lambda I.
    L = torch.linalg.cholesky(greg)
    m = torch.cholesky_solve(c @ Q.T, L)
    D = L.T @ (m - s * eye)
    U, S, Vh = torch.linalg.svd(D, full_matrices=False, driver="gesvd")
    A = torch.linalg.solve_triangular(L.T, U, upper=True)
    B = S[:, None] * Vh
    print("recovery error", norm((s * eye + A @ B) @ Q - ridge) / norm(ridge))
    # Input PCA gains: same linear complexity when the PCA basis is frozen.
    e, V = torch.linalg.eigh(g)
    pc = ((V.T @ (c @ Q.T)) * V.T).sum(1) / e
    params = dict(
        in_gain=in_gain,
        out_gain=out_gain,
        stream=stream,
        sr=sr,
        A=A,
        B=B,
        S=S,
        V=V,
        pc=pc,
    )
    save(f"geo_fit_q{q}.npz", **{k: v.cpu().numpy() for k, v in params.items()})


if __name__ == "__main__":
    for q in (2, 6):
        fit(q)
