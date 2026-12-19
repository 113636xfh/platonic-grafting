"""Procrustes from sufficient statistics. Q is stored for row-vector inputs."""

import time
import numpy as np
import torch
from q4_text_donor import save


def solve(cross, energy):
    u, s, vh = torch.linalg.svd(cross, full_matrices=False)
    q = (u @ vh).float()
    err = (q.double() @ q.double().T - torch.eye(len(q))).abs().max().item()
    assert err < 1e-6
    return q, float(s.sum() / energy), err


def fit(modes=("strict", "joint", "streams", "strict_streams")):
    with np.load("orth_stats.npz") as data:
        cross = torch.from_numpy(data["cross"])
        xm = torch.from_numpy(data["xm"])
        total = torch.from_numpy(data["total"])
        n = int(data["n"])
        norm = float(data["norm"])
    for j, layer in enumerate((2, 6)):
        for mode in modes:
            t = time.monotonic()
            centered = not mode.startswith("strict")
            mx = xm if centered else torch.zeros_like(xm)
            my = total[j] / n if centered else torch.zeros_like(total[j])
            cov = cross[j] - mx[:, None] * total[j][None, :]
            energy = norm - n * mx.square().sum()
            blocks = cov.chunk(4 if mode.endswith("streams") else 1, dim=1)
            q, s, e = zip(*(solve(block, energy) for block in blocks))
            print(
                mode,
                layer,
                "s",
                s,
                "orth_err",
                max(e),
                "seconds",
                round(time.monotonic() - t, 2),
            )
            save(
                f"orth_{mode}_q{layer}.npz",
                Q=torch.cat(q, dim=1).numpy(),
                s=np.array(s),
                mx=mx.float().numpy(),
                my=my.float().numpy(),
                error=np.array(e),
            )


if __name__ == "__main__":
    fit()
