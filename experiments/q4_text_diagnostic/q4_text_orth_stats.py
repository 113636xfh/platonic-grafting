"""Fit the three scaled isometries on the cached wide-8192 manifest.
Accumulate sufficient statistics in float64 without materializing both target layers.
"""

import numpy as np
import torch
from q4_text_engine import start
from q4_text_donor import extract, save


def pairs():
    data = np.load("scale_inputs.npz")
    idx = np.r_[0:512, 8192:15872]
    rows = data["rows"][idx]
    ids = data["ids"][idx]
    assert ids.shape == (8192, 14)
    x = extract(rows.tolist(), 128)[:, 2:].contiguous()
    assert torch.isfinite(x).all()
    torch.cuda.empty_cache()
    xm = x.mean((0, 1), dtype=torch.float64)
    norm = torch.zeros((), dtype=torch.float64, device="cuda")
    cross = torch.zeros((2, 2048, 8192), device="cuda", dtype=torch.float64)
    total = torch.zeros((2, 8192), device="cuda", dtype=torch.float64)
    cl = start()
    try:
        for i in range(0, len(ids), 128):
            u = ids[i : i + 128]
            pos = np.arange(u.size).reshape(u.shape)[:, 2:].flatten()
            _, _, ms, taps = cl.grad_forward(
                u.flatten(),
                np.arange(0, u.size + 1, 14),
                pos[-1:],
                [],
                forward_taps=[(q, pos, True) for q in (2, 6)],
                keep_ckpt=False,
                max_layer=6,
            )
            a = x[i : i + 128].reshape(-1, 2048).double()
            norm += a.square().sum()
            for j, t in enumerate(taps):
                y = torch.as_tensor(t, device="cuda").half().double()
                cross[j].addmm_(a.T, y)
                total[j] += y.sum(0)
            if (i + 128) % 1024 == 0:
                print("paired", i + 128, ms)
    finally:
        cl.close()
    save(
        "orth_stats.npz",
        cross=cross.cpu().numpy(),
        xm=xm.cpu().numpy(),
        total=total.cpu().numpy(),
        norm=norm.item(),
        n=x.numel() // 2048,
    )


if __name__ == "__main__":
    pairs()
