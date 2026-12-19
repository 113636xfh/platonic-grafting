"""Nested sample-size study. Keep the old test rows as the first 64 in each test."""

import random
import numpy as np
import torch
from q4_text_donor import host, enc, shared, colors, names, extract, save
from q4_text_engine import start
from q4_text_fit import tensor

novel = "orange purple gray gold silver grey violet cyan".split()
sizes = (512, 2048, 8192)


def make():
    orig = np.load("donor.npz")["rows"].tolist()
    new = np.load("novel.npz")["rows"].tolist()
    used = {r[1] for r in orig + new}

    def rows(seed, pool, count, test=False):
        rng = random.Random(seed)
        out = []
        while len(out) < count:
            a, b, c = rng.sample(names, 3)
            x, y, z = rng.sample(pool, 3)
            k = rng.randrange(3)
            if test:
                v = pool[len(out) % 8]
                rest = rng.sample([t for t in pool if t != v], 2)
                rest.insert(k, v)
                x, y, z = rest
            body = f" {a} is {x}, {b} is {y}, {c} is {z}."
            if body in used:
                continue
            used.add(body)
            out.append(
                [
                    "Colors:",
                    body,
                    f" What color is {[a, b, c][k]}? Answer:",
                    str(pool.index([x, y, z][k])),
                ]
            )
        return out

    test = orig[512:] + rows(150, colors, 192, True) + new + rows(151, novel, 448, True)
    narrow = orig[:512] + rows(155, colors, 7680)
    # Keep entities and positions matched, exchange only the value tokens.
    words = [
        w[1:]
        for w, i in sorted(host.get_vocab().items(), key=lambda t: t[1])
        if w.startswith("Ġ")
        and w[1:].isascii()
        and w[1:].islower()
        and w[1:].isalpha()
        and len(w) > 3
        and w[1:] not in novel + colors
        and shared(" " + w[1:])
    ][:4096]
    assert len(words) == 4096
    rng = random.Random(156)
    wide = orig[:512]
    for pre, body, suf, _ in narrow[512:]:
        a, b, c = body.split()[::3]
        x, y, z = rng.sample(words, 3)
        wide.append([pre, f" {a} is {x}, {b} is {y}, {c} is {z}.", suf, "-1"])
    return np.array(narrow + wide[512:] + test)


def train():
    rows = make()
    ids = np.array([enc(a + b) for a, b, _, _ in rows])
    assert ids.shape == (16640, 14)
    assert not set(ids[:-768].flat).intersection(enc(" " + c)[0] for c in novel)
    save("scale_inputs.npz", rows=rows, ids=ids)
    x = extract(rows.tolist(), 128)[:, 2:].contiguous()
    assert torch.isfinite(x).all()
    # Preserve original test features to avoid donor batch-size effects.
    for file, sl in [
        ("donor.npz", slice(-768, -704)),
        ("novel.npz", slice(-512, -448)),
    ]:
        x[sl] = torch.from_numpy(np.load(file)["x"][-64:, 2:])
    save("scale_test.npz", x=x[-768:].cpu().numpy())
    torch.cuda.empty_cache()
    cl = start()
    try:
        for label, idx in [
            ("narrow", np.arange(8192)),
            ("wide", np.r_[0:512, 8192:15872]),
        ]:
            ys = torch.empty((8192, 12, 2, 8192), dtype=torch.float16, device="cuda")
            for i in range(0, 8192, 128):
                u = ids[idx[i : i + 128]]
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
                for j, t in enumerate(taps):
                    ys[i : i + 128, :, j] = torch.from_numpy(t.reshape(128, 12, 8192))
                n = i + 128
                if n % 1024 == 0:
                    print(label, n, ms)
                if n not in sizes or (label == "wide" and n == 512):
                    continue
                # Accumulate centered Gram and cross products in bounded chunks.
                a = x[idx[:n]].flatten(0, 1).float()
                xm = a.mean(0)
                a -= xm
                gram = a.T @ a
                gram.diagonal().add_(gram.diagonal().mean() * 0.1)
                params = {}
                for j, q in enumerate([2, 6]):
                    y = ys[:n, :, j].reshape(-1, 8192)
                    ym = y.mean(0, dtype=torch.float32)
                    cross = torch.zeros(2048, 8192, device="cuda")
                    for xx, yy in zip(a.split(4096), y.split(4096)):
                        cross.addmm_(xx.T, yy.float() - ym)
                    w = torch.linalg.solve(gram, cross)
                    assert torch.isfinite(w).all()
                    params[f"w{q}"] = w.cpu().numpy()
                    params[f"b{q}"] = (ym - xm @ w).cpu().numpy()
                    del y
                save(f"scale_{label}_{n}.npz", **params)
                del a
            del ys
    finally:
        cl.close()


if __name__ == "__main__":
    train()
