"""Independent evaluation on 24 new value tokens in three eight-way banks."""

import numpy as np
import torch, random, time
from q4_text_donor import save, names, enc, extract, shared
from q4_text_geometry import mat
from q4_text_scale_eval import start, tensor, load_lm_head, DEFAULT_LM_HEAD_ST


def compact():
    fit = np.load("geo_fit_q2.npz")
    base = np.load("orth_fixed_bias_q2.npz")
    p = np.load("geo_polar_q2.npz")
    a, b = mat(fit["A"][:, :64]), mat(fit["B"][:64])
    Q = mat(base["Q"])
    w = float(base["s"][0]) * Q + a @ (b @ Q)
    bias = mat(p["my"]) - mat(p["mx"]) @ w
    save(
        "geo_adapter64.npz",
        A=a.cpu().numpy(),
        B=b.cpu().numpy(),
        s=base["s"],
        bias=bias.float().cpu().numpy(),
    )
    return w.float(), bias.float()


def run():
    adapter = compact()
    banks = [
        "navy lime teal bronze beige coral olive amber".split(),
        "lavender turquoise ivory jade peach ruby pearl mint".split(),
        "plum crimson rust charcoal salmon azure copper lemon".split(),
    ]
    train = set(np.load("scale_inputs.npz")["ids"][:-768].flat)
    assert all(
        shared(" " + t) and enc(" " + t)[0] not in train for bank in banks for t in bank
    )
    rng = random.Random(314159)
    rows = []
    for bank in banks:
        for i in range(256):
            a, b, c = rng.sample(names, 3)
            idx = i % 8
            k = rng.randrange(3)
            vals = rng.sample([t for t in bank if t != bank[idx]], 2)
            vals.insert(k, bank[idx])
            x, y, z = vals
            rows.append(
                (
                    "Colors:",
                    f" {a} is {x}, {b} is {y}, {c} is {z}.",
                    f" What color is {[a, b, c][k]}? Answer:",
                    idx,
                )
            )
    seq = np.array([enc(a + b + c) for a, b, c, _ in rows])
    assert seq.shape == (768, 21)
    x = extract(rows, 128)[:, 2:].float().contiguous()
    save(
        "geo_holdout.npz", rows=np.array(rows), banks=np.array(banks), x=x.cpu().numpy()
    )
    torch.cuda.empty_cache()
    gold = tensor([r[3] for r in rows]).long()
    heads = (
        load_lm_head(DEFAULT_LM_HEAD_ST, "cpu")[
            [enc(" " + c)[0] for bank in banks for c in bank]
        ]
        .reshape(3, 8, -1)
        .float()
        .cuda()
    )
    base = np.load("orth_fixed_bias_q2.npz")
    ridge = np.load("scale_wide_8192.npz")
    for _ in range(180):
        if __import__("pathlib").Path("geo_scores_rank256_q6.npz").exists():
            break
        time.sleep(1)
    cl = start()
    try:
        for label, params in [
            ("teacher", None),
            ("base", (tensor(base["Q"]) * float(base["s"][0]), tensor(base["my"]))),
            ("ridge", (tensor(ridge["w2"]), tensor(ridge["b2"]))),
            ("rank64", adapter),
        ]:
            hs = []
            for i in range(0, len(seq), 96):
                u = seq[i : i + 96].copy()
                kw = {}
                if params:
                    u[:, 2:14] = enc(" ")[0]
                    pos = np.arange(u.size).reshape(u.shape)[:, 2:14].flatten()
                    val = (
                        (x[i : i + 96] @ params[0] + params[1])
                        .reshape(-1, 8192)
                        .cpu()
                        .numpy()
                    )
                    kw = dict(l0_zero_pos=pos, hc_replace_injections=[(2, pos, val)])
                _, h, _, _ = cl.grad_forward(
                    u.flatten(),
                    np.arange(0, u.size + 1, 21),
                    np.arange(20, u.size, 21),
                    [],
                    keep_ckpt=False,
                    **kw,
                )
                hs.append(tensor(h))
            h = torch.cat(hs)
            logits = (h.reshape(3, 256, -1) @ heads.transpose(1, 2)).reshape(-1, 8)
            ok = logits.argmax(-1) == gold
            print(label, ok.reshape(3, 256).sum(1).tolist(), ok.sum().item())
            save(
                "geo_fresh_" + label + ".npz",
                h=h.cpu().numpy(),
                logits=logits.cpu().numpy(),
                gold=gold.cpu().numpy(),
            )
    finally:
        cl.close()


if __name__ == "__main__":
    run()
