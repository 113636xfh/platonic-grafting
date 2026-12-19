"""Zero-shot audio readout with the frozen Q3.5 L8 -> Q4 Q2 rank-64 text map."""

import torch, numpy as np, random
from pathlib import Path
from q4_text_donor import host, enc, save
from q4_text_scale_eval import tensor, start, load_lm_head, DEFAULT_LM_HEAD_ST
from q4_text_geometry import mat
import argparse

root = Path.home() / "platonic_omni25_l12"


def load(path):
    return torch.load(path, map_location="cpu", weights_only=False, mmap=True)


def choose():
    data = load(root / "omni25_l12_train_11k.pt")
    rng = random.Random(20261215)
    used = set()
    rows = []
    for group in sorted({t["group"] for t in data if t["group"].startswith("l2_")}):
        pool = [
            t
            for t in data
            if t["group"] == group
            and "Transcript: " in t["a"]
            and 55 <= len(t["h_aut"]) <= 120
        ]
        rng.shuffle(pool)
        items = []
        for t in pool:
            text = t["a"].split("Transcript: ")[-1].strip()
            if text.lower() in used or not 5 <= len(text.split()) <= 12:
                continue
            used.add(text.lower())
            items.append((t["id"], text, t["h_aut"]))
            if len(items) == 16:
                break
        assert len(items) == 16
        items.sort(key=lambda t: len(t[2]))
        for i in range(0, 16, 4):
            block = items[i : i + 4]
            rng.shuffle(block)
            rows.extend(block)
    assert len(rows) == 96
    return rows


def fused_bridge():
    p = np.load("aud_omni12_q4q2_rank64.npz")
    W, b = tensor(p["W"]), tensor(p["bias"])
    return lambda h: tensor(h) @ W + b


def bridge():
    base = np.load("orth_fixed_bias_q2.npz")
    delta = np.load("geo_adapter64.npz")
    Q = mat(base["Q"])
    w = (float(delta["s"][0]) * Q + mat(delta["A"]) @ (mat(delta["B"]) @ Q)).float()
    b = tensor(delta["bias"])
    old = load("/mnt/ssd2/orth_bridges/orth_split_orderA_O12_Q08.pt")

    def apply(h, kind):
        x = tensor(h)
        if kind in ["pre", "post"]:
            x = (x - tensor(old["mx_" + kind])) @ tensor(old["Q_" + kind]) * old[
                "s_" + kind
            ] + tensor(old["my_" + kind])
        elif kind == "no_rank":
            x = (x - tensor(old["mx_pre"])) @ tensor(old["Q_pre"]) * old[
                "s_pre"
            ] + tensor(old["my_pre"])
            return (x @ Q.float()) * base["s"].item() + tensor(base["my"])
        elif kind == "norm":
            x = x * 0.1439 / x.square().mean().sqrt()
        elif kind == "zero":
            return x.new_zeros(len(x), 8192)
        elif kind not in ["raw", "text"]:
            raise ValueError(kind)
        return x @ w + b

    return apply


pre = enc("<|im_start|>user\n")
pad = host.token_to_id("<|endoftext|>")


def suffix(q):
    return enc("\n" + q + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")


def fwd(cl, items):
    toks, cu, pos, vals = [], [0], [], []
    for h, suf in items:
        pos.extend(range(len(toks) + len(pre), len(toks) + len(pre) + len(h)))
        vals.append(h)
        toks.extend(pre + [pad] * len(h) + suf)
        cu.append(len(toks))
    assert len(toks) <= 2048
    p = np.array(pos)
    _, h, _, _ = cl.grad_forward(
        np.array(toks),
        np.array(cu),
        np.array(cu[1:]) - 1,
        [],
        l0_zero_pos=p,
        hc_replace_injections=[(2, p, torch.cat(vals).cpu().numpy())],
        keep_ckpt=False,
    )
    return tensor(h)


def run(extra=False):
    rows = choose()
    apply = bridge()
    if extra:
        fused = fused_bridge()
    ids, txt, features = zip(*rows)
    labels = np.arange(96) % 4
    opts = []
    for i in range(0, 96, 4):
        q = (
            "Which sentence was spoken in the audio?\n"
            + "\n".join(f"({l}) {s}" for l, s in zip("ABCD", txt[i : i + 4]))
            + "\nAnswer with only the single letter A, B, C, or D."
        )
        opts.extend([suffix(q)] * 4)
    if extra:
        assert list(ids) == list(np.load("aud_manifest.npz")["ids"])
    else:
        save(
            "aud_manifest.npz",
            ids=ids,
            txt=txt,
            lens=[len(h) for h in features],
            labels=labels,
        )
    head = (
        load_lm_head(DEFAULT_LM_HEAD_ST, "cpu")[[enc(c)[0] for c in "ABCD"]]
        .float()
        .cuda()
    )
    cl = start()
    try:
        for kind in (
            ["fused", "no_rank"] if extra else ["raw", "zero", "pre", "post", "norm"]
        ):
            hs = []
            batch = []
            size = 0
            for h, suf in zip(features, opts):
                n = len(h) + len(pre) + len(suf)
                if size + n > 2000:
                    hs.append(fwd(cl, batch))
                    batch = []
                    size = 0
                batch.append((fused(h) if kind == "fused" else apply(h, kind), suf))
                size += n
            hs.append(fwd(cl, batch))
            h = torch.cat(hs)
            logits = h @ head.T
            assert torch.isfinite(logits).all()
            pred = logits.argmax(-1).cpu().numpy()
            print(
                kind,
                "correct/96",
                sum(pred == labels),
                "wrong audio shifts",
                [int(sum(pred == (labels + k) % 4)) for k in (1, 2, 3)],
                "hist",
                np.bincount(pred, minlength=4),
            )
            save(
                f"aud_{kind}.npz",
                h=h.cpu().numpy(),
                logits=logits.cpu().numpy(),
                pred=pred,
                labels=labels,
            )
    finally:
        cl.close()


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--extra", action="store_true")
    run(cli.parse_args().extra)
