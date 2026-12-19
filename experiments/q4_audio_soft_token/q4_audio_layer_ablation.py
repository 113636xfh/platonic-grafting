"""Controlled O4 vs O8 vs O12 layer ablation on Qwen4-35B Q2 soft-token + Rank-16 SFT.

Reuses the exact same 160 train clips (soft_train.npz), 96 held-out test clips (aud_manifest.npz),
18 boundary soft tokens, 32-step training budget, and full greedy free-generation WER evaluation
as q4_audio_soft.py / q4_audio_soft_full.py.
"""

import json
import os
import random
import re
import time
from pathlib import Path

import numpy as np
import torch

from q4_audio_direct import (
    DEFAULT_LM_HEAD_ST,
    enc,
    fwd,
    host,
    load,
    load_lm_head,
    pad,
    pre,
    save,
    start,
    tensor,
)
from q4_audio_soft import END, LEFT, N, RIGHT, S, STEPS, clean, init
from q4_audio_soft_eval import batches
from q4_aut_vjp_train import chunked_hidden_ce_kl_and_grad

PATHS = {
    4: Path("/mnt/hdd2/Small-audio_encoder/cache/platonic_omni25_l4/omni25_l4_train_11k.pt"),
    8: Path("/mnt/hdd2/Small-audio_encoder/cache/platonic_omni25_l8/omni25_l8_train_11k.pt"),
    12: Path.home() / "platonic_omni25_l12/omni25_l12_train_11k.pt",
}


def words(s):
    return re.findall(r"[a-z0-9]+(?:'[a-z]+)?", s.lower())


def edits(a, b):
    d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        row = [i]
        for j, y in enumerate(b, 1):
            row.append(min(row[-1] + 1, d[j] + 1, d[j - 1] + int(x != y)))
        d = row
    return d[-1]


def wer_metrics(rows):
    ref = [words(r["text"]) for r in rows]
    hyp = [words(r["output"]) for r in rows]
    errs = [edits(a, b) for a, b in zip(ref, hyp)]
    cnt = sum(map(len, ref))
    return dict(
        n=len(rows),
        literal=sum(r["text"] == r["output"] for r in rows),
        exact=errs.count(0),
        ended=sum(r["ended"] for r in rows),
        words=cnt,
        errors=sum(errs),
        wer=sum(errs) / cnt,
    )


def fit_ridge_bridges(layers=(4, 8), n_fit=2000, lam=10.0):
    test_m = np.load("aud_manifest.npz")
    train_m = np.load("soft_train.npz")
    test_ids = list(test_m["ids"])
    test_txt = list(test_m["txt"])
    train_ids = list(train_m["ids"])
    train_txt = list(train_m["text"])

    exclude_ids = set(test_ids)
    exclude_clean = {clean(t) for t in test_txt}
    exclude_files = {x.split("_arctic_")[-1] for x in test_ids if "_arctic_" in x}

    p12 = np.load("aud_omni12_q4q2_rank64.npz")
    W12 = torch.as_tensor(p12["W"], dtype=torch.float32, device="cuda")
    b12 = torch.as_tensor(p12["bias"], dtype=torch.float32, device="cuda")

    print("[ridge] loading O12 cache...", flush=True)
    d12 = load(PATHS[12])
    m12 = {}
    fit_ids = []
    for t in d12:
        tid = t["id"]
        m12[tid] = t["h_aut"]
        if tid in exclude_ids:
            continue
        if "_arctic_" in tid and tid.split("_arctic_")[-1] in exclude_files:
            continue
        ans = t.get("a", "")
        if "Transcript: " in ans and clean(ans.split("Transcript: ")[-1]) in exclude_clean:
            continue
        fit_ids.append(tid)

    rng = random.Random(223)
    rng.shuffle(fit_ids)
    fit_ids = fit_ids[:n_fit]
    print(f"[ridge] fit_ids={len(fit_ids)}, train_ids={len(train_ids)}, test_ids={len(test_ids)}", flush=True)

    bundles = {}
    for L in layers:
        t0 = time.monotonic()
        print(f"[ridge L={L}] loading {PATHS[L]}...", flush=True)
        dL = load(PATHS[L])
        mL = {t["id"]: t["h_aut"] for t in dL}

        xtx = torch.zeros((2049, 2049), dtype=torch.float64, device="cuda")
        xty = torch.zeros((2049, 8192), dtype=torch.float64, device="cuda")
        n_frames = 0
        for tid in fit_ids:
            x = mL[tid].to("cuda", dtype=torch.float32)
            y12 = m12[tid].to("cuda", dtype=torch.float32)
            y = y12 @ W12 + b12
            ones = torch.ones((x.shape[0], 1), dtype=torch.float32, device="cuda")
            xa = torch.cat([x, ones], dim=1).double()
            xtx.addmm_(xa.T, xa)
            xty.addmm_(xa.T, y.double())
            n_frames += x.shape[0]

        reg = torch.eye(2049, dtype=torch.float64, device="cuda") * lam
        reg[-1, -1] = 0.0
        sol = torch.linalg.solve(xtx + reg, xty).float()
        W_L = sol[:-1].contiguous()
        b_L = sol[-1].contiguous()

        # Held-out 96-clip reconstruction metrics vs O12 -> Q4 Q2
        num, den, cos_sum, cos_cnt = 0.0, 0.0, 0.0, 0
        for tid in test_ids:
            x = mL[tid].to("cuda", dtype=torch.float32)
            y_ref = m12[tid].to("cuda", dtype=torch.float32) @ W12 + b12
            y_hat = x @ W_L + b_L
            num += (y_hat - y_ref).square().sum().item()
            den += (y_ref - y_ref.mean(0, keepdim=True)).square().sum().item()
            cos_sum += torch.nn.functional.cosine_similarity(y_hat, y_ref, dim=-1).sum().item()
            cos_cnt += x.shape[0]
        r2 = 1.0 - num / max(den, 1e-12)
        cos = cos_sum / max(cos_cnt, 1)
        print(
            f"[ridge L={L}] frames={n_frames} test_R2={r2:.4f} test_cos={cos:.4f} ({time.monotonic()-t0:.1f}s)",
            flush=True,
        )

        save(
            f"bridge_l{L}_q4q2.npz",
            W=W_L.cpu().numpy(),
            bias=b_L.cpu().numpy(),
            r2=np.array([r2]),
            cos=np.array([cos]),
        )
        bundles[L] = dict(
            W=W_L.cpu(),
            b=b_L.cpu(),
            r2=r2,
            cos=cos,
            train_rows=[(tid, txt, mL[tid].clone()) for tid, txt in zip(train_ids, train_txt)],
            test_rows=[(tid, txt, mL[tid].clone()) for tid, txt in zip(test_ids, test_txt)],
        )
        del dL, mL
    del d12, m12
    return bundles


class LayerWrap(torch.nn.Module):
    def __init__(self, state, W, b):
        super().__init__()
        self.register_buffer("W", W.to("cuda", dtype=torch.float32))
        self.register_buffer("b", b.to("cuda", dtype=torch.float32))
        self.soft = torch.nn.Parameter(state.clone())
        self.a = torch.nn.Parameter(
            torch.randn(2048, 16, device="cuda") / 2048**0.5, requires_grad=False
        )
        self.b_lora = torch.nn.Parameter(
            torch.zeros(16, 8192, device="cuda"), requires_grad=False
        )

    def forward(self, h):
        x = tensor(h)
        z = x @ self.W + self.b + (x @ self.a) @ self.b_lora
        return torch.cat([self.soft[: len(LEFT)], z, self.soft[len(LEFT) :]])


def pack(rows, model):
    toks, cu, pos, vals, read, targets = [], [0], [], [], [], []
    for key, text, h in rows:
        z = model(h)
        pos.extend(range(len(toks) + len(pre), len(toks) + len(pre) + len(z)))
        vals.append(z)
        toks.extend(pre + [pad] * len(z) + S)
        ids = enc(text)
        read.extend(range(len(toks) - 1, len(toks) + len(ids)))
        targets.extend(ids + [END])
        toks.extend(ids)
        cu.append(len(toks))
    assert len(toks) <= 2048
    return (
        np.array(toks),
        np.array(cu),
        np.array(pos),
        torch.cat(vals),
        np.array(read),
        np.array(targets),
    )


def run_phase(cl, head, model, rows, tag, lr, adapt=False):
    pars = [dict(params=[model.soft], lr=lr)]
    if adapt:
        model.a.requires_grad_(True)
        model.b_lora.requires_grad_(True)
        pars.append(dict(params=[model.a, model.b_lora], lr=0.00018))
    opt = torch.optim.AdamW(pars, weight_decay=0)
    t0 = time.monotonic()
    for i in range(0, len(rows), N):
        opt.zero_grad(set_to_none=True)
        toks, cu, p, z, read, targets = pack(rows[i : i + N], model)
        ckpt, h, ms, _ = cl.grad_forward(
            toks,
            cu,
            read,
            [],
            l0_zero_pos=p,
            hc_replace_injections=[(2, p, z.detach().cpu().numpy())],
            keep_ckpt=True,
        )
        ce, _, _, top = chunked_hidden_ce_kl_and_grad(h, targets, head, "cuda")
        grads, _ = cl.grad_backward(
            ckpt, len(toks), read, top, [(2, p)], full_hc_taps=True
        )
        z.backward(tensor(grads[0]))
        g = torch.nn.utils.clip_grad_norm_(
            model.parameters(), 1.0, error_if_nonfinite=True
        )
        assert g > 0
        opt.step()
        if (i // N + 1) in (1, 8, 16):
            print(
                f"  [{tag}] step {i // N + 1:2d}/{STEPS} loss={ce:.4f} gn={float(g):.3f} t={time.monotonic()-t0:.1f}s",
                flush=True,
            )


@torch.no_grad()
def eval_full(cl, head, model, test_rows, tag):
    stop = {host.token_to_id(t) for t in ("<|im_end|>", "<|endoftext|>")}
    wrong = [((i + 1) % 4) + (i // 4) * 4 for i in range(len(test_rows))]
    tests = [
        (dict(i=i, id=key, text=gt, gen=[], ended=False, wrong=wrong[i]), model(h))
        for i, (key, gt, h) in enumerate(test_rows)
    ]
    for t in range(24):
        active = [pair for pair in tests if not pair[0]["ended"]]
        if not active:
            break
        for batch in batches(active, lambda x: len(x[1]) + len(pre) + len(S) + t):
            hs = fwd(cl, [(z, S + r["gen"]) for r, z in batch])
            logits = hs.half() @ head.T
            assert torch.isfinite(logits).all()
            for (r, _), tok in zip(batch, logits.argmax(1).tolist()):
                if tok in stop:
                    r["ended"] = True
                else:
                    r["gen"].append(tok)
    recs = []
    for r, _ in tests:
        r["output"] = host.decode(r["gen"], skip_special_tokens=False)
        recs.append(r)
    m = wer_metrics(recs)
    swapped = [
        dict(r, output=recs[r["wrong"]]["output"], ended=recs[r["wrong"]]["ended"])
        for r in recs
    ]
    ms = wer_metrics(swapped)
    save(
        f"layer_ablation_{tag}_full.npz",
        records=np.array([json.dumps(r) for r in recs]),
    )
    return m, ms


def main():
    os.chdir("/home/xfh/pg_text_dec15")
    bundles = fit_ridge_bridges((4, 8))
    head = load_lm_head(DEFAULT_LM_HEAD_ST, "cuda")
    cl = start()
    results = {}
    try:
        init_state = init(cl)
        for L in (4, 8):
            torch.manual_seed(223)
            b = bundles[L]
            model = LayerWrap(init_state, b["W"], b["b"])
            print(f"\n=== Training O{L:02d} -> Q4 Q2 (32 steps) ===", flush=True)
            run_phase(cl, head, model, b["train_rows"][: N * STEPS], f"L{L}_warm", 0.003, False)
            run_phase(cl, head, model, b["train_rows"][N * STEPS :], f"L{L}_joint", 0.0015, True)
            save(
                f"layer_ablation_l{L}_ckpt.npz",
                soft=model.soft.detach().cpu().numpy(),
                a=model.a.detach().cpu().numpy(),
                b_lora=model.b_lora.detach().cpu().numpy(),
            )
            m, ms = eval_full(cl, head, model, b["test_rows"], f"l{L}")
            results[f"O{L:02d}"] = dict(
                ridge_r2=round(b["r2"], 4),
                ridge_cos=round(b["cos"], 4),
                matched=m,
                swapped=ms,
            )
            print(
                f"[RESULT O{L:02d}] exact={m['exact']}/96 ({100*m['exact']/96:.1f}%) "
                f"WER={100*m['wer']:.1f}% ended={m['ended']}/96 | swapped_WER={100*ms['wer']:.1f}%",
                flush=True,
            )
    finally:
        cl.close()

    with open("layer_ablation_summary.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\n=== SUMMARY ===", flush=True)
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
