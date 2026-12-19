"""Eight-candidate evaluation with ordinary routing and the original Q2/Q6 masks."""

from q4_text_scale import np, torch, enc, colors, novel, tensor, start, save
from q4_aut_vjp_train import load_lm_head, DEFAULT_LM_HEAD_ST
from pathlib import Path


def evaluate(bridges=None):
    rows = np.load("scale_inputs.npz")["rows"][-768:]
    seq = np.array([enc(a + b + c) for a, b, c, _ in rows])
    assert seq.shape == (768, 21)
    gold = tensor(rows[:, 3].astype(int)).long()
    x = tensor(np.load("scale_test.npz")["x"])
    weights = load_lm_head(DEFAULT_LM_HEAD_ST, "cpu")
    head = weights[[enc(" " + c)[0] for c in colors + novel]].float().cuda()
    cl = start()

    def run(name, q, params):
        if Path(name + ".npz").exists():
            return
        hs = []
        for i in range(0, len(seq), 96):
            u = seq[i : i + 96].copy()
            kw = {}
            if q:
                u[:, 2:14] = enc(" ")[0]
                pos = np.arange(u.size).reshape(u.shape)[:, 2:14].flatten()
                batch = x[i : i + 96]
                if callable(params):
                    out = params(batch)
                else:
                    w, b = params
                    out = batch @ w + b
                value = out.reshape(-1, 8192).cpu().numpy()
                kw = dict(l0_zero_pos=pos, hc_replace_injections=[(q, pos, value)])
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
        logits = torch.cat([h[:256] @ head[:8].T, h[256:] @ head[8:].T])
        assert torch.isfinite(logits).all()
        ok = logits.argmax(-1) == gold
        print(
            name,
            "seen/256",
            ok[:256].sum().item(),
            "novel/512",
            ok[256:].sum().item(),
            "old64",
            ok[:64].sum().item(),
            ok[256:320].sum().item(),
        )
        save(
            name + ".npz",
            h=h.cpu().numpy(),
            logits=logits.cpu().numpy(),
            gold=gold.cpu().numpy(),
        )

    try:
        if bridges is not None:
            for name, q, bridge in bridges:
                run(name, q, bridge)
            return
        run("scores_teacher", 0, None)
        for key in [
            "original",
            "narrow_512",
            "narrow_2048",
            "narrow_8192",
            "wide_2048",
            "wide_8192",
        ]:
            for q in (2, 6):
                if key == "original":
                    p = np.load("ridge2.npz" if q == 2 else "ridge.npz")
                    params = tensor(p["w"]), tensor(p["b"])
                else:
                    p = np.load("scale_" + key + ".npz")
                    params = tensor(p[f"w{q}"]), tensor(p[f"b{q}"])
                run(f"scores_{key}_q{q}", q, params)
    finally:
        cl.close()


if __name__ == "__main__":
    evaluate()
