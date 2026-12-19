from q4_text_fit import *
from q4_aut_vjp_train import load_lm_head, DEFAULT_LM_HEAD_ST
import torch.nn.functional as F


def mean(u):
    return (
        u.reshape(len(u), 12, 4, -1)
        .mean(2, keepdim=True)
        .expand(-1, -1, 4, -1)
        .flatten(2)
    )


def evaluate():
    rows = np.load("donor.npz")["rows"][-64:]
    ids = np.array([enc(a + b + c) for a, b, c, _ in rows])
    gold = tensor(rows[:, 3].astype(int)).long()
    head = (
        load_lm_head(DEFAULT_LM_HEAD_ST, "cpu")[[enc(" " + c)[0] for c in colors]]
        .float()
        .cuda()
    )
    y = tensor(np.load("host.npz")["y"][-64:])
    d = np.load("ridge.npz")
    z = tensor(np.load("donor.npz")["x"][-64:, 2:]) @ tensor(d["w"]) + tensor(d["b"])
    cl = start(True)
    try:
        for cu in [[0, 2, 3, 6], [0, 6]]:
            try:
                cl.grad_forward(
                    np.arange(6), np.array(cu), np.array([5]), [], keep_ckpt=False
                )
                raise AssertionError("malformed triplet accepted")
            except RuntimeError as ex:
                assert "triplet" in str(ex).lower(), ex
                print(ex)
        all_ids = np.array(
            [enc(a + b + c) for a, b, c, _ in np.load("donor.npz")["rows"]]
        )
        taps = []
        for u in np.split(all_ids, 8):
            pos = np.arange(u.size)
            _, _, _, f = cl.grad_forward(
                u.flatten(),
                np.arange(0, u.size + 1, 21),
                pos[-1:],
                [],
                forward_taps=[(q, pos, True) for q in (2, 4, 6)],
                keep_ckpt=False,
                max_layer=6,
            )
            taps.append(np.array(f, dtype=np.float16).reshape(3, len(u), 21, 8192))
        states = np.concatenate(taps, axis=1)
        save("layers.npz", states=states)
        x = tensor(np.load("donor.npz")["x"][:, 2:])
        tests = []
        for i, q in enumerate([2, 4]):
            target = tensor(states[i, :, 2:14])
            w, b = fit(x[:512].flatten(0, 1), target[:512].flatten(0, 1))
            save(f"ridge{q}.npz", w=w.cpu().numpy(), b=b.cpu().numpy())
            tests.extend(
                [(f"own{q}", target[-64:], q), (f"fit{q}", x[-64:] @ w + b, q)]
            )
        suffix = tensor(states[2, -64:, 14:])
        scaled = (
            mean(z) * z.norm(dim=-1, keepdim=True) / mean(z).norm(dim=-1, keepdim=True)
        )
        tests.extend(
            [
                ("own6", y, 6),
                ("fit6", z, 6),
                ("scaled", scaled, 6),
                ("all6", y, 6),
                ("suffix6", y * 0, 6),
                ("fit_suffix", z, 6),
            ]
        )
        for name, u, q in tests:
            results = []
            for j in (0, 32):
                seq = np.tile(ids[j : j + 32], (3, 1))
                seq[32:, 2:14] = enc(" ")[0]
                pos = np.arange(seq.size).reshape(seq.shape)[32:, 2:14].flatten()
                val = u[j : j + 32].repeat(2, 1, 1).reshape(-1, 8192).cpu().numpy()
                inj = [(q, pos, val)]
                if name in ["all6", "suffix6", "fit_suffix"]:
                    sp = np.arange(seq.size).reshape(seq.shape)[32:, 14:].flatten()
                    inj.append(
                        (
                            6,
                            sp,
                            suffix[j : j + 32]
                            .repeat(2, 1, 1)
                            .reshape(-1, 8192)
                            .cpu()
                            .numpy(),
                        )
                    )
                _, h, ms, _ = cl.grad_forward(
                    seq.flatten(),
                    np.arange(0, seq.size + 1, seq.shape[1]),
                    np.arange(seq.shape[1] - 1, seq.size, seq.shape[1]),
                    [],
                    l0_zero_pos=pos,
                    hc_replace_injections=inj,
                    keep_ckpt=False,
                )
                results.append(tensor(h).reshape(3, 32, -1))
            h = torch.cat(results, 1)
            logits = h @ head.T
            print(
                name,
                "Q" + str(q),
                F.cosine_similarity(u, tensor(states[q // 2 - 1, -64:, 2:14]), dim=-1)
                .mean()
                .item(),
                "correct",
                (logits.argmax(-1) == gold).sum(1).tolist(),
                "cos",
                F.cosine_similarity(h, h[:1], dim=-1).mean(1).tolist(),
                "CE",
                [F.cross_entropy(l, gold).item() for l in logits],
            )
            save(
                name + ".npz",
                h=h.cpu().numpy(),
                logits=logits.cpu().numpy(),
                gold=gold.cpu().numpy(),
            )
    finally:
        cl.close()


if __name__ == "__main__":
    evaluate()
