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
        for name, u in [
            ("native", y),
            ("blank", y * 0),
            ("mean", mean(y)),
            ("graft", z),
            ("graft_mean", mean(z)),
            ("shuffle", z.roll(1, 0)),
            ("swap", y.reshape(64, 12, 4, -1).roll(1, 2).flatten(2)),
        ]:
            results = []
            for j in (0, 32):
                seq = np.tile(ids[j : j + 32], (3, 1))
                seq[32:, 2:14] = enc(" ")[0]
                pos = np.arange(seq.size).reshape(seq.shape)[32:, 2:14].flatten()
                val = u[j : j + 32].repeat(2, 1, 1).reshape(-1, 8192).cpu().numpy()
                _, h, ms, _ = cl.grad_forward(
                    seq.flatten(),
                    np.arange(0, seq.size + 1, seq.shape[1]),
                    np.arange(seq.shape[1] - 1, seq.size, seq.shape[1]),
                    [],
                    l0_zero_pos=pos,
                    hc_replace_injections=[(6, pos, val)],
                    keep_ckpt=False,
                )
                results.append(tensor(h).reshape(3, 32, -1))
            h = torch.cat(results, 1)
            logits = h @ head.T
            print(
                name,
                "Q6",
                F.cosine_similarity(u, y, dim=-1).mean().item(),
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
