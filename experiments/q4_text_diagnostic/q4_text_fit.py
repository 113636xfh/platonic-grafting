from q4_text_engine import start
from q4_text_donor import *


def tensor(a):
    return torch.as_tensor(a, device="cuda", dtype=torch.float32)


def fit(x, y):
    xm, ym = x.mean(0), y.mean(0)
    a = x - xm
    g = a.T @ a
    w = torch.linalg.solve(
        g + torch.eye(len(g), device="cuda") * g.diag().mean() * 0.1, a.T @ (y - ym)
    )
    return w, ym - xm @ w


if __name__ == "__main__":
    rows = data()
    ids = np.array([enc(a + b) for a, b, _, _ in rows])
    n, L = ids.shape
    cl = start()
    taps = []
    try:
        for i, u in enumerate(np.split(ids, 6)):
            pos = np.arange(u.size).reshape(u.shape)[:, 2:].flatten()
            _, _, ms, f = cl.grad_forward(
                u.flatten(),
                np.arange(0, u.size + 1, L),
                pos[-1:],
                [],
                forward_taps=[(6, pos, True)],
                keep_ckpt=False,
                max_layer=6,
            )
            print(i, ms, f[0].shape, f[0].std())
            taps.append(f[0].astype("float16"))
    finally:
        cl.close()
    y = np.concatenate(taps).reshape(n, 12, 8192)
    save("host.npz", y=y)
    d = np.load("donor.npz")
    assert np.array_equal(d["rows"], np.array(rows))
    x = tensor(d["x"][:, 2:]).flatten(0, 1)
    w, b = fit(x[: 512 * 12], tensor(y[:512]).flatten(0, 1))
    save("ridge.npz", w=w.cpu().numpy(), b=b.cpu().numpy())
