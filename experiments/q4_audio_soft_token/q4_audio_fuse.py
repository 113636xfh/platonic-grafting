"""Collapse the Omni L12 text alignment and the rank-64 text map into one affine map."""

from q4_audio_direct import load, mat, save, choose, bridge, np, torch


def fuse():
    old = load("/mnt/ssd2/orth_bridges/orth_split_orderA_O12_Q08.pt")
    grid = load("/mnt/ssd2/orth_bridges/grid_maps_all121.pt")
    for key, v in grid["orth"][12, 8].items():
        a, b = mat(old[key + "_pre"]), mat(v)
        print(key, "grid error", float((a - b).abs().max()))
        assert torch.allclose(a, b)
    U = mat(old["Q_pre"]) * old["s_pre"]
    c = mat(old["my_pre"]) - mat(old["mx_pre"]) @ U
    base = np.load("orth_fixed_bias_q2.npz")
    delta = np.load("geo_adapter64.npz")
    Q = mat(base["Q"])
    W = delta["s"].item() * Q + mat(delta["A"]) @ (mat(delta["B"]) @ Q)
    b = mat(delta["bias"])
    F = (U @ W).float()
    g = (c @ W + b).float()
    save("aud_omni12_q4q2_rank64.npz", W=F.cpu().numpy(), bias=g.cpu().numpy())
    fn = bridge()
    worst = 0.0
    for _, _, h in choose():
        ref = fn(h, "pre")
        got = h.float().cuda() @ F + g
        worst = max(worst, float((ref - got).norm() / ref.norm()))
    print("worst relative output error", worst)
    assert worst < 1e-5


if __name__ == "__main__":
    fuse()
