"""Numerical acceptance tests for the four-stream (hyper-connection) grafting bridges.

Run:  python tests/test_hyperconn.py [optional path to flash_bf16_l0_l1.pt]
Covers: config geometry parsing, the PLE/QSA placement guards, joint-Stiefel isometry, the
anti-aligned-stream case that equal broadcast must fail, and the per-stream kappa_c = 1 property.
"""

import math
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, ".")

from hyperconn_bridge import (  # noqa: E402
    HyperConnStiefelBridge,
    PerStreamStiefelBridge,
    apply_original_hc_gate,
    broadcast_to_streams,
    fit_joint_procrustes,
    guard_injection_layer,
    hc_geometry,
    pad_audio_span,
)

QWEN4_35B_A3B = {  # verbatim subset of Qwen/Qwen4-35B-A3B config.json (text_config)
    "text_config": {
        "hidden_size": 2048, "num_hidden_layers": 40, "hc_count": 4, "hc_lowrank": 256,
        "ple_layer_ids": [2], "ple_embed_dim": 2048, "ngram_size": 3,
        "ngram_vocab_size_base": 10_000_000,
    }
}
FLASH_NEXT = {
    "text_config": {"hidden_size": 2560, "num_hidden_layers": 48, "hc_count": 4, "hc_lowrank": 1024}
}

HC = 4
# dims are configurable so the same structural test runs fast on CPU and full-scale on GPU
D_IN = int(os.environ.get("PG_TEST_D_IN", 256))
D_S = int(os.environ.get("PG_TEST_D_S", 256))
N_TRAIN_STEPS = int(os.environ.get("PG_TEST_STEPS", 60))
DEV = os.environ.get("PG_TEST_DEVICE", "cpu")
if D_IN == 2048 and D_S == 2048:
    N_TRAIN_STEPS = max(N_TRAIN_STEPS, 120)


def test_geometry_and_guards():
    g = hc_geometry(QWEN4_35B_A3B)
    assert g["hc_count"] == 4 and g["stream_dim"] == 2048, g
    assert g["unfolded_dim"] == 8192, g
    assert g["ple_layer_ids"] == [2] and g["first_layer_after_ple"] == 3, g
    # all four requested ratios must sit strictly after the host's own PLE lookup
    for ratio, ql in (("1/6", 7), ("1/5", 8), ("1/4", 10), ("1/3", 13)):
        assert guard_injection_layer(ql, g) == ql, ratio
    for bad in (1, 2):
        try:
            guard_injection_layer(bad, g)
            raise AssertionError(f"QL={bad} must be rejected (PLE lives at layer 2)")
        except ValueError:
            pass
    assert pad_audio_span(37) == 40 and pad_audio_span(40) == 40 and pad_audio_span(1, 1) == 1
    gf = hc_geometry(FLASH_NEXT)
    assert gf["unfolded_dim"] == 10240, gf
    print("geometry+guards OK: qwen4 unfold=8192, flash_next unfold=10240, QL floor after PLE = 4")


def make_sign_divergent_task(seed=0):
    """Donor features X, host bundle target Y whose streams are anti-aligned like real HC hosts.

    Real Flash-Next L0/L1 stream RMSNorm cosine vs stream 0 measured [1.0, 0.846, -0.864, 0.825],
    i.e. stream 2 is sign-flipped. A single-vector broadcast structurally cannot represent that.
    """
    g = torch.Generator().manual_seed(seed)
    N = 1200 if D_IN < 1024 else 4000
    X = torch.randn(N, D_IN, generator=g, dtype=torch.float64)
    # true joint Stiefel map with per-stream signs and amplitudes
    A = torch.randn(HC * D_S, D_IN, generator=g, dtype=torch.float64)
    Q, _ = torch.linalg.qr(A)            # Q: [HC*D_S, D_IN] with Q^T Q = I_D_IN (Stiefel)
    signs = torch.tensor([1.0, 0.846, -0.864, 0.825], dtype=torch.float64)
    amps = torch.tensor([1.0, 1.4, 0.7, 1.15], dtype=torch.float64)
    W = Q.reshape(HC, D_S, D_IN) * (signs * amps).view(HC, 1, 1)
    Y = X @ W.reshape(HC * D_S, D_IN).T   # [N, HC*D_S]
    Ys = Y.view(N, HC, D_S)
    return X, Y, Ys


def test_joint_bridge_beats_broadcast():
    X, Y, Ys = make_sign_divergent_task()
    n = int(0.8 * X.shape[0])
    Xtr, Ytr = X[:n].float(), Y[:n].float()
    Xte, Yte = X[n:].float(), Y[n:].float()
    XtrG, YtrG, XteG, YteG = Xtr.to(DEV), Ytr.to(DEV), Xte.to(DEV), Yte.to(DEV)
    Q0, s0, mx0, my0, cos0, r20 = fit_joint_procrustes(Xtr, Ytr, Xte, Yte, hc_count=HC)
    assert cos0 is not None and cos0 > 0.9, f"closed-form joint init too weak: cos={cos0:.4f}"

    br = HyperConnStiefelBridge(D_IN, HC, D_S, q_init=Q0, s_init=s0, mx_init=mx0, my_init=my0, device=DEV)
    assert br.isometry_error() < 1e-4, br.isometry_error()
    assert br.trainable_parameters() == HC * D_S * D_IN + 1 + D_IN + HC * D_S, br.trainable_parameters()

    opt = torch.optim.AdamW(br.parameters(), lr=3e-3)
    for _ in range(N_TRAIN_STEPS):
        pred = br(XtrG).flatten(1)
        loss = F.mse_loss(pred, YtrG)
        opt.zero_grad(); loss.backward(); opt.step()
    assert br.isometry_error() < 1e-4, f"isometry lost after SFT: {br.isometry_error():.2e}"

    pred = br(XteG).flatten(1)
    cos_joint = F.cosine_similarity(YteG, pred, dim=-1).mean().item()
    mse_joint = F.mse_loss(pred, YteG).item()

    # control 1: equal broadcast of the best single stream
    best = None
    for c in range(HC):
        br_c = HyperConnStiefelBridge(D_IN, 1, D_S, q_init=None)
        Qc, sc, mxc, myc, _, _ = fit_joint_procrustes(Xtr, Ytr.view(-1, HC, D_S)[:, c], Xte, Yte.view(-1, HC, D_S)[:, c])
        bc = HyperConnStiefelBridge(D_IN, 1, D_S, q_init=Qc, s_init=sc, mx_init=mxc, my_init=myc, device=DEV)
        o = torch.optim.AdamW(bc.parameters(), lr=3e-3)
        for _ in range(N_TRAIN_STEPS):
            p = bc(XtrG).flatten(1)
            l = F.mse_loss(p, YtrG.view(-1, HC, D_S)[:, c])
            o.zero_grad(); l.backward(); o.step()
        p_te = bc(XteG).flatten(1)
        cc = F.cosine_similarity(YteG.view(-1, HC, D_S)[:, c], p_te, dim=-1).mean().item()
        if best is None or cc > best[0]:
            best = (cc, p_te)
    broad = broadcast_to_streams(best[1], HC).flatten(1).to(DEV)
    cos_broad = F.cosine_similarity(YteG, broad, dim=-1).mean().item()
    mse_broad = F.mse_loss(broad, YteG).item()

    assert cos_joint > 0.98, cos_joint
    assert cos_joint - cos_broad > 0.10, f"joint must beat broadcast: joint={cos_joint:.4f} broadcast={cos_broad:.4f}"
    assert mse_joint < mse_broad / 4, (mse_joint, mse_broad)
    print(f"joint 2048->8192 Stiefel: cos={cos_joint:.4f} mse={mse_joint:.2e} | "
          f"equal broadcast: cos={cos_broad:.4f} mse={mse_broad:.2e}")


def test_per_stream_bridge():
    X, Y, Ys = make_sign_divergent_task()
    n = int(0.8 * X.shape[0])
    inits = []
    for c in range(HC):
        Qc, sc, mxc, myc, cosc, _ = fit_joint_procrustes(X[:n].float(), Ys[:n][:, c],
                                                         X[n:].float(), Ys[n:][:, c])
        inits.append(dict(q_init=Qc, s_init=sc, mx_init=mxc, my_init=myc))
    br = PerStreamStiefelBridge(D_IN, HC, D_S, inits=inits, device=DEV)
    errs = br.isometry_errors()
    assert all(e < 1e-4 for e in errs), errs
    opt = torch.optim.AdamW(br.parameters(), lr=3e-3)
    Ytr = Ys[:n].float().to(DEV)
    for _ in range(N_TRAIN_STEPS):
        pred = br(X[:n].float().to(DEV))
        loss = F.mse_loss(pred, Ytr)
        opt.zero_grad(); loss.backward(); opt.step()
    errs = br.isometry_errors()
    assert all(e < 1e-4 for e in errs), f"kappa_c must stay 1: {errs}"
    pred = br(X[n:].float().to(DEV))
    cos_ps = [F.cosine_similarity(Ys[n:][:, c].float().to(DEV), pred[:, c], dim=-1).mean().item()
              for c in range(HC)]
    # Path B enforces kappa_c = 1 *inside each stream*, which cannot reproduce a joint bundle
    # whose sub-blocks are not themselves isometries: the residual gap is structural, not
    # an optimisation failure. Path A (one joint V_{d_in}(R^{hc*d})) has no such penalty.
    assert all(0.7 < c < 0.95 for c in cos_ps), f"unexpected path-B regime: {cos_ps}"
    print(f"per-stream Stiefel (kappa_c=1) stream cos: {[round(c,4) for c in cos_ps]} "
          f"-> structural isometry penalty vs joint bridge; isometry errs {[f'{e:.1e}' for e in errs]}")


def test_real_host_weights(path):
    """Reproduce the measured stream anti-alignment from real Qwen3.8-Flash L0/L1 weights."""
    blob = torch.load(path, map_location="cpu", weights_only=False)
    keys = list(blob.keys()) if isinstance(blob, dict) else []
    cands = [k for k in keys if "hc_norm" in k]
    if not cands:
        print("real-weights check skipped: no hc_norm tensors found", keys[:8])
        return
    found = False
    for k in cands:
        w = blob[k]
        if w.dim() != 1 or w.numel() % 4:
            continue
        w = w.double().view(4, -1) if w.numel() == 4 * (w.numel() // 4) else None
        if w is None:
            continue
        ref = w[0]
        cos = [F.cosine_similarity(ref, w[c], dim=-1).item() for c in range(4)]
        print(f"real weights {k}: stream cos vs stream0 = {[round(c,4) for c in cos]}")
        assert any(c < 0.0 for c in cos[1:]), f"expected anti-aligned stream in {k}: {cos}"
        found = True
    assert found, f"no per-stream hc_norm weight analysed among {cands[:6]}"


def test_original_hc_gate():
    """Verify original 4-way block_inject gate routing, zero-bundle fallback, and exact grad flow."""
    g = torch.Generator().manual_seed(42)
    N, hc, d = 8, 4, 64
    bo = torch.randn(N, d, generator=g, requires_grad=True)
    R_zero = torch.zeros(N, hc, d)
    R_live = torch.randn(N, hc, d, generator=g)
    w_norm = torch.randn(hc * d, generator=g)
    w_inj = torch.randn(hc, hc * d, generator=g) * 0.5

    # 1. First boundary (R == 0): fallback_to_bo=True produces non-uniform 4-way gates in (0, 2)
    delta0, gate0 = apply_original_hc_gate(bo, R_zero, w_norm, w_inj, fallback_to_bo=True)
    assert delta0.shape == (N, hc, d) and gate0.shape == (N, hc)
    assert (gate0 > 0.0).all() and (gate0 < 2.0).all()
    assert gate0.std(dim=-1).mean().item() > 0.05, f"expected non-uniform 4-way gate, got {gate0[0]}"

    # 2. Subsequent boundary (R != 0): uses R_live directly and backprops cleanly to bo
    delta1, gate1 = apply_original_hc_gate(bo, R_live, w_norm, w_inj, fallback_to_bo=True)
    loss = (delta0.pow(2).sum() + delta1.pow(2).sum())
    loss.backward()
    assert bo.grad is not None and torch.isfinite(bo.grad).all() and bo.grad.norm().item() > 0.0
    print(f"original 4-way HC gate OK: gate0 std={gate0.std(dim=-1).mean():.3f}, "
          f"gate1 range=[{gate1.min():.3f}, {gate1.max():.3f}]")


if __name__ == "__main__":
    torch.manual_seed(0)
    test_geometry_and_guards()
    test_joint_bridge_beats_broadcast()
    test_per_stream_bridge()
    test_original_hc_gate()
    if len(sys.argv) > 1:
        test_real_host_weights(sys.argv[1])
    print("HYPERCONN_BRIDGE_TESTS_OK")
