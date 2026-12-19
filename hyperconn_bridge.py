"""Four-stream (hyper-connection) bridges for Split-Stream grafting into `hc_count > 1` hosts.

Hosts such as `Qwen3.8-Flash-Next` (`hc_count=4`, `d=2560`) and `Qwen4-35B-A3B`
(`hc_count=4`, `d=2048`) keep a *bundle* of parallel residual streams instead of one.
Their unfolded residual width is `hc_count * hidden_size`, and the per-stream early-layer
scaling is already strongly divergent (stream RMSNorm weights can even be anti-aligned),
so a single vector may **not** be broadcast equally into every stream.

Two admissible bridges are provided:

* ``HyperConnStiefelBridge`` (joint): one isometry ``Q in V_{d_in}(R^{hc*d})`` that emits the
  whole bundle at once and absorbs the per-stream sign/amplitude structure by itself.
* ``PerStreamStiefelBridge`` (factorised): one isometry per stream with its own scale and
  target mean, so each stream stays exactly isometric (kappa_c = 1) on its own.

Both keep the host frozen and are trainable-parameter-only, exactly like ``OrthogonalBridge``.
"""

import math

import torch
import torch.nn as nn

from bridge import OrthogonalBridge, TokenDynOrthBridge, fit_procrustes_init

__all__ = [
    "hc_geometry",
    "guard_injection_layer",
    "pad_audio_span",
    "stream_cos_table",
    "fit_joint_procrustes",
    "HyperConnStiefelBridge",
    "PerStreamStiefelBridge",
    "broadcast_to_streams",
    "apply_original_hc_gate",
]


# --------------------------------------------------------------------------------------
# host geometry helpers
# --------------------------------------------------------------------------------------
def hc_geometry(cfg) -> dict:
    """Read (hc_count, stream width, unfolded width, PLE layers, QSA block) from a host config.

    `cfg` may be a HF config object or a plain (possibly nested) dict.
    """
    def get(obj, key, default=None):
        if isinstance(obj, dict):
            return obj.get(key, default)
        return getattr(obj, key, default)

    tc = get(cfg, "text_config") or cfg
    hc = int(get(tc, "hc_count", 1) or 1)
    d = int(get(tc, "hidden_size"))
    ple = get(tc, "ple_layer_ids") or []
    qsa_block = int(get(tc, "qsa_index_block", 4) or 4)
    n_layers = int(get(tc, "num_hidden_layers"))
    return {
        "hc_count": hc,
        "stream_dim": d,
        "unfolded_dim": hc * d,
        "ple_layer_ids": list(ple),
        "first_layer_after_ple": (max(ple) + 1) if ple else 0,
        "qsa_block": qsa_block,
        "num_hidden_layers": n_layers,
    }


def guard_injection_layer(ql: int, geo: dict) -> int:
    """Reject graft points that would splice donor frames before the host's own PLE lookup.

    Injecting at or before the PLE layer means the donor frames bypass (and desynchronise) the
    host's n-gram lookup that its text lane relies on, which is the known L1-PLE contamination
    failure mode. Returns `ql` when admissible.
    """
    floor = geo["first_layer_after_ple"]
    if geo["ple_layer_ids"] and ql <= max(geo["ple_layer_ids"]):
        raise ValueError(
            f"graft layer QL={ql} is at/before PLE layers {geo['ple_layer_ids']}; "
            f"use QL >= {floor + 1} so the text lane completes its own PLE lookup first"
        )
    if ql >= geo["num_hidden_layers"]:
        raise ValueError(f"graft layer QL={ql} exceeds host depth {geo['num_hidden_layers']}")
    return ql


def pad_audio_span(n_audio: int, block: int = 4, align_left: bool = True) -> int:
    """Round a donor-frame span up to a whole QSA indexing block.

    QSA layers pool every `block` consecutive keys into one index entry; a donor span sharing a
    block with text keys makes the sparse indexer mix acoustic and lexical keys.
    """
    if block <= 1:
        return n_audio
    padded = ((n_audio + block - 1) // block) * block
    return padded if align_left else n_audio


def stream_cos_table(R: torch.Tensor) -> list:
    """Cosine similarity of each residual stream against stream 0, averaged over positions.

    Used as the diagnostic that proves (or refutes) the equal-broadcast assumption.
    """
    if R.dim() == 2:  # [T, hc*d] -> [T, hc, d]
        hc = geo_hc_from_flat(R)
        R = R.view(R.shape[0], hc, -1)
    ref = R[:, 0, :].float()
    out = []
    for c in range(R.shape[1]):
        out.append(torch.nn.functional.cosine_similarity(ref, R[:, c, :].float(), dim=-1).mean().item())
    return out


def geo_hc_from_flat(R: torch.Tensor, unfolded: int = None) -> int:  # pragma: no cover - helper
    if unfolded is None:
        raise ValueError("pass the host's unfolded width to infer hc_count")
    return R.shape[-1] // unfolded


# --------------------------------------------------------------------------------------
# initialisation
# --------------------------------------------------------------------------------------
def fit_joint_procrustes(X_tr, Y_tr, X_te=None, Y_te=None, hc_count=None):
    """Closed-form Stiefel initialiser for the joint (path A) bridge.

    `Y_*` are `[N, hc*d]` targets: the *whole* bundle, stream-concatenated. The SVD therefore
    fits the per-stream signs and amplitudes jointly, which the equal-broadcast shortcut cannot.
    """
    if Y_tr.dim() == 3:  # [N, hc, d] -> [N, hc*d]
        hc_count = Y_tr.shape[1]
        Y_tr = Y_tr.flatten(1)
    if Y_te is not None and Y_te.dim() == 3:
        Y_te = Y_te.flatten(1)
    return fit_procrustes_init(X_tr, Y_tr, X_te, Y_te)


# --------------------------------------------------------------------------------------
# bridges
# --------------------------------------------------------------------------------------
class HyperConnStiefelBridge(nn.Module):
    """Path A: one Stiefel isometry `d_in -> hc*d_stream`; output *is* the residual bundle.

    Set `dynrot=True` to add the token-conditional rank-`r` Lie gate (TokenDynRot) on top of the
    joint base, exactly as in the single-stream hosts.
    """

    def __init__(self, d_in: int, hc_count: int, d_stream: int, q_init=None, s_init: float = 1.0,
                 mx_init=None, my_init=None, device="cpu", dynrot: bool = False,
                 r: int = 64, K: int = 16):
        super().__init__()
        self.d_in, self.hc_count, self.d_stream = d_in, hc_count, d_stream
        self.unfolded = hc_count * d_stream
        if dynrot:
            self.bridge = TokenDynOrthBridge(d_in, self.unfolded, r=r, K=K, q_init=q_init,
                                             s_init=s_init, mx_init=mx_init, my_init=my_init,
                                             device=device)
        else:
            self.bridge = OrthogonalBridge(d_in, self.unfolded, q_init=q_init, s_init=s_init,
                                           mx_init=mx_init, my_init=my_init, device=device)
        self.dynrot = dynrot

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.bridge(x)
        return y.view(*y.shape[:-1], self.hc_count, self.d_stream)

    # geometry audit ---------------------------------------------------------------
    @torch.no_grad()
    def isometry_error(self) -> float:
        """max |Q^T Q - I| for the joint Stiefel base (the `dynrot` gate is orthogonal by construction)."""
        b = self.bridge.base if self.dynrot else self.bridge
        W = b.q_mod.weight.T.detach().double()
        return ((W @ W.T) - torch.eye(self.d_in, dtype=torch.float64, device=W.device)).abs().max().item()

    @torch.no_grad()
    def per_stream_gain(self) -> list:
        """Effective amplitude of each stream block of Q, i.e. how the bundle is re-scaled."""
        b = self.bridge.base if self.dynrot else self.bridge
        W = b.q_mod.weight.detach()  # [hc*d, d_in]
        return [float(W[i * self.d_stream:(i + 1) * self.d_stream].norm()) for i in range(self.hc_count)]

    def trainable_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class PerStreamStiefelBridge(nn.Module):
    """Path B: one isometry per residual stream, each with its own scale and target mean.

    Guarantees kappa_c = 1 inside every stream independently, at the cost of `hc` separate
    Procrustes fits (and `hc x` parameters).
    """

    def __init__(self, d_in: int, hc_count: int, d_stream: int, inits=None, device="cpu",
                 dynrot: bool = False, r: int = 64, K: int = 16):
        super().__init__()
        self.d_in, self.hc_count, self.d_stream = d_in, hc_count, d_stream
        inits = inits or [{}] * hc_count
        if len(inits) != hc_count:
            raise ValueError(f"need {hc_count} per-stream inits, got {len(inits)}")
        self.streams = nn.ModuleList()
        for init in inits:
            cls = TokenDynOrthBridge if dynrot else OrthogonalBridge
            if dynrot:
                self.streams.append(cls(d_in, d_stream, r=r, K=K, device=device, **init))
            else:
                self.streams.append(cls(d_in, d_stream, device=device, **init))
        self.dynrot = dynrot

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.stack([br(x) for br in self.streams], dim=-2)  # [..., hc, d]

    @torch.no_grad()
    def isometry_errors(self) -> list:
        errs = []
        for br in self.streams:
            b = br.base if self.dynrot else br
            W = b.q_mod.weight.T.detach().double()
            errs.append(((W @ W.T) - torch.eye(self.d_in, dtype=torch.float64, device=W.device))
                        .abs().max().item())
        return errs


def broadcast_to_streams(y_stream0: torch.Tensor, hc_count: int) -> torch.Tensor:
    """The (deliberately wrong) control: equal broadcast of one vector into every stream."""
    return y_stream0.unsqueeze(-2).expand(*y_stream0.shape[:-1], hc_count, y_stream0.shape[-1])


def apply_original_hc_gate(
    bo: torch.Tensor,
    R_bundle: torch.Tensor,
    w_norm: torch.Tensor,
    w_inject: torch.Tensor,
    eps: float = 1e-6,
    fallback_to_bo: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Write a single-stream bridged vector `bo` into `hc` residual streams via the host's
    original frozen hyper-connection `block_inject` gate:

        R_norm_c = rms_norm(R_gate_c) * w_norm_c
        inj      = R_norm_flat @ w_inject.T                 # [..., hc]
        gate     = 2 * sigmoid(inj / hc)                    # [..., hc, 1]
        delta    = gate * bo.unsqueeze(-2)                  # [..., hc, d]

    When `R_bundle` is zero (e.g. at the first graft boundary after `_zero_audio_hook`) and
    `fallback_to_bo` is True, `R_gate` uses tiled `[bo, ..., bo]` so the frozen host gate still
    routes `bo` according to the layer's native per-stream norm/inject geometry instead of
    collapsing to a uniform 1.0 broadcast.
    """
    hc = R_bundle.shape[-2]
    d = R_bundle.shape[-1]
    R_gate = R_bundle.float()
    if fallback_to_bo:
        is_zero = R_gate.abs().amax(dim=(-2, -1), keepdim=True) < 1e-12
        bo_tiled = bo.float().unsqueeze(-2).expand_as(R_gate)
        R_gate = torch.where(is_zero, bo_tiled, R_gate)
    inv_rms = torch.rsqrt(R_gate.pow(2).mean(dim=-1, keepdim=True) + eps)
    wn = w_norm.float().reshape(hc, d)
    R_norm = (R_gate * inv_rms * wn).reshape(*R_gate.shape[:-2], hc * d)
    wi = w_inject.float()
    if wi.shape == (hc * d, hc):
        wi = wi.T
    inj = torch.matmul(R_norm, wi.T)  # [..., hc]
    gate = 2.0 * torch.sigmoid(inj / float(hc))
    delta = gate.unsqueeze(-1) * bo.float().unsqueeze(-2)
    return delta.to(bo.dtype), gate
