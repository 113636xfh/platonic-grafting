"""Orthogonal, Stiefel, and Token-Conditional Lie-Group bridges for Split-Stream grafting."""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import orthogonal


class OrthogonalBridge(nn.Module):
    """Isometric similarity transform: y = s * (x - mx) @ Q + my with Q^T Q = I."""

    def __init__(self, d_in: int, d_out: int, q_init=None, s_init: float = 1.0,
                 mx_init=None, my_init=None, device="cpu"):
        super().__init__()
        lin = nn.Linear(d_in, d_out, bias=False, device=device, dtype=torch.float32)
        self.q_mod = orthogonal(lin, name="weight", orthogonal_map="cayley")
        if q_init is not None:
            self.q_mod.weight = q_init.T.float().to(device)
        self.log_s = nn.Parameter(
            torch.tensor(math.log(max(float(s_init), 1e-4)), device=device, dtype=torch.float32)
        )
        self.mx = nn.Parameter(
            mx_init.float().to(device) if mx_init is not None else torch.zeros(d_in, device=device)
        )
        self.my = nn.Parameter(
            my_init.float().to(device) if my_init is not None else torch.zeros(d_out, device=device)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.exp(self.log_s) * self.q_mod(x.float() - self.mx) + self.my


class TokenDynOrthBridge(nn.Module):
    """OrthogonalBridge augmented with a rank-r token-conditional SO(r) Lie-algebra gate."""

    def __init__(self, d_in: int, d_out: int, r: int = 64, K: int = 16,
                 q_init=None, s_init: float = 1.0, mx_init=None, my_init=None, device="cpu"):
        super().__init__()
        self.base = OrthogonalBridge(d_in, d_out, q_init, s_init, mx_init, my_init, device=device)
        self.r, self.K = r, K
        u_lin = nn.Linear(r, d_out, bias=False, device=device, dtype=torch.float32)
        self.u_mod = orthogonal(u_lin, name="weight", orthogonal_map="cayley")
        self.gate = nn.Linear(d_in, K, bias=True, device=device, dtype=torch.float32)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)
        self.B_basis = nn.Parameter(torch.randn((K, r, r), device=device, dtype=torch.float32) * 0.05)
        self.register_buffer("eye_r", torch.eye(r, device=device, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        z = self.base.q_mod(xf - self.base.mx)
        g = torch.tanh(self.gate(xf - self.base.mx)) * 1.5
        a_basis = self.B_basis - self.B_basis.transpose(-1, -2)
        G = torch.einsum("tk,kij->tij", g, a_basis)
        E = torch.matrix_exp(G) - self.eye_r.unsqueeze(0)
        U = self.u_mod.weight
        dz = torch.bmm((z @ U).unsqueeze(1), E).squeeze(1) @ U.T
        return torch.exp(self.base.log_s) * (z + dz) + self.base.my


def fit_procrustes_init(X_tr: torch.Tensor, Y_tr: torch.Tensor,
                        X_te: torch.Tensor = None, Y_te: torch.Tensor = None):
    """Closed-form Procrustes SVD initializer supporting square SO(d) and Stiefel (d_in -> d_out)."""
    X64, Y64 = X_tr.double(), Y_tr.double()
    mx = X64.mean(0, keepdim=True)
    my = Y64.mean(0, keepdim=True)
    Xc, Yc = X64 - mx, Y64 - my
    U, S, Vt = torch.linalg.svd(Xc.T @ Yc, full_matrices=False)
    Q = U @ Vt
    s = (S.sum() / ((Xc * Xc).sum() + 1e-12)).item()
    eval_cos, eval_r2 = None, None
    if X_te is not None and Y_te is not None and len(X_te) > 0:
        Xe, Ye = X_te.double(), Y_te.double()
        pred = s * ((Xe - mx) @ Q) + my
        eval_cos = F.cosine_similarity(Ye, pred, dim=-1).mean().item()
        eval_r2 = (1.0 - (Ye - pred).pow(2).sum() / ((Ye - Ye.mean(0, keepdim=True)).pow(2).sum() + 1e-12)).item()
    return Q.float().cpu(), float(s), mx.squeeze(0).float().cpu(), my.squeeze(0).float().cpu(), eval_cos, eval_r2


def load_bridge(ckpt_path: str, device="cpu"):
    """Load OrthogonalBridge or TokenDynOrthBridge checkpoint cleanly."""
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    state = ck["state"]
    if "B_basis" in state:
        d_out, r = state["u_mod.parametrizations.weight.original"].shape
        d_in = state["gate.weight"].shape[1]
        br = TokenDynOrthBridge(d_in, d_out, r=r, K=state["B_basis"].shape[0], device=device)
    else:
        d_out, d_in = state["q_mod.parametrizations.weight.original"].shape
        br = OrthogonalBridge(d_in, d_out, device=device)
    br.load_state_dict(state, strict=True)
    br.eval()
    return br, ck
