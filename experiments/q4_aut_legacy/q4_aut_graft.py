"""Qwen3-Omni AuT (last output only) -> Qwen4 multi-boundary graft via original 4-way HC gate.

Compared to the v0.2.0 Qwen2.5-Omni-3B 1/3 donor graft (`q4_multi.py`):
- Donor: ONLY the ~0.6B frozen Qwen3-Omni AuT audio encoder (`output_dim=2048`, 12.5 Hz).
  Zero donor LLM layers.
- Bridges: One compact square orthogonal bridge `OrthogonalBridge(2048, 2048)` (~16.8 MB FP32)
  per injection layer (e.g. Q6, Q8, Q10, Q13) instead of `2048 -> 4*2048` (335 MB each, 20x larger).
- Write side: Writes the 2048-dim bridged audio vector `bo` into Qwen4's 4 residual streams
  through Qwen4's OWN frozen 4-way hyper-connection `block_inject` gate:
      R_c += 2 * sigmoid((w_inject @ (rms_norm(R_gate) * w_norm))_c / 4) * bo
"""

from __future__ import annotations

import torch
import torch.nn as nn

from bridge import OrthogonalBridge
from hyperconn_bridge import apply_original_hc_gate
from q4_multi import get_embed, get_layers

DEFAULT_SITES = (6, 8, 10, 13)


def _find_hc_gate_weights(layer) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Locate a Qwen4 decoder layer's frozen attention hyper-connection norm & block_inject weights."""
    hc_mod = getattr(layer, "attn_hyper_connection", None)
    if hc_mod is None:
        raise AttributeError(f"Layer {type(layer).__name__} has no attn_hyper_connection module")
    w_norm = getattr(getattr(hc_mod, "hc_norm", None), "weight", None)
    w_inj = getattr(getattr(hc_mod, "block_inject_weight", None), "weight", None)
    if w_inj is None:
        w_inj = getattr(hc_mod, "block_inject_weight", None)
    if w_norm is None or w_inj is None:
        raise AttributeError(f"Missing hc_norm or block_inject_weight on {type(hc_mod).__name__}")
    eps = float(getattr(getattr(hc_mod, "hc_norm", None), "eps", 1e-6))
    return w_norm, w_inj, eps


class OriginalGateGraft:
    """Multi-boundary AuT -> Qwen4 graft that writes through Qwen4's original 4-way HC gate."""

    def __init__(
        self,
        model,
        sites: tuple[int, ...] = DEFAULT_SITES,
        bridges: nn.ModuleList | None = None,
        *,
        mix_logits: torch.Tensor | None = None,
        d_in: int = 2048,
        d_stream: int = 2048,
        device: str = "cuda",
    ):
        self.sites = tuple(sorted(sites))
        self.layers = get_layers(model)
        if bridges is None:
            bridges = nn.ModuleList([
                OrthogonalBridge(d_in, d_stream, device=device) for _ in self.sites
            ])
        if len(bridges) != len(self.sites):
            raise ValueError(f"Expected {len(self.sites)} bridges, got {len(bridges)}")
        self.bridges = bridges
        self.site_idx = {q: i for i, q in enumerate(self.sites)}
        if mix_logits is not None and tuple(mix_logits.shape) != (len(self.sites) - 1,):
            raise ValueError("Expected one mix logit per site after the first")
        self.mix_logits = mix_logits
        self.previous_bo = None
        self.state = None  # (rows [B, T] bool, aut_last [N_aud, 2048])
        self.handles = []

        first_q = self.sites[0]
        self.handles.append(
            get_embed(model).register_forward_hook(self._zero_audio_hook(), with_kwargs=True)
        )
        for li, layer in enumerate(self.layers):
            if li < first_q:
                self.handles.append(
                    layer.register_forward_hook(self._identity_hook(), with_kwargs=True)
                )
        for q in self.sites:
            self.handles.append(
                self.layers[q].register_forward_pre_hook(self._inject_hook(q), with_kwargs=True)
            )

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles.clear()

    @staticmethod
    def _bundle_of(args, kwargs):
        if "hidden_states" in kwargs and kwargs["hidden_states"] is not None:
            return kwargs, "hidden_states"
        if args and torch.is_tensor(args[0]):
            return args, 0
        return None, None

    def _zero_audio_hook(self):
        def hook(module, args, kwargs, output):
            if not self.state:
                return None
            rows = self.state[0]
            out = output[0] if isinstance(output, tuple) else output
            if not torch.is_tensor(out):
                return None
            out = out.clone()
            out[rows] = 0.0
            return (out,) + tuple(output[1:]) if isinstance(output, tuple) else out
        return hook

    def _identity_hook(self):
        def hook(module, args, kwargs, output):
            if not self.state:
                return None
            rows = self.state[0]
            src, tag = self._bundle_of(args, kwargs)
            if src is None:
                return None
            hs_in = src[tag]
            out = output[0] if isinstance(output, tuple) else output
            if not torch.is_tensor(out) or out.shape != hs_in.shape:
                return None
            out = out.clone()
            out[rows] = hs_in[rows].to(out.dtype)
            return (out,) + tuple(output[1:]) if isinstance(output, tuple) else out
        return hook

    def _inject_hook(self, q: int):
        idx = self.site_idx[q]

        def hook(module, args, kwargs):
            if not self.state:
                return None
            rows, aut_last = self.state
            src, tag = self._bundle_of(args, kwargs)
            if src is None:
                return None
            hs = src[tag]
            x = aut_last.to(hs.device, dtype=torch.float32)
            bo = self.bridges[idx](x)  # [N_aud, 2048] FP32
            if idx > 0:
                if self.previous_bo is None:
                    raise RuntimeError("OriginalGateGraft sites must execute in ascending order")
                if self.mix_logits is None:
                    bo = 0.5 * (bo + self.previous_bo)
                else:
                    alpha = self.mix_logits[idx - 1].sigmoid()
                    bo = alpha * bo + (1.0 - alpha) * self.previous_bo
            self.previous_bo = bo if idx + 1 < len(self.sites) else None

            w_norm, w_inj, eps = _find_hc_gate_weights(self.layers[q])
            delta, _gate = apply_original_hc_gate(
                bo, hs[rows], w_norm, w_inj, eps=eps, fallback_to_bo=(idx == 0)
            )
            hs = hs.clone()
            hs[rows] = hs[rows] + delta.to(hs.dtype)
            if tag == "hidden_states":
                kwargs["hidden_states"] = hs
                return args, kwargs
            new_args = list(args)
            new_args[tag] = hs
            return tuple(new_args), kwargs

        return hook
