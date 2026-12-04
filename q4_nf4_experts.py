"""NF4 storage and routed input gradients for frozen Qwen4 experts."""
from contextlib import contextmanager
from pathlib import Path
import json
import os
from collections import defaultdict

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

PROJECTIONS = ("gate_up_proj", "down_proj")


def is_expert_key(key):
    return any(key.endswith(f".experts.{p}") for p in PROJECTIONS)


class FrozenNF4Experts(nn.Module):
    def __init__(self, config):
        super().__init__()
        from transformers.activations import ACT2FN

        self.num_experts = config.num_experts
        self.hidden_dim = config.hidden_size
        self.intermediate_dim = config.moe_intermediate_size
        self.act_fn = ACT2FN[config.hidden_act]
        # HF's model initializer still calls normal_ on these attributes. Ordinary
        # meta tensors satisfy that contract without exposing BF16 weights to dispatch.
        self.gate_up_proj = torch.empty(self.num_experts, 2 * self.intermediate_dim,
                                        self.hidden_dim, device="meta")
        self.down_proj = torch.empty(self.num_experts, self.hidden_dim,
                                     self.intermediate_dim, device="meta")
        self.packed = {}

    def _expert(self, x, expert):
        from bitsandbytes.functional import dequantize_4bit

        gate_up = dequantize_4bit(*self.packed["gate_up_proj"][expert]).to(x.dtype)
        down = dequantize_4bit(*self.packed["down_proj"][expert]).to(x.dtype)
        gate, up = F.linear(x, gate_up).chunk(2, dim=-1)
        return F.linear(self.act_fn(gate) * up, down)

    def _group(self, x, experts):
        from bitsandbytes.functional import dequantize_4bit

        w0, w1 = [torch.stack([dequantize_4bit(*self.packed[p][e]) for e in experts]).to(x.dtype)
                  for p in PROJECTIONS]
        gate, up = torch.bmm(x, w0.transpose(1, 2)).chunk(2, dim=-1)
        return torch.bmm(self.act_fn(gate) * up, w1.transpose(1, 2))

    def _grouped_forward(self, hidden_states, top_k_index, top_k_weights):
        # One routing readback per layer, rather than a CUDA nonzero per expert.
        routes = [[] for _ in range(self.num_experts)]
        for token, indices in enumerate(top_k_index.detach().tolist()):
            for slot, expert in enumerate(indices):
                if expert != self.num_experts:
                    routes[expert].append((token, slot))
        buckets = defaultdict(list)
        for expert, route in enumerate(routes):
            if route:
                buckets[1 << (len(route) - 1).bit_length()].append(expert)
        tokens, updates = [], []
        for width, bucket in buckets.items():
            for start in range(0, len(bucket), 8):
                experts = tuple(bucket[start:start + 8])
                padded = [routes[e] + [(0, 0)] * (width - len(routes[e])) for e in experts]
                packed_routes = torch.as_tensor(padded, device=hidden_states.device, dtype=torch.long)
                token, slot = packed_routes.unbind(-1)
                x = hidden_states[token]
                if torch.is_grad_enabled() and x.requires_grad:
                    y = checkpoint(self._group, x, experts, use_reentrant=False, preserve_rng_state=False)
                else:
                    y = self._group(x, experts)
                real = [j * width + k for j, e in enumerate(experts) for k in range(len(routes[e]))]
                real = torch.as_tensor(real, device=hidden_states.device, dtype=torch.long)
                vals = (y * top_k_weights[token, slot].unsqueeze(-1)).flatten(0, 1)
                tokens.append(token.flatten().index_select(0, real))
                updates.append(vals.index_select(0, real))
        out = torch.zeros_like(hidden_states)
        if tokens:
            out.index_add_(0, torch.cat(tokens), torch.cat(updates).to(out.dtype))
        return out

    def forward(self, hidden_states, top_k_index, top_k_weights):
        if len(self.packed) != 2:
            raise RuntimeError("NF4 experts not installed")
        if os.environ.get("Q4_GROUPED_EXPERTS") == "1":
            return self._grouped_forward(hidden_states, top_k_index, top_k_weights)
        with torch.no_grad():
            mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1).permute(2, 1, 0)
            hits = mask.any(dim=(1, 2)).nonzero().flatten().tolist()
        out = torch.zeros_like(hidden_states)
        for expert in hits:
            if expert == self.num_experts:
                continue
            slot, token = torch.where(mask[expert])
            x = hidden_states[token]
            # Recreate only this expert's BF16 weights when needed by backward.
            if torch.is_grad_enabled() and x.requires_grad:
                y = checkpoint(self._expert, x, expert, use_reentrant=False, preserve_rng_state=False)
            else:
                y = self._expert(x, expert)
            out.index_add_(0, token, (y * top_k_weights[token, slot, None]).to(out.dtype))
        return out


@contextmanager
def replace_qwen4_experts():
    from transformers.models.qwen4_moe import modeling_qwen4_moe as mq

    original = mq.Qwen4MoeTextExperts
    mq.Qwen4MoeTextExperts = FrozenNF4Experts
    try:
        yield
    finally:
        mq.Qwen4MoeTextExperts = original


@torch.no_grad()
def install_nf4_weights(model, model_dir, device="cuda:0"):
    """Read one expert at a time from the BF16 checkpoint; never move a full bank."""
    from bitsandbytes.functional import quantize_4bit
    from safetensors import safe_open

    root = Path(model_dir)
    with (root / "model.safetensors.index.json").open(encoding="utf-8") as f:
        index = json.load(f)["weight_map"]
    modules = [(name, m) for name, m in model.named_modules() if isinstance(m, FrozenNF4Experts)]
    if not modules:
        raise RuntimeError("No Qwen4 expert modules replaced")
    keys = {}
    for name, _ in modules:
        for proj in PROJECTIONS:
            runtime_key = f"{name}.{proj}"
            candidates = [runtime_key]
            # AutoModelForCausalLM instantiates the text trunk without the
            # multimodal checkpoint's language_model wrapper.
            if runtime_key.startswith("model.layers."):
                candidates.append("model.language_model." + runtime_key.removeprefix("model."))
            matches = [key for key in candidates if key in index]
            if len(matches) != 1:
                raise RuntimeError(f"Expected one checkpoint key for {runtime_key}; got {matches}")
            keys[name, proj] = matches[0]
    if len(set(keys.values())) != len(keys):
        raise RuntimeError("Multiple runtime projections map to the same expert tensor")
    packed_bytes = 0
    for i, (name, module) in enumerate(modules, 1):
        for proj in PROJECTIONS:
            key = keys[name, proj]
            expected = (module.num_experts, 2 * module.intermediate_dim, module.hidden_dim)
            if proj == "down_proj":
                expected = (module.num_experts, module.hidden_dim, module.intermediate_dim)
            values = []
            with safe_open(root / index[key], framework="pt", device="cpu") as reader:
                source = reader.get_slice(key)
                if tuple(source.get_shape()) != expected:
                    raise ValueError(f"{key}: invalid shape {source.get_shape()}, expected {expected}")
                for expert in range(module.num_experts):
                    packed, state = quantize_4bit(source[expert].to(device),
                                                   quant_type="nf4", compress_statistics=True)
                    values.append((packed, state))
                    packed_bytes += packed.numel() * packed.element_size()
            module.packed[proj] = values
        if i == 1 or i % 5 == 0 or i == len(modules):
            print(f"[experts] NF4 {i}/{len(modules)} banks; payload={packed_bytes / 2**30:.2f} GiB "
                  f"allocated={torch.cuda.memory_allocated(device) / 2**30:.2f} GiB", flush=True)
    return len(modules)
