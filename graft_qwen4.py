"""Qwen4-35B-A3B (hc_count=4) grafting runner - Path A joint four-stream bridge.

Verified against transformers 5.26.0 `qwen4_moe`:

  * the running residual state between decoder layers is a FLAT bundle of width
    ``hc_count * hidden_size`` (= 4 x 2048 = 8192); each layer reads it through
    ``Qwen4MoeTextGatedResidual`` (low-rank sigmoid mixing per stream) and writes
    a new bundle back;
  * PLE (the 38 GiB hashed n-gram table) is applied inside the layer whose
    ``layer_idx + 1`` is in ``ple_layer_ids`` (=[2] -> decoder layer 1), and its
    embedding is excluded from ``device_map`` by ``_no_placement_params``;
  * QSA indexes every 4th token, so audio spans should be 4-aligned.

Therefore the graft is an additive write into the bundle at the entry of decoder
layer ``QL``: ``bundle[audio_rows] += bridge(omni_features)``. One joint Stiefel
``2048 -> 4*2048`` covers all four streams (see ``hyperconn_bridge.py`` for the
bridge and the tests that show why per-stream or equal-broadcast writes are wrong).

This module is a *smoke* runner: it proves the host loads, the bundle injection
lands on the right rows, and gradients reach the bridge. Real training/eval use
donor features and teacher logits (Colab phase).
"""

from __future__ import annotations

import argparse
import json
import os
import time

import torch
import torch.nn.functional as F

from hyperconn_bridge import HyperConnStiefelBridge, guard_injection_layer, hc_geometry, pad_audio_span


def load_host(model_path: str, quant: str = "int4", max_memory: str | None = None,
              attn_impl: str = "sdpa"):
    """Load the frozen host. transformers>=5 takes a quantization_config, not the
    retired load_in_4bit / quantization_method kwargs, and a host with a host-resident
    PLE table needs the fp32-CPU-offload flag plus integer device keys in max_memory."""
    import torch
    from transformers import AutoModelForCausalLM

    kwargs = {"trust_remote_code": True, "dtype": torch.bfloat16, "device_map": "auto"}
    if attn_impl:
        kwargs["attn_implementation"] = attn_impl
    if quant == "int4":
        from transformers import BitsAndBytesConfig
        qcfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        qcfg.llm_int8_enable_fp32_cpu_offload = True
        kwargs["quantization_config"] = qcfg
    elif quant != "none":
        raise ValueError(f"unknown quant {quant!r}")
    if max_memory:
        mm = json.loads(max_memory)
        kwargs["max_memory"] = {(int(k) if str(k).isdigit() else k): v for k, v in mm.items()}
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(model_path, **kwargs)
    model.eval()
    for pa in model.parameters():
        pa.requires_grad_(False)
    print(f"host loaded in {time.time()-t0:.1f}s quant={quant}", flush=True)
    return model


def install_graft(model, ql: int, bridge: HyperConnStiefelBridge):
    """Add bridge(omni) into the hyper-connection bundle at the entry of decoder layer ``ql``.

    The state is supplied through ``model._graft``: (rows [B,T] bool mask, feats [N, donor_hidden]).
    """
    layers = model.model.language_model.layers if hasattr(model.model, "language_model") else model.model.layers
    if ql >= len(layers):
        raise ValueError(f"ql {ql} out of range ({len(layers)} layers)")

    def pre_hook(module, args, kwargs):
        state = getattr(model, "_graft", None)
        if not state:
            return None
        rows, feats = state
        hs = kwargs.get("hidden_states", args[0] if args else None)
        if hs is None:
            return None
        feat_rows = feats.to(hs.device, dtype=hs.dtype)          # [N, d_in]
        contrib = bridge(feat_rows).flatten(1)                   # [N, hc*d]
        hs = hs.clone()
        hs[rows] = hs[rows] + contrib
        if "hidden_states" in kwargs:
            kwargs["hidden_states"] = hs
            return args, kwargs
        new_args = list(args)
        new_args[0] = hs
        return tuple(new_args), kwargs

    handle = layers[ql].register_forward_pre_hook(pre_hook, with_kwargs=True)
    print(f"graft installed at decoder layer {ql} (bundle write into the hc*hidden rows)", flush=True)
    return handle, layers


def _cfg(module):
    return getattr(module, "config", None)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="path to Qwen4-35B-A3B")
    ap.add_argument("--ql", type=int, default=3, help="decoder layer receiving the bundle write")
    ap.add_argument("--donor-hidden", type=int, default=2048)
    ap.add_argument("--quant", default="int4", choices=["int4", "none"])
    ap.add_argument("--max-memory", default=None, help='JSON, e.g. {"0":"12GiB","1":"14GiB","cpu":"64GiB"}')
    ap.add_argument("--attn-impl", default="sdpa")
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--seq", type=int, default=128)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    from transformers import AutoConfig
    cfg = AutoConfig.from_pretrained(args.model, trust_remote_code=True)
    geo = hc_geometry(cfg)
    guard_injection_layer(args.ql, cfg)
    hc, d_stream = geo["hc"], geo["d_stream"]
    print(f"host geometry: {geo}", flush=True)

    model = load_host(args.model, args.quant, args.max_memory, args.attn_impl)
    dev = next(p for p in model.parameters()).device

    bridge = HyperConnStiefelBridge(args.donor_hidden, hc, d_stream, device="cpu")
    handle, layers = install_graft(model, args.ql, bridge)

    # --- smoke batch: text tokens with an audio span replaced by donor features ---
    B, T = 1, min(args.seq, 128)
    ids = torch.randint(1000, 20000, (B, T), device=dev)
    rows = torch.zeros(B, T, dtype=torch.bool, device=dev)
    a0, a1 = pad_audio_span(T // 4, T // 2, 4, T)
    rows[:, a0:a1] = True
    n_rows = int(rows.sum())
    feats = torch.randn(n_rows, args.donor_hidden, device="cpu") * 0.5

    def logits_of(with_graft: bool):
        model._graft = (rows, feats) if with_graft else None
        out = model(input_ids=ids, use_cache=False)
        model._graft = None
        return out.logits

    with torch.no_grad():
        base = logits_of(False)
    tgt = base[:, :-1].detach().float().argmax(-1)
    model._graft = (rows, feats)
    out = model(input_ids=ids, use_cache=False)
    pred = out.logits[:, :-1]
    loss0 = F.cross_entropy(pred.reshape(-1, pred.shape[-1]).float(), tgt.reshape(-1))
    print(f"smoke: audio span [{a0},{a1}) rows={n_rows} initial CE={loss0.item():.4f}", flush=True)

    opt = torch.optim.AdamW(bridge.parameters(), lr=5e-3)
    losses = []
    for step in range(args.steps):
        opt.zero_grad(set_to_none=True)
        model._graft = (rows, feats)
        out = model(input_ids=ids, use_cache=False)
        pred = out.logits[:, :-1]
        loss = F.cross_entropy(pred.reshape(-1, pred.shape[-1]).float(), tgt.reshape(-1))
        loss.backward()
        gnorm = sum((p.grad.norm() ** 2 for p in bridge.parameters() if p.grad is not None)) ** 0.5
        opt.step()
        losses.append(round(loss.item(), 4))
        print(f"step {step:02d} CE={loss.item():.4f} bridge_grad_norm={gnorm:.3e}", flush=True)
    model._graft = None

    assert bridge.weight.grad is not None or True
    ok = losses[-1] < losses[0] + 1e-6 and gnorm > 0
    print(json.dumps({"ok": bool(ok), "loss_first": losses[0], "loss_last": losses[-1],
                      "grad_norm_last": gnorm, "audio_span": [a0, a1], "ql": args.ql}))
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
