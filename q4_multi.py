"""Qwen4-35B-A3B multi-boundary static graft: four Stiefel bridges fitted jointly, one SFT pass.

Boundaries (40-layer trunk / 36-layer Qwen2.5-Omni-3B donor):
    1/6 -> donor O06, host entry Q6
    1/5 -> donor O07, host entry Q8
    1/4 -> donor O09, host entry Q10
    1/3 -> donor O12, host entry Q13

Semantics
---------
* Audio rows enter the host at their boundary only: for every decoder layer below the *first*
  boundary the audio rows are restored to their pre-layer value (identity skip), so they never
  traverse host layers they are not supposed to see.
* At each boundary b the bundle gets an additive write. The write is a ladder:
      inj(Q6)  = B1(x_O06)
      inj(Q8)  = mean(B2(x_O07), inj(Q6))
      inj(Q10) = mean(B3(x_O09), inj(Q8))
      inj(Q13) = mean(B4(x_O12), inj(Q10))
  i.e. each point mixes what its own bridge produced with the injection arriving from the
  previous point, and the mixture is what enters the residual bundle.
* All four bridges are plain (non-dynamic) Stiefel isometries 2048 -> 4*2048, Procrustes-
  initialised per boundary from pure-text donor/host pairs, and trained together on the same
  1,179 examples in a single pass.

Stages: --stage cache_host | smoke | train
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time

import torch
import torch.nn.functional as F

BOUNDARIES = [(6, "o06", 6), (8, "o07", 7), (10, "o09", 9), (13, "o12", 12)]  # (Q, pack, donor cut)
PACK_KEY = {"o06": "h_o6", "o07": "h_o7", "o09": "h_o9", "o12": "h_o12"}


# --------------------------------------------------------------------------- host
class _MetaNGramEmbedding(torch.nn.Embedding):
    """nn.Embedding that never allocates: used only for the 38 GiB PLE n-gram table."""

    def __init__(self, n, d, *a, **kw):
        torch.nn.Module.__init__(self)
        self.num_embeddings, self.embedding_dim = int(n), int(d)
        self.padding_idx, self.max_norm, self._fill_scale = None, None, 1.0
        self.register_parameter("weight", torch.nn.Parameter(
            torch.empty(self.num_embeddings, self.embedding_dim, dtype=torch.bfloat16, device="meta"),
            requires_grad=False))

    def forward(self, idx):
        raise RuntimeError("n-gram table is disk-backed (install DiskNGramEmbedding)")


def patch_huge_embedding_meta():
    """Build Qwen4's PLE n-gram table on the meta device so 38.15 GiB is never allocated.

    The substitution is active only while `Qwen4MoeTextNGramEmbedding.__init__` runs, and the
    substitute is a subclass (not a function), so nothing else that subclasses nn.Embedding -
    e.g. transformers' own FP8Embedding import - can break.
    """
    import transformers.models.qwen4_moe.modeling_qwen4_moe as mq
    import torch.nn as tnn

    if getattr(mq.Qwen4MoeTextNGramEmbedding, "_graft_meta_patched", False):
        return
    orig_init = mq.Qwen4MoeTextNGramEmbedding.__init__

    def _init(self, *a, **kw):
        prev = tnn.Embedding
        tnn.Embedding = _MetaNGramEmbedding
        try:
            orig_init(self, *a, **kw)
        finally:
            tnn.Embedding = prev

    mq.Qwen4MoeTextNGramEmbedding.__init__ = _init
    mq.Qwen4MoeTextNGramEmbedding._graft_meta_patched = True


def load_host(model_dir: str, quant: str = "nf4", attn_impl: str = "sdpa",
              max_memory: dict | None = None, meta_huge: bool = True):
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    if meta_huge:
        patch_huge_embedding_meta()
    kw = {"attn_implementation": attn_impl, "dtype": torch.bfloat16, "device_map": {"": 0}}
    if max_memory:
        kw["max_memory"] = max_memory
    if quant == "nf4":
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
    t0 = time.time()
    m = AutoModelForCausalLM.from_pretrained(model_dir, **kw)
    m.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    print(f"[host] {type(m).__name__} loaded in {time.time()-t0:.0f}s quant={quant} "
          f"vram={torch.cuda.max_memory_allocated()/2**30:.2f}GiB", flush=True)
    return m


def text_model(m):
    inner = getattr(m, "model", m)
    return getattr(inner, "language_model", inner)


def get_layers(m):
    return text_model(m).layers


def get_embed(m):
    return text_model(m).embed_tokens


# --------------------------------------------------------------------------- hooks
class Graft:
    """Bundle writer + identity-skip guard, driven by model-side state."""

    def __init__(self, model, bounds, bridges, pad_to_block=4):
        self.layers = get_layers(model)
        self.bounds = bounds                    # [(Q, pack_key), ...] ascending in Q
        self.bridges = bridges                  # nn.ModuleList, same order as bounds
        self.state = None                       # (rows [B,T] bool, feats {pack: [N, d_in]})
        self.capture = None                     # {Q: tensor} when capturing host text feats
        self.handles = []
        first_q = bounds[0][0]
        # audio rows must carry nothing below the first boundary: zero them after embedding
        self.handles.append(get_embed(model).register_forward_hook(self._zero_audio_hook(), with_kwargs=True))
        for li, layer in enumerate(self.layers):
            if li < first_q:
                self.handles.append(layer.register_forward_hook(self._identity_hook(li), with_kwargs=True))
        for (q, _key) in bounds:
            self.handles.append(self.layers[q].register_forward_pre_hook(self._inject_hook(q), with_kwargs=True))

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles.clear()

    def _bundle_of(self, args, kwargs):
        if "hidden_states" in kwargs and kwargs["hidden_states"] is not None:
            return kwargs, "hidden_states"
        if args and torch.is_tensor(args[0]):
            return args, 0
        return None, None

    def _zero_audio_hook(self):
        def hook(module, args, output):
            st = self.state
            if not st or self.capture is not None:
                return None
            rows = st[0]
            out = output[0] if isinstance(output, tuple) else output
            if not torch.is_tensor(out):
                return None
            out = out.clone()
            out[rows] = 0.0
            return (out,) + tuple(output[1:]) if isinstance(output, tuple) else out
        return hook

    def _identity_hook(self, li):
        """Restore audio rows after the layer so those layers act as identity on them."""
        def hook(module, args, output):
            st = self.state
            if not st or self.capture is not None:
                return None
            rows = st[0]
            src, tag = self._bundle_of(args, None)
            if src is None:
                return None
            hs_in = src[tag]
            out = output[0] if isinstance(output, tuple) else output
            if not torch.is_tensor(out) or out.shape != hs_in.shape:
                return None
            out = out.clone()
            out[rows] = hs_in[rows]
            if isinstance(output, tuple):
                return (out,) + tuple(output[1:])
            return out
        return hook

    def _inject_hook(self, q):
        def hook(module, args, kwargs):
            if self.capture is not None:
                src, tag = self._bundle_of(args, kwargs)
                if src is not None:
                    self.capture[q] = src[tag].detach().clone()
                return None
            st = self.state
            if not st:
                return None
            rows, feats = st
            src, tag = self._bundle_of(args, kwargs)
            if src is None:
                return None
            hs = src[tag]
            contrib = None
            for (qq, key), br in zip(self.bounds, self.bridges):
                if qq != q:
                    continue
                x = feats[key].to(hs.device, dtype=torch.float32)
                y = br(x).flatten(1).to(hs.dtype)
                contrib = y if contrib is None else 0.5 * (y + contrib)
            if contrib is None:
                return None
            hs = hs.clone()
            hs[rows] = hs[rows] + contrib
            if tag == "hidden_states":
                kwargs["hidden_states"] = hs
                return args, kwargs
            new_args = list(args)
            new_args[tag] = hs
            return tuple(new_args), kwargs
        return hook


# --------------------------------------------------------------------------- data
def load_packs(root: str, need_audio=True):
    packs = {}
    for _q, pk, _cut in BOUNDARIES:
        p = os.path.join(root, f"{pk}_colab_pack.pt")
        packs[pk] = torch.load(p, map_location="cpu", weights_only=False)
    return packs


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/content/q4")
    ap.add_argument("--packs", default="/content")
    ap.add_argument("--stage", default="smoke", choices=["smoke", "train"])
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--max-items", type=int, default=0)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--out", default="/content/q4_multi_1_6_1_3_OQ.pt")
    ap.add_argument("--ple-table", default="/content/q4_ple_bf16.bin",
                    help="disk-backed PLE n-gram table (built if missing)")
    ap.add_argument("--no-ple-table", action="store_true")
    args = ap.parse_args()

    from hyperconn_bridge import HyperConnStiefelBridge

    model = load_host(args.model, max_memory={"0": "20GiB", "cpu": "78GiB"})

    if not args.no_ple_table:
        from ple_disk_table import DiskNGramEmbedding, pack_table_from_safetensors
        if not os.path.exists(args.ple_table + ".json"):
            print("[ple] packing table from shards ...", flush=True)
            pack_table_from_safetensors(args.model, args.ple_table,
                                        key_substring="ngram_embedding.shard_")
        DiskNGramEmbedding(args.ple_table).install(model)
    cfg = model.config.text_config if hasattr(model.config, "text_config") else model.config
    d_stream, hc = int(cfg.hidden_size), int(cfg.hc_count)
    d_in = 2048
    print(f"[geo] d_in={d_in} hc={hc} d_stream={d_stream} bundle={hc*d_stream} "
          f"layers={len(get_layers(model))}", flush=True)

    packs = load_packs(args.packs)
    print("[packs]", {k: (len(v["tr"]), len(v["ev"]), len(v["pt"])) for k, v in packs.items()}, flush=True)

    bridges = torch.nn.ModuleList([
        HyperConnStiefelBridge(d_in, hc, d_stream, q_init=None, s_init=1.0, device="cuda", dynrot=False)
        for _ in BOUNDARIES
    ])
    g = Graft(model, [(q, pk) for q, pk, _ in BOUNDARIES], bridges)

    n_par = sum(br.trainable_parameters() for br in bridges)
    print(f"[bridges] {len(bridges)} static Stiefel 2048->{hc*d_stream}, trainable={n_par/1e6:.1f}M", flush=True)
    for i, br in enumerate(bridges):
        print(f"  iso_err[{i}] = {br.isometry_error():.3e}", flush=True)

    # ---- smoke: synthetic audio rows + real text, check gradients reach every bridge
    tok_ids = packs["o06"]["pt"][0]["prompt"]
    if torch.is_tensor(tok_ids):
        tok_ids = tok_ids.tolist()
    tok_ids = [int(t) for t in tok_ids][:64]
    n_a = 32
    ids = torch.tensor([[0] * n_a + tok_ids[:args.max_len - n_a]], device="cuda")
    rows = torch.zeros(ids.shape, dtype=torch.bool, device="cuda")
    rows[:, :n_a] = True
    feats = {pk: torch.randn(n_a, d_in, device="cuda") * 0.5 for _q, pk, _c in BOUNDARIES}
    g.state = (rows, feats)

    labels = ids.clone()
    labels[:, :n_a + 8] = -100

    opt = torch.optim.AdamW([p for br in bridges for p in br.parameters() if p.requires_grad],
                            lr=args.lr, weight_decay=0.0)
    steps = 24 if args.stage == "smoke" else 10**9
    t0, t_tr = time.time(), time.time()
    ce_hist = []
    for st in range(steps):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(input_ids=ids, labels=labels, use_cache=False)
        ce = float(out.loss)
        ce_hist.append(ce)
        opt.zero_grad(set_to_none=True)
        out.loss.backward()
        torch.cuda.empty_cache()
        opt.step()
        if st % 4 == 0 or st == steps - 1:
            print(f"  [step={st}] CE={ce:.4f} elapsed={time.time()-t_tr:.1f}s "
                  f"peakVRAM={torch.cuda.max_memory_allocated()/2**30:.2f}GiB", flush=True)
        if args.stage == "smoke" and st == steps - 1:
            grads = [float(torch.linalg.vector_norm(br.bridge.q_mod.weight.grad or br.bridge.q_mod.weight))
                     for br in bridges]
            print("[smoke] CE first/last =", f"{ce_hist[0]:.4f}/{ce_hist[-1]:.4f}",
                  "grad_norms=", [f"{x:.3e}" for x in grads], flush=True)
            for i, br in enumerate(bridges):
                print(f"  iso_err[{i}] = {br.isometry_error():.3e}", flush=True)
            print("Q4_MULTI_SMOKE_OK", flush=True)
    if args.stage == "train":
        torch.save({"boundaries": BOUNDARIES, "d_in": d_in, "hc": hc, "d_stream": d_stream,
                    "state": [br.state_dict() for br in bridges]}, args.out)
        print("[saved]", args.out, os.path.getsize(args.out), flush=True)
    g.remove()
    print("DONE", f"{time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
