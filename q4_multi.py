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
  These are the initial mixes. Training can supply one learned logit for each later
  point; sigmoid(logit) weights the new bridge output and its complement weights the
  previous injection. The mixture enters the residual bundle additively.
* All four bridges are plain (non-dynamic) Stiefel isometries 2048 -> 4*2048, Procrustes-
  initialised per boundary from pure-text donor/host pairs, and trained together on the same
  1,179 examples in a single pass.

Stages: --stage cache_host | smoke | train
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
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
        # Deliberately NOT a Parameter and not a buffer: neither the checkpoint loader nor
        # accelerate's dispatch (which would `to_empty` it onto the GPU) ever sees it. The
        # table is served by DiskNGramEmbedding, installed right after loading.
        self.weight = torch.empty(self.num_embeddings, self.embedding_dim,
                                  dtype=torch.bfloat16, device="meta")

    def forward(self, idx):
        """Look the table up where it lives (CPU RAM) and move only the gathered rows.

        The table is 160,003,584 x 128 (38.15 GiB) and can never sit on the GPU, but the
        gather result is tiny: B*T*ngram_heads*128*2 bytes (~0.8 MB at B=1, T=192).
        """
        w = self.weight
        if w.is_meta:
            raise RuntimeError("n-gram table was never materialised (device_map must place "
                               "the ngram_embedding module on 'cpu')")
        if w.device.type == "cpu" and idx.device.type != "cpu":
            return torch.nn.functional.embedding(idx.cpu(), w).to(idx.device)
        return torch.nn.functional.embedding(idx, w)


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


def prepare_lean_checkpoint(model_dir: str, out_dir: str | None = None, *, omit_experts=False) -> str:
    """Mirror `model_dir` with the PLE n-gram keys dropped from the safetensors index.

    The v5 loader materialises every indexed parameter on the execution device before it
    quantises, and `device_map` cannot steer that step (measured: the n-gram table landed as
    39.7 GiB of VRAM even with the module mapped to "cpu"). Dropping the keys from a mirrored
    index makes the loader skip the 38.15 GiB table altogether; shard files are untouched and
    reached through symlinks, so nothing is copied or re-quantised.
    """
    from q4_nf4_experts import is_expert_key

    suffix = "_nople_noexperts" if omit_experts else "_nople"
    out_dir = out_dir or (model_dir.rstrip("/") + suffix)
    if os.path.isdir(out_dir) and any(n.endswith(".index.json") for n in os.listdir(out_dir)):
        print(f"[ple] lean checkpoint already present: {out_dir}", flush=True)
        return out_dir
    os.makedirs(out_dir, exist_ok=True)
    dropped = 0
    for name in sorted(os.listdir(model_dir)):
        src, dst = os.path.join(model_dir, name), os.path.join(out_dir, name)
        if name.endswith(".safetensors.index.json"):
            data = json.load(open(src, encoding="utf-8"))
            wmap = data["weight_map"]
            keep = {k: v for k, v in wmap.items()
                    if ".ngram_embedding." not in k and not (omit_experts and is_expert_key(k))}
            dropped += len(wmap) - len(keep)
            data["weight_map"] = keep
            with open(dst + ".tmp", "w", encoding="utf-8") as f:
                json.dump(data, f)
        elif not os.path.lexists(dst):
            os.symlink(os.path.abspath(src), dst)
    for name in os.listdir(out_dir):
        if name.endswith(".safetensors.index.json.tmp"):
            os.replace(os.path.join(out_dir, name), os.path.join(out_dir, name[:-4]))
    print(f"[host] lean checkpoint {out_dir}: dropped {dropped} deferred weight keys", flush=True)
    return out_dir


def _ple_module_paths(model_dir: str) -> list[str]:
    """Real module paths of PLE n-gram tables, read from the checkpoint index.

    Config `ple_layer_ids` and the state-dict layer numbering do not have to agree, so the
    index is the only trustworthy source for device_map keys.
    """
    import glob
    import json

    found: list[str] = []
    for idx in glob.glob(os.path.join(model_dir, "*.safetensors.index.json")):
        try:
            weight_map = json.load(open(idx))["weight_map"]
        except Exception:
            continue
        for key in weight_map:
            marker = ".ngram_embedding."
            if marker in key:
                path = key.split(marker)[0]
                if path not in found:
                    found.append(path)
    return found


def load_host(model_dir: str, quant: str = "nf4", attn_impl: str = "sdpa",
              max_memory: dict | None = None, meta_huge: bool = True, lean_index: bool = True):
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    from q4_nf4_experts import install_nf4_weights, replace_qwen4_experts

    source_dir = model_dir
    expert_nf4 = quant == "nf4" and meta_huge and lean_index
    if meta_huge:
        patch_huge_embedding_meta()
        if lean_index:
            model_dir = prepare_lean_checkpoint(model_dir, omit_experts=expert_nf4)
    dm = {"": 0}
    kw = {"attn_implementation": attn_impl, "dtype": torch.bfloat16, "device_map": dm}
    if max_memory:
        kw["max_memory"] = max_memory
    if quant == "nf4":
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16,
            llm_int8_enable_fp32_cpu_offload=True)
    t0 = time.time()
    with replace_qwen4_experts() if expert_nf4 else nullcontext():
        m = AutoModelForCausalLM.from_pretrained(model_dir, **kw)
    if expert_nf4:
        install_nf4_weights(m, source_dir)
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

    def __init__(self, model, bounds, bridges, pad_to_block=4, *, mix_logits=None):
        self.previous_inj = None
        if mix_logits is not None and tuple(mix_logits.shape) != (len(bounds) - 1,):
            raise ValueError("Expected one mix logit per boundary after the first")
        self.mix_logits = mix_logits
        self.mix_index = {q: i for i, (q, _) in enumerate(bounds[1:])}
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
        def hook(module, args, kwargs, output):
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
        def hook(module, args, kwargs, output):
            st = self.state
            if not st or self.capture is not None:
                return None
            rows = st[0]
            src, tag = self._bundle_of(args, kwargs)
            if src is None:
                return None
            hs_in = src[tag]
            out = output[0] if isinstance(output, tuple) else output
            if not torch.is_tensor(out) or out.shape != hs_in.shape:
                return None
            out = out.clone()
            out[rows] = hs_in[rows].to(out.dtype)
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
                y = br(x).reshape(-1, *hs.shape[2:]).to(hs.dtype)
                contrib = y if contrib is None else 0.5 * (y + contrib)
            if contrib is None:
                return None
            if q != self.bounds[0][0]:
                if self.previous_inj is None:
                    raise RuntimeError("Graft boundaries must execute in ascending order")
                if self.mix_logits is None:
                    contrib = 0.5 * (contrib + self.previous_inj)
                else:
                    alpha = self.mix_logits[self.mix_index[q]].sigmoid()
                    contrib = alpha * contrib + (1.0 - alpha) * self.previous_inj
            self.previous_inj = contrib if q != self.bounds[-1][0] else None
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
def load_packs(root: str, bounds):
    packs = {}
    for _q, pk, _cut in bounds:
        p = os.path.join(root, f"{pk}_colab_pack.pt")
        packs[pk] = torch.load(p, map_location="cpu", weights_only=False)
    return packs


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/content/q4")
    ap.add_argument("--packs", default="/content")
    ap.add_argument("--stage", default="smoke", choices=["smoke", "train"])
    ap.add_argument("--bounds", type=int, nargs="+", default=[10, 13], choices=[6, 8, 10, 13])
    ap.add_argument("--smoke-steps", type=int, default=6)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--max-items", type=int, default=0)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--out", default="/content/q4_multi_1_6_1_3_OQ.pt")
    ap.add_argument("--ple-table", default="/content/q4_ple_bf16.bin",
                    help="disk-backed PLE n-gram table (built if missing)")
    ap.add_argument("--no-ple-table", action="store_true")
    args = ap.parse_args()
    if args.stage == "train":
        ap.error("formal training requires Procrustes initialization; only smoke is implemented")
    if args.smoke_steps < 2 or args.max_len <= 41:
        ap.error("smoke requires at least two steps and --max-len > 41")
    bounds = [boundary for boundary in BOUNDARIES if boundary[0] in args.bounds]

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

    packs = load_packs(args.packs, bounds)
    print("[packs]", {k: (len(v["tr"]), len(v["ev"]), len(v["pt"])) for k, v in packs.items()}, flush=True)

    bridges = torch.nn.ModuleList([
        HyperConnStiefelBridge(d_in, hc, d_stream, q_init=None, s_init=1.0, device="cuda", dynrot=False)
        for _ in bounds
    ])
    g = Graft(model, [(q, pk) for q, pk, _ in bounds], bridges)

    n_par = sum(br.trainable_parameters() for br in bridges)
    print(f"[bridges] {len(bridges)} static Stiefel 2048->{hc*d_stream}, trainable={n_par/1e6:.1f}M", flush=True)
    for i, br in enumerate(bridges):
        print(f"  iso_err[{i}] = {br.isometry_error():.3e}", flush=True)

    # ---- smoke: synthetic audio rows + real text, check gradients reach every bridge
    from transformers import AutoTokenizer

    prompt = packs[bounds[0][1]]["pt"][0]["prompt"]
    if not isinstance(prompt, str):
        raise TypeError("Expected the donor pack's original prompt text")
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    tok_ids = tokenizer.encode(prompt, add_special_tokens=False, truncation=True, max_length=64)
    if len(tok_ids) < 10:
        raise ValueError("Smoke prompt is too short to leave a supervised target")
    n_a = 32
    ids = torch.tensor([[0] * n_a + tok_ids[:args.max_len - n_a]], device="cuda")
    rows = torch.zeros(ids.shape, dtype=torch.bool, device="cuda")
    rows[:, :n_a] = True
    feats = {pk: torch.randn(n_a, d_in, device="cuda") * 0.5 for _q, pk, _c in bounds}
    g.state = (rows, feats)

    labels = ids.clone()
    labels[:, :n_a + 8] = -100

    opt = torch.optim.AdamW([p for br in bridges for p in br.parameters() if p.requires_grad],
                            lr=args.lr, weight_decay=0.0)
    steps = args.smoke_steps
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
            leaves = [br.bridge.q_mod.parametrizations.weight.original for br in bridges]
            grads = [float(p.grad.norm()) if p.grad is not None else 0.0 for p in leaves]
            print("[smoke] CE first/last =", f"{ce_hist[0]:.4f}/{ce_hist[-1]:.4f}",
                  "grad_norms=", [f"{x:.3e}" for x in grads], flush=True)
            for i, br in enumerate(bridges):
                print(f"  iso_err[{i}] = {br.isometry_error():.3e}", flush=True)
            if not all(math.isfinite(g) and g > 0 for g in grads):
                raise RuntimeError("Missing or invalid Stiefel gradients")
            if not all(map(math.isfinite, ce_hist)) or ce_hist[-1] >= ce_hist[0]:
                raise RuntimeError("Smoke CE did not decrease")
            print("Q4_MULTI_SMOKE_OK", flush=True)
    g.remove()
    print("DONE", f"{time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
