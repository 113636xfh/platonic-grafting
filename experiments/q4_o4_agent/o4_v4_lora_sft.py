"""v4 End-to-End O4 LoRA (r=64, 29 Linear Layers) + Full Bridge SFT (~6,500+ Balanced Items).

Architecture (0% modification to frozen Qwen4-35B-A3B backbone):
  1. Frozen audio_tower (pre-cached [T, 1280] fp16 features)
  2. Trainable LoRA (r=64, alpha=64, dropout=0.05) on ALL 29 linear layers:
       - audio_tower.proj (1280 -> 2048) [1 layer]
       - Qwen2.5-Omni-3B Thinker layers[0..3]: q_proj, k_proj, v_proj, o_proj,
         gate_proj, up_proj, down_proj [7 x 4 = 28 layers]
     Total LoRA params: ~13.5M (~27 MB fp16), zero-init B -> exact v3-sft at step 0!
  3. Trainable Full Linear Bridge (W_base 2048->8192, b_base, Rank-32 delta,
     Depthwise Conv1d + gate, 18 Boundary Soft Tokens), warm-started from v3-sft!
  4. Frozen Qwen4-35B-A3B on GPUs 1 & 2 via Strata VJP (max_context=3072).

Differential learning rates (safe low-LR adaptation):
  - Omni 29-layer LoRA: lr = 2.0e-5, weight_decay = 0.01
  - Full Bridge (W_base, b_base, a, b, dw_conv): lr = 3.0e-5
  - 18 Soft Tokens: lr = 1.5e-4
  5% linear warmup + cosine decay.

Auto-exports self-contained o4_agent_bundle_v4_lora64.npz (~95 MB) and ep_mid checkpoint.
"""

from __future__ import annotations

import json
import math
import os
import random
import sys
import time
from pathlib import Path

import gguf
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import (
    Qwen2_5OmniConfig,
    Qwen2_5OmniProcessor,
    Qwen2_5OmniThinkerForConditionalGeneration,
)

sys.path.insert(0, "/home/xfh/pg_text_dec15")
sys.path.insert(0, "/home/xfh/o4_agent_pilot")
sys.path.insert(0, "/mnt/hdd2/Small-audio_encoder/five_stream")

from o4_agent_inc_sft import start_3k
from o4_agent_train_eval import (
    PILOT_DIR,
    SOFT_LEFT_IDS,
    SOFT_RIGHT_IDS,
    make_agent_prefix,
    make_analysis_prefix,
    make_user_suffix,
)
from o4_agent_build_data import OMNI_DIR
from q4_audio_direct import DEFAULT_LM_HEAD_ST, enc, load_lm_head, pad, tensor
from q4_audio_soft import END
from q4_aut_vjp_train import chunked_hidden_ce_kl_and_grad
from qwen25_omni_q8 import Q8_0Embedding, _copy_tensor, _load_linear_into, _np_copy

V4_DIR = PILOT_DIR / "v4_data"


def _load_fp16_linear_into(parent: nn.Module, attr: str, w_entry, b_entry=None, dtype=torch.float16):
    orig = getattr(parent, attr)
    w_np = gguf.dequantize(w_entry.data, w_entry.tensor_type)
    lin = nn.Linear(orig.in_features, orig.out_features, bias=(b_entry is not None), dtype=dtype)
    with torch.no_grad():
        lin.weight.copy_(torch.from_numpy(np.array(w_np, copy=True)).to(dtype).reshape(lin.weight.shape))
        if b_entry is not None:
            b_np = gguf.dequantize(b_entry.data, b_entry.tensor_type)
            lin.bias.copy_(torch.from_numpy(np.array(b_np, copy=True)).to(dtype).reshape(lin.bias.shape))
    setattr(parent, attr, lin)


class LoRALinear(nn.Module):
    """Wraps a frozen fp16 nn.Linear with trainable fp32 LoRA (r=64, alpha=64, dropout=0.05)."""

    def __init__(self, base: nn.Linear, r: int = 64, alpha: float = 64.0, dropout: float = 0.05):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.r = r
        self.scale = alpha / float(r)
        self.drop = nn.Dropout(dropout)
        in_f, out_f = base.in_features, base.out_features
        dev = base.weight.device
        self.lora_A = nn.Parameter(torch.empty(r, in_f, device=dev, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(out_f, r, device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        dx = F.linear(F.linear(self.drop(x.float()), self.lora_A), self.lora_B) * self.scale
        return out + dx.to(out.dtype)


class O4LoRAFullBridge(nn.Module):
    """End-to-end differentiable O4 (proj + 4 Thinker layers w/ LoRA r=64) + Full Bridge."""

    def __init__(self, bundle_v3_path: Path, r: int = 64, alpha: float = 64.0, dropout: float = 0.05):
        super().__init__()
        dev = torch.device("cuda")
        dtype = torch.float16
        self.r = r
        self.alpha = alpha

        # 1. Load frozen Qwen2.5-Omni-3B audio_tower.proj + Thinker layers[0..3]
        print("[v4 model] loading Qwen2.5-Omni-3B proj + first 4 Thinker layers...", flush=True)
        proc = Qwen2_5OmniProcessor.from_pretrained(OMNI_DIR)
        cfg = Qwen2_5OmniConfig.from_pretrained(OMNI_DIR)
        tcfg = cfg.thinker_config
        tcfg.text_config.num_hidden_layers = 4
        with torch.device("meta"):
            thinker = Qwen2_5OmniThinkerForConditionalGeneration(tcfg)
        base = thinker.model if hasattr(thinker, "model") and hasattr(thinker.model, "audio_tower") else thinker
        at = base.audio_tower
        tm = base.language_model if hasattr(base, "language_model") else thinker.model

        mm_reader = gguf.GGUFReader(os.path.join(OMNI_DIR, "mmproj-Qwen2.5-Omni-3B-Q8_0.gguf"))
        mm_map = {t.name: t for t in mm_reader.tensors}
        _load_fp16_linear_into(at, "proj", mm_map["mm.a.fc.weight"], mm_map["mm.a.fc.bias"], dtype)
        proj = at.proj.to(device=dev, dtype=dtype)
        del mm_reader, mm_map

        llm_reader = gguf.GGUFReader(os.path.join(OMNI_DIR, "Qwen2.5-Omni-3B-Q8_0.gguf"))
        lm_map = {t.name: t for t in llm_reader.tensors}
        tm.to_empty(device="cpu")
        tm.rotary_emb = type(tm.rotary_emb)(config=tcfg.text_config)
        emb_entry = lm_map["token_embd.weight"]
        if emb_entry.tensor_type == gguf.GGMLQuantizationType.Q8_0:
            qemb = Q8_0Embedding(tcfg.text_config.vocab_size, tcfg.text_config.hidden_size)
            qemb.set_q8_data(torch.from_numpy(_np_copy(emb_entry)))
            tm.embed_tokens = qemb
        else:
            _copy_tensor(tm.embed_tokens.weight, emb_entry, dtype)
        tm.embed_tokens.to(device=dev)

        for i, layer in enumerate(tm.layers):
            pfx = f"blk.{i}"
            _copy_tensor(layer.input_layernorm.weight, lm_map[f"{pfx}.attn_norm.weight"], dtype)
            _copy_tensor(layer.post_attention_layernorm.weight, lm_map[f"{pfx}.ffn_norm.weight"], dtype)
            _load_fp16_linear_into(layer.self_attn, "q_proj", lm_map[f"{pfx}.attn_q.weight"], lm_map[f"{pfx}.attn_q.bias"], dtype)
            _load_fp16_linear_into(layer.self_attn, "k_proj", lm_map[f"{pfx}.attn_k.weight"], lm_map[f"{pfx}.attn_k.bias"], dtype)
            _load_fp16_linear_into(layer.self_attn, "v_proj", lm_map[f"{pfx}.attn_v.weight"], lm_map[f"{pfx}.attn_v.bias"], dtype)
            _load_fp16_linear_into(layer.self_attn, "o_proj", lm_map[f"{pfx}.attn_output.weight"], None, dtype)
            _load_fp16_linear_into(layer.mlp, "gate_proj", lm_map[f"{pfx}.ffn_gate.weight"], None, dtype)
            _load_fp16_linear_into(layer.mlp, "up_proj", lm_map[f"{pfx}.ffn_up.weight"], None, dtype)
            _load_fp16_linear_into(layer.mlp, "down_proj", lm_map[f"{pfx}.ffn_down.weight"], None, dtype)
            layer.to(device=dev, dtype=dtype)
        tm.rotary_emb.to(device=dev)
        del llm_reader, lm_map

        # Precompute fixed wrapper embeddings around <|AUDIO|>
        aud_tok_id = getattr(thinker.config, "audio_token_index", None) or proc.tokenizer.convert_tokens_to_ids("<|AUDIO|>")
        dummy_convo = [{"role": "user", "content": [{"type": "audio", "audio": np.zeros(16000, dtype=np.float32)}]}]
        dummy_txt = proc.apply_chat_template(dummy_convo, add_generation_prompt=False, tokenize=False)
        ids = proc.tokenizer(dummy_txt, return_tensors="pt")["input_ids"][0]
        aud_pos = int(torch.nonzero(ids == aud_tok_id, as_tuple=False)[0].item())
        with torch.no_grad():
            pre_emb = tm.embed_tokens(ids[:aud_pos].to(dev)).to(dtype)
            suf_emb = tm.embed_tokens(ids[aud_pos + 1 :].to(dev)).to(dtype)
        self.register_buffer("pre_emb", pre_emb)
        self.register_buffer("suf_emb", suf_emb)

        # Freeze all base weights
        for p in proj.parameters():
            p.requires_grad_(False)
        for p in tm.layers.parameters():
            p.requires_grad_(False)

        # 2. Attach LoRA (r=64, alpha=64, dropout=0.05) to ALL 29 linear layers!
        self.lora_modules: dict[str, LoRALinear] = {}
        self.audio_proj = LoRALinear(proj, r=r, alpha=alpha, dropout=dropout)
        self.lora_modules["audio_proj"] = self.audio_proj
        self.layers = tm.layers
        self.rotary_emb = tm.rotary_emb

        for i, layer in enumerate(self.layers):
            for attr_parent, names in [
                (layer.self_attn, ("q_proj", "k_proj", "v_proj", "o_proj")),
                (layer.mlp, ("gate_proj", "up_proj", "down_proj")),
            ]:
                for name in names:
                    wrapped = LoRALinear(getattr(attr_parent, name), r=r, alpha=alpha, dropout=dropout)
                    setattr(attr_parent, name, wrapped)
                    self.lora_modules[f"layer{i}.{name}"] = wrapped

        # 3. Full Bridge warm-started from v3-sft bundle (merge v3 rank-32 delta into W_base!)
        b3 = np.load(bundle_v3_path)
        W_init = b3["W_base"].astype(np.float32) + (b3["a"].astype(np.float32) @ b3["b"].astype(np.float32))
        self.W_full = nn.Parameter(torch.as_tensor(W_init, dtype=torch.float32, device=dev))
        self.b_full = nn.Parameter(torch.as_tensor(b3["b_base"], dtype=torch.float32, device=dev))
        self.soft = nn.Parameter(torch.as_tensor(b3["soft"], dtype=torch.float32, device=dev))
        self.dw_conv = nn.Conv1d(8192, 8192, kernel_size=3, padding=1, groups=8192, bias=True).to(dev)
        with torch.no_grad():
            self.dw_conv.weight.copy_(torch.as_tensor(b3["dw_w"], dtype=torch.float32, device=dev))
            self.dw_conv.bias.copy_(torch.as_tensor(b3["dw_b"], dtype=torch.float32, device=dev))
        self.dw_gate = nn.Parameter(torch.as_tensor(b3["dw_gate"], dtype=torch.float32, device=dev))
        self.left_ids = b3["left_ids"]
        self.right_ids = b3["right_ids"]

        n_lora = sum(p.numel() for m in self.lora_modules.values() for p in (m.lora_A, m.lora_B))
        n_bridge = self.W_full.numel() + self.b_full.numel() + self.dw_conv.weight.numel() + self.dw_conv.bias.numel() + self.dw_gate.numel()
        n_soft = self.soft.numel()
        print(
            f"[v4 model] READY: {len(self.lora_modules)} LoRA linear layers (r={r}, {n_lora/1e6:.2f}M) "
            f"+ Full Bridge ({n_bridge/1e6:.2f}M) + 18 Soft Tokens ({n_soft/1e3:.1f}K) "
            f"= {(n_lora+n_bridge+n_soft)/1e6:.2f}M trainable params",
            flush=True,
        )

    def forward_audio(self, h_pre_cpu: torch.Tensor) -> torch.Tensor:
        """h_pre_cpu: [T, 1280] fp16 -> z: [18 + T, 8192] fp32."""
        h_pre = h_pre_cpu.to(device=self.W_full.device, dtype=torch.float16)
        h_proj = self.audio_proj(h_pre)  # [T, 2048] fp16
        P = self.pre_emb.shape[0]
        T = h_proj.shape[0]
        x = torch.cat([self.pre_emb, h_proj, self.suf_emb], dim=0).unsqueeze(0)  # [1, P+T+S, 2048]
        seq_len = x.shape[1]
        pos_1d = torch.arange(seq_len, device=x.device)
        # Qwen2.5-Omni mRoPE expects [3, B, L]
        pos_3d = pos_1d.view(1, 1, seq_len).expand(3, 1, seq_len)
        cos, sin = self.rotary_emb(x, pos_3d)
        # Causal mask is handled automatically by SDPA when attention_mask=None
        h = x
        for layer in self.layers:
            out = layer(h, position_embeddings=(cos, sin))
            h = out[0] if isinstance(out, tuple) else out
        h_aud = h[0, P : P + T].float()  # [T, 2048] fp32

        # Full bridge + gated depthwise Conv1d + 18 boundary soft tokens
        y = h_aud @ self.W_full + self.b_full
        conv_out = self.dw_conv(y.transpose(0, 1).unsqueeze(0)).squeeze(0).transpose(0, 1)
        y = y + torch.tanh(self.dw_gate) * conv_out
        n_left = len(SOFT_LEFT_IDS)
        return torch.cat([self.soft[:n_left], y, self.soft[n_left:]], dim=0)

    def export_bundle(self, out_path: Path):
        payload = {
            "W_base": self.W_full.detach().cpu().numpy().astype(np.float32),
            "b_base": self.b_full.detach().cpu().numpy().astype(np.float32),
            "soft": self.soft.detach().cpu().numpy().astype(np.float32),
            "a": np.zeros((2048, 32), dtype=np.float32),
            "b": np.zeros((32, 8192), dtype=np.float32),
            "dw_w": self.dw_conv.weight.detach().cpu().numpy().astype(np.float32),
            "dw_b": self.dw_conv.bias.detach().cpu().numpy().astype(np.float32),
            "dw_gate": self.dw_gate.detach().cpu().numpy().astype(np.float32),
            "left_ids": self.left_ids,
            "right_ids": self.right_ids,
            "inject_layer": np.array([2], dtype=np.int32),
            "lora_r": np.array([self.r], dtype=np.int32),
            "lora_alpha": np.array([self.alpha], dtype=np.float32),
        }
        for name, mod in self.lora_modules.items():
            key = name.replace(".", "_")
            payload[f"lora_{key}_A"] = mod.lora_A.detach().cpu().half().numpy()
            payload[f"lora_{key}_B"] = mod.lora_B.detach().cpu().half().numpy()
        np.savez(out_path, **payload)
        print(f"[v4 bundle] exported {out_path} ({out_path.stat().st_size} bytes)", flush=True)


def validate_sft_target(tgt: str, thinking: bool) -> str | None:
    """Return error reason if target is malformed (empty think, reasoning-only, unclosed tags)."""
    s = (tgt or "").strip()
    if not s:
        return "empty_target"
    if thinking:
        if "<think>" not in s or "</think>" not in s:
            return "missing_think_tags"
        inner = s.split("<think>", 1)[1].split("</think>", 1)[0].strip()
        after = s.split("</think>", 1)[1].strip()
        if not inner:
            return "empty_think_block"
        if not after:
            return "reasoning_only_no_visible_answer"
    else:
        if "<think>" in s or "</think>" in s:
            return "think_tag_in_off_mode"
    if s.count("<tool_call>") != s.count("</tool_call>"):
        return "unclosed_tool_call"
    if s.count("<function=") != s.count("</function>"):
        return "unclosed_function"
    return None


def build_v4_train_items():
    raw_items = json.load(open(V4_DIR / "v4_all_items.json", encoding="utf-8"))
    tower_cache = torch.load(V4_DIR / "o4_v4_tower_preproj.pt", map_location="cpu", weights_only=False)
    an_pre_off = make_analysis_prefix(effort="off")
    an_pre_low = make_analysis_prefix(effort="low")
    tool_pre_cache = {}

    items = []
    skipped_bad = {}
    for it in raw_items:
        wp = it.get("wav_path", "")
        if wp not in tower_cache:
            continue
        h_pre = tower_cache[wp]
        if len(h_pre) > 650:
            h_pre = h_pre[:650]
        thinking = bool(it.get("thinking", False))
        err = validate_sft_target(it.get("target", ""), thinking)
        if err:
            skipped_bad[err] = skipped_bad.get(err, 0) + 1
            continue
        effort = it.get("effort", "low" if thinking else "off")
        if it.get("tools"):
            k = (it["sys_prompt"], json.dumps(it["tools"], sort_keys=True), effort)
            if k not in tool_pre_cache:
                tool_pre_cache[k] = make_agent_prefix(it["sys_prompt"], it["tools"], effort=effort)
            pre = tool_pre_cache[k]
        else:
            pre = an_pre_low if thinking else an_pre_off
        up = it.get("user_prompt", "")
        suf = make_user_suffix(("\n" + up) if up else "", thinking_on=thinking)
        tgt_ids = enc(it["target"]) + [END]
        tot = len(pre) + len(SOFT_LEFT_IDS) + len(h_pre) + len(SOFT_RIGHT_IDS) + len(suf) + len(tgt_ids)
        if tot > 2920:
            continue
        items.append(dict(id=it["id"], bucket=it["bucket"], pre=pre, suf=suf, tgt_ids=tgt_ids, h_pre=h_pre, tot_len=tot))
    print(f"[v4 train] ready items={len(items)} (from {len(raw_items)} raw, skipped_bad={skipped_bad})", flush=True)
    return items


def pack_v4_batches(items: list[dict], max_toks: int = 2920, seed: int = 20261221) -> list[list[dict]]:
    rng = random.Random(seed)
    order = list(items)
    rng.shuffle(order)
    out, cur, cur_len = [], [], 0
    for it in order:
        if cur and cur_len + it["tot_len"] > max_toks:
            out.append(cur)
            cur, cur_len = [], 0
        cur.append(it)
        cur_len += it["tot_len"]
    if cur:
        out.append(cur)
    return out


def main():
    os.chdir("/home/xfh/pg_text_dec15")
    torch.manual_seed(20261221)
    items = build_v4_train_items()
    batches = pack_v4_batches(items, max_toks=2920, seed=20261221)
    total_steps = len(batches)
    print(f"[v4-lora64] items={len(items)} total_steps={total_steps} (1 full epoch over ~6,500 balanced items)", flush=True)

    model = O4LoRAFullBridge(PILOT_DIR / "o4_agent_bundle_v3_sft.npz", r=64, alpha=64.0, dropout=0.05)
    head = load_lm_head(DEFAULT_LM_HEAD_ST, "cuda")
    cl = start_3k()

    try:
        lora_params = [p for m in model.lora_modules.values() for p in (m.lora_A, m.lora_B)]
        bridge_params = [model.W_full, model.b_full, model.dw_conv.weight, model.dw_conv.bias, model.dw_gate, model.soft]
        opt = torch.optim.AdamW(
            [
                {"params": lora_params, "lr": 5.0e-5, "base_lr": 5.0e-5, "weight_decay": 0.01},
                {"params": bridge_params, "lr": 3.0e-5, "base_lr": 3.0e-5, "weight_decay": 0.0},
            ]
        )

        warmup = max(20, int(0.05 * total_steps))
        t0 = time.monotonic()
        loss_ema = None
        model.train()

        for step, batch in enumerate(batches, 1):
            if step <= warmup:
                scale = step / float(warmup)
            else:
                prog = (step - warmup) / max(1, total_steps - warmup)
                scale = 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * prog))
            for pg in opt.param_groups:
                pg["lr"] = pg["base_lr"] * scale

            opt.zero_grad(set_to_none=True)
            toks, cu, pos, vals, read, targets = [], [0], [], [], [], []
            for it in batch:
                z = model.forward_audio(it["h_pre"])
                sp = len(toks) + len(it["pre"])
                pos.extend(range(sp, sp + len(z)))
                vals.append(z)
                toks.extend(it["pre"] + [pad] * len(z) + it["suf"])
                read.extend(range(len(toks) - 1, len(toks) + len(it["tgt_ids"]) - 1))
                targets.extend(it["tgt_ids"])
                toks.extend(it["tgt_ids"])
                cu.append(len(toks))

            z_cat = torch.cat(vals, dim=0)
            p_arr = np.array(pos)
            ckpt, h, _, _ = cl.grad_forward(
                np.array(toks),
                np.array(cu),
                np.array(read),
                [],
                l0_zero_pos=p_arr,
                hc_replace_injections=[(2, p_arr, z_cat.detach().cpu().numpy())],
                keep_ckpt=True,
            )
            ce, _, _, top = chunked_hidden_ce_kl_and_grad(h, np.array(targets), head, "cuda")
            grads, _ = cl.grad_backward(ckpt, len(toks), np.array(read), top, [(2, p_arr)], full_hc_taps=True)
            z_cat.backward(tensor(grads[0]))
            g = torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], 1.0, error_if_nonfinite=True
            )
            opt.step()

            loss_ema = ce if loss_ema is None else 0.95 * loss_ema + 0.05 * ce
            if step % 25 == 0 or step in (1, total_steps // 2, total_steps):
                el = time.monotonic() - t0
                eta = el / step * (total_steps - step)
                print(
                    f"[v4-lora64 step {step:4d}/{total_steps}] bs={len(batch)} toks={len(toks):4d} "
                    f"loss={ce:.4f} ema={loss_ema:.4f} gn={float(g):.2f} lr_lora={opt.param_groups[0]['lr']:.2e} "
                    f"t={el/60:.1f}m eta={eta/60:.1f}m",
                    flush=True,
                )
            if step == total_steps // 2:
                model.export_bundle(PILOT_DIR / "o4_agent_bundle_v4_mid.npz")

        model.export_bundle(PILOT_DIR / "o4_agent_bundle_v4_lora64.npz")
    finally:
        cl.close()


if __name__ == "__main__":
    main()
