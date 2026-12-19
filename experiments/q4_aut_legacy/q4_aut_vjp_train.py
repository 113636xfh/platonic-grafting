"""Train Qwen3-Omni AuT (last output only) -> Qwen4 [Q6, Q8, Q10, Q13] with Qwen4's
original 4-way hyper-connection block_inject gate via multi-GPU Strata VJP (`output_kind=hidden`).

Three-stage Platonic Grafting pipeline (prevents overfitting & preserves host reasoning):
  Stage 0 (`--procrustes_init`): Closed-form SVD Procrustes alignment from time-aligned AuT frames
    to frozen Qwen4 text-teacher residual states at Q6, Q8, Q10, Q13.
  Stage 1 (`--prealign_epochs`): Pure host self-distillation (hidden-state cosine + Smooth-L1
    matching against frozen Qwen4 reading the text counterpart; zero hard SFT labels).
  Stage 2 (`--epochs`): Light KL-anchored SFT (`CE + kl_weight * KL_self + hidden_weight * L_hidden`)
    using chunked GPU `lm_head` over `output_kind=hidden` (121x less SHM I/O than full logits!).
"""

from __future__ import annotations

import argparse
import math
import os
import random
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from tokenizers import Tokenizer

from bridge import OrthogonalBridge, fit_procrustes_init
from vjp_tuner import build_strata_args, build_token_batches, build_vjp_tune_config

DEFAULT_SITES = (6, 8, 10, 13)
DEFAULT_LM_HEAD_ST = "/mnt/ssd2/models/Qwen4-35B-A3B-NVFP4/model-00010-of-00011.safetensors"


class StrataVjpClient:
    """Persistent stdin/stdout driver for `strata --serve` GRAD_FWD / GRAD_BWD."""

    def __init__(self, strata_exe: str, args: list[str], env: dict[str, str], shm_dir: str):
        self.shm_dir = Path(shm_dir)
        self.shm_dir.mkdir(parents=True, exist_ok=True)
        self.proc = subprocess.Popen(
            [strata_exe, "--serve"] + args,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
            text=True,
            bufsize=1,
        )
        t0 = time.time()
        while True:
            line = self.proc.stdout.readline()
            if not line:
                err = self.proc.stderr.read()
                raise RuntimeError(f"strata --serve exited early:\n{err[-2000:]}")
            s = line.strip()
            if s.startswith("READY"):
                print(f"[vjp] {s} (startup {time.time() - t0:.1f}s)", flush=True)
                break

    def close(self):
        if self.proc.poll() is None:
            try:
                self.proc.stdin.close()
                self.proc.wait(timeout=10)
            except Exception:
                self.proc.kill()
        shutil.rmtree(self.shm_dir, ignore_errors=True)

    def grad_forward(
        self,
        tokens: np.ndarray,
        cu_seqlens: np.ndarray,
        readout_pos: np.ndarray,
        gate_injections: list[tuple[int, np.ndarray, np.ndarray]],
        l0_zero_pos: np.ndarray | None = None,
        forward_taps: list[tuple[int, np.ndarray]] | None = None,
        hc_replace_injections: list[tuple[int, np.ndarray, np.ndarray]] | None = None,
        hc_add_injections: list[tuple[int, np.ndarray, np.ndarray]] | None = None,
        keep_ckpt: bool = True,
        max_layer: int = -1,
        output_kind: str = "hidden",
    ) -> tuple[int, np.ndarray, float, list[np.ndarray]]:
        d = self.shm_dir / "fwd"
        d.mkdir(exist_ok=True)
        tokens.astype(np.int32).tofile(d / "tokens.bin")
        cu_seqlens.astype(np.int32).tofile(d / "cu_seqlens.bin")
        readout_pos.astype(np.int32).tofile(d / "readout.bin")
        out_path = d / "out.bin"

        lines = [
            f"T {len(tokens)}",
            f"output_kind {output_kind}",
            f"keep_ckpt {1 if keep_ckpt else 0}",
            f"max_layer {max_layer}",
            f"out_shm_path {out_path}",
            f"n_cu_seqlens {len(cu_seqlens)}",
            f"n_readout {len(readout_pos)}",
        ]
        if l0_zero_pos is not None and len(l0_zero_pos) > 0:
            zpp = d / "inj_l0_pos.bin"
            zdp = d / "inj_l0_data.bin"
            l0_zero_pos.astype(np.int32).tofile(zpp)
            np.zeros((len(l0_zero_pos), 2048), dtype=np.float32).tofile(zdp)
            lines.append("n_inject 1")
            lines.append(f"0 {len(l0_zero_pos)} {zpp} {zdp}")
        if gate_injections:
            lines.append(f"n_inject_gate {len(gate_injections)}")
            for idx, (layer, pos, data) in enumerate(gate_injections):
                pp = d / f"inj_{idx}_pos.bin"
                dp = d / f"inj_{idx}_data.bin"
                pos.astype(np.int32).tofile(pp)
                data.astype(np.float32).tofile(dp)
                lines.append(f"{layer} {len(pos)} {pp} {dp}")
        if hc_replace_injections:
            lines.append(f"n_inject_hc_replace {len(hc_replace_injections)}")
            for idx, (layer, pos, data) in enumerate(hc_replace_injections):
                pp = d / f"inj_hcr_{idx}_pos.bin"
                dp = d / f"inj_hcr_{idx}_data.bin"
                pos.astype(np.int32).tofile(pp)
                data.astype(np.float32).tofile(dp)
                lines.append(f"{layer} {len(pos)} {pp} {dp}")
        if hc_add_injections:
            lines.append(f"n_inject_hc_add {len(hc_add_injections)}")
            for idx, (layer, pos, data) in enumerate(hc_add_injections):
                pp = d / f"inj_hca_{idx}_pos.bin"
                dp = d / f"inj_hca_{idx}_data.bin"
                pos.astype(np.int32).tofile(pp)
                data.astype(np.float32).tofile(dp)
                lines.append(f"{layer} {len(pos)} {pp} {dp}")
        ft_paths = []
        if forward_taps:
            use_hc_ft = any(len(ft) == 3 and ft[2] for ft in forward_taps)
            lines.append(f"{'n_ftaps_hc' if use_hc_ft else 'n_ftaps'} {len(forward_taps)}")
            for idx, ft in enumerate(forward_taps):
                layer, pos = ft[0], ft[1]
                pp = d / f"ftap_{idx}_pos.bin"
                op = d / f"ftap_{idx}_out.bin"
                pos.astype(np.int32).tofile(pp)
                lines.append(f"{layer} {len(pos)} {pp} {op}")
                ft_paths.append((len(pos), op))

        req_path = d / "req.txt"
        req_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        self.proc.stdin.write(f"GRAD_FWD {d}\n")
        self.proc.stdin.flush()

        while True:
            resp = self.proc.stdout.readline().strip()
            if not resp:
                raise RuntimeError("strata --serve closed during GRAD_FWD")
            if resp.startswith("GRAD_OK"):
                kv = dict(tok.split("=", 1) for tok in resp.split()[1:] if "=" in tok)
                ckpt_id = int(kv["ckpt_id"])
                k = int(kv["k"])
                out_cols = int(kv["out_cols"])
                fwd_ms = float(kv.get("fwd_ms", 0.0))
                out = np.fromfile(out_path, dtype=np.float32).reshape(k, out_cols)
                ftaps = [np.fromfile(op, dtype=np.float32).reshape(m, -1) for m, op in ft_paths]
                return ckpt_id, out, fwd_ms, ftaps
            if resp.startswith("ERR"):
                raise RuntimeError(f"GRAD_FWD error: {resp}")

    def grad_backward(
        self,
        ckpt_id: int,
        T: int,
        readout_pos: np.ndarray,
        top_grad: np.ndarray,
        gate_taps: list[tuple[int, np.ndarray]],
        grad_injections: list[tuple[int, np.ndarray, np.ndarray]] | None = None,
        full_hc_taps: bool = False,
        release_ckpt: bool = True,
        output_kind: str = "hidden",
    ) -> tuple[list[np.ndarray], float]:
        d = self.shm_dir / "bwd"
        d.mkdir(exist_ok=True)
        readout_pos.astype(np.int32).tofile(d / "readout.bin")
        tg_path = d / "top_grad.bin"
        top_grad.astype(np.float32).tofile(tg_path)

        tap_key = "n_taps_hc" if full_hc_taps else "n_taps_gate"
        tap_cols = 8192 if full_hc_taps else 2048
        lines = [
            f"ckpt_id {ckpt_id}",
            f"T {T}",
            f"output_kind {output_kind}",
            f"release_ckpt {1 if release_ckpt else 0}",
            f"n_readout {len(readout_pos)}",
            f"top_grad_shm_path {tg_path}",
            f"{tap_key} {len(gate_taps)}",
        ]
        out_paths = []
        for idx, (layer, pos) in enumerate(gate_taps):
            pp = d / f"tap_{idx}_pos.bin"
            op = d / f"tap_{idx}_out.bin"
            pos.astype(np.int32).tofile(pp)
            lines.append(f"{layer} {len(pos)} {pp} {op}")
            out_paths.append((len(pos), op))
        if grad_injections:
            use_hc_gi = any(len(gi) == 4 and gi[3] for gi in grad_injections)
            lines.append(f"{'n_ginj_hc' if use_hc_gi else 'n_ginj'} {len(grad_injections)}")
            for idx, gi in enumerate(grad_injections):
                layer, pos, data = gi[0], gi[1], gi[2]
                pp = d / f"ginj_{idx}_pos.bin"
                dp = d / f"ginj_{idx}_data.bin"
                pos.astype(np.int32).tofile(pp)
                data.astype(np.float32).tofile(dp)
                lines.append(f"{layer} {len(pos)} {pp} {dp}")

        req_path = d / "req.txt"
        req_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        self.proc.stdin.write(f"GRAD_BWD {d}\n")
        self.proc.stdin.flush()

        while True:
            resp = self.proc.stdout.readline().strip()
            if not resp:
                raise RuntimeError("strata --serve closed during GRAD_BWD")
            if resp.startswith("GRAD_OK"):
                kv = dict(tok.split("=", 1) for tok in resp.split()[1:] if "=" in tok)
                bwd_ms = float(kv.get("bwd_ms", 0.0))
                grads = [np.fromfile(op, dtype=np.float32).reshape(m, tap_cols) for m, op in out_paths]
                return grads, bwd_ms
            if resp.startswith("ERR"):
                raise RuntimeError(f"GRAD_BWD error: {resp}")


def load_lm_head(safetensors_path: str, device: str) -> torch.Tensor:
    t0 = time.time()
    with safe_open(safetensors_path, framework="pt", device="cpu") as f:
        w = f.get_tensor("lm_head.weight")
    w = w.to(device=device, dtype=torch.float16)
    print(f"[lm_head] loaded {tuple(w.shape)} fp16 on {device} ({w.numel()*2/1e6:.0f} MB, {time.time()-t0:.1f}s)", flush=True)
    return w


def prepare_examples(items: list[dict], tokenizer: Tokenizer, max_seq_len: int = 512):
    pre = tokenizer.encode("<|im_start|>user\n", add_special_tokens=False).ids
    stop = tokenizer.token_to_id("<|im_end|>")
    pad_tok = tokenizer.token_to_id("<|endoftext|>")
    if pad_tok is None:
        pad_tok = tokenizer.encode(" ", add_special_tokens=False).ids[0]
    rows = []
    for it in items:
        h = it["h_aut"]
        n_aud = int(h.shape[0])
        a_txt = str(it.get("a", "")).strip()
        q_txt = str(it.get("q", "")).strip()
        if n_aud == 0 or not a_txt:
            continue
        suf = tokenizer.encode(
            f"\n{q_txt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
            add_special_tokens=False,
        ).ids
        tgt = tokenizer.encode(a_txt, add_special_tokens=False).ids + [stop]
        toks = pre + [pad_tok] * n_aud + suf + tgt
        if len(toks) > max_seq_len:
            continue

        # Text-teacher twin (exact same frozen Qwen4 reading the text counterpart)
        txt_desc = tokenizer.encode(f"[音频内容：{a_txt}]", add_special_tokens=False).ids
        txt_toks = pre + txt_desc + suf + tgt
        if len(txt_toks) > max_seq_len:
            continue

        rows.append(
            {
                "toks": toks,
                "aud_start": len(pre),
                "n_aud": n_aud,
                "ans_start": len(pre) + n_aud + len(suf),
                "h_aut": h,
                "txt_toks": txt_toks,
                "txt_span_start": len(pre),
                "txt_span_len": len(txt_desc),
                "txt_ans_start": len(pre) + len(txt_desc) + len(suf),
                "h_teacher": None,
            }
        )
    return rows


def pack_batch(batch_rows):
    all_toks = []
    cu = [0]
    aud_pos = []
    aud_feats = []
    ro_pos = []
    targets = []
    teacher_hs = []
    has_teacher = all(r["h_teacher"] is not None for r in batch_rows)
    offset = 0
    for r in batch_rows:
        toks = r["toks"]
        all_toks.extend(toks)
        aud_pos.extend(range(offset + r["aud_start"], offset + r["aud_start"] + r["n_aud"]))
        aud_feats.append(r["h_aut"].float())
        for p in range(r["ans_start"] - 1, len(toks) - 1):
            ro_pos.append(offset + p)
            targets.append(toks[p + 1])
        if has_teacher:
            teacher_hs.append(r["h_teacher"].float())
        offset += len(toks)
        cu.append(offset)
    return (
        np.array(all_toks, dtype=np.int32),
        np.array(cu, dtype=np.int32),
        np.array(aud_pos, dtype=np.int32),
        torch.cat(aud_feats, dim=0),
        np.array(ro_pos, dtype=np.int32),
        np.array(targets, dtype=np.int64),
        torch.cat(teacher_hs, dim=0).numpy() if has_teacher else None,
    )


def fit_platonic_procrustes(
    client: StrataVjpClient,
    train_rows: list[dict],
    sites: tuple[int, ...],
    n_samples: int = 512,
    target_tokens: int = 16384,
):
    """Stage 0: Closed-form SVD Procrustes init aligning AuT frames to Qwen4 text residuals at `sites`."""
    t0 = time.time()
    sub_all = train_rows[: min(len(train_rows), n_samples)]
    batches = build_token_batches([(r["txt_toks"], r) for r in sub_all], target_tokens=target_tokens, shuffle=False)
    xs = []
    ys = {q: [] for q in sites}
    for b in batches:
        all_toks = []
        cu = [0]
        span_pos = []
        offset = 0
        for _, r in b:
            t = r["txt_toks"]
            all_toks.extend(t)
            s0 = r["txt_span_start"]
            slen = r["txt_span_len"]
            span_pos.extend(range(offset + s0, offset + s0 + slen))
            # Time-align AuT [n_aud, 2048] -> [slen, 2048] via linear interpolation
            h = r["h_aut"].float().transpose(0, 1).unsqueeze(0)  # [1, 2048, n_aud]
            h_res = F.interpolate(h, size=slen, mode="linear", align_corners=False).squeeze(0).transpose(0, 1)
            xs.append(h_res)
            offset += len(t)
            cu.append(offset)
        pos_np = np.array(span_pos, dtype=np.int32)
        _, _, _, ftaps = client.grad_forward(
            np.array(all_toks, dtype=np.int32),
            np.array(cu, dtype=np.int32),
            np.array([0], dtype=np.int32),
            [],
            forward_taps=[(q, pos_np) for q in sites],
            keep_ckpt=False,
            output_kind="hidden",
        )
        for q, ft in zip(sites, ftaps):
            ys[q].append(torch.from_numpy(ft))

    X = torch.cat(xs, dim=0)
    inits = []
    for q in sites:
        Y = torch.cat(ys[q], dim=0)
        n_te = max(64, len(X) // 10)
        Q, s, mx, my, cos, r2 = fit_procrustes_init(X[:-n_te], Y[:-n_te], X[-n_te:], Y[-n_te:])
        inits.append((Q, s, mx, my))
        print(
            f"[procrustes] Q{q}: pairs={len(X)} s={s:.3f} heldout_cos={cos:.4f} R2={r2:.4f} "
            f"y_norm={Y.norm(dim=-1).mean():.2f}",
            flush=True,
        )
    print(f"[procrustes] closed-form SVD init done in {time.time() - t0:.1f}s", flush=True)
    return inits


def cache_text_teacher_hidden(client: StrataVjpClient, rows: list[dict], target_tokens: int = 32768):
    """Pre-compute frozen Qwen4 text-teacher final hidden states `[n_ans, 2048]` for self-distillation."""
    t0 = time.time()
    batches = build_token_batches([(r["txt_toks"], r) for r in rows], target_tokens=target_tokens, shuffle=False)
    tot_tok = 0
    for b in batches:
        all_toks = []
        cu = [0]
        ro_pos = []
        counts = []
        offset = 0
        for _, r in b:
            t = r["txt_toks"]
            all_toks.extend(t)
            n_ans = len(t) - r["txt_ans_start"]
            for p in range(r["txt_ans_start"] - 1, len(t) - 1):
                ro_pos.append(offset + p)
            counts.append(n_ans)
            offset += len(t)
            cu.append(offset)
        _, h_out, _, _ = client.grad_forward(
            np.array(all_toks, dtype=np.int32),
            np.array(cu, dtype=np.int32),
            np.array(ro_pos, dtype=np.int32),
            [],
            keep_ckpt=False,
            output_kind="hidden",
        )
        cur = 0
        for (_, r), c in zip(b, counts):
            r["h_teacher"] = torch.from_numpy(h_out[cur : cur + c]).half()
            cur += c
        tot_tok += len(all_toks)
    dt = max(1e-3, time.time() - t0)
    print(f"[teacher] cached {len(rows)} text-teacher hidden states ({tot_tok} tok in {dt:.1f}s, {tot_tok/dt:.0f} tok/s)", flush=True)


def forward_bridges(bridges: torch.nn.ModuleList, mix_logits: torch.nn.Parameter | None, h_aut: torch.Tensor):
    bos = []
    prev = None
    for idx, br in enumerate(bridges):
        bo = br(h_aut)
        if idx > 0 and prev is not None:
            if mix_logits is None:
                bo = 0.5 * (bo + prev)
            else:
                alpha = mix_logits[idx - 1].sigmoid()
                bo = alpha * bo + (1.0 - alpha) * prev
        bos.append(bo)
        prev = bo
    return bos


def hidden_self_distill_loss_and_grad(h_np: np.ndarray, h_teacher_np: np.ndarray, dev: str = "cuda:0"):
    """Stage 1: Pure hidden-state self-distillation (1 - cos + 0.25 * smooth_l1). Zero lm_head cost!"""
    h = torch.from_numpy(h_np).to(dev).requires_grad_(True)
    ht = torch.from_numpy(h_teacher_np).to(dev)
    cos = F.cosine_similarity(h, ht, dim=-1).mean()
    l_cos = 1.0 - cos
    l_mse = F.smooth_l1_loss(h, ht)
    loss = l_cos + 0.25 * l_mse
    loss.backward()
    return loss.item(), cos.item(), h.grad.detach().cpu().numpy()


def chunked_hidden_ce_kl_and_grad(
    h_np: np.ndarray,
    targets: np.ndarray,
    lm_head_w: torch.Tensor,
    head_dev: str,
    h_teacher_np: np.ndarray | None = None,
    ce_weight: float = 1.0,
    kl_weight: float = 0.5,
    hidden_weight: float = 0.5,
    temp: float = 2.0,
    chunk: int = 64,
):
    """Stage 2: Zero-autograd analytical chunked GPU `lm_head` CE + Teacher-KL + Hidden-Cos -> exact `dL/dh`."""
    n = len(targets)
    if n == 0:
        return 0.0, 0.0, 0.0, np.zeros_like(h_np)
    top_grad = np.empty_like(h_np)
    tot_ce = 0.0
    tot_kl = 0.0
    tot_hid = 0.0
    inv_n = 1.0 / float(n)
    use_kl = (h_teacher_np is not None) and (kl_weight > 0.0)
    use_hid = (h_teacher_np is not None) and (hidden_weight > 0.0)

    with torch.no_grad():
        for s in range(0, n, chunk):
            e = min(n, s + chunk)
            m = e - s
            h = torch.from_numpy(h_np[s:e]).to(head_dev, dtype=torch.float32)
            y = torch.from_numpy(targets[s:e]).to(head_dev)
            logits = F.linear(h.half(), lm_head_w).float()
            d_logits = torch.zeros_like(logits)

            if ce_weight > 0.0:
                logp = F.log_softmax(logits, dim=-1)
                tot_ce += F.nll_loss(logp, y, reduction="sum").item()
                p = logp.exp()
                p[torch.arange(m, device=head_dev), y] -= 1.0
                d_logits.add_(p, alpha=ce_weight * inv_n)
                del logp, p

            d_h = torch.zeros_like(h)
            if use_kl or use_hid:
                ht = torch.from_numpy(h_teacher_np[s:e]).to(head_dev, dtype=torch.float32)
                if use_kl:
                    t_logits = F.linear(ht.half(), lm_head_w).float()
                    t_probs = F.softmax(t_logits / temp, dim=-1)
                    s_logp = F.log_softmax(logits / temp, dim=-1)
                    # KL(t || s) = sum t * (log t - log s)
                    t_logp = F.log_softmax(t_logits / temp, dim=-1)
                    tot_kl += (t_probs * (t_logp - s_logp)).sum().item() * (temp * temp)
                    s_probs = s_logp.exp()
                    # d(T^2 * KL)/d(logits) = T * (s_probs - t_probs)
                    d_logits.add_(s_probs - t_probs, alpha=kl_weight * temp * inv_n)
                    del t_logits, t_probs, t_logp, s_logp, s_probs
                if use_hid:
                    # d(1 - cos(h, ht))/dh = -(ht/(|h||ht|) - cos * h / |h|^2)
                    h_norm = h.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                    ht_norm = ht.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                    hu = h / h_norm
                    htu = ht / ht_norm
                    cos = (hu * htu).sum(dim=-1, keepdim=True)
                    tot_hid += (1.0 - cos).sum().item()
                    d_h.add_(-(htu - cos * hu) / h_norm, alpha=hidden_weight * inv_n)
                del ht

            # dL/dh += d_logits @ lm_head_w (scale by n before fp16 cast to prevent underflow)
            d_h.add_(F.linear((d_logits * float(n)).half(), lm_head_w.T).float(), alpha=inv_n)
            top_grad[s:e] = d_h.cpu().numpy()
            del h, y, logits, d_logits, d_h

    return tot_ce * inv_n, tot_kl * inv_n, tot_hid * inv_n, top_grad


def evaluate(
    client: StrataVjpClient,
    eval_rows: list[dict],
    bridges,
    mix_logits,
    sites,
    lm_head_w: torch.Tensor,
    target_tokens: int = 16384,
    dev: str = "cuda:0",
    head_dev: str = "cuda:0",
):
    tot_loss = 0.0
    tot_tok = 0
    first_ok = 0
    first_n = 0
    batches = build_token_batches([(r["toks"], r) for r in eval_rows], target_tokens=target_tokens, shuffle=False)
    with torch.no_grad():
        for b in batches:
            sub = [r for _, r in b]
            toks, cu, aud_pos, h_aut, ro_pos, targets, _ = pack_batch(sub)
            bos = forward_bridges(bridges, mix_logits, h_aut.to(dev))
            injs = [(q, aud_pos, bo.detach().cpu().numpy()) for q, bo in zip(sites, bos)]
            _, h_np, _, _ = client.grad_forward(
                toks, cu, ro_pos, injs, l0_zero_pos=aud_pos, keep_ckpt=False, output_kind="hidden"
            )
            preds_list = []
            for s in range(0, len(targets), 256):
                e = min(len(targets), s + 256)
                h = torch.from_numpy(h_np[s:e]).to(head_dev, dtype=torch.float16)
                y = torch.from_numpy(targets[s:e]).to(head_dev)
                logits = F.linear(h, lm_head_w).float()
                tot_loss += F.cross_entropy(logits, y, reduction="sum").item()
                preds_list.append(logits.argmax(dim=-1).cpu())
            preds = torch.cat(preds_list, dim=0)
            tot_tok += len(targets)
            cursor = 0
            for r in sub:
                n_ans = len(r["toks"]) - r["ans_start"]
                if n_ans > 0:
                    first_ok += int(preds[cursor].item() == targets[cursor])
                    first_n += 1
                    cursor += n_ans
    return tot_loss / max(1, tot_tok), first_ok / max(1, first_n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_pt", required=True)
    ap.add_argument("--eval_pt", required=True)
    ap.add_argument("--tokenizer", default="/mnt/ssd2/models/Qwen4-35B-A3B-NVFP4/tokenizer-compat")
    ap.add_argument("--lm_head_st", default=DEFAULT_LM_HEAD_ST)
    ap.add_argument("--strata_exe", default="/home/xfh/strata/Strata-vjp-merged/build-q4lite/strata")
    ap.add_argument("--gpus", default="0,1,2", help="Comma-separated GPU IDs (supports 1/2/3/4+ GPUs)")
    ap.add_argument("--profile", default="32k", choices=["8k", "16k", "32k", "64k"])
    ap.add_argument("--layer_split", default="", help="Override auto-balanced layer split (empty=auto)")
    ap.add_argument("--stage_weights", default="", help="Optional per-GPU relative speed weights, e.g. '1,1,1,0.75'")
    ap.add_argument("--pipe_chunk", type=int, default=0, help="Override STRATA_VJP_PIPE_CHUNK (0=auto)")
    ap.add_argument("--target_tokens", type=int, default=0, help="Dynamic token budget per step (0=auto)")
    ap.add_argument("--batch_size", type=int, default=0, help="Fixed sample batch size (0=use target_tokens)")
    ap.add_argument("--resident_cpu_experts", default="auto", choices=["auto", "on", "off"])
    ap.add_argument("--sites", default="6,8,10,13")
    ap.add_argument("--procrustes_init", action="store_true", help="Stage 0: Closed-form SVD Procrustes init")
    ap.add_argument("--prealign_epochs", type=int, default=0, help="Stage 1: Pure hidden self-distillation epochs")
    ap.add_argument("--epochs", type=int, default=3, help="Stage 2: KL-anchored SFT epochs")
    ap.add_argument("--kl_weight", type=float, default=0.5, help="Stage 2 teacher KL anchor weight")
    ap.add_argument("--hidden_weight", type=float, default=0.5, help="Stage 2 teacher hidden-cosine anchor weight")
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--prealign_lr", type=float, default=3e-3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--resume", default="", help="Optional checkpoint path to resume weights from")
    ap.add_argument("--out", default="/mnt/ssd2/platonic_aut/q4_aut_4way_gate.pt")
    args = ap.parse_args()

    sites = tuple(int(x) for x in args.sites.split(","))
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    stage_w = [float(x) for x in args.stage_weights.split(",") if x.strip()] if args.stage_weights else None
    tune = build_vjp_tune_config(
        gpus=args.gpus,
        n_layers=40,
        min_tap_layer=min(sites),
        profile=args.profile,
        layer_split_override=args.layer_split or None,
        pipe_chunk_override=args.pipe_chunk or None,
        target_tokens_override=args.target_tokens or None,
        resident_cpu_experts=args.resident_cpu_experts,
        stage_speed_weights=stage_w,
    )
    print(tune.summary(), flush=True)

    # Make PyTorch see the same GPUs as Strata; place bridges + lm_head on cuda:1 if >=2 GPUs
    # (GPU 0 holds Stage 0 + PLE + VRAM checkpoints, while GPU 1 has ~3.5 GiB free headroom).
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpus
    n_vis = torch.cuda.device_count() if torch.cuda.is_available() else 0
    dev = "cuda:1" if n_vis >= 2 else ("cuda:0" if n_vis >= 1 else "cpu")
    head_dev = dev
    print(f"[torch] visible_gpus={n_vis} bridges/lm_head on {dev}", flush=True)

    tok = Tokenizer.from_file(str(Path(args.tokenizer) / "tokenizer.json"))
    train_items = torch.load(args.train_pt, map_location="cpu", weights_only=False)
    eval_items = torch.load(args.eval_pt, map_location="cpu", weights_only=False)
    train_rows = prepare_examples(train_items, tok)
    eval_rows = prepare_examples(eval_items, tok)
    print(f"[data] train={len(train_rows)} eval={len(eval_rows)} sites={sites}", flush=True)

    lm_head_w = load_lm_head(args.lm_head_st, head_dev)

    strata_args, env = build_strata_args(tune)
    shm_dir = tempfile.mkdtemp(prefix="q4_aut_vjp_", dir="/dev/shm")
    client = StrataVjpClient(args.strata_exe, strata_args, env, shm_dir)
    try:
        # Stage 0: Initialization (either closed-form Platonic Procrustes or norm-calibrated)
        if args.procrustes_init and not args.resume:
            inits = fit_platonic_procrustes(client, train_rows, sites, n_samples=512, target_tokens=min(16384, tune.target_tokens))
            bridges = torch.nn.ModuleList([
                OrthogonalBridge(2048, 2048, q_init=Q, s_init=s, mx_init=mx, my_init=my, device=dev)
                for (Q, s, mx, my) in inits
            ])
        else:
            aut_sample = torch.cat([r["h_aut"].float() for r in train_rows[:256]], dim=0)
            mx_init = aut_sample.mean(dim=0)
            aut_norm = (aut_sample - mx_init).norm(dim=-1).mean().item()
            cal_toks, cal_cu, cal_aud, _, cal_ro, _, _ = pack_batch(train_rows[:8])
            aud_set = set(cal_aud.tolist())
            txt_pos = np.array([p for p in range(len(cal_toks)) if p not in aud_set][:128], dtype=np.int32)
            _, _, _, ftaps = client.grad_forward(
                cal_toks, cal_cu, cal_ro[:1], [], forward_taps=[(q, txt_pos) for q in sites], keep_ckpt=False, output_kind="hidden"
            )
            s_inits = []
            for q, ft in zip(sites, ftaps):
                h_norm = float(np.linalg.norm(ft, axis=-1).mean())
                s0 = max(1.0, (h_norm / max(aut_norm, 1e-4)) * 0.5)
                s_inits.append(s0)
                print(f"[calib] Q{q}: host_text_norm={h_norm:.2f} -> s_init={s0:.2f}", flush=True)
            bridges = torch.nn.ModuleList([
                OrthogonalBridge(2048, 2048, s_init=s0, mx_init=mx_init, device=dev)
                for s0 in s_inits
            ])

        mix_logits = torch.nn.Parameter(torch.zeros(len(sites) - 1, device=dev)) if len(sites) > 1 else None
        if args.resume:
            ck = torch.load(args.resume, map_location=dev, weights_only=False)
            bridges.load_state_dict(ck["bridges"])
            if mix_logits is not None and ck.get("mix_logits") is not None:
                with torch.no_grad():
                    mix_logits.copy_(ck["mix_logits"].to(dev))
            print(f"[resume] loaded weights from {args.resume}", flush=True)

        # Pre-cache frozen Qwen4 text-teacher hidden states if Stage 1 or KL/hidden anchor is active
        need_teacher = (args.prealign_epochs > 0) or (args.kl_weight > 0.0) or (args.hidden_weight > 0.0)
        if need_teacher:
            cache_text_teacher_hidden(client, train_rows, target_tokens=tune.target_tokens)

        def make_epoch_batches(rows, ep_seed: int):
            if args.batch_size > 0:
                items = list(rows)
                random.Random(ep_seed).shuffle(items)
                return [items[i : i + args.batch_size] for i in range(0, len(items), args.batch_size)]
            packed = build_token_batches(
                [(r["toks"], r) for r in rows],
                target_tokens=tune.target_tokens,
                max_samples=tune.max_batch_samples,
                shuffle=True,
                seed=ep_seed,
            )
            return [[r for _, r in b] for b in packed]

        q_params = [p for n, p in bridges.named_parameters() if n.split(".")[-1] != "log_s"]
        s_params = [p for n, p in bridges.named_parameters() if n.split(".")[-1] == "log_s"]
        if mix_logits is not None:
            s_params.append(mix_logits)
        params = q_params + s_params

        ev_loss0, ev_acc0 = evaluate(client, eval_rows, bridges, mix_logits, sites, lm_head_w, min(16384, tune.target_tokens), dev, head_dev)
        print(f"[eval init] ce={ev_loss0:.4f} first_tok_acc={ev_acc0*100:.2f}%", flush=True)
        best_loss = ev_loss0

        def save_ckpt(tag: str, ev_loss: float, ev_acc: float, ep_num: int):
            out_p = Path(args.out)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "sites": sites,
                    "donor": "Qwen3-Omni-AuT-last",
                    "gate_mode": "original_4way_block_inject",
                    "stage": tag,
                    "bridges": bridges.state_dict(),
                    "mix_logits": None if mix_logits is None else mix_logits.detach().cpu(),
                    "eval_ce": ev_loss,
                    "eval_first_tok_acc": ev_acc,
                    "epoch": ep_num,
                },
                out_p,
            )
            print(f"[saved:{tag}] {out_p} ({out_p.stat().st_size / (1024**2):.1f} MB)", flush=True)

        # ---- Stage 1: Pure Hidden-State Self-Distillation Pre-Alignment (Zero SFT) ----
        if args.prealign_epochs > 0:
            est_steps = len(make_epoch_batches(train_rows, args.seed))
            opt1 = torch.optim.AdamW(
                [{"params": q_params, "lr": args.prealign_lr}, {"params": s_params, "lr": args.prealign_lr * 5.0}],
                weight_decay=0.0,
            )
            sched1 = torch.optim.lr_scheduler.CosineAnnealingLR(
                opt1, T_max=max(1, args.prealign_epochs * est_steps), eta_min=args.prealign_lr * 0.1
            )
            for ep in range(1, args.prealign_epochs + 1):
                batches = make_epoch_batches(train_rows, args.seed + 100 + ep)
                ep_loss, ep_cos, ep_steps = 0.0, 0.0, 0
                t0 = time.time()
                for step, sub in enumerate(batches, 1):
                    t_s0 = time.time()
                    toks, cu, aud_pos, h_aut, ro_pos, _, h_teacher = pack_batch(sub)
                    opt1.zero_grad()
                    bos = forward_bridges(bridges, mix_logits, h_aut.to(dev))
                    injs = [(q, aud_pos, bo.detach().cpu().numpy()) for q, bo in zip(sites, bos)]
                    ckpt_id, h_np, fwd_ms, _ = client.grad_forward(
                        toks, cu, ro_pos, injs, l0_zero_pos=aud_pos, keep_ckpt=True, output_kind="hidden"
                    )
                    loss_val, cos_val, top_grad = hidden_self_distill_loss_and_grad(h_np, h_teacher, dev=head_dev)
                    taps = [(q, aud_pos) for q in sites]
                    grads_np, bwd_ms = client.grad_backward(
                        ckpt_id, len(toks), ro_pos, top_grad, taps, release_ckpt=True, output_kind="hidden"
                    )
                    grad_tensors = [torch.from_numpy(g).to(dev) for g in grads_np]
                    torch.autograd.backward(bos, grad_tensors)
                    torch.nn.utils.clip_grad_norm_(params, 1.0)
                    opt1.step()
                    sched1.step()
                    ep_loss += loss_val
                    ep_cos += cos_val
                    ep_steps += 1
                    step_s = max(1e-3, time.time() - t_s0)
                    if step == 1 or step % 3 == 0 or step == len(batches):
                        eng_tps = len(toks) / max(1e-3, (fwd_ms + bwd_ms) / 1000.0)
                        bwd_tps = len(toks) / max(1e-3, bwd_ms / 1000.0)
                        wall_tps = len(toks) / step_s
                        s_str = " s=" + ",".join(f"{torch.exp(b.log_s).item():.2f}" for b in bridges)
                        print(
                            f"[prealign ep {ep} step {step}/{len(batches)}] loss={ep_loss/ep_steps:.4f} cos={ep_cos/ep_steps:.4f} "
                            f"B={len(sub)} T={len(toks)} fwd={fwd_ms:.0f}ms bwd={bwd_ms:.0f}ms "
                            f"(bwd={bwd_tps:.0f} eng={eng_tps:.0f} wall={wall_tps:.0f} tok/s){s_str} ({time.time()-t0:.0f}s)",
                            flush=True,
                        )
                ev_loss, ev_acc = evaluate(client, eval_rows, bridges, mix_logits, sites, lm_head_w, min(16384, tune.target_tokens), dev, head_dev)
                print(f"[eval prealign ep={ep}] ce={ev_loss:.4f} first_tok_acc={ev_acc*100:.2f}%", flush=True)
                if ev_loss < best_loss:
                    best_loss = ev_loss
                    save_ckpt(f"prealign_ep{ep}", ev_loss, ev_acc, ep)
            del opt1, sched1
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        # ---- Stage 2: KL-Anchored Light SFT ----
        if args.epochs > 0:
            est_steps = len(make_epoch_batches(train_rows, args.seed))
            opt = torch.optim.AdamW(
                [{"params": q_params, "lr": args.lr}, {"params": s_params, "lr": args.lr * 5.0}],
                weight_decay=0.0,
            )
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(
                opt, T_max=max(1, args.epochs * est_steps), eta_min=args.lr * 0.1
            )
            for ep in range(1, args.epochs + 1):
                batches = make_epoch_batches(train_rows, args.seed + 200 + ep)
                ep_ce, ep_kl, ep_steps = 0.0, 0.0, 0
                t0 = time.time()
                for step, sub in enumerate(batches, 1):
                    t_s0 = time.time()
                    toks, cu, aud_pos, h_aut, ro_pos, targets, h_teacher = pack_batch(sub)
                    opt.zero_grad()
                    bos = forward_bridges(bridges, mix_logits, h_aut.to(dev))
                    injs = [(q, aud_pos, bo.detach().cpu().numpy()) for q, bo in zip(sites, bos)]
                    ckpt_id, h_np, fwd_ms, _ = client.grad_forward(
                        toks, cu, ro_pos, injs, l0_zero_pos=aud_pos, keep_ckpt=True, output_kind="hidden"
                    )
                    ce_v, kl_v, hid_v, top_grad = chunked_hidden_ce_kl_and_grad(
                        h_np,
                        targets,
                        lm_head_w,
                        head_dev,
                        h_teacher_np=h_teacher,
                        ce_weight=1.0,
                        kl_weight=args.kl_weight,
                        hidden_weight=args.hidden_weight,
                    )
                    taps = [(q, aud_pos) for q in sites]
                    grads_np, bwd_ms = client.grad_backward(
                        ckpt_id, len(toks), ro_pos, top_grad, taps, release_ckpt=True, output_kind="hidden"
                    )
                    grad_tensors = [torch.from_numpy(g).to(dev) for g in grads_np]
                    torch.autograd.backward(bos, grad_tensors)
                    torch.nn.utils.clip_grad_norm_(params, 1.0)
                    opt.step()
                    sched.step()
                    ep_ce += ce_v
                    ep_kl += kl_v
                    ep_steps += 1
                    step_s = max(1e-3, time.time() - t_s0)
                    if step == 1 or step % 3 == 0 or step == len(batches):
                        mix_str = ""
                        if mix_logits is not None:
                            mix_str = " mix=" + ",".join(f"{x:.3f}" for x in mix_logits.detach().sigmoid().tolist())
                        s_str = " s=" + ",".join(f"{torch.exp(b.log_s).item():.2f}" for b in bridges)
                        eng_tps = len(toks) / max(1e-3, (fwd_ms + bwd_ms) / 1000.0)
                        bwd_tps = len(toks) / max(1e-3, bwd_ms / 1000.0)
                        wall_tps = len(toks) / step_s
                        print(
                            f"[sft ep {ep} step {step}/{len(batches)}] ce={ep_ce/ep_steps:.4f} kl={ep_kl/ep_steps:.4f} "
                            f"B={len(sub)} T={len(toks)} fwd={fwd_ms:.0f}ms bwd={bwd_ms:.0f}ms "
                            f"(bwd={bwd_tps:.0f} eng={eng_tps:.0f} wall={wall_tps:.0f} tok/s){s_str}{mix_str} ({time.time()-t0:.0f}s)",
                            flush=True,
                        )

                ev_loss, ev_acc = evaluate(client, eval_rows, bridges, mix_logits, sites, lm_head_w, min(16384, tune.target_tokens), dev, head_dev)
                print(f"[eval sft ep={ep}] ce={ev_loss:.4f} first_tok_acc={ev_acc*100:.2f}%", flush=True)
                if ev_loss < best_loss or ep == args.epochs:
                    best_loss = min(best_loss, ev_loss)
                    save_ckpt(f"sft_ep{ep}", ev_loss, ev_acc, ep)
    finally:
        client.close()


if __name__ == "__main__":
    main()
