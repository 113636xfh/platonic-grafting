"""native_o4.py - the O4 audio path with NO torch / transformers / ggml: numpy only, reading the
native GGUF package.

This is the executable specification for the C++ reader: mel front end -> audio tower (conv front,
32 windowed-attention layers, stride-2 pooling, ln_post, projection) -> the template token
embeddings around the audio slot -> 4 Thinker layers (GQA + RoPE) -> O4 bridge (linear + low-rank +
gated depthwise conv) -> SVE3 record. With --compare it checks every stage against the PyTorch
reference dumps written by tower_ref.py.

  python native_o4.py --model o4_native-f16.gguf --wav X.wav --out DIR [--compare REFDIR]
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import struct
import sys
import wave

import numpy as np

try:
    from scipy.special import erf as _erf
except Exception:  # pragma: no cover - fallback keeps the script dependency-free
    def _erf(x):
        x = np.asarray(x, dtype=np.float64)
        t = 1.0 / (1.0 + 0.3275911 * np.abs(x))
        poly = (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t
        return np.sign(x) * (1.0 - poly * np.exp(-x * x))

SVE3_MAGIC = 0x33455653
# ggml.h: F32 0, F16 1, Q8_0 8, I32 26, I64 27, BF16 30
GGML_F32, GGML_F16, GGML_Q8_0, GGML_I32, GGML_I64, GGML_BF16 = 0, 1, 8, 26, 27, 30


# --------------------------------------------------------------------------- GGUF

class Gguf:
    """Minimal GGUF reader. Tensor access returns torch layout: dims = reversed(ne), last dim fastest."""

    def __init__(self, path: str):
        self.path = path
        with open(path, "rb") as f:
            head = f.read(24)
            assert head[:4] == b"GGUF", "not a GGUF file"
            self.version, self.n_tensors, self.n_kv = struct.unpack("<IQQ", head[4:])

            def rstr():
                (n,) = struct.unpack("<Q", f.read(8))
                return f.read(n).decode("utf-8")

            def rv(t):
                if t == 0:
                    return f.read(1)[0]
                if t == 1:
                    return struct.unpack("<b", f.read(1))[0]
                if t == 2:
                    return struct.unpack("<H", f.read(2))[0]
                if t == 3:
                    return struct.unpack("<h", f.read(2))[0]
                if t == 4:
                    return struct.unpack("<I", f.read(4))[0]
                if t == 5:
                    return struct.unpack("<i", f.read(4))[0]
                if t == 6:
                    return struct.unpack("<f", f.read(4))[0]
                if t == 7:
                    return bool(f.read(1)[0])
                if t == 8:
                    return rstr()
                if t == 9:
                    (at,) = struct.unpack("<I", f.read(4))
                    (n,) = struct.unpack("<Q", f.read(8))
                    return [rv(at) for _ in range(n)]
                if t == 10:
                    return struct.unpack("<Q", f.read(8))[0]
                if t == 11:
                    return struct.unpack("<q", f.read(8))[0]
                if t == 12:
                    return struct.unpack("<d", f.read(8))[0]
                raise ValueError(f"kv type {t}")

            self.kv = {}
            for _ in range(self.n_kv):
                k = rstr()
                self.kv[k] = rv(struct.unpack("<I", f.read(4))[0])
            self.infos = []
            for _ in range(self.n_tensors):
                name = rstr()
                (nd,) = struct.unpack("<I", f.read(4))
                ne = [struct.unpack("<Q", f.read(8))[0] for _ in range(nd)]
                dtype, off = struct.unpack("<IQ", f.read(12))
                self.infos.append({"name": name, "ne": ne, "dtype": dtype, "off": off})
            self.alignment = int(self.kv.get("general.alignment", 32))
            self.data_start = (f.tell() + self.alignment - 1) // self.alignment * self.alignment
        self.by_name = {t["name"]: t for t in self.infos}
        self.raw = np.memmap(path, dtype=np.uint8, mode="r")

    def get(self, name: str) -> np.ndarray:
        info = self.by_name.get(name)
        if info is None:
            raise KeyError(name)
        ne, dt, off = info["ne"], info["dtype"], info["off"]
        p = self.data_start + off
        n = int(np.prod(ne)) if ne else 1
        shape = tuple(reversed(ne))
        if dt == GGML_F32:
            a = self.raw[p:p + 4 * n].view("<f4")
        elif dt == GGML_F16:
            a = self.raw[p:p + 2 * n].view("<f2").astype(np.float32)
        elif dt == GGML_BF16:
            a = (self.raw[p:p + 2 * n].view("<u2").astype(np.uint32) << 16).view(np.float32)
        elif dt == GGML_I32 or dt == 23:          # 26 in current ggml.h; 23 was written by the
            a = self.raw[p:p + 4 * n].view("<i4")   # first v5 export - accepted, not produced
        elif dt == GGML_I64:
            a = self.raw[p:p + 8 * n].view("<i8")
        elif dt == GGML_Q8_0:
            nb = n // 32
            blk = self.raw[p:p + nb * 34].reshape(nb, 34)
            d = blk[:, :2].copy().view("<f2")[:, 0].astype(np.float32)
            q = blk[:, 2:].view(np.int8).astype(np.float32)
            a = (q * d[:, None]).reshape(-1).astype(np.float32)
        else:
            raise ValueError(f"{name}: unsupported GGML type {dt}")
        assert a.size == n, (name, a.size, n)
        a = a.reshape(shape)
        if a.ndim > 1 and sum(1 for s in shape if s > 1) == 1:
            a = a.reshape(-1)                             # collapse degenerate dims, e.g. conv bias ne=[1,1280]
        return np.ascontiguousarray(a)

    def kvf(self, key, default=None):
        v = self.kv.get(key, default)
        return float(v) if v is not None else default

    def kvi(self, key, default=None):
        v = self.kv.get(key, default)
        return int(v) if v is not None else default


# --------------------------------------------------------------------------- math

def layer_norm(x, w, b, eps):
    mu = x.mean(axis=-1, keepdims=True)
    var = ((x - mu) ** 2).mean(axis=-1, keepdims=True)
    return (x - mu) / np.sqrt(var + eps) * w + b


def rms_norm(x, w, eps):
    return x / np.sqrt((x * x).mean(axis=-1, keepdims=True) + eps) * w


def gelu(x):
    return 0.5 * x * (1.0 + _erf(x / math.sqrt(2.0)))


def softmax(x, axis=-1):
    m = x.max(axis=axis, keepdims=True)
    e = np.exp(x - m)
    return e / e.sum(axis=axis, keepdims=True)


def conv1d_k3(x, weight, bias, stride, out_len):
    """x [batch, Cin, Lin] -> [batch, Cout, out_len]; kernel 3, zero padding, torch weight [Cout,Cin,3]."""
    b, C, Lin = x.shape
    xp = np.concatenate([np.zeros((b, C, 1), np.float32), x, np.zeros((b, C, 1), np.float32)], axis=2)
    # output o uses samples o*stride + k - 1 (zero padded), i.e. xp[o*stride + k]: stride the taps
    cols = np.stack([xp[:, :, k::stride][:, :, :out_len] for k in range(3)], axis=3)  # [b,C,out_len,3]
    im = np.ascontiguousarray(cols.transpose(0, 2, 1, 3).reshape(b, out_len, C * 3))
    return np.ascontiguousarray(im @ weight.reshape(weight.shape[0], -1).T + bias)


def sinusoidal_pe(length, channels, max_timescale=10000.0):
    """transformers' SinusoidsPositionEmbedding table; the tower buffer is not in the checkpoint, so
    the exported a.position_embd.weight must match this exactly - checked as a free geometry test."""
    inc = np.log(max_timescale) / (channels // 2 - 1)
    inv = np.exp(-inc * np.arange(channels // 2, dtype=np.float64))
    st = np.arange(length, dtype=np.float64)[:, None] * inv[None, :]
    return np.concatenate([np.sin(st), np.cos(st)], axis=1).astype(np.float32)


# --------------------------------------------------------------------------- mel

def mel_features(pcm, filters, n_fft, hop, n_samples):
    """transformers' WhisperFeatureExtractor path, reproduced exactly.

    Pad the waveform to `n_samples` (30 s) with zeros, centre pad by n_fft//2 with the REFLECT mode,
    window each 400-sample frame with a PERIODIC Hann window, rfft into n_fft bins, power spectrum,
    mel projection with a 1e-10 floor, log10, drop the last frame, clamp to (global max - 8), map by
    (x + 4) / 4. Returns ([n_mel, frames], feature_lens).
    """
    feature_lens = int((pcm.size + hop - 1) // hop)
    wav = np.zeros(max(n_samples, pcm.size), dtype=np.float64)
    wav[: pcm.size] = pcm
    pad = n_fft // 2
    wav = np.pad(wav, (pad, pad), mode="reflect")
    window = np.hanning(n_fft + 1)[:-1]
    num_frames = int(1 + np.floor((wav.size - n_fft) / hop))
    spec = np.empty((num_frames, n_fft // 2 + 1), dtype=np.complex64)
    buf = np.zeros(n_fft, dtype=np.float64)
    t = 0
    for i in range(num_frames):
        buf[:n_fft] = wav[t:t + n_fft]
        buf[:n_fft] *= window
        spec[i] = np.fft.rfft(buf)
        t += hop
    spec = np.abs(spec, dtype=np.float64) ** 2
    mel = np.maximum(1e-10, filters.T @ spec.T)
    mel = np.log10(mel).astype(np.float32)[:, :-1]
    mel = np.maximum(mel, mel.max() - 8.0)
    return ((mel + 4.0) / 4.0, feature_lens)


# --------------------------------------------------------------------------- model

class O4Native:
    def __init__(self, model_path):
        self.g = Gguf(model_path)
        g = self.g
        self.n_mel = g.kvi("mel.feature_size", 128)
        self.n_fft = g.kvi("mel.n_fft", 400)
        self.hop = g.kvi("mel.hop_length", 160)
        self.mel_n_samples = g.kvi("mel.n_samples", 16000 * 300)
        self.filters = g.get("mel.filters")                     # [n_freq, n_mel]
        self.d_model = g.kvi("audio.embedding_length", 1280)
        self.n_layers = g.kvi("audio.block_count", 32)
        self.n_heads = g.kvi("audio.attention.head_count", 20)
        self.n_window = g.kvi("audio.n_window", 100)
        self.ln_eps = g.kvf("audio.layer_norm_epsilon", 1e-5)
        self.h = g.kvi("text.embedding_length", 2048)
        self.n_q = g.kvi("text.attention.head_count", 16)
        self.n_kv = g.kvi("text.attention.head_count_kv", 2)
        self.n_txt = g.kvi("text.block_count", 4)
        self.rope_theta = g.kvf("text.rope_theta", 1e6)
        self.rms_eps = g.kvf("text.rms_norm_eps", 1e-6)
        self.inject_layer = g.kvi("breeze.inject_layer", 2)
        self.w = {t["name"]: g.get(t["name"]) for t in g.infos if t["name"] != "mel.filters"}
        self.pre_ids = self.w["o4.pre_ids"].astype(np.int64)
        self.suf_ids = self.w["o4.suf_ids"].astype(np.int64)

    # ---- mel -> tower ----
    def tower(self, mel, feature_lens, stages, log):
        win2 = 2 * self.n_window
        nchunks = int(np.ceil(feature_lens / win2))
        chunk_lengths = [win2] * nchunks
        chunk_lengths[-1] = feature_lens % win2 or win2
        L = max(chunk_lengths)
        padded = np.zeros((nchunks, self.n_mel, L), dtype=np.float32)
        pos = 0
        for c, cl in enumerate(chunk_lengths):
            padded[c, :, :cl] = mel[:, pos:pos + cl]
            pos += cl
        after = [(cl - 1) // 2 + 1 for cl in chunk_lengths]
        L2 = (L - 1) // 2 + 1
        cu = [0]
        for a in after:
            cu.append(cu[-1] + a)
        log["chunk_lengths"] = chunk_lengths
        log["after_conv"] = after
        log["cu_seqlens"] = cu
        log["audio_tokens"] = (sum(after) - 2) // 2 + 1

        # conv front: conv1d_k3 works in [batch, channels, length] and returns [batch, length, channels]
        # (channel last, which is what the matmul wants); stages store the reference layout.
        # gelu(conv1(x)) * padded_mask -> gelu(conv2(.)) -> + sinusoidal position table
        h1 = conv1d_k3(padded, self.w["a.conv1d.1.weight"], self.w["a.conv1d.1.bias"], 1, L)
        stages["conv1"] = h1.transpose(0, 2, 1)                       # [nchunks, d_model, L]
        mask = (np.arange(L)[None, :] < np.array(chunk_lengths)[:, None]).astype(np.float32)
        h1 = gelu(h1) * mask[:, :, None]
        h2 = conv1d_k3(np.ascontiguousarray(h1.transpose(0, 2, 1)),
                       self.w["a.conv1d.2.weight"], self.w["a.conv1d.2.bias"], 2, L2)
        stages["conv2"] = h2.transpose(0, 2, 1)                       # [nchunks, d_model, L2]
        h2 = gelu(h2) + self.w["a.position_embd.weight"][:L2][None, :, :]
        hs = np.concatenate([h2[c, :after[c]] for c in range(nchunks)], axis=0)   # [total_valid, d_model]
        stages["tower_in"] = hs

        hd = self.d_model // self.n_heads
        for i in range(self.n_layers):
            p = f"a.blk.{i}"
            y = layer_norm(hs, self.w[f"{p}.ln1.weight"], self.w[f"{p}.ln1.bias"], self.ln_eps)
            q = y @ self.w[f"{p}.attn_q.weight"].T + self.w[f"{p}.attn_q.bias"]
            k = y @ self.w[f"{p}.attn_k.weight"].T
            v = y @ self.w[f"{p}.attn_v.weight"].T + self.w[f"{p}.attn_v.bias"]
            attn = np.empty_like(hs)
            for c, a in enumerate(after):
                lo, hi = cu[c], cu[c + 1]
                qc = q[lo:hi].reshape(a, self.n_heads, hd).transpose(1, 0, 2)
                kc = k[lo:hi].reshape(a, self.n_heads, hd).transpose(1, 0, 2)
                vc = v[lo:hi].reshape(a, self.n_heads, hd).transpose(1, 0, 2)
                oc = softmax(qc @ kc.transpose(0, 2, 1) / math.sqrt(hd), axis=-1) @ vc
                attn[lo:hi] = oc.transpose(1, 0, 2).reshape(a, -1)
            hs = hs + attn @ self.w[f"{p}.attn_out.weight"].T + self.w[f"{p}.attn_out.bias"]
            y = layer_norm(hs, self.w[f"{p}.ln2.weight"], self.w[f"{p}.ln2.bias"], self.ln_eps)
            y = gelu(y @ self.w[f"{p}.ffn_up.weight"].T + self.w[f"{p}.ffn_up.bias"])
            hs = hs + y @ self.w[f"{p}.ffn_down.weight"].T + self.w[f"{p}.ffn_down.bias"]
            stages[f"aut_layer{i:02d}"] = hs
            if (i + 1) % 8 == 0:
                print(f"  [tower] {i + 1}/{self.n_layers} layers", flush=True)

        n_pool = (sum(after) - 2) // 2 + 1
        idx = np.arange(n_pool) * 2
        hp = (hs[idx] + hs[idx + 1]) / 2.0
        hp = layer_norm(hp, self.w["a.post_ln.weight"], self.w["a.post_ln.bias"], self.ln_eps)
        stages["ln_post"] = hp
        feats = hp @ self.w["mm.a.fc.weight"].T + self.w["mm.a.fc.bias"]
        stages["tower_features"] = feats
        return feats

    # ---- tower features -> the four Thinker layers ----
    def text_layers(self, feats, position_ids, stages):
        # The slim package carries only the template rows (o4.template_embd = pre rows then suf rows);
        # the older package carried the whole vocabulary table.
        if "o4.template_embd" in self.w:
            rows = self.w["o4.template_embd"]
            pre, suf = rows[:len(self.pre_ids)], rows[len(self.pre_ids):]
        else:
            embd = self.w["token_embd.weight"]
            pre, suf = embd[self.pre_ids], embd[self.suf_ids]
        x = np.concatenate([pre, feats, suf], axis=0)
        L, P, T = x.shape[0], pre.shape[0], feats.shape[0]
        # One-dimensional sequence positions, matching what the engine does when it injects an SVE3
        # record. A reference run through the Omni Thinker hands out 3 x L (mRoPE t/h/w); for an audio-only
        # prompt all three rows are the same 0..L-1, so row 0 is used - and a mismatch is reported rather
        # than silently folded away, because the SVE3 record assumes 1-D RoPE.
        pos = np.arange(L) if position_ids is None else np.asarray(position_ids)
        if pos.size == 3 * L and L != 0:                 # 3 x L, flattened or not
            rows = pos.reshape(3, L)
            if not (np.array_equal(rows[0], rows[1]) and np.array_equal(rows[1], rows[2])):
                print(f"[o4-native] WARNING reference position ids are 3xL and the t/h/w rows differ; "
                      f"the SVE3 path assumes one-dimensional positions", file=sys.stderr)
            pos = rows[0]
        elif pos.size == 2 * L and L != 0:               # a second guard for other mRoPE layouts
            rows = pos.reshape(-1, L)
            print(f"[o4-native] WARNING reference position ids have {rows.shape[0]} rows; using row 0",
                  file=sys.stderr)
            pos = rows[0]
        pos = pos.reshape(-1)
        if pos.size != L:
            raise ValueError(f"position ids: {pos.size} entries for a sequence of {L}")
        if not np.array_equal(pos.astype(np.int64), np.arange(L)):
            print(f"[o4-native] NOTE reference positions are not 0..L-1 (max {int(pos.max())}, "
                  f"first 8 {pos[:8].tolist()})", file=sys.stderr)
        hd = self.h // self.n_q
        inv = 1.0 / (self.rope_theta ** (np.arange(0, hd, 2, dtype=np.float64) / hd))
        ang = pos[:, None].astype(np.float64) * inv[None, :]
        cos = np.cos(ang).repeat(2, axis=1).astype(np.float32)[None]
        sin = np.sin(ang).repeat(2, axis=1).astype(np.float32)[None]
        causal = np.triu(np.full((L, L), -np.inf, dtype=np.float32), 1)
        groups = self.n_q // self.n_kv

        def rot_half(t):
            a, b = t[..., : hd // 2], t[..., hd // 2:]
            return np.concatenate([-b, a], axis=-1)

        h = x
        for i in range(self.n_txt):
            p = f"blk.{i}"
            y = rms_norm(h, self.w[f"{p}.attn_norm.weight"], self.rms_eps)
            q = (y @ self.w[f"{p}.attn_q.weight"].T + self.w[f"{p}.attn_q.bias"]).reshape(L, self.n_q, hd).transpose(1, 0, 2)
            k = (y @ self.w[f"{p}.attn_k.weight"].T + self.w[f"{p}.attn_k.bias"]).reshape(L, self.n_kv, hd).transpose(1, 0, 2)
            v = (y @ self.w[f"{p}.attn_v.weight"].T + self.w[f"{p}.attn_v.bias"]).reshape(L, self.n_kv, hd).transpose(1, 0, 2)
            q = q * cos + rot_half(q) * sin
            k = k * cos + rot_half(k) * sin
            k = np.repeat(k, groups, axis=0)
            v = np.repeat(v, groups, axis=0)
            sc = q @ k.transpose(0, 2, 1) / math.sqrt(hd) + causal[None]
            attn = (softmax(sc, axis=-1) @ v).transpose(1, 0, 2).reshape(L, -1)
            h = h + attn @ self.w[f"{p}.attn_output.weight"].T
            y = rms_norm(h, self.w[f"{p}.ffn_norm.weight"], self.rms_eps)
            gate = y @ self.w[f"{p}.ffn_gate.weight"].T
            up = y @ self.w[f"{p}.ffn_up.weight"].T
            h = h + (gate / (1.0 + np.exp(-gate)) * up) @ self.w[f"{p}.ffn_down.weight"].T
            stages[f"txt_layer{i}"] = h
        stages["text_features"] = h[P:P + T]
        return h[P:P + T]

    # ---- bridge + SVE3 ----
    def bridge(self, x, stages):
        z = x @ self.w["o4.W_base"] + self.w["o4.b_base"]
        a, b = self.w["o4.a"], self.w["o4.b"]
        if a.size and np.any(a) and np.any(b):
            z = z + (x @ a) @ b
        dw = self.w["o4.dw_w"]                                # [8192, 1, 3]
        T = z.shape[0]
        acc = np.zeros_like(z)
        for kk in range(3):
            off = kk - 1
            lo, hi = max(0, -off), min(T, T - off)
            acc[lo:hi] += z[lo + off:hi + off] * dw[:, 0, kk][None, :]
        z = z + (acc + self.w["o4.dw_b"][None, :]) * np.tanh(self.w["o4.dw_gate"])[None, :]
        n_left = int(len(self.w["o4.left_ids"]))
        soft = self.w["o4.soft"]
        rows = np.concatenate([soft[:n_left], z, soft[n_left:]], axis=0).astype(np.float32)
        stages["bridge_z"] = z
        stages["sve3_rows"] = rows
        return rows

    def write_sve3(self, path, rows):
        n_tok, width = rows.shape
        with open(path, "wb") as f:
            f.write(struct.pack("<5i", SVE3_MAGIC, n_tok, self.inject_layer, 1 | 2, width))
            f.write(np.ascontiguousarray(rows, dtype="<f4").tobytes(order="C"))

    def run(self, wav_path, out_dir, compare, position_ids):
        stages, log = {}, {}
        with wave.open(wav_path, "rb") as wf:
            rate, sw, ch = wf.getframerate(), wf.getsampwidth(), wf.getnchannels()
            frames = wf.readframes(wf.getnframes())
        assert rate == 16000, f"expected 16 kHz, got {rate}"
        assert sw == 2, f"expected 16-bit pcm, got {sw} bytes/sample"
        pcm = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
        if ch > 1:
            pcm = pcm.reshape(-1, ch).mean(axis=1)
        print(f"[native] {wav_path}: {pcm.size} samples ({pcm.size / 16000:.2f} s)", flush=True)
        mel, flen = mel_features(pcm, self.filters, self.n_fft, self.hop, self.mel_n_samples)
        print(f"[native] mel {mel.shape}, feature_lens={flen}", flush=True)
        stages["mel"] = mel
        feats = self.tower(mel, flen, stages, log)
        print(f"[native] tower features {feats.shape} (audio tokens)", flush=True)
        txt = self.text_layers(feats, position_ids, stages)
        rows = self.bridge(txt, stages)
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        self.write_sve3(str(out / "native.sve3"), rows)
        for name, arr in stages.items():
            np.save(out / f"native_{name}.npy", np.asarray(arr, dtype=np.float32))
        summary = {"wav": str(wav_path), "mel_shape": list(mel.shape), "feature_lens": flen,
                   "geometry": log, "tower_features": list(feats.shape), "sve3_rows": list(rows.shape),
                   "position_embd_check": {
                       "max_abs_vs_sinusoids": float(np.abs(self.w["a.position_embd.weight"] -
                                                            sinusoidal_pe(self.w["a.position_embd.weight"].shape[0],
                                                                          self.d_model)).max())},
                   "stats": {"mel": stat(mel), "tower_features": stat(feats),
                             "text_features": stat(txt), "sve3_rows": stat(rows)}}
        if compare:
            summary["compare"] = compare_stages(Path(compare), stages)
            print("[compare] stage            max_abs        rel          cosine", flush=True)
            for k, v in summary["compare"].items():
                if "cosine" in v:
                    print(f"  {k:18s} {v['max_abs']:.3e}  {v['rel']:.3e}  {v['cosine']:.6f}"
                          + (f"  ({v['note']})" if v.get("note") else ""), flush=True)
                else:
                    print(f"  {k:18s} {v}", flush=True)
        (out / "native_report.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
        print(json.dumps({k: summary[k] for k in ("geometry", "sve3_rows", "position_embd_check")},
                         indent=1), flush=True)
        print(json.dumps(summary["stats"], indent=1), flush=True)
        return summary


def stat(a):
    a = np.asarray(a, dtype=np.float64)
    return {"mean": float(a.mean()), "std": float(a.std()), "min": float(a.min()), "max": float(a.max()),
            "finite": bool(np.isfinite(a).all())}


def compare_stages(ref_dir: Path, stages: dict) -> dict:
    pairs = {"mel": "mel_input_features.npy", "conv1": "ref_conv1.npy", "conv2": "ref_conv2.npy",
             "ln_post": "ref_ln_post.npy", "tower_features": "ref_tower_features.npy",
             "text_features": "ref_txt_features.npy", "sve3_rows": "ref_sve3_rows.npy"}
    for i in range(32):
        pairs[f"aut_layer{i:02d}"] = f"ref_aut_layer{i:02d}.npy"
    for i in range(4):
        pairs[f"txt_layer{i}"] = f"ref_txt_layer{i}.npy"
    res = {}
    for name, fn in pairs.items():
        ref_p = ref_dir / fn
        if name not in stages or not ref_p.is_file():
            continue
        ref = np.load(ref_p)
        mine = np.asarray(stages[name], dtype=np.float32)
        note = None
        while ref.ndim > mine.ndim and ref.shape[0] == 1:
            ref = ref[0]                                     # drop batch dims the reference keeps
        if mine.shape != ref.shape and mine.ndim == ref.ndim:
            cand = np.swapaxes(ref, -1, -2)
            if cand.shape == mine.shape:
                ref, note = cand, "compared with the last two axes swapped"
        if mine.shape != ref.shape:
            res[name] = {"shape_native": list(mine.shape), "shape_ref": list(ref.shape),
                         "note": "shape mismatch (pre- vs post-activation stage)"}
            continue
        d = np.abs(mine - ref)
        num = float(mine.ravel() @ ref.ravel() / (np.linalg.norm(mine.ravel()) * np.linalg.norm(ref.ravel()) + 1e-30))
        res[name] = {"max_abs": float(d.max()),
                     "rel": float(d.max() / max(float(np.abs(ref).max()), 1e-12)),
                     "cosine": num, **( {"note": note} if note else {})}
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="o4_native-f16.gguf or o4_native-q8_0.gguf")
    ap.add_argument("--wav", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--compare", default=None, help="directory with tower_ref.py dumps")
    ap.add_argument("--ref-position-ids", default=None, help="ref_text_position_ids.npy, optional")
    args = ap.parse_args()
    pos = np.load(args.ref_position_ids) if args.ref_position_ids else None
    O4Native(args.model).run(args.wav, Path(args.out), Path(args.compare) if args.compare else None, pos)
    return 0


if __name__ == "__main__":
    sys.exit(main())

