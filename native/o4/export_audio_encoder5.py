"""export_audio_encoder5.py - build the standalone native package for the Breeze-O4 audio path.

Fixes over v4:
  1. Dim order: GGUF stores ne[0] fastest, so the flat byte stream reshapes to reversed(ne) to get
     the torch/HF layout ([out, in], input fastest), and writing back uses ne = reversed(shape).
     The 12-18 package kept the transposed view, so every matrix in it was wrong for a standard
     reader (and its Q8_0 blocks ran along the wrong axis).
  2. Completeness: the tower LayerNorms (ln1/ln2 weight+bias, 32 layers) and the attention q/v
     biases are all exported; v4 dropped 160 tensors, which makes the tower impossible to run
     outside transformers (the Qwen audio tower has no k bias).
  3. Memory: v4 held every converted tensor in RAM and gguf-py's writer buffered them again, so the
     13 GB process was OOM-killed before writing anything. v5 keeps the sources memory-mapped,
     materializes ONE tensor at a time, and writes the GGUF itself, streaming each tensor's bytes
     straight to disk.
     The sources are genuinely Q8_0 (general.file_type = 3 = Mostly Q8_0); gguf-py hands out raw
     block bytes for those, so every quantized tensor is dequantized through gguf.quants.

Contents of one package (all geometry also lands in the GGUF metadata, so the reader needs no
config.json and no tokenizer):
  mel front end   : mel.filters (F32) + n_fft/hop/n_mel/n_samples keys
  audio tower     : a.* (conv front + position embeddings + 32 layers + ln_post), mm.a.fc (+LoRA)
  4 Thinker layers: blk.0..3.* with q/k/v/o/gate/up/down LoRAs fused (Qwen2.5-Omni's own weights)
  template        : o4.pre_ids / o4.suf_ids, o4.left_ids / o4.right_ids, o4.template_embd
  O4 bridge       : o4.W_base/b_base/a/b/soft/dw_w/dw_b/dw_gate (LoRA of the pilot adapter fused)

  python export_audio_encoder5.py --out /mnt/hdd2/audio_export_1219
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import sys
import time

import numpy as np

DEFAULT_ENCODER = "/mnt/hdd2/Small-audio_encoder/models/qwen2.5-omni-3b-q8"
DEFAULT_ADAPTER = "/home/xfh/o4_agent_pilot/breeze_1217_pilot_32.npz"

F32, F16 = 0, 1
# ggml type codes from the ggml this engine builds against (strata-ggml/ggml.h):
# F32 0, F16 1, Q8_0 8, I32 26 - verified against the enum, not guessed.
QT_F32, QT_F16, QT_I32, QT_Q8_0 = 0, 1, 26, 8
# One tower layer, in the source's own naming.  attn_k has no bias (the audio tower is k_no_bias), but
# attn_out / ffn_up / ffn_down all do - they are nn.Linear/Conv1d biases the deployed encoder applies.
TOWER_SUFFIXES = ("ln1.weight", "ln1.bias", "ln2.weight", "ln2.bias",
                  "attn_q.weight", "attn_q.bias", "attn_k.weight", "attn_v.weight", "attn_v.bias",
                  "attn_out.weight", "attn_out.bias",
                  "ffn_up.weight", "ffn_up.bias", "ffn_down.weight", "ffn_down.bias")

_KV_STR, _KV_U32, _KV_I32, _KV_F32, _KV_BOOL, _KV_ARR = 8, 4, 5, 6, 7, 9


# --------------------------------------------------------------------------- source (lazy)

class Src:
    """Memory-mapped source GGUF; dequantizes tensor by tensor, on demand."""

    def __init__(self, path: Path):
        import gguf
        self.g = gguf
        self.r = gguf.GGUFReader(str(path))
        self.t = {x.name: x for x in self.r.tensors}

    def __contains__(self, name: str) -> bool:
        return name in self.t

    def ne(self, name: str) -> tuple:
        return tuple(int(s) for s in self.t[name].shape)

    def shape(self, name: str) -> tuple:
        return tuple(reversed(self.ne(name)))

    def get(self, name: str) -> np.ndarray:
        t = self.t[name]
        raw = np.array(t.data)
        if raw.dtype == np.uint8:                      # quantized block bytes -> dequantize
            flat = self.g.quants.dequantize(raw, t.tensor_type)
        else:
            flat = raw
        a = np.asarray(flat, dtype=np.float32).reshape(self.shape(name))
        if a.ndim > 1 and sum(1 for d in a.shape if d > 1) == 1:
            a = a.reshape(-1)        # conv bias is stored with a degenerate dim (ne=[1,1280])
        return np.ascontiguousarray(a)

    def close(self):
        del self.r
        self.t = {}


# --------------------------------------------------------------------------- writer

class Writer:
    """Streaming GGUF writer. Tensor shapes are given in torch layout; ne is written reversed."""

    def __init__(self, path: str, alignment: int = 32):
        self.path, self.align = path, alignment
        self.kv: list[tuple[str, int, object]] = []
        self.plan: list[tuple[str, tuple, int]] = []          # (name, torch_shape, ggml_type)
        self.tmp = path + ".data"            # tensor bytes only, appended in plan order
        self.assembled = path + ".assembled"  # header + bytes, then renamed onto path
        self.f = open(self.tmp, "wb")
        self.off = 0

    def add_kv(self, key: str, value) -> None:
        if isinstance(value, bool):
            self.kv.append((key, _KV_BOOL, value))
        elif isinstance(value, str):
            self.kv.append((key, _KV_STR, value))
        elif isinstance(value, float):
            self.kv.append((key, _KV_F32, value))
        elif isinstance(value, int):
            self.kv.append((key, _KV_I32 if value < 0 else _KV_U32, value))
        elif isinstance(value, (list, tuple, np.ndarray)):
            arr = list(value)
            if arr and isinstance(arr[0], str):
                self.kv.append((key, _KV_ARR, (_KV_STR, arr)))
            elif arr and isinstance(arr[0], float):
                self.kv.append((key, _KV_ARR, (_KV_F32, arr)))
            else:
                self.kv.append((key, _KV_ARR, (_KV_U32, [int(x) for x in arr])))
        else:
            raise TypeError(f"{key}: {type(value)}")

    def _s(self, b: bytes) -> bytes:
        return struct.pack("<Q", len(b)) + b

    def size_of(self, shape, ggml_type) -> int:
        n = int(np.prod(shape)) if shape else 1
        if ggml_type == QT_Q8_0:
            assert n % 32 == 0, f"{shape}: Q8_0 needs a multiple of 32 elements"
            return (n // 32) * 34
        return n * {QT_F32: 4, QT_F16: 2, QT_I32: 4}[ggml_type]

    def add(self, name: str, arr: np.ndarray, ggml_type: int) -> None:
        """arr is in torch layout; bytes are written with the last dim fastest (ggml ne[0]).
        Converted and streamed in chunks so a single big table never needs several full copies."""
        shape = tuple(int(x) for x in arr.shape)
        self.plan.append((name, shape, ggml_type))
        n = int(np.prod(shape)) if shape else 1
        written = 0
        if ggml_type == QT_I32:
            buf = np.ascontiguousarray(arr, dtype=np.int32).tobytes()
            self.f.write(buf)
            written = len(buf)
        else:
            flat = np.ascontiguousarray(np.asarray(arr), dtype=np.float32).reshape(-1)
            step = (1 << 22) if ggml_type == QT_Q8_0 else (1 << 23)   # Q8_0 steps stay 32-aligned
            for i in range(0, n, step):
                seg = flat[i:i + step]
                if ggml_type == QT_F16:
                    buf = seg.astype(np.float16).tobytes()
                elif ggml_type == QT_F32:
                    buf = seg.astype(np.float32).tobytes()
                else:
                    buf = q8_quant(seg).tobytes()
                self.f.write(buf)
                written += len(buf)
            del flat
        pad = (-written) % self.align
        self.f.write(b"\0" * pad)
        self.off += written + pad

    def finish(self) -> dict:
        self.f.close()
        # header + kv + tensor infos first; offsets must be known, and they are: the tensors were
        # written in order from a fixed data start, so recompute here.
        infos, off = [], 0
        for name, shape, gt in self.plan:
            infos.append((name, tuple(reversed(shape)), gt, off))
            off += self.size_of(shape, gt)
            off += (-off) % self.align
        head = bytearray()
        head += b"GGUF" + struct.pack("<IQQ", 3, len(infos), len(self.kv))
        for key, vt, val in self.kv:
            head += self._s(key.encode()) + struct.pack("<I", vt)
            if vt == _KV_BOOL:
                head += struct.pack("<B", int(val))
            elif vt == _KV_STR:
                head += self._s(val.encode())
            elif vt == _KV_U32:
                head += struct.pack("<I", val)
            elif vt == _KV_I32:
                head += struct.pack("<i", val)
            elif vt == _KV_F32:
                head += struct.pack("<f", val)
            else:
                vt2, arr = val
                head += struct.pack("<I", vt2) + struct.pack("<Q", len(arr))
                for v in arr:
                    if vt2 == _KV_STR:
                        head += self._s(v.encode())
                    elif vt2 == _KV_F32:
                        head += struct.pack("<f", v)
                    else:
                        head += struct.pack("<I", v)
        for name, ne, gt, o in infos:
            head += self._s(name.encode()) + struct.pack("<I", len(ne))
            for d in ne:
                head += struct.pack("<Q", d)
            head += struct.pack("<I", gt) + struct.pack("<Q", o)
        data_start = (len(head) + self.align - 1) // self.align * self.align
        head += b"\0" * (data_start - len(head))
        with open(self.tmp, "rb") as src, open(self.assembled, "wb") as dst:
            dst.write(head)
            while True:
                chunk = src.read(1 << 22)
                if not chunk:
                    break
                dst.write(chunk)
        os.remove(self.tmp)
        os.replace(self.assembled, self.path)
        # never trust a writer: re-open and check the magic and the exact expected size
        expect = data_start + self.off
        actual = os.path.getsize(self.path)
        assert actual == expect, f"{self.path}: size {actual} != expected {expect}"
        with open(self.path, "rb") as f:
            assert f.read(4) == b"GGUF", f"{self.path}: bad magic"
        return {"tensors": len(infos), "data_start": data_start,
                "bytes": actual}


def q8_quant(w: np.ndarray) -> np.ndarray:
    """Q8_0 blocks along the last (input) dimension: one f16 scale per 32 contiguous elements."""
    x = np.ascontiguousarray(w, dtype=np.float32).reshape(-1, 32)
    scale = (np.abs(x).max(axis=1) / 127.0).astype(np.float16)
    q = np.rint(x / scale.astype(np.float32)[:, None]).astype(np.int8)
    out = np.empty((x.shape[0], 34), dtype=np.uint8)
    out[:, :2] = scale.view(np.uint8).reshape(-1, 2)
    out[:, 2:] = q.view(np.uint8).reshape(-1, 32)
    return out.reshape(-1)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------------- export

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--encoder", default=DEFAULT_ENCODER)
    ap.add_argument("--adapter", default=DEFAULT_ADAPTER)
    ap.add_argument("--skip-q8", action="store_true")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    enc = Path(args.encoder)
    report = {"encoder": str(enc), "adapter": args.adapter,
              "mmproj_sha256": sha256_file(enc / "mmproj-Qwen2.5-Omni-3B-Q8_0.gguf"),
              "lm_sha256": sha256_file(enc / "Qwen2.5-Omni-3B-Q8_0.gguf")}

    bz = dict(np.load(args.adapter))
    r = int(bz["lora_r"][0])
    alpha = float(bz["lora_alpha"][0]) if "lora_alpha" in bz else float(r)
    scale = alpha / float(r)
    merged = [0]

    def fuse(w: np.ndarray, lora_key: str | None) -> np.ndarray:
        w = np.asarray(w, dtype=np.float32)
        if lora_key is not None:
            A = np.asarray(bz[lora_key + "_A"], dtype=np.float32)
            B = np.asarray(bz[lora_key + "_B"], dtype=np.float32)
            delta = (B @ A) * scale
            if delta.shape == w.shape:
                w = w + delta
            else:
                assert delta.T.shape == w.shape, (lora_key, delta.shape, w.shape)
                w = w + delta.T
            merged[0] += 1
        return w

    # ---- metadata from the checkpoint config, the processor and the adapter ----
    cfg = json.loads((enc / "config.json").read_text(encoding="utf-8"))
    ac, tc = cfg["thinker_config"]["audio_config"], cfg["thinker_config"]["text_config"]
    from transformers import Qwen2_5OmniProcessor
    proc = Qwen2_5OmniProcessor.from_pretrained(str(enc))
    fe = proc.feature_extractor
    dummy = np.zeros(1600, dtype=np.float32)
    convo = [{"role": "user", "content": [{"type": "audio", "audio": dummy}]}]
    txt = proc.apply_chat_template(convo, add_generation_prompt=False, tokenize=False)
    oi = proc(text=txt, audio=[dummy], return_tensors="pt", padding=True)
    ids = oi["input_ids"][0]
    aud_id = int(proc.tokenizer.convert_tokens_to_ids("<|AUDIO|>"))
    slots = (ids == aud_id).nonzero().flatten()
    pa, end = int(slots[0]), int(slots[-1])+1
    if end-pa != slots.numel():
        raise ValueError("Expected a single contiguous audio slot")
    pre_ids = np.ascontiguousarray(ids[:pa].numpy().astype(np.int32))
    suf_ids = np.ascontiguousarray(ids[end:].numpy().astype(np.int32))
    report["template"] = {"text": txt, "audio_token_id": aud_id, "n_pre": int(pre_ids.size),
                          "n_suf": int(suf_ids.size)}
    report["mel"] = {"n_fft": int(fe.n_fft), "hop": int(fe.hop_length), "n_mel": int(fe.feature_size),
                     "n_samples": int(fe.n_samples), "nb_max_frames": int(fe.nb_max_frames),
                     "filters_shape": list(np.asarray(fe.mel_filters).shape)}
    mel_filters = np.ascontiguousarray(np.asarray(fe.mel_filters, dtype=np.float32))

    meta = {
        "general.name": "breeze-o4-native",
        "general.architecture": "o4-native-audio",
        "general.alignment": 32,
        "general.file_type": 1,   # refined per variant below
        "breeze.version": 5,
        "breeze.adapter_sha256": sha256_file(Path(args.adapter)),
        "breeze.lora_r": r, "breeze.lora_alpha": alpha,
        "breeze.inject_layer": int(bz["inject_layer"][0]) if "inject_layer" in bz else 2, "breeze.audio_token_id": aud_id,
        "breeze.n_left": int(len(bz["left_ids"])), "breeze.n_right": int(len(bz["right_ids"])),
        "audio.type": "qwen2_5_omni_audio_tower",
        "audio.n_mel_bins": int(ac["num_mel_bins"]), "audio.embedding_length": int(ac["d_model"]),
        "audio.block_count": int(ac["encoder_layers"]),
        "audio.feed_forward_length": int(ac["encoder_ffn_dim"]),
        "audio.attention.head_count": int(ac["encoder_attention_heads"]),
        "audio.n_window": int(ac["n_window"]),
        "audio.max_source_positions": int(ac["max_source_positions"]),
        "audio.layer_norm_epsilon": float(ac.get("layer_norm_eps", 1e-5)),
        "audio.conv_kernel": 3, "audio.pool_kernel": 2, "audio.pool_stride": 2,
        "audio.projection_dim": int(ac["output_dim"]),
        "text.architecture": "qwen2", "text.embedding_length": int(tc["hidden_size"]),
        "text.block_count": 4, "text.attention.head_count": int(tc["num_attention_heads"]),
        "text.attention.head_count_kv": int(tc["num_key_value_heads"]),
        "text.feed_forward_length": int(tc["intermediate_size"]),
        "text.rope_theta": float(tc["rope_theta"]), "text.rms_norm_eps": float(tc["rms_norm_eps"]),
        "text.vocab_size": int(tc["vocab_size"]),
        "mel.n_fft": int(fe.n_fft), "mel.hop_length": int(fe.hop_length),
        "mel.feature_size": int(fe.feature_size), "mel.n_samples": int(fe.n_samples),
        "mel.nb_max_frames": int(fe.nb_max_frames),
        "o4.bridge_width": int(bz["W_base"].shape[1]), "o4.n_soft": int(bz["soft"].shape[0]),
        "o4.dw_kernel": 3, "o4.serving": "SVE3 inject at layer 2",
        "o4.n_template": int(pre_ids.size + suf_ids.size),   # rows of o4.template_embd
    }

    def emit(variant: str, path: Path) -> dict:
        """variant 'F16' or 'Q8_0'; materializes one tensor at a time."""
        merged[0] = 0
        big = QT_Q8_0 if variant == "Q8_0" else QT_F16
        w = Writer(str(path))
        file_type = {"F16": 1, "Q8_0": 8}[variant]   # GGUF file_type: 1 = ALL_F16, 8 = Mostly Q8_0
        for k, v in meta.items():
            w.add_kv(k, file_type if k == "general.file_type" else v)
        mm, lm = Src(enc / "mmproj-Qwen2.5-Omni-3B-Q8_0.gguf"), Src(enc / "Qwen2.5-Omni-3B-Q8_0.gguf")
        t0 = time.time()

        def put(name: str, arr, gt: int):
            w.add(name, arr, gt)

        # ggml block quantization runs along the fastest dimension, so a Q8_0 tensor needs ne[0] % 32 == 0.
        # The kernel-3 conv weights have ne[0] = 3, so they stay F16 in both variants (0.5 M and 4.9 M
        # elements - quantizing them would save nothing and would make the file unreadable).
        def wt(name: str) -> int:
            return QT_F16 if ".conv1d." in name else big

        for name in ("a.position_embd.weight", "a.conv1d.1.weight", "a.conv1d.1.bias",
                     "a.conv1d.2.weight", "a.conv1d.2.bias", "a.post_ln.weight", "a.post_ln.bias"):
            put(name, mm.get(name), wt(name))
        put("mm.a.fc.weight", fuse(mm.get("mm.a.fc.weight"), "lora_audio_proj"), big)
        if "mm.a.fc.bias" in mm:
            put("mm.a.fc.bias", mm.get("mm.a.fc.bias"), big)
        for i in range(int(ac["encoder_layers"])):
            for suf in TOWER_SUFFIXES:
                nm = f"a.blk.{i}.{suf}"
                if nm in mm:
                    put(nm, mm.get(nm), big)
                else:
                    print(f"WARNING missing tower tensor {nm}", flush=True)
        for i in range(4):
            p = f"blk.{i}"
            for suf, lora in (("attn_norm.weight", None), ("ffn_norm.weight", None),
                              ("attn_q.weight", "q_proj"), ("attn_q.bias", None),
                              ("attn_k.weight", "k_proj"), ("attn_k.bias", None),
                              ("attn_v.weight", "v_proj"), ("attn_v.bias", None),
                              ("attn_output.weight", "o_proj"),
                              ("ffn_gate.weight", "gate_proj"), ("ffn_up.weight", "up_proj"),
                              ("ffn_down.weight", "down_proj")):
                nm = f"{p}.{suf}"
                key = f"lora_layer{i}_{lora}" if lora else None
                gt = big if nm.endswith(".weight") else (QT_F32 if variant == "Q8_0" else QT_F16)
                put(nm, fuse(lm.get(nm), key), gt)
        # The O4 audio path only embeds the template around the audio slot, so the package carries those
        # rows (n_pre + n_suf) instead of the full 151936 x 2048 vocabulary table: 622 MB F16 -> 78 KB.
        embd = lm.get("token_embd.weight")
        ids = np.concatenate([pre_ids, suf_ids]).astype(np.int64)
        put("o4.template_embd", np.ascontiguousarray(embd[ids]), QT_F16)
        report.setdefault("template_rows", {"n": int(ids.size), "ids": [int(x) for x in ids]})
        for k in ("W_base", "b_base", "soft", "dw_w", "dw_b", "dw_gate", "a", "b"):
            put("o4." + k, np.ascontiguousarray(bz[k]), QT_F32)
        for k in ("left_ids", "right_ids", "inject_layer"):
            put("o4." + k, np.ascontiguousarray(bz[k]), QT_I32)
        put("o4.pre_ids", pre_ids, QT_I32)
        put("o4.suf_ids", suf_ids, QT_I32)
        put("mel.filters", mel_filters, QT_F32)
        import re as _re
        # Coverage audit against the source files themselves: a hand-written keep-list agreed with a
        # wrong export once, so the source's own tensor names are the contract.
        written = {p2[0] for p2 in w.plan}
        want = {n for n in mm.t if n.startswith("a.") or n in ("mm.a.fc.weight", "mm.a.fc.bias")}
        want |= {n for n in lm.t if _re.match(r"^blk\.[0-3]\.", n)}      # the vocabulary table is not part
        if "token_embd.weight" in written:                                # of the audio path any more
            want.add("token_embd.weight")
        missing = sorted(want - written)
        if missing:
            print(f"[{variant}] COVERAGE MISSING {len(missing)}: {missing[:8]} ...", flush=True)
        mm.close()
        lm.close()
        info = w.finish()
        info.update({"coverage_missing": missing})
        info.update({"variant": variant, "seconds": round(time.time() - t0, 1),
                     "bytes": path.stat().st_size, "sha256": sha256_file(path),
                     "lora_merged": merged[0]})
        print(f"[{variant}] {path.name}: {info['tensors']} tensors, "
              f"{info['bytes'] / 1e6:.0f} MB in {info['seconds']} s", flush=True)
        return info

    report["f16"] = emit("F16", out / "o4_native-f16.gguf")
    if not args.skip_q8:
        report["q8_0"] = emit("Q8_0", out / "o4_native-q8_0.gguf")
    (out / "export_report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k in ("f16", "q8_0", "template", "mel")},
                     indent=1), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

