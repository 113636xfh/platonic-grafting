# What we changed in the Qwen Materials

Required by §3 b of the Qwen Research License Agreement ("you shall cause any modified files
to carry prominent notices stating that you changed the files"). Applies to
`o4_native-f16.gguf`, `o4_native-q8_0.gguf` and the adapter checkpoints.

## Starting point

`Qwen/Qwen2.5-Omni-3B`, loaded from its **Q8_0** quantised files together with the processor
configuration. No Alibaba Cloud code is redistributed; what we ship is a tensor package plus
our own trained tensors.

## Deletions

| What | Size removed | Why |
|---|---:|---|
| `token_embd.weight` (`151,936 × 2048`) | `622 MB` (F16) | the text generation path is not used. Only `19` embedding rows are needed to wrap the audio slot; they are stored directly as `o4.template_embd` (`78 KB`) |
| Thinker layers beyond the first four | — | only layers 0–3 participate in the audio feature path we train against |
| Vision and speech-generation stacks, language heads, everything off the audio path | — | the package is an audio encoder, not a chat model |
| Earlier packages also carried duplicate placeholder rows | — | removed during recovery; see `native/o4/recover_1219c.py` |

Package size after this: F16 `1.93 → 1.96 GB`, Q8_0 `1.05 → 1.08 GB` relative to the pre-cleanup builds
(the final numbers are in [`../RUNTIME.md`](../RUNTIME.md) §2).

## Retained, with modifications

| Tensor group | Modification |
|---|---|
| `a.*` — 32-layer audio tower, `480` tensors (`1.27 GB` F16) | kept as the computation graph; **dequantised from Q8_0 to F16** for the F16 package; quantised to Q8_0 for the Q8 package; the conv weights `a.conv1d.*` are always stored **F16** because `ne[0] = 3` breaks the 32-element quantisation block and the previous Q8 file was not a readable GGUF |
| `mm.a.fc.{weight,bias}` — tower→text projection `1280 → 2048` | **29 LoRA updates merged in** at export |
| `blk.0..3.*` — first four Thinker layers, `48` tensors (`0.62 GB` F16) | same: **LoRA merged** (each layer's `q/k/v/o/gate/up/down_proj`), increment computed in FP32 (`r=64`, `α=64`, scale `1.0`), quantised once |
| Tensor-name coverage | an earlier package of ours was missing per-layer biases (`attn_out`, `ffn_up`, `ffn_down` across 32 layers = 96 tensors); the exporter now audits coverage against the tensor names actually present in the source package and fails on a gap |
| Shape convention | `ne` is written reversed relative to byte order (`ne[0]` fastest), matching llama.cpp-style readers; the file header is re-parsed after writing as a self-check |
| ID arrays (`o4.pre_ids`, `o4.suf_ids`, `o4.left_ids`) | stored as GGUF `I32 (26)`; earlier packages wrongly used `23` (`IQ4_XS`), which standard readers reject |

## Additions (our own trained parameters, our copyright)

| Group | Content |
|---|---|
| `mel.filters` | `201 × 128` Slaney-normalised filter bank; the rest of the mel parameters live in package metadata |
| Bridge `o4.*` (`34.4 MB`) | `W_base` (`2048 → 8192`), `b_base`, rank-1 `a`/`b` delta, depthwise `Conv1d` (`dw_w`, `dw_b`, groups `8192`, padding `1`) and its gate — kept in **FP32**, not quantised |
| Boundary soft tokens | `7` rows (`5` left, `2` right) in **FP32**, elementwise identical to the training checkpoint, plus the boundary token ids |
| `o4.template_embd` | `19` rows replacing the whole vocabulary embedding |

## What was not changed

Nothing was pruned, distilled, approximated or re-tuned on the audio computation path beyond
quantisation. Numerical acceptance against an independent PyTorch FP32 reference run
(`native/o4/verify.py`, results in `weights/o4_1219/release/verification.json`):

| Comparison | Whole-clip cosine | Worst single row |
|---|---:|---:|
| F16 package vs PyTorch FP32 | `0.9999826` | `0.99667` |
| Q8_0 package vs PyTorch FP32 | `0.9991561` | `0.90982` |
| F16 CUDA vs CPU | `0.99999999985` | `0.99999998` |

## The bridge checkpoints in Releases `v0.1.0` / `v0.2.0`

Those `.pt` files contain only our own parameters, but they were **initialised by an orthogonal
Procrustes SVD fitted on aligned text spans of the donor and the host** (so they are derived
from donor token embeddings) and trained against cached donor activations. We treat them as
derivative works for notice purposes and ship the same agreement, this notice and this file
with them.
