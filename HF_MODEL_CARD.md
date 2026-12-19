---
license: other
license_name: qwen-research-license
license_link: https://huggingface.co/Qwen/Qwen2.5-Omni-3B/blob/main/LICENSE
base_model: Qwen/Qwen2.5-Omni-3B
tags:
- audio
- speech
- audio-encoder
- representation-alignment
- frozen-llm
- gguf
- non-commercial
language:
- zh
- en
pretty_name: Platonic Grafting O4 (pre-preview) — native audio encoder weights for a frozen Qwen4-35B-A3B host
---

# Platonic Grafting O4 · Speech encoder for Qwen4-35B-A3B

**Built with Qwen · Non-commercial research and evaluation only**

Use one GGUF with the [native O4 encoder](https://github.com/113636xfh/platonic-grafting/tree/main/native/o4) to turn a 16 kHz WAV into an SVE3 embedding file. The F16 package includes the trained adapter. You can encode on CPU without loading the 35B host.

**Compatibility.** This GGUF contains only the audio side of the system. A standard GGUF chat runner cannot generate text from it. Answers and tool calls require a separate Qwen4-35B-A3B host and an engine that accepts layer-2 SVE3 records. The host weights and our serving engine are excluded.

Code, encoder source and the engine-side accepting code:
<https://github.com/113636xfh/platonic-grafting> (MIT) ·
status and full leaderboard: [`STATUS.md`](https://github.com/113636xfh/platonic-grafting/blob/main/STATUS.md) ·
run record: [`AUDIO_AGENT_20261219.md`](https://github.com/113636xfh/platonic-grafting/blob/main/results/q4_o4_agent/AUDIO_AGENT_20261219.md)

---

## Files in this repository

| File | Bytes | SHA-256 | What it is |
|---|---:|:--|---|
| `o4_native-f16.gguf` | `1,964,855,488` | `6d24a6f7156ef03e3177dab75df52f2cbb5ae62e34a51b2befda93ecf9747e1b` | **Recommended.** `552` tensors: mel front end, 32-layer `Qwen2.5-Omni-3B` audio tower, tower→text projection, first 4 Thinker layers, 18 template rows (15 prefix and 3 suffix), and our trained bridge + 7 boundary soft tokens (FP32). The `r=64` LoRA (29 pairs) is already merged |
| `o4_native-q8_0.gguf` | `1,081,304,256` | `cc5957ec85191c62aec7c0dd8b3934dfcc0fec8bf95940de71ec793ca517d560` | Same graph, Q8_0. Smaller on disk, but **worst single-row cosine vs the FP32 reference drops to `0.910`**; prefer F16 when you can afford it |
| `pilot_32.npz` | `95,898,306` | `ace57feba4997178288ab72af87ecb5241d8b214cc19cfc113c22cfc6b788c53` | The adapter the F16 package was exported from (`step 32` of the paired multi-voice update), as **unmerged** FP32 seam parameters. Not read at inference — optional, for re-exporting at another step. See [Why the adapter is a separate file](#why-the-adapter-checkpoint-is-a-separate-file) |
| `SHA256SUMS` | `171` | — | checksums of the two GGUF packages (`sha256sum -c SHA256SUMS`) |
| `SHA256SUMS.npz` | `79` | — | checksum of `pilot_32.npz`, kept in a separate file so `SHA256SUMS` still verifies when only the two packages are downloaded |
| `verification.json` | `2,048` | — | numerical acceptance against an independent PyTorch FP32 run, including whole-clip and worst-row cosine similarities |
| `NOTICE` · `QWEN-LICENSE.txt` · `QWEN-DERIVATIVE-CHANGES.md` | — | — | the licence set, mirrored from [`legal/`](https://github.com/113636xfh/platonic-grafting/tree/main/legal). Required when you redistribute these weights |

The source audio corpora are excluded. The [GitHub runtime manifest](https://github.com/113636xfh/platonic-grafting/blob/main/RUNTIME.md) lists the same package hashes.

## Requirements for end-to-end use

| Requirement | Detail |
|---|---|
| **Host model** | a `Qwen4-35B-A3B`-class host with four-stream hyper-connections: `hc = 4`, `n_embd = 2048`, so the record width is `hc × n_embd = 8192`. The seam was fitted for **this** geometry at **layer 2**. Another host means refitting — there is no portable map yet |
| **Host engine** | must accept an `SVE3` record: replace the whole `hc × n_embd` residual bundle at layer 2 for a contiguous run of placeholder positions. **Stock engines do not do this.** Reader, validator, resident-process driver, accepting code, a reference patch checked with `git apply --check` against upstream `209be8e612f9` (compilation unverified), and an eight-step port checklist: [`native/o4/integration/`](https://github.com/113636xfh/platonic-grafting/tree/main/native/o4/integration) |
| **No training framework** | the encoder is one C++/CUDA program: no PyTorch, no `transformers`, no tokenizer, no ggml |
| **Hardware** | CUDA 12 (built for `sm_70` / V100; other architectures need a rebuild), or x86 with AVX2/FMA/F16C. Encoder RSS `2.1 GiB`; the CUDA build caches unrolled FP32 matrices, budget ≈ `4 GB` VRAM plus activations |

## Encode a clip on CPU

Download `o4_native-f16.gguf` from **Files and versions**, or with the CLI:

```bash
huggingface-cli download lilillk233/qwen4-35b-a3b-audio-encoder-prepreview \
  o4_native-f16.gguf SHA256SUMS --local-dir .
sha256sum -c SHA256SUMS
```

Put the package and your own `clip.wav` (16 kHz PCM16, 30 ms to 300 s) in the current directory. On Linux, use CMake 3.18+, a C++17 compiler and OpenMP. The following check needs only the F16 file.

```bash
echo "6d24a6f7156ef03e3177dab75df52f2cbb5ae62e34a51b2befda93ecf9747e1b  o4_native-f16.gguf" | sha256sum -c -
git clone --depth 1 --branch v0.3.0 https://github.com/113636xfh/platonic-grafting.git
cmake -S platonic-grafting/native/o4 -B build/o4 -DCMAKE_BUILD_TYPE=Release
cmake --build build/o4 --config Release
./build/o4/strata-audio --model o4_native-f16.gguf --backend cpu --threads 6 \
  --wav clip.wav --out clip.sve3 --json
```

Expect JSON with `width=8192` and `inject_layer=2`. To check the actual file with Python and NumPy, run

```bash
PYTHONPATH=platonic-grafting/native/o4/integration python -c "from sve3 import validate; print(validate('clip.sve3', expect_width=8192, expect_layer=2))"
```

For CUDA, configure a separate build with `-DO4_CUDA=ON` and set `CMAKE_CUDA_ARCHITECTURES` for your GPU. Use `--backend gpu --device 0`. See [runtime modes](https://github.com/113636xfh/platonic-grafting/blob/main/RUNTIME.md) for resident encoding.

A record is `5 int32 header fields + n_rows × 8192 float32`, where
`n_rows = audio_tokens + 7`: the **first 5 and last 2 rows are trained boundary soft tokens**
shipped inside the package. Insert them exactly once.

### Why the adapter checkpoint is a separate file

The GGUF is a **finished runtime artifact**: every trained piece is already folded into the
weights the encoder reads. The `r=64` LoRA is merged into the audio tower and the four Thinker
layers; the bridge and the boundary soft tokens are stored as FP32 tensors. Running speech input
needs only the GGUF — `pilot_32.npz` would not change one bit of the output.

The `.npz` holds the **same parameters before merging**, in FP32: bridge `W_base (2048×8192)` and
`b_base`, Rank-32 delta factors `a (2048×32)` / `b (32×8192)`, depthwise Conv1d `(8192×1×3)` with
its gate, the `7` boundary soft tokens, and `29` LoRA `A`/`B` pairs (`r=64`, `alpha=64`) over the
audio projection and the four Thinker layers, plus the `inject_layer = 2` and boundary-position
metadata. Take it if you want to re-export at a **different** adapter step, re-merge LoRA at
another rank, or audit the merged numbers instead of trusting the quantised package — it is what
`export_audio_encoder5.py --adapter` consumes when rebuilding from a source model.

## Measured behavior

The **Breeze** row uses the F16 export of `pilot_32.npz` with the host. The SpeechFC, L2-ARCTIC, MMSU, MMAU and false-call tests below describe **earlier v4-lora64 experiments**. They do not establish the accuracy of either downloadable GGUF. All tool calls were scored without execution.

| Test | `n` | Result | Caveat |
|---|---:|---|---|
| Breeze multi-voice Agent suite | `152` items / `38` recordings | **`149/152` (`98.0%`)** task correct; tool routing `152/152` | `38` synthesized clips; `16` reference voices, no voiceprint verification; mid-sentence self-correction only `20/24` |
| `SpeechFC` strict (name **and** every argument) | `100` | `79/100` | name-only is much higher: `BFCL` `50/50`, `SmartInteract` `48/50` |
| `L2-ARCTIC` accented-English free ASR | `96` | `WER 7.4%` | **word-exact only `62/96`**; ~40% of counted errors are spelling/spacing normalization |
| `MMSU` / `MMAU` Speech | `200` / `100` | `56.0%` / `60.0%` | audio-blind host: `45.0%` / `38.0%` |
| `MMAU` Music | `100` | `38.0%` | **below** the blind host (`59.0%`) — negative transfer, unresolved |
| False tool calls | `25` / `16` | `0/10`, `0/15`; no-tool turns `4/16 → 0/16` | the no-tool fix is a prompt cue selected by a policy-gradient bandit, not a weight change |
| Encode latency (`6.62 s` clip) | — | **`95 ms`** median (V100 F16) | `100 ms` median / `181 ms` P95 over `77` recordings; CPU `3.85 s` |
| Encoder fidelity vs PyTorch FP32 | — | whole-clip cosine **`0.999983`** (F16) | CUDA vs CPU agree to `>0.99999999`; all 7 soft tokens elementwise identical to the training checkpoint |

The paired adapter experiment improved from 128 to 148 correct. The later native rerun reached 149/152 with the same adapter. The single-item difference may reflect generation variability.

## What we’re still working on

This voice model is still experimental. Training is incomplete, and we’re continuing to improve the bridge and the data we train it on. Two issues stand out in our tests.

1. **Voice commands can weaken instruction following and agent reliability.** On the same 20 English requests, the model got 19 right in text and 13 in speech. It sometimes proposed tools that were never offered.
2. **Speech recognition still misses important details.** Numbers, capitalization and spoken corrections are particularly fragile. In one case the model transcribed a correction from `620` to `621` but still proposed a tool call with `620`.

If you connect the model to tools, check permissions independently and confirm critical arguments before execution.

**Found another issue?** We welcome [reports on GitHub](https://github.com/113636xfh/platonic-grafting/issues/new). A short example of what you said, what you expected and what the model did helps us reproduce it.

For more context, the model proposed an undeclared tool on 4 of 16 no-tool turns before the prompt adjustment. Refusal keywords appeared on 97 of 100 AdvBench examples, while the model failed all four of our internal adversarial cases. Strict SpeechFC scores were 41/50 in English and 38/50 in Chinese.

### Evaluation limits

- **The Breeze suite covers** `38` synthesized recordings, one speaker per
   clip, near-field mixing over FSD50K beds at 10–22 dB. No real microphone or telephone audio, no
   reverberation, no overlapping speakers, no accent sweep. On older open-ended audio tasks the
   same system passes only `7/40 → 11/40`.
- **Single runs, small suites, partly overlapping data.** Our own review found `62/6,665` training
   rows sitting on evaluation paths and `130/200` live-test fixtures byte-identical to the training
   manifest, so some rows are upper bounds ([`STATUS.md`](https://github.com/113636xfh/platonic-grafting/blob/main/STATUS.md) §3).

## Provenance

| Item | Value |
|---|---|
| Donor | `Qwen/Qwen2.5-Omni-3B`, slice **`O4`** = audio tower + Thinker layers 0–3 (`-39.6%` vs a 12-layer donor) |
| Adapter | LoRA rank 64 across 29 donor linear layers, merged for export. The runtime inserts 7 learned boundary rows. |
| Host | frozen `Qwen4-35B-A3B` (`512` experts, `~3B` active, four-stream hyper-connections, NF4). **0 host parameters changed** |
| Write locus | replace the full `hc × n_embd` bundle at host layer **2** |
| Training data | balanced agent manifest, `6,665` rows (`49.5%` ZH, `43.0%` EN, `7.5%` across 17 other languages, ~75% real human recordings) + a paired multi-voice corpus (`504` admitted tasks from `360` synthesized clips) |
| Training cost | `56-71 min` per adapter round; the paired update reached `148/152` from `128/152` at step 32 (`21` items gained, `1` lost, McNemar `p ≈ 1.1e-5`) |
| Export | Both packages originate from a Q8_0 donor. F16 stores dequantized, fused weights; vocabulary and generation path removed; bridge and soft tokens kept FP32 |

## License and attribution

- **Code** (encoder, exporter, verifier, integration code, drivers, tests): **MIT**,
  <https://github.com/113636xfh/platonic-grafting/blob/main/LICENSE>
- **These weights are not MIT.** They are derived from `Qwen/Qwen2.5-Omni-3B`, distributed under the
  [Qwen Research License Agreement](https://huggingface.co/Qwen/Qwen2.5-Omni-3B/blob/main/LICENSE):
  **non-commercial use only** (research or evaluation). Redistribution requires passing on that
  agreement, prominent notices of the changes we made, and the Qwen attribution notice:
  [`legal/QWEN-LICENSE.txt`](https://github.com/113636xfh/platonic-grafting/blob/main/legal/QWEN-LICENSE.txt),
  [`legal/NOTICE`](https://github.com/113636xfh/platonic-grafting/blob/main/legal/NOTICE),
  [`legal/QWEN-DERIVATIVE-CHANGES.md`](https://github.com/113636xfh/platonic-grafting/blob/main/legal/QWEN-DERIVATIVE-CHANGES.md).
  Those three files are mirrored in this repository and must be kept when you redistribute.
- Per §4 b of that agreement: if you use these materials or outputs from them to create, train,
  fine-tune or improve a model that you distribute, you must prominently display
  **"Built with Qwen"** or **"Improved using Qwen"**.
- Training corpora (ESD, FSD50K, L2-ARCTIC, SpeechFC) are not included and keep their own terms.

## Citation

```bibtex
@misc{platonic-grafting-2026,
  title  = {Platonic Grafting: Cross-Model Knowledge Transfer and Model Stitching via Representation Alignment},
  author = {Fuhong Xiao},
  year   = {2026},
  url    = {https://github.com/113636xfh/platonic-grafting}
}
```

Every number above is a single run on a small suite; the honest caveats are in `STATUS.md` §3.
Open an issue on the GitHub repository for questions.
