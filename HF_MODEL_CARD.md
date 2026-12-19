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
pretty_name: Platonic Grafting O4 — native audio encoder weights for a frozen Qwen4-35B-A3B host
---

# Platonic Grafting `O4` — audio weights for the native runtime

**These files turn a text-only LLM into one that understands speech, without touching the LLM.**
They hold a frozen donor's audio stack plus a small trained seam. The encoder built from them
emits an embedding record (`SVE3`) that a host engine writes into one intermediate layer of its
own residual stream. The host's weights, vocabulary and chat template are unchanged — **0 host
parameters are modified.**

This is a **research artifact, not a product**: experimental, tied to one host model family,
licensed **non-commercial**. Read [Limitations](#limitations--read-before-use) before building
anything on it.

Code, encoder source and the engine-side accepting code:
<https://github.com/113636xfh/platonic-grafting> (MIT) ·
status and full leaderboard: [`STATUS.md`](https://github.com/113636xfh/platonic-grafting/blob/main/STATUS.md) ·
run record: [`AUDIO_AGENT_20261219.md`](https://github.com/113636xfh/platonic-grafting/blob/main/results/q4_o4_agent/AUDIO_AGENT_20261219.md)

---

## Files in this repository

| File | Bytes | SHA-256 | What it is |
|---|---:|:--|---|
| `o4_native-f16.gguf` | `1,964,855,488` | `6d24a6f7156ef03e3177dab75df52f2cbb5ae62e34a51b2befda93ecf9747e1b` | **Recommended.** `552` tensors: mel front end, 32-layer `Qwen2.5-Omni-3B` audio tower, tower→text projection, first 4 Thinker layers, 19 template rows, and our trained bridge + 7 boundary soft tokens (FP32). The `r=64` LoRA (29 pairs) is already merged |
| `o4_native-q8_0.gguf` | `1,081,304,256` | `cc5957ec85191c62aec7c0dd8b3934dfcc0fec8bf95940de71ec793ca517d560` | Same graph, Q8_0. Smaller on disk and in RAM, but **worst single-row cosine vs the FP32 reference drops to `0.910`**; prefer F16 when you can afford it |
| `pilot_32.npz` | `95,898,306` | `ace57feba4997178288ab72af87ecb5241d8b214cc19cfc113c22cfc6b788c53` | The adapter the F16 package was exported from (`step 32` of the paired multi-voice update). Only needed to re-export at another adapter step |
| `SHA256SUMS` | `171` | — | checksums of the two packages |
| `verification.json` | `2,048` | — | numerical acceptance against an independent PyTorch FP32 run, so a user can prove their copy behaves |

**Deliberately not here:** the host LLM (you supply your own, under its own terms); the
synthesized training audio (derived from ESD / FSD50K / L2-ARCTIC / SpeechFC — regenerate it with
the published scripts); the host engine (neither source nor binaries).

## Requirements

| Requirement | Detail |
|---|---|
| **Host model** | a `Qwen4-35B-A3B`-class host with four-stream hyper-connections: `hc = 4`, `n_embd = 2048`, so the record width is `hc × n_embd = 8192`. The seam was fitted for **this** geometry at **layer 2**. Another host means refitting — there is no portable map yet |
| **Host engine** | must accept an `SVE3` record: replace the whole `hc × n_embd` residual bundle at layer 2 for a contiguous run of placeholder positions. **Stock engines do not do this.** Reader, validator, resident-process driver, accepting code, an `112`-line patch that applies to upstream Strata `209be8e612f9`, and an eight-step port checklist: [`native/o4/integration/`](https://github.com/113636xfh/platonic-grafting/tree/main/native/o4/integration) |
| **No training framework** | the encoder is one C++/CUDA program: no PyTorch, no `transformers`, no tokenizer, no ggml |
| **Hardware** | CUDA 12 (built for `sm_70` / V100; other architectures need a rebuild), or x86 with AVX2/FMA/F16C. Encoder RSS `2.1 GiB`; the CUDA build caches unrolled FP32 matrices, budget ≈ `4 GB` VRAM plus activations |

## Quickstart

```bash
git clone https://github.com/113636xfh/platonic-grafting
cd platonic-grafting/native/o4
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DO4_CUDA=ON -DO4_AVX2=ON -DCMAKE_CUDA_ARCHITECTURES=70
cmake --build build

# one shot: WAV (16 kHz mono PCM16, 30 ms-300 s) -> SVE3 record
./build/strata-audio --model /path/to/o4_native-f16.gguf --backend gpu --device 0 \
  --wav clip.wav --out clip.sve3 --json

# resident process, one weight load for many clips
./build/strata-audio --model /path/to/o4_native-f16.gguf --backend gpu --device 0 --serve
```

A record is `5 int32 header fields + n_rows × 8192 float32`, where
`n_rows = audio_tokens + 7`: the **first 5 and last 2 rows are trained boundary soft tokens**
shipped inside the package. Validate a record before handing it to an engine
(`native/o4/integration/sve3.py`, or run `test_accept.py`).

## Measured behavior

Single runs at temperature 0; the suites are small and partly synthetic, so `n` is part of the number.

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

## Limitations — read before use

1. **Voice turns perturb the host's own instruction following.** The seam overwrites layer-2 state
   the host was never trained on. Measured: the same instruction scores `19/20` as text, `13/20`
   as audio; on turns with no tools declared `4/16` invent a tool call (answer sometimes empty);
   refusal is `97/100` on one suite and **`0/4`** on another. **Never connect the output to an
   executor** without your own policy layer, and re-run your text regression suite with audio present.
2. **Recognition accuracy is not yet trustable as an input path.** Numbers are the fragile class:
   `127` answered as `2127`, a transcript reading `620 → 621` while the issued command still
   carried `620`, `1500 → 15000`, case distinctions lost. Strict tool arguments: `41/50` (EN),
   `38/50` (ZH).
3. **Generalization is bounded by what we tested:** `38` synthesized recordings, one speaker per
   clip, near-field mixing over FSD50K beds at 10–22 dB. No real microphone or telephone audio, no
   reverberation, no overlapping speakers, no accent sweep. On older open-ended audio tasks the
   same system passes only `7/40 → 11/40`.
4. **Single runs, small suites, partly overlapping data.** Our own review found `62/6,665` training
   rows sitting on evaluation paths and `130/200` live-test fixtures byte-identical to the training
   manifest, so some rows are upper bounds ([`STATUS.md`](https://github.com/113636xfh/platonic-grafting/blob/main/STATUS.md) §3).

## Provenance

| Item | Value |
|---|---|
| Donor | `Qwen/Qwen2.5-Omni-3B`, slice **`O4`** = audio tower + Thinker layers 0–3 (`-39.6%` vs a 12-layer donor) |
| Trainable seam | `0.51M` (18 boundary soft tokens + Rank-32 delta + depthwise Conv1d) or `30.4M` (adds `LoRA r=64` over the donor's 29 linear layers + full bridge `W_base`) |
| Host | frozen `Qwen4-35B-A3B` (`512` experts, `~3B` active, four-stream hyper-connections, NF4). **0 host parameters changed** |
| Write locus | replace the full `hc × n_embd` bundle at host layer **2** |
| Training data | balanced agent manifest, `6,665` rows (`49.5%` ZH, `43.0%` EN, `7.5%` across 17 other languages, ~75% real human recordings) + a paired multi-voice corpus (`504` admitted tasks from `360` synthesized clips) |
| Training cost | `56-71 min` per adapter round; the shipped adapter is `step 32` of the paired update (`21` items gained, `1` lost, McNemar `p ≈ 1.1e-5`) |
| Export | LoRA merged into donor weights in FP32, quantised once; vocabulary and generation path removed; bridge and soft tokens kept FP32 |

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
