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

# Giving Qwen4-35B-A3B a speech input

**Platonic Grafting O4 · Experimental pre-preview · Built with Qwen · Non-commercial research and evaluation only**

Can a text model answer a spoken question or fill in a tool call without first turning the recording into text? We built O4 to try that with **Qwen4-35B-A3B**, keeping every weight in the language model frozen.

For example, a caller asks about a support ticket. The same recording can drive a ticket lookup, a note for a colleague, or a reply containing just the ticket number. The text instruction tells the host which task to perform. The audio supplies the details.

[Source code](https://github.com/113636xfh/platonic-grafting) · [Integration guide](https://github.com/113636xfh/platonic-grafting/blob/main/native/o4/integration/SVE3_CONTRACT.md) · [Experiment notes](https://github.com/113636xfh/platonic-grafting/blob/main/results/q4_o4_agent/RELEASE_EVAL.md) · [Report an issue](https://github.com/113636xfh/platonic-grafting/issues/new)

## How the graft works

We borrowed the audio tower and the first **four** Thinker layers from Qwen2.5-Omni-3B. A learned bridge translates their output into the internal representation that Qwen4 uses at layer 2. We trained the bridge, learned boundary tokens and adapted the donor with LoRA. The host keeps its own tokenizer, chat template and text generation.

```text
Recording → O4 speech encoder → learned bridge → audio embeddings
                                                      ↓
Instructions and tools → frozen Qwen4-35B-A3B → layer 2 → answer or proposed call
```

**What you get.** Each GGUF contains the complete audio encoder and bridge. With the [native encoder](https://github.com/113636xfh/platonic-grafting/tree/v0.3.0/native/o4) you can turn a WAV file into an SVE3 embedding file on a CPU or GPU. No separate adapter or PyTorch installation is needed.

**What you need for answers.** Supply Qwen4-35B-A3B and a host engine that accepts SVE3. Opening this file in a standard GGUF chat application will not produce a transcript or a reply. We publish the integration code and a reference patch. Our full serving engine and the 35B host weights are excluded.

## How well does the released model work?

We ran **the F16 package on this page** with Qwen4-35B-A3B UD-Q4_K_XL. We also ran the original **Qwen2.5-Omni-3B** audio tower and all 36 Thinker layers in Q8_0, using its own text output head. Both systems received the same 700 recordings and user prompts. We matched each recording by SHA-256 and used the same answer parser.

| Benchmark subset | O4 F16 + Qwen4 | Native Omni-3B | Qwen4 without audio |
|---|---:|---:|---:|
| **MMAU test-mini** | **185/300 (61.7%)** | **196/300 (65.3%)** | 144/300 (48%) |
| ↳ Speech | 60/100 | 58/100 | 38/100 |
| ↳ Environmental sound | 60/100 | 70/100 | 45/100 |
| ↳ Music | 65/100 | 68/100 | 61/100 |
| **MMSU** | **126/200 (63%)** | **115/200 (57.5%)** | 91/200 (45.5%) |
| ↳ Perception | 44/100 | 41/100 | 40/100 |
| ↳ Reasoning | 82/100 | 74/100 | 51/100 |
| **VoiceBench OpenBookQA** · off, 16 tokens | **106/200 (53%)** | **157/200 (78.5%)** | Question is spoken |
| ↳ OpenBookQA · off, 256 tokens | 106/200 (53%) | — | — |
| ↳ OpenBookQA · low reasoning, 256 tokens | **158/200 (79%)** | — | — |

**Reasoning changed the result on spoken questions.** With the same 256-token limit, enabling `low` reasoning improved OpenBookQA by **26 percentage points**. Of the same 200 questions, 62 changed from wrong to right and 10 from right to wrong. The original 53% run returned a single valid letter every time. No answer hit its 16-token limit.

We alternated the order of `off` and `low` at temperature zero. 200/200 low-mode responses used reasoning tokens (mean 53.6). All 400 replies were single letters with no truncation. Median request time rose from 0.79 s to 3.51 s with up to four concurrent requests. The native Omni comparison used a 16-token limit. We did not run Omni under the larger budget, so compare the two systems using the 16-token rows only.

With 16 tokens, O4 + Qwen4 answered 11 more MMSU questions and 11 fewer MMAU questions correctly than native Omni. On OpenBookQA, where both the question and choices are spoken, native Omni answered 51 more correctly. These are local subset results. The systems differ in size, quantization, chat template and runtime. Downstream accuracy for O4 Q8_0 remains untested.

### Transcription and tool calls with O4 F16

The next tests cover the grafted system only. We did not run native tool calling. In our transcription probe, native Omni frequently added commentary, which makes a word error comparison misleading.

| Speech task | F16 result | Scoring |
|---|---:|---|
| SpeechFC · BFCL Single (English) | **42/50** | 50/50 matched the function name |
| SpeechFC · SmartInteract (Chinese) | **38/50** | 49/50 matched the function name |
| L2-ARCTIC · accented English | **7.85% word error rate** | 72 word edits over 917 reference words. 56/96 transcripts matched after normalization. |

**80/100 SpeechFC requests passed strict scoring.** We require one call with the correct function and all arguments. We scored what the model proposed without executing any tools.

### A closer look at spoken commands

On our **Breeze** test, the F16 system passed **149 of 152 tasks**. We reused 38 synthetic recordings across four instructions per recording. It passed 38/38 action requests, 36/38 note-only requests, 37/38 digit extractions and 38/38 lookups. In a separate set of 40 older, open-ended audio tasks, it passed only **11/40**. The narrow Breeze score tells us little about performance on an unfamiliar workflow.

## What we’re still working on

This is an experimental model. Training is still incomplete, and we’re continuing to improve the bridge and the data we train it on. Two problems stand out.

1. **Speech can weaken instruction following and agent reliability.** A frozen host can still behave differently when audio enters its hidden states. On four internal adversarial requests, all four proposed actions failed our safety checks. Re-test your own instructions with speech and enforce permissions outside the model.
2. **Recognition errors can change important details.** On the same recording, the model used ticket number `127` correctly in a ticket request but returned `2127` when asked to extract the digits. It handled 21 of 24 spoken corrections correctly. Confirm numbers, names and corrections before acting.

The Breeze recordings have one speaker each. Room echoes, phone calls and overlapping speakers need more testing. Some earlier project datasets overlapped training material. We have not established that every item here is unseen. [Evaluation details and caveats](https://github.com/113636xfh/platonic-grafting/blob/main/results/q4_o4_agent/RELEASE_EVAL.md)

**Found another problem?** [Open a GitHub issue](https://github.com/113636xfh/platonic-grafting/issues/new) with the package, prompt, expected behavior and actual output. A short, non-sensitive example helps us reproduce it.

## Which file should I download?

| File | Size | When to use it |
|---|---:|---|
| [o4_native-f16.gguf](https://huggingface.co/lilillk233/qwen4-35b-a3b-audio-encoder-prepreview/resolve/main/o4_native-f16.gguf) | 1.96 GB | **Recommended.** This is the package used for the results above. |
| [o4_native-q8_0.gguf](https://huggingface.co/lilillk233/qwen4-35b-a3b-audio-encoder-prepreview/resolve/main/o4_native-q8_0.gguf) | 1.08 GB | Smaller download. The least similar embedding row scored 0.910 cosine similarity to the FP32 reference, versus 0.997 for F16. |

Both exports come from the same Q8_0 donor with the LoRA updates merged. F16 stores dequantized, fused weights. The CUDA backend expands matrices to FP32, so budget about 4 GB of GPU memory plus activations for either package, separately from the host.

## Try one recording on CPU

On Linux, install Git, CMake 3.18+, a C++17 compiler and OpenMP. Put a 16 kHz PCM16 WAV named `clip.wav` in the working directory. Supported duration is 30 ms to 300 seconds. The encoder averages channels.

```bash
hf download lilillk233/qwen4-35b-a3b-audio-encoder-prepreview \
  o4_native-f16.gguf SHA256SUMS --local-dir .
grep ' o4_native-f16.gguf$' SHA256SUMS | sha256sum -c -

git clone --depth 1 --branch v0.3.0 https://github.com/113636xfh/platonic-grafting.git
cmake -S platonic-grafting/native/o4 -B build/o4 -DCMAKE_BUILD_TYPE=Release
cmake --build build/o4 --config Release
./build/o4/strata-audio --model o4_native-f16.gguf --backend cpu --threads 6 \
  --wav clip.wav --out clip.sve3 --json
```

Look for `width=8192` and `inject_layer=2` in the JSON. The file has one row per audio token plus five learned rows at the start and two at the end. The host replaces all four 2,048-dimensional residual streams at the audio positions. Insert the boundary rows only once.

On a V100, encoding a 6.62-second clip took a median of **95 ms** after warm-up. The same clip took 3.85 seconds on an eight-thread AVX2 CPU. Host generation takes additional time. See [CUDA and resident mode](https://github.com/113636xfh/platonic-grafting/blob/main/RUNTIME.md) and the [host porting guide](https://github.com/113636xfh/platonic-grafting/blob/main/native/o4/integration/engine_accept_code.md). The reference patch has been checked for applicability only.

## Training and verification

The agent training manifest contained 6,665 examples, about 50% Chinese and 43% English. We then trained on paired voices and exported step 32. The package contains 552 tensors, including 18 fixed template rows and the learned bridge. The adapter hash in the metadata records provenance. All required adapter parameters are already included.

[SHA256SUMS](https://huggingface.co/lilillk233/qwen4-35b-a3b-audio-encoder-prepreview/blob/main/SHA256SUMS) covers both GGUF files. [verification.json](https://huggingface.co/lilillk233/qwen4-35b-a3b-audio-encoder-prepreview/blob/main/verification.json) records numerical comparisons against PyTorch FP32 and CPU/CUDA parity checks.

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
