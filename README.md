# Platonic Grafting

**What if we could take a capability one model has already learned and graft it onto another?**

Our goal is to make capabilities reusable across model architectures. Imagine choosing a language model for its reasoning, then giving it hearing from an audio model or sight from a vision model. Could we do that by training only the connection between them, while keeping both models frozen?

We started with hearing. We train a bridge to translate the internal representations of an audio model into a form a text model can use. So far, we’ve tested this approach on 2B and 27B dense models and a 35B mixture-of-experts model.

[中文说明](STATUS.zh.md) · [Results and limits](STATUS.md) · [Technical report](docs/TECHNICAL_REPORT.md) · [Releases](https://github.com/113636xfh/platonic-grafting/releases)

## This release · Giving a text model hearing

We connected the audio tower and first four Thinker layers of Qwen2.5-Omni-3B to Qwen4-35B-A3B. In our experiments, the text model answered spoken questions and proposed tool calls directly from audio, without an intermediate transcript. We updated **zero host parameters**.

[v0.3.0](https://github.com/113636xfh/platonic-grafting/releases/tag/v0.3.0) includes the C++/CUDA encoder source and the code that shows how a host can accept its output. The encoder runs independently on CPU or GPU. Generating answers requires a compatible host engine.

### What we measured

We ran the [released F16 package](https://huggingface.co/lilillk233/qwen4-35b-a3b-audio-encoder-prepreview) with Qwen4-35B-A3B on five public benchmark subsets. For MMAU and MMSU, we repeated the same questions without audio.

| Task | Result | Context |
|---|---|---|
| MMAU test-mini | **185/300 (61.7%)** | 144/300 without audio |
| MMSU | **126/200 (63%)** | 91/200 without audio |
| VoiceBench OpenBookQA · off | **106/200 (53%)** | 16-token limit. With 256 tokens and reasoning off, 106/200 (53%). |
| VoiceBench OpenBookQA · low | **158/200 (79%)** | Same recordings, 256 tokens. Enabling reasoning gained 26 percentage points at this budget. |
| SpeechFC | **80/100** strict calls | English 42/50, Chinese 38/50. We scored calls without executing them. |
| L2-ARCTIC | **7.85%** word error rate | 56/96 normalized transcripts matched exactly |
| Breeze voice agent · internal | **149/152** | 38 synthetic clips reused across four tasks. Spoken corrections succeeded in 21/24 cases. |
| Encoder only · F16 on V100 | **95 ms** median for a 6.62 s clip | Across 77 recordings the median was 100 ms and P95 was 181 ms. |

See the [same-input comparison with the full Qwen2.5-Omni-3B donor](results/q4_o4_agent/RELEASE_EVAL.md), [voice-agent run record](results/q4_o4_agent/AUDIO_AGENT_20261219.md) and [data audit](STATUS.md). Samples are small and training overlap has not been ruled out.

### What we’re still working on

This voice model is still experimental. Training is incomplete, and we’re continuing to improve the bridge and the data we train it on. Two issues stand out in our tests.

1. **Voice commands can weaken instruction following and agent reliability.** The F16 system failed all four of our internal adversarial cases.
2. **Speech recognition still misses important details.** Numbers, capitalization and spoken corrections are particularly fragile. The same recording yielded ticket `127` in an action request and `2127` in a digit extraction task.

If you connect the model to tools, check permissions independently and confirm critical arguments before execution.

**Found another issue?** We welcome [reports on GitHub](https://github.com/113636xfh/platonic-grafting/issues/new). A short example of what you said, what you expected and what the model did helps us reproduce it.

## What you can run

| Goal | Start here | What you need |
|---|---|---|
| Check the audio record format | [Seven local tests](#check-the-record-format) | Python and NumPy |
| Encode a WAV file | [Native O4 encoder](#encode-a-wav-file) | C++ build and one O4 GGUF. [Download F16 or Q8_0](https://huggingface.co/lilillk233/qwen4-35b-a3b-audio-encoder-prepreview/tree/main) |
| Generate answers or tool calls | [Host integration guide](native/o4/integration/engine_accept_code.md) | Your own Qwen4-35B-A3B weights and a compatible engine |
| Reproduce earlier experiments | [Bridge checkpoints and commands](weights/README.md) | Dense bridges in [v0.1.0](https://github.com/113636xfh/platonic-grafting/releases/tag/v0.1.0) or sparse MoE bridges in [v0.2.0](https://github.com/113636xfh/platonic-grafting/releases/tag/v0.2.0) |

The earlier bridge checkpoints cannot substitute for the O4 GGUF. See the [weight manifest](RUNTIME.md) and [Hugging Face model card](HF_MODEL_CARD.md).

## How speech reaches the model

```text
16 kHz WAV → audio tower → 4 Thinker layers → bridge → SVE3 audio rows
                                                            ↓
Text prompt → Qwen4's own text layers ──────────────→ layer 2 → answer or tool call
```

The encoder writes one 8,192-value row per audio position, including five learned rows at the start and two at the end. The host replaces all four residual streams at those positions. Text stays on the host's usual path, but later layers attend to the audio, so the same instruction can produce a different answer.

The [SVE3 specification](native/o4/integration/SVE3_CONTRACT.md) describes the layout. The [reference patch](native/o4/integration/sve3_accept.patch) passed `git apply --check` on upstream commit `209be8e612f9`. It still needs compilation and serving integration. We do not distribute our host engine.

## Check the record format

From the repository root, run these commands in a Python environment. No weights, audio or GPU are required.

```bash
python -m pip install numpy
python native/o4/integration/test_accept.py
```

Expect seven passing format tests. The live encoder tests skip unless you supply a runtime bundle and recordings.

## Encode a WAV file

For Linux with CMake 3.18+, a C++17 compiler and OpenMP, build the CPU encoder from the repository root.

```bash
cmake -S native/o4 -B build/o4 -DCMAKE_BUILD_TYPE=Release
cmake --build build/o4 --config Release
```

Once you have `o4_native-f16.gguf`, put it and a 16 kHz PCM16 `clip.wav` in the repository root. The output is an embedding file. Generating text requires the host described above.

```bash
./build/o4/strata-audio --model o4_native-f16.gguf --backend cpu --threads 6 \
  --wav clip.wav --out clip.sve3 --json
```

See [build and export notes](native/o4/README.md) for CUDA and Windows, and [runtime details](RUNTIME.md) for checksums, memory and resident mode.

## Research and reproduction

We also tested frozen 2B and 27B dense hosts. The 27B graft scored **58.0% on CORE-631** with 12 donor layers. The [experiment tables](docs/EXPERIMENTS.md) compare donor depth, bridge design and training objectives, including text-only initialization.

- [Technical report](docs/TECHNICAL_REPORT.md) and [illustrated walkthrough](https://113636xfh.github.io/technical%20summary/platonic-grafting-capabilities-between-frozen-llms/)
- [Run index](results/INDEX.md), [data layout](experiments/PATHS.md) and [audio cleaning checklist](docs/AUDIO_DATA_CLEANING_CHECKLIST.md)
- [Training script](train_split_graft.py), [sample manifest](example_data/sample_manifest.jsonl) and [inference script](infer_graft.py)

Raw training audio and the December 8 small-donor drivers are excluded. The [small-donor records](results/q4_aut/) are available.

## Credits and license

Inspired by *The Platonic Representation Hypothesis*, *Plato's Key* and Jackie (`@latakian_`).

**Built with Qwen.** Our code is [MIT licensed](LICENSE). We distribute donor-derived weights for non-commercial research and evaluation under the [Qwen Research License Agreement](legal/QWEN-LICENSE.txt). See the [attribution notice](legal/NOTICE) and [changes to the donor](legal/QWEN-DERIVATIVE-CHANGES.md).
