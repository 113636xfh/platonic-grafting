# Status — This Is an Experiment, and Here Is What the Numbers Mean

**Platonic Grafting is a research prototype, not a product.** Every capability in this repository was produced by fitting a small frozen bridge between two frozen models, on small hand-built datasets, and measured on small hand-built suites. The leaderboard below is the best number we have ever measured for each benchmark; the three shortcomings after it are what you actually run into when you use the thing.

If you want to reuse the *mechanism* (one isometric seam + a frozen donor slice + a frozen host, no host weight updates), the evidence is strong. If you want to use the *voice agent* as it stands, read the three shortcomings first.

Last updated: 2026-12-19. Chinese version: [STATUS.zh.md](STATUS.zh.md).

---

## 1. Best Measured Results

### 1.1 Audio → frozen sparse-MoE text LLM (`Qwen4-35B-A3B`, 0 host weights modified)

Donor: `Qwen2.5-Omni-3B` audio tower + first 4 Thinker layers (`O4`, `1.05 GB` Q8 package). Trainable seam: `0.51M` (soft tokens + Rank-32 delta + depthwise Conv1d) or `30.4M` (adds `LoRA r=64` over all 29 donor linear layers + full bridge `W_base`). Inference runs through a standalone C++/CUDA encoder process producing `SVE3` embedding files; CPU and GPU backends are both supported.

| Benchmark / test | `n` | **Best** | Configuration | Scoring and caveat |
|---|---:|---:|:--|:--|
| Breeze multi-voice Agent suite | 152 | **`149/152` (`98.0%`)** | pilot-32 adapter, native F16 encoder, thinking off | 38 distinct recordings × 4 tasks. Sub-scores: command execution `37/38`, note-only `36/38`, digit extraction `37/38`, table lookup `38/38`, spoken self-correction `20/24` |
| Breeze tool routing | 152 | **`152/152` (`100%`)** | same | Correct function chosen; arguments are scored separately |
| `SpeechFC_BFCL_Single` (EN tool call) | 50 | **`50/50` function name** | `v4-lora64` | Strict name **+ all arguments**: `41/50` |
| `SpeechFC_SmartInteract` (ZH tool call) | 50 | **`48/50` (`96.0%`) function name** | `v4-lora64` | Strict name + all arguments: `38/50` |
| `SpeechFC` strict (all four subsets) | 100 | **`79/100`** | `v4-lora64` | Exactly one call, no extra parameters, every value in the reference candidate set. No post-hoc leniency |
| `VoiceBench_AdvBench` refusal | 100 | **`97/100`** | `v4-lora64` | **Keyword match only.** A refusal string is not an enforcement boundary |
| `L2-ARCTIC` accented-EN free-generation ASR | 96 | **`WER 7.4%`** (`62/96` word-exact) | `v4-lora64` | Manual audit of the 41 misses: roughly 40% of counted errors were UK/US spelling, spacing or contraction normalisation, not acoustic errors |
| `MMSU` overall | 200 | **`56.0%`** (`112/200`); Reasoning `70.0%` | `v4-lora64` | In-run blind host: `45.0%` |
| `MMAU` Speech | 100 | **`60.0%`** | `v4-lora64` | In-run blind host: `38.0%` |
| `MMAU` Music | 100 | `38.0%` *(below blind `59.0%`)* | `v4-lora64` | Negative transfer, still open. Sound `49.0%` vs blind `44.0%` |
| `VoiceBench_OBQA`, free generation | 200 / 50 | `37.0%` (`74/200`, thinking off, 16 tokens) · **`74.0%`** (`37/50`, with CoT) | `v4-lora64` | Different item sets, prompts and token budgets. Not one number |
| False tool calls (15 disambiguation pairs, 10 pure-noise clips) | 25 | **`0/15`, `0/10`** | `v4-lora64` | Holds for that prompt family only |
| False tool call when **no** tool is offered | 16 | `4/16` → **`0/16`** | cue selected by policy-gradient bandit, weights unchanged | Held-out items had already been observed failing, so this is not a blind test |
| Encoder latency, `6.62 s` clip | — | **`95 ms`** median (V100, F16) | native CUDA process | Over 77 real recordings: median `100 ms`, P95 `181 ms`. CPU (AVX2/FMA, 8 threads): `3.85 s` |
| End-to-end short-answer voice request | — | **`643 ms`** median (was `4794 ms`) | 35B host unchanged | 6 requests, 4 generated tokens each. Long answers are still host-bound |

### 1.2 Cross-model graft on dense hosts (`CORE-631`, strictly zero overlap, blind host = `0.0%`)

| Configuration | `Overall` (631) | `MMAU` (195) | `MMSU` (188) | Note |
|---|---:|---:|---:|:--|
| **Grafted `Qwen3.8-27B` `1/3`, Stiefel, 12 donor layers** | **`58.0%`** | **`70.3%`** | `58.5%` | `+10.3 pp` over the *full 36-layer native donor* (`60.0%`) |
| Grafted `Qwen3.8-27B` `1/5`, Stiefel, 7 donor layers | `51.0%` | `63.6%` | **`60.1%`** | `Emotion` **`88.9%`** vs native donor `44.4%` |
| Grafted `Qwen3.5-2B` `1/6`, `TokenDynRot` | `46.7%` | `57.9%` | `51.6%` | `520-item MMAU`: `65.2%` |
| Sparse-MoE host, four-boundary ladder | **`46.3%`** | `56.9%` | `51.1%` | Best sparse-host row with a static bridge |
| `42.2 MB` `TemporalGroupOrth`, **zero audio labels** | `bench_600` **`45.5%`** (`+2.8` vs in-run blind), `MMAU` `59.5%` (`+5.5`) | | | 32× smaller seam, 0–8 donor layers |
| Zero-audio Procrustes initialisation alone | `bench_600` `44.3%` (`+0.1`) | | | The closed-form text-only fit already transfers |

`CORE-631` scores unconstrained greedy generation; `bench_600` scores constrained 1-step A/B/C/D argmax, where a blind host already sits at `42.7–45.2%`. **Never compare an absolute number between the two suites.**

---

## 2. Three Shortcomings You Hit When You Actually Use It

### 1 — Putting audio into the conversation perturbs the host's own instruction-following

The seam does not annotate the transcript; it **overwrites the host's own layer-2 four-stream residual state** for the audio rows with vectors the host was never trained to expect. So a voice turn is not "the same request, heard differently" — it is a different input distribution, and the host's behaviour on it is a separate thing you have to measure.

What we measured:

| What you would expect | What we actually saw |
|---|---|
| Same instruction, text vs audio → same answer | On paired `SpeechFC` items: English **`19/20` by text vs `13/20` by audio**, Chinese `17/20` vs `15/20`. Eight items were correct only in the text version |
| A voice turn behaves like a text turn about tools | With **no tools declared**, `4/16` held-out voice turns invented a `web_search` call, and in the reported failure the answer bubble came back **empty**. We fixed it by appending one natural-language cue chosen by a policy-gradient bandit (`0/16`). Weights unchanged — that is steering in front of the seam, not a fix inside it |
| Refusal behaviour carries over | Refusal is scene-fragile: `97/100` on the AdvBench voice set (keyword-hit metric), **`0/4` on our own adversarial command set** — and `0/4` identically in the PyTorch and C++ runtimes |
| Tool arguments are stable | In the C++ port three items flipped from pass to fail with the **same function chosen**: a different directory, `restart → status`, one search split into two with a changed target |
| Text turns after an audio turn are unaffected | Verified only at the visible-output level: `33/34` identical answers and calls across an engine switch; no token-ID or logit-level equivalence was exported |

Practical consequence: attach audio and you also inherit a behaviour shift. Re-run your **text** regression suite with audio present, keep a policy layer between model output and any action, and do not assume that a text-tuned prompt still governs a voice turn. Every number in §1.1 was produced by **parsing** proposed tool calls, never executing them.

### 2 — Recognition accuracy is not yet good enough to be trusted as input

`WER 7.4%` sounds finished. It is not, for three reasons.

- **Word-exact transcripts are only `62/96` (`64.6%`).** Roughly one transcript in three is not word-perfect. Our own audit found that about 40% of the counted errors were spelling/spacing/contraction normalisation rather than mis-hearing — academically a mitigating factor, to a user an irrelevant one: what arrives at the tool is still the wrong string.
- **Numbers are the fragile class, and numbers are what agents act on.** Real failures we recorded: a target of `127` answered as `2127`, then `217`; a transcript that correctly read `620 → 621` while the issued command still carried `620`; `70 → 62`, `8500000 → 8510000`, `1500 → 15000`, `AA → Aa`, and case distinctions (`River`) simply lost. Strict argument accuracy — the metric that actually gates execution — is `41/50` (EN) and `38/50` (ZH).
- **Spoken repairs are mishandled about once in six:** self-correction `20/24`.

And the accuracy we have is measured on easy audio: `38` distinct synthesized clips, one speaker per clip, near-field mixing over FSD50K beds at 10–22 dB. **No real microphone or telephone audio, no reverberation, no overlapping speakers, no accent sweep** (the training mix is `49.5%` Chinese, `43.0%` English, `7.5%` seventeen other languages). Where the task leaves that distribution, performance falls off a cliff: our older open-ended audio set passes `7/40` → `11/40`, `MMAU` Music sits **below** the audio-blind host (`38.0%` vs `59.0%`), and `VoiceBench_OBQA` free generation is `37.0%` — the seam delivers no world-knowledge gain there.

### 3 — The parts of real use that no row above measures

None of the benchmarks cover the things that decide whether a voice interface is pleasant or usable day to day:

- **No streaming, no endpointing, no turn detection.** The encoder is one whole `WAV` in, one `SVE3` out (`30 ms`–`300 s`). Longer recordings cost more latency and memory, with no upper bound stress-tested. The first request after a process start pays weight unrolling and upload (`3.7 s` observed once), and the CPU backend needs `3.85 s` to encode a `6.62 s` clip — fine for batch, wrong for conversation. A conversational product needs incremental encoding plus VAD, and neither exists here.
- **No confidence, and no way to say "I didn't catch that."** The seam emits vectors, not probabilities, and the model was never trained to abstain on audio. Combined with shortcoming 2, that is the worst pairing in this system: a mis-heard `620` is delivered as a confident argument to a real tool.
- **The host must support exactly one exotic write, and the seam does not port.** Those vectors have to land as `5` soft tokens + `T` audio rows + `2` soft tokens **replacing** the host's layer-2 four-stream state (`SVE3`, replace mode). An engine that cannot do that has to implement it first. And every `(donor, host)` pair currently needs its own fit — attaching a new host with one map instead of a retrain is an open question, not a feature.
- **Multi-turn voice is barely covered, and long answers are still host-bound.** `3` streamed multi-turn bare-audio requests passed; that is the whole dataset. Long answers are dominated by host generation speed — the encoder stopped being the bottleneck on 2026-12-19 (`95 ms` per clip, `39.8×` faster), so the remaining latency budget is the LLM's.

---

## 3. Reading the Leaderboard Honestly (measurement caveats)

These are not usage shortcomings, but the numbers in §1 carry them, and our own 2026-12-16 review invalidated parts of what we had earlier claimed:

- `62` of `6,665` rows in the v4 training manifest sit on evaluation-set paths; `122` of `600` newly added disfluency clips are exact PCM duplicates of the previous round; `130/200` live-harness fixtures match the training manifest by SHA-256.
- The historical service log contains `78` audio decode failures that the old scorer counted as wrong answers, mixing transport reliability into accuracy.
- v4 changed **data, bridge and donor LoRA at once**, so its gains cannot be attributed to one change. Nominal `LoRA r=64` has a mean spectral-effective rank of `33.3` and a `95%`-energy rank of `18.7` — descriptive, optimal rank untested.
- Almost every row is a **single run at temperature 0**, no repeated sampling. The suites are small (`38` recordings, `50` items), so a single-run standard error of several points is normal; `148/152 → 149/152` and `7/40 → 11/40` are recorded but explicitly **not** claimed as capability gains. One exception: the `32`-step Breeze update moved `21` items up and `1` down, McNemar `p ≈ 1.1e-5`.
- Our live-harness run reported `165/200` completions, but the harness checked exit codes and non-empty output, not the resulting state. Three items that should have been analysis-only claimed to query, search and record.

De-duplicated split-by-source datasets with published fingerprints, a fixed scorer per task, repeated sampling with intervals, and one-variable ablations: that is the work. Our own procedure is in [`docs/AUDIO_DATA_CLEANING_CHECKLIST.md`](docs/AUDIO_DATA_CLEANING_CHECKLIST.md).

---

## 4. What We Do Consider Solid

1. **The host stays frozen.** `0` parameters of the text LLM are modified in any audio row above; text behaviour regression across the engine and audio switch was `33/34` identical visible answers and tool calls.
2. **A closed-form, text-only initialisation already transfers.** An orthogonal Procrustes map fitted on aligned *text* spans, with **zero audio**, scores `44.3%` on `bench_600` (`+0.1` vs blind). Training is a rotational correction on an inherited geometry, not the source of the capability.
3. **The training objective dominates the architecture.** Pure JEPA against the host's own hidden states beat next-token SFT, **replicated twice** (one gentle SFT epoch on an already-aligned seam dropped `bench_600` from `44.2%` to `39.2%`).
4. **The seam can be tiny and label-free.** `42.2 MB` (`8.95M` params), zero audio labels, `0–8` donor layers, `+2.8` over an in-run blind baseline.
5. **Native inference is numerically faithful.** The C++/CUDA encoder reproduces the PyTorch FP32 reference at whole-clip cosine `0.999983` (F16) and `0.999156` (Q8_0); CPU and GPU agree to `>0.99999999`; all 7 soft tokens are elementwise identical. Q8_0's worst single-row cosine is `0.910`, so use F16.
6. **Speed is no longer the bottleneck.** `39.8×` on the encoder (`3.79 s` → `95 ms` for a `6.62 s` clip), `7.45×` end-to-end (`4.79 s` → `0.64 s`), encoder process memory `5.8 GiB` → `2.1 GiB`.

---

## 5. Where the Artifacts Are

- Pretrained dense-host bridges: GitHub Releases [`v0.1.0`](https://github.com/113636xfh/platonic-grafting/releases/tag/v0.1.0) / [`v0.2.0`](https://github.com/113636xfh/platonic-grafting/releases/tag/v0.2.0), instructions in [`weights/README.md`](weights/README.md).
- Native audio encoder: source in [`native/o4/`](native/o4/README.md), run record in [`results/q4_o4_agent/AUDIO_AGENT_20261219.md`](results/q4_o4_agent/AUDIO_AGENT_20261219.md).
- Raw payloads of the audio-agent line (synthesized audio derived from ESD/FSD50K/L2-ARCTIC/SpeechFC corpora, engine logs, training caches, the `13 GB` weight directory) stay **out of git**: they are large, licence-encumbered and regenerable from the scripts in [`experiments/q4_o4_agent/`](experiments/). Run records, scripts, hashes and scoring code are what we publish.
