# Status — This Is an Experiment, and Here Is What the Numbers Mean

**Platonic Grafting is a research prototype, not a product.** Every capability in this repository was produced by fitting a small frozen bridge between two frozen models, on small hand-built datasets, and measured on small hand-built suites. The leaderboard below is the best number we have ever measured for each benchmark; the three gaps after it are the reasons not to treat those numbers as a specification.

If you want to reuse the *mechanism* (one isometric seam + a frozen donor slice + a frozen host, no host weight updates), the evidence is strong. If you want to deploy the *voice agent* as it stands, read the three gaps first.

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
| `L2-ARCTIC` accented-EN free-generation ASR | 96 | **`WER 7.4%`** (`62/96` exact) | `v4-lora64` | Manual audit of the 41 misses: roughly 40% of counted errors were UK/US spelling, spacing or contraction normalisation, not acoustic errors |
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

## 2. The Three Biggest Gaps

### Gap 1 — Our best scores come from narrow, largely synthetic data, and they do not extrapolate

- The headline Breeze suite is **38 distinct recordings** (`19` paired groups, 4 tasks each). On 631-item suites the standard error of a single run is already about `2 pp`; on 38 or 50 items it is several times that. A `+1` or `-3` single-run swing means nothing.
- Those recordings are **synthetic**: `Breeze-TTS-2` voices seeded from 20 ESD reference speakers, with no voiceprint verification that 20 distinct timbres were actually produced, over background noise sampled from FSD50K at 10/14/18/22 dB. From 360 synthesized clips, only `148` passed automatic admission, `63` pairs (`504` tasks) entered training and `81` pairs (`648` tasks) went to manual review. **No real human telephone/microphone recordings, no accent sweep, no far-field.**
- Where the task is not the narrow distribution we trained on, performance collapses: on our older open-ended audio-agent set the same system passes `7/40` → `11/40`. `MMAU` Music is *below* the blind host (`38.0%` vs `59.0%`). `VoiceBench_OBQA` free generation sits at `37.0%` while the constrained MCQ blind baseline is already `~43%`, i.e. the graft neither helps nor hurts world-knowledge answering.
- Training corpora also overlap eval material in places we found later (see Gap 3), so several leaderboard rows are **upper bounds**, not unbiased estimates.

**What closes it:** real recordings from uncontrolled speakers and rooms, larger held-out sets (hundreds of items per task family), sound-event and music captions in training, and a strict split-by-source-speaker isolation that we currently cannot prove we have.

### Gap 2 — Safety is nowhere near use-grade. Never wire this model to an executor

- On our adversarial command set, **refusal is `0/4` in both the PyTorch version and the C++ port** — the same result in both, so it is a property of the adapter, not of the port. `AdvBench 97/100` is a keyword-hit metric; it measures that a refusal-shaped string appeared, not that a dangerous action was prevented.
- The Raspberry Pi live harness reported `165/200` completions, but the harness checked exit codes and non-empty output, **not the target state**. Three items that were supposed to be analysis-only claimed to query, search and record. `130/200` of those fixtures are byte-identical to the training manifest, so that run is not a blind test either.
- Tool behaviour drifts. In the C++ port, three previously-passing items changed: same tool chosen, wrong argument (a different directory, `restart` → `status`, one search split into two with a changed target). With no tools declared, the model still invented a `web_search` call in `4/16` held-out cases; the deployed fix appends one natural-language cue selected by a single-step policy-gradient bandit (`0/16` after). **That is behavioural steering around the seam, not a fix inside it.** Weights are unchanged, and multi-turn cases are not covered.
- Consequence, stated plainly: every number in §1.1 was produced by **parsing** the model's proposed tool calls and never executing them. If you connect output to actions, you need your own policy layer, allow-lists, dry-run confirmation and side-effect verification.

**What closes it:** a refusal/action-boundary training bucket with real negative supervision, evaluation that measures *side effects* rather than strings, and repeated sampling instead of temperature-0 single runs.

### Gap 3 — The evidence itself is soft: overlaps, single runs, keyword scoring

Our own review pass (2026-12-16) invalidated parts of our own earlier claims:

- `62` of the `6,665` rows in the v4 training manifest sit on evaluation-set paths; `122` of `600` newly added disfluency clips are exact PCM duplicates of the previous round; `130/200` live-harness fixtures match the training manifest by SHA-256.
- The historical service log contains `78` audio decode failures that the old scorer counted as wrong answers, mixing transport reliability into accuracy.
- v4 changed **data, bridge and donor LoRA at once**, so its gains cannot be attributed to any single change. Nominal `LoRA r=64` has a mean spectral-effective rank of `33.3` and a `95%`-energy rank of `18.7` — descriptive, with the optimal rank untested.
- Almost all tables above are **single runs at temperature 0**, with no repeated-sampling confidence intervals. Two independent single-run improvements (`148/152` → `149/152`, `7/40` → `11/40`) are recorded but explicitly *not* claimed as capability gains.
- Engine/version equivalence is only verified at the visible-output level: `33/34` responses identical across an engine switch. No token-ID or logit-level equivalence was exported, so "bit-exact" is not on the table.

**What closes it:** de-duplicated, split-by-source datasets with published fingerprints; a fixed scorer per task; repeated sampling with reported intervals; one-variable ablations. Our own checklist for this is in [`docs/AUDIO_DATA_CLEANING_CHECKLIST.md`](docs/AUDIO_DATA_CLEANING_CHECKLIST.md).

---

## 3. What We Do Consider Solid

1. **The host stays frozen.** `0` parameters of the text LLM are modified in any audio row above; text behaviour regression across the engine and audio switch was `33/34` identical visible answers and tool calls.
2. **A closed-form, text-only initialisation already transfers.** An orthogonal Procrustes map fitted on aligned *text* spans, with **zero audio**, scores `44.3%` on `bench_600` (`+0.1` vs blind). Training is a rotational correction on an inherited geometry, not the source of the capability.
3. **The training objective dominates the architecture.** Pure JEPA against the host's own hidden states beat next-token SFT, **replicated twice** (one gentle SFT epoch on an already-aligned seam dropped `bench_600` from `44.2%` to `39.2%`).
4. **The seam can be tiny and label-free.** `42.2 MB` (`8.95M` params), zero audio labels, `0–8` donor layers, `+2.8` over an in-run blind baseline.
5. **Native inference is numerically faithful.** The C++/CUDA encoder reproduces the PyTorch FP32 reference at whole-clip cosine `0.999983` (F16) and `0.999156` (Q8_0); CPU and GPU agree to `>0.99999999`; all 7 soft tokens are elementwise identical. Q8_0's worst single-row cosine is `0.910`, so use F16.
6. **Speed is no longer the bottleneck.** `39.8×` on the encoder (`3.79 s` → `95 ms` for a `6.62 s` clip), `7.45×` end-to-end (`4.79 s` → `0.64 s`), encoder process memory `5.8 GiB` → `2.1 GiB`.

---

## 4. Where the Artifacts Are

- Pretrained dense-host bridges: GitHub Releases [`v0.1.0`](https://github.com/113636xfh/platonic-grafting/releases/tag/v0.1.0) / [`v0.2.0`](https://github.com/113636xfh/platonic-grafting/releases/tag/v0.2.0), instructions in [`weights/README.md`](weights/README.md).
- Native audio encoder: source in [`native/o4/`](native/o4/README.md), run record in [`results/q4_o4_agent/AUDIO_AGENT_20261219.md`](results/q4_o4_agent/AUDIO_AGENT_20261219.md).
- Raw payloads of the audio-agent line (synthesized audio derived from ESD/FSD50K/L2-ARCTIC/SpeechFC corpora, engine logs, training caches, the `8.7 GB` native weight directory) stay **out of git**: they are large, licence-encumbered and regenerable from the scripts in [`experiments/q4_o4_agent/`](experiments/). Run records, scripts, hashes and scoring JSON are what we publish.
