# Platonic Grafting: Cross-Model Knowledge Transfer and Model Stitching via Representation Alignment

> **Can we transplant a working capability from one frozen neural network into another with minimal training — instead of retraining monolithic models from scratch for every new skill?**

**Yes, and as of 2026-12-19 we can run one such transplant as a standalone program.** A frozen `Qwen4-35B-A3B` text LLM that has never seen audio now takes a spoken recording, answers in natural language, and emits native tool calls. Nothing about the host changed: `0` host parameters updated, same vocabulary, same chat template, same generation path. The transplant is one small seam plus a **C++/CUDA encoder process** that needs no PyTorch, no tokenizer and no training framework.

> **Status: experimental research prototype.** The best number we have ever measured per benchmark, and the two shortcomings you hit when you actually use it, are in **[STATUS.md](STATUS.md)** ([中文](STATUS.zh.md)).

---

## This release: a voice input path that runs anywhere

Raw audio → frozen donor's audio stack → one trained seam → the host's own layer-2 residual state → host answers or calls tools.

```
WAV ──► strata-audio (C++/CUDA, 1.96 GB F16 GGUF, CPU or GPU) ──► SVE3 record ──► frozen Qwen4-35B-A3B
        audio tower + 4 Thinker layers + bridge + 7 boundary soft tokens          replaces layer-2
        95 ms median encode of a 6.6 s clip                                        four-stream bundle
```

| What we measured | Result | How |
|---|---:|:--|
| Voice Agent suite, multi-voice + noise (Breeze, `152` items / `38` recordings) | **`149/152` (`98.0%`)** | task correct; tool routing **`152/152`**. Sub-scores: execution `37/38`, note-only `36/38`, digit extraction `37/38`, lookup `38/38`, spoken self-correction `20/24` |
| One adapter update, paired test | `128 → 148/152`, `21` items up, `1` down | McNemar `p ≈ 1.1e-5` |
| Port PyTorch → native C++/CUDA | whole-clip cosine **`0.999983`** (F16) vs the FP32 reference | `200`-item regression: Breeze `148/152` identical, `151/152` byte-identical output; the legacy open-ended set went `10/40 → 7/40`, and we report those three regressions rather than averaging them away |
| Encoder speed | **`3.79 s → 95 ms`** (`39.8×`) for a `6.62 s` clip | median `100 ms`, P95 `181 ms` over `77` recordings; CPU `3.85 s`; process memory `5.8 GiB → 2.1 GiB` |
| End-to-end voice request | **`4794 ms → 643 ms`** (`7.45×`) | 35B host untouched |
| Voice turns with **no tools declared** | misfire `4/16 → **`0/16`**` | a single cue selected by a policy-gradient bandit; the competing soft-token RL attempt **failed** (`5/16 → 5/16`) and its weights were not adopted |
| Accepting code | published, four pieces + applicable patch + acceptance test | [`native/o4/integration/`](native/o4/integration/) |

### What is new here, and what did not change

The **write mechanism never changed** across three model families: a mid-layer, near-isometric seam (`QᵀQ = I`) splices donor representations into a frozen host's residual stream, the host's own text lane stays untouched, and the seam can be initialised in closed form from **text only**.

The **training recipe changed several times** on the way to a working voice agent, and each change moved a measurable number:

| Stage | Donor slice | Trainable seam | Objective / data | Why it changed |
|---|---|---:|---|---|
| Dense-host grafts | `1/6`–`1/3` of `Qwen2.5-Omni-3B` (`6`–`12` layers) | `10–270 M` orthogonal / Stiefel / Lie-gated | supervised next-token on `1,179` caption examples, after a pure-text Procrustes init | establish that one rotation transfers |
| Small-donor line | `O08` (`8` layers) | **`8.95M` / `42.2 MB`** | **pure JEPA, zero audio labels**, against the host's own hidden states | a `4×` bigger bridge overfit; JEPA beat SFT, replicated twice |
| Voice-agent line | **`O4`**: audio tower + first 4 Thinker layers | `0.51M` (18 boundary soft tokens + Rank-32 delta + depthwise Conv1d), then `30.4M` (adds `LoRA r=64` over all 29 donor linears) | balanced SFT over a `6,665`-row agent manifest (`49.5%` ZH / `43.0%` EN, ~75% real human recordings), TTS + noise + paired-speaker design | free generation and native `<tool_call>` needed boundary tokens and a bridge delta, not a bigger rotation |
| 2026-12-17 → 19 | same `O4` | same seam | paired multi-voice corpus (`504` admitted tasks), then export into one fused GGUF | speaker/noise diversity without new text tasks; and to run without PyTorch |

What stays true through all of it: **the host is never trained.**

Two honest limits, stated up front (full version in [STATUS.md](STATUS.md)):

1. **Audio turns perturb the host's own instruction following.** The seam overwrites the host's layer-2 state with vectors it was never trained on: the same instruction scores `19/20` by text but `13/20` by audio; on turns with no tools declared, `4/16` invent a tool call (and the answer comes back empty) until a selected cue brings it to `0/16`; refusal is `97/100` on one set yet `0/4` on another. Never connect the output to an executor without your own policy layer.
2. **Recognition accuracy is not yet trustable as input.** `WER 7.4%` hides word-exact `62/96`; numbers are the fragile class (`127 → 2127`, `620` vs `621`, `1500 → 15000`), and strict tool arguments are `41/50` (EN) / `38/50` (ZH).

---

## Two publication tracks

| Track | Artifact | Where |
| :-- | :-- | :-- |
| **Research** (this repository) | Mechanism, run records, training and scoring code, failure register. No weights, no binaries, no raw payload | `README.md`, [`docs/`](docs/), [`results/`](results/INDEX.md), `experiments/` |
| **Runtime & weights** | The standalone `WAV → SVE3` encoder (source, build, drivers), the host-side accepting code, the GGUF weight packages and adapter checkpoints | code: [`RUNTIME.md`](RUNTIME.md), [`native/o4/`](native/o4/README.md), [`native/o4/integration/`](native/o4/integration/) · weights: HuggingFace `TBD/platonic-grafting-o4` (page draft: [`HF_MODEL_CARD.md`](HF_MODEL_CARD.md)), [`weights/README.md`](weights/README.md) |

Weight packages go to **HuggingFace**, source and accepting code to **GitHub**; nothing binary goes into the git tree. Raw audio payload stays local: it is derived from ESD, FSD50K, L2-ARCTIC and SpeechFC and is licence-encumbered.

---

## Documentation

| Document | What is in it |
| :-- | :-- |
| **[STATUS.md](STATUS.md)** | **Read first.** Best measured result per benchmark (voice-agent line and graft line), the two shortcomings in real use, the measurement caveats, and which claims we consider solid. [中文](STATUS.zh.md) |
| **[RUNTIME.md](RUNTIME.md)** | The runtime track: asset manifest with byte counts and SHA-256, verification numbers, how to run standalone or attach to a host engine, and the licence gate on shipping donor-derived weights |
| **[native/o4/integration/](native/o4/integration/SVE3_CONTRACT.md)** | The `SVE3` record contract, the reference reader/validator, the resident-subprocess driver, the **engine-side accepting code** + patch, and an acceptance test |
| **[HF_MODEL_CARD.md](HF_MODEL_CARD.md)** | The page for the HuggingFace weight repository: files with SHA-256, requirements, measured results with their `n`, limitations, licence terms |
| **[legal/](legal/NOTICE)** | `QWEN-LICENSE.txt` (verbatim agreement), `NOTICE` (required attribution), `QWEN-DERIVATIVE-CHANGES.md` (what we changed in the donor weights) |
| **[docs/TECHNICAL_REPORT.md](docs/TECHNICAL_REPORT.md)** | The full technical record: method and notation, bridge families, write mechanisms into dense vs four-stream hyper-connection hosts, training objectives, all result tables, the **failure-mode register** (§6), reproduction requirements (§8), open questions ranked by leverage |
| **[results/INDEX.md](results/INDEX.md)** | Every experiment line: dates, question, headline, which file is the published record, which scripts produced it, what stays out of git and how to regenerate it |
| **[results/q4_o4_agent/AUDIO_AGENT_20261219.md](results/q4_o4_agent/AUDIO_AGENT_20261219.md)** | Run record for 2026-12-17 → 12-19: paired multi-voice suite and its admission funnel, the `32`-step adapter update, the native encoder package and four export defects that had to be fixed, the `39.8×` speedup, the `200`-item port regression, the two reinforcement experiments |
| [results/q4/CORE631.md](results/q4/CORE631.md) · [results/q4_aut/EXPERIMENT_LOG.md](results/q4_aut/EXPERIMENT_LOG.md) | Sparse-MoE CORE run record; dated lab log for the small-donor / pure-JEPA line |
| [docs/Q4_WRITE_GATE_SPEC.md](docs/Q4_WRITE_GATE_SPEC.md) | Where a graft may write on `Qwen4-35B-A3B` (additive vs replace, frozen vs trainable 4-way gate), with the acceptance tests that pin it |
| [Blog write-up](https://113636xfh.github.io/technical%20summary/platonic-grafting-capabilities-between-frozen-llms/) | Accessible narrative with the visual diagnostics. Start here if you are not implementing |

**Two benchmark suites, not interchangeable.** `CORE-631` scores unconstrained greedy generation, where a blind host scores `0.0%`. `bench_600` scores constrained 1-step A/B/C/D argmax, where a blind host already scores `42.7–45.2%`, so those rows are reported as `Δ` against an **in-run** blind baseline. Never compare an absolute `CORE-631` number with an absolute `bench_600` number.

---

## Core Design: Split-Stream Surgical Grafting

Naive cross-model stitching fails on `L0` embeddings (`AuT` frames sit `85°–88°` off text vocab anchors), ill-conditioned Ridge projections (weights explode `410.1%`, `<0.4%` invertibility), and incompatible `pos=0` sinks (`4,241` in `Omni` vs `10.8–23.3` in DeltaNet) / fractured `<think>` tags.

**Split-Stream Grafting** decouples text and donor modalities in parallel lanes ($\text{Audio}[:k] \to \text{Bridge} \parallel \text{Text}[:m] \to \text{Host}[m:]$):

1. **Mid-layer Audio Lane (`O06..O12`, or `O4` for the agent line)**: only audio frames traverse the frozen donor's early layers, pass through **one trainable near-isometric bridge** ($Q^\top Q=I$), and splice into causal RoPE positions inside the host.
2. **Untouched Native Text Lane**: system prompts, `pos=0` attention sinks, `<think>\n\n</think>\n\n` and generated tokens flow exclusively through the frozen host's own early layers, which is why text degradation is `0%`.
3. **Causal Ordering (`Audio → Question`)**: bridged audio tokens sit before the text question, so every question and option token attends back to acoustic representations across all remaining frozen host layers.

Seams are initialised in **closed form**: an orthogonal Procrustes SVD fitted on aligned *text* spans only, with no audio at all. That initialisation alone transfers — a `0`-audio graft scores `44.3%` on `bench_600` (`+0.1%` vs blind) — which is why we treat training as a `~22%` rotational correction on an inherited geometry rather than as the source of the capability.

---

## Core Results: dense hosts, strictly zero-overlap `CORE-631`

`195` unseen `MMAU` + `188` 47-task `MMSU` + `200` `VoiceBench OBQA` + `30` `ASR` + `18` `Emotion`:

| Model (Frozen Host + Donor Slice) | `Overall` (`631`) | `MMAU` (`195`) | `MMSU` (`188`) | Spoken `OBQA` (`200`) | `ASR` (`30`) | `Emotion` (`18`) |
|---|---|---|---|---|---|---|
| Blind `Qwen3.5-2B` / `Qwen3.8-27B` | `0.0%` | `0.0%` | `0.0%` / `0.5%` | `0.0%` | `0.0%` | `0.0%` |
| **Native `Qwen2.5-Omni-3B`** (full 36L donor) | `61.5%` | `60.0%` *(520: `63.8%`)* | `59.6%` | **`62.5%`** | **`86.7%`** | `44.4%` |
| **Grafted `2B` `1/6` (`TokenDynRot`)** | `46.7%` | `57.9%` *(520: **`65.2%`**)* | `51.6%` | `25.0%` | `76.7%` | `66.7%` |
| **Grafted `27B` `1/6` (`TokenDynRot`, `6` donor L)** | `52.8%` | `62.6%` | `59.0%` | `31.0%` | `80.0%` | `77.8%` |
| **Grafted `27B` `1/5` (Stiefel, `7` donor L)** | `51.0%` | `63.6%` | **`60.1%`** | `24.0%` | `70.0%` | **`88.9%`** |
| **Grafted `27B` `1/4` (Stiefel, `9` donor L)** | `53.4%` | `61.5%` | `51.6%` | `39.5%` | `83.3%` | **`88.9%`** |
| **Grafted `27B` `1/3` (Stiefel, `12` donor L)** | **`58.0%`** | **`70.3%`** *(`+10.3%`)* | `58.5%` | **`41.0%`** | `80.0%` | `72.2%` |
| **Grafted `27B` `1/3` (`TokenDynRot`, `12` donor L)** | `53.1%` | `69.2%` *(Music **`75.4%`**)* | `47.3%` | `36.5%` | `76.7%` | `83.3%` |
| *Sparse MoE host — static bridges, NF4 host* | | | | | | |
| **Grafted `Qwen4-35B-A3B` `1/4` (Stiefel, `9` donor L)** | `44.5%` | `50.3%` | `50.5%` | `27.0%` | `73.3%` | `66.7%` |
| **Grafted `Qwen4-35B-A3B` `1/3` (Stiefel, `12` donor L)** | `43.3%` | `51.3%` | `49.5%` | `24.0%` | `66.7%` | `66.7%` |
| **Grafted `Qwen4-35B-A3B` four-boundary ladder (`Q6`/`Q8`/`Q10`/`Q13`)** | **`46.3%`** | `56.9%` | `51.1%` | `26.5%` | `66.7%` | `66.7%` |

Highlights, with the caveat that these are single runs on a `631`-item suite (standard error ≈ `2` points):

- **The transplant beats the monolithic donor.** Grafted `27B 1/3` reaches **`70.3%` MMAU** against `60.0%` for the full `36`-layer `Qwen2.5-Omni-3B`, on strictly zero-overlap data.
- **A sparse MoE host is a different regime, and two dense-host rules stop transferring.** Depth stops helping (`1/4` vs `1/3` differ inside one run's error), and one seam is not enough: writing four hyper-connection boundaries at once reaches `46.3%` / `56.9%` MMAU, with the gain landing where single boundaries were weakest (`MMAU Speech +13.9`).
- **Bridge families redistribute rather than lift.** At `1/3` the token-dynamic bridge matches static Stiefel on aggregate `MMAU` (`69.2%` vs `70.3%`) but trades `Music 75.4%`/`Emotion 83.3%` against `Sound 63.1%`/`MMSU 47.3%`. At `1/5` it is strictly worse — ~100k extra gate weights overfit `1,179` examples by epoch 2.

### Small donor + pure JEPA on the sparse-MoE host (`bench_600`, `Δ` vs in-run blind)

`TemporalGroupOrth 2L d=512` (`8.95M`, `42.2 MB`, **32× smaller** than the bridges above), `Q6` four-stream replace + `Q8/Q10/Q13` add with a trainable 4-way write gate, pure-JEPA objective at host `L36 (−4)`, donor slice `O08`:

| Configuration | Bridge | Donor LLM L | `bench_600` Overall (`Δ`) | `MMAU` (`Δ`) | `MMSU` (`Δ`) |
| :-- | :--: | :--: | :--: | :--: | :--: |
| **`O08` TGO 2L + Q6-replace + trainable gate @`0.5x`** | `42.2 MB` | `8` | **`45.5%` (`+2.8%`)** | **`59.5%` (`+5.5%`)** | `49.5%` (`+3.0%`) |
| `O04` same recipe @`0.75x` | `42.2 MB` | `4` | `45.0%` (`+1.0%`) | `60.5%` (`+5.0%`) | `47.0%` (`−1.0%`) |
| `AuT 0L` TGO 2L JEPA @`0.75x` | `42.2 MB` | **`0`** | `44.3%` (`+0.8%`) | `58.5%` (`+6.0%`) | `47.0%` (`−3.5%`) |
| `O04` zero-audio Procrustes only @`0.75x` | `42.2 MB` | `4` | `44.3%` (`+0.1%`) | `55.0%` (`−1.5%`) | `50.0%` (`+1.5%`) |

Two findings here are load-bearing: **pure JEPA strictly beats next-token SFT, replicated twice** (one gentle SFT epoch on an already well-aligned seam dropped `bench_600` from `44.2%` to `39.2%`), and **constrained multiple-choice scoring hid a real bug** that only free-run generation exposed (additive `Q6` write leaving `L0..L5` placeholder residue). Details: [docs/TECHNICAL_REPORT.md](docs/TECHNICAL_REPORT.md) §5–§6.

### Voice agent on the frozen sparse-MoE host (2026-12-15 → 12-19)

Donor `Qwen2.5-Omni-3B O4` (`0.94 GB` Q8, `-39.6%` smaller than `O12`), written at the **`Q2`** hyper-connection boundary, wrapped in learned boundary soft tokens, with a `Rank-32` + depthwise-Conv1d bridge delta (`0.51M`) or `+ LoRA r=64` over the donor's 29 linears (`30.4M`). Trained in `56–71 min`, `0` host weights updated:

| Evaluation Suite | Metric | Best | Notes |
|---|---:|---:|---|
| `96` held-out `L2-ARCTIC` free-gen ASR | WER ↓ / exact | **`7.4%`** / `62/96` | ~40% of counted errors are spelling/spacing normalisation, not mis-hearing |
| `152`-item Breeze multi-voice Agent suite | task correct | **`149/152`** | tool routing `152/152`; self-correction `20/24` |
| `SpeechFC` strict (name + all arguments) | `100` | **`79/100`** | `BFCL` name `50/50`, `SmartInteract` name `48/50` |
| `VoiceBench_OBQA` free generation | `200` | `37.0%` / **`74.0%`** (`50` with CoT) | different protocols, never one number |
| `MMSU` / `MMAU` Speech | `200` / `100` | **`56.0%`** / **`60.0%`** | blind host `45.0%` / `38.0%` |
| `MMAU` Music | `100` | `38.0%` | **below** blind (`59.0%`): negative transfer, still open |
| False tool calls (noise, disambiguation, no-tool turns) | `25`/`16` | **`0/10`, `0/15`**, `4/16 → 0/16` | the no-tool fix is a selected cue, not a weight change |

Full run record: [results/q4_o4_agent/AUDIO_AGENT_20261219.md](results/q4_o4_agent/AUDIO_AGENT_20261219.md). Full leaderboard with `n` and scoring caveats: [STATUS.md](STATUS.md).

---

## Quickstart

### 1. Run the voice input path (no training, no PyTorch)

```bash
cd native/o4
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DO4_CUDA=ON -DO4_AVX2=ON -DCMAKE_CUDA_ARCHITECTURES=70
cmake --build build

# the weight package lives on HuggingFace, not in git
huggingface-cli download TBD/platonic-grafting-o4 o4_native-f16.gguf SHA256SUMS --local-dir .
sha256sum -c SHA256SUMS

./build/strata-audio --model o4_native-f16.gguf --backend gpu --device 0 --wav clip.wav --out clip.sve3 --json
```

`clip.sve3` is one embedding record. A host engine consumes it by replacing the `hc × n_embd` residual bundle at layer 2 for those prompt positions — the reader, validator, resident-process driver, accepting code, an applicable patch and an acceptance test are in [`native/o4/integration/`](native/o4/integration/SVE3_CONTRACT.md). Weight packages, checksums and the download command: [`RUNTIME.md`](RUNTIME.md).

### 2. Download pretrained bridges and run inference (`Qwen3.5-2B` / `Qwen3.8-27B`)

```bash
pip install -r requirements.txt
curl -L -o weights/q38_27b_1_3_O12_Q21_ep1.pt \
  https://github.com/113636xfh/platonic-grafting/releases/download/v0.1.0/q38_27b_1_3_O12_Q21_ep1.pt

python infer_graft.py --ckpt weights/q38_27b_1_3_O12_Q21_ep1.pt \
  --audio path/to/clip.wav --question "What sound is heard in this audio?"
```

`Qwen/Qwen2.5-Omni-3B` and the host are pulled from HuggingFace by default (`--donor_id` / `--host_id` for local folders). More checkpoints: [`weights/README.md`](weights/README.md).

### 3. Train a split-stream bridge

Prepare train/eval JSONL matching `example_data/sample_manifest.jsonl` (`{"audio_path": ..., "question": ..., "answer": ...}`), then:

```bash
python train_split_graft.py --host 2b  --depth 1/6 --dynrot --epochs 1 \
  --train_jsonl train.jsonl --eval_jsonl eval.jsonl --out weights/q35_2b_custom.pt

python train_split_graft.py --host 27b --depth 1/3 --epochs 1 \
  --train_jsonl train.jsonl --eval_jsonl eval.jsonl --out weights/q38_27b_1_3_custom.pt
```

### 4. Sparse-MoE host (`Qwen4-35B-A3B`)

Stage order is in [docs/TECHNICAL_REPORT.md](docs/TECHNICAL_REPORT.md) §8.2 (donor extraction → text-only Procrustes init → pure-JEPA seam training → `CORE-631` / `bench_600` / free-generation scoring), and §8.4 lists the measurement discipline needed to reproduce our numbers (in-run blind baseline, left-padded generation, logged injection scale `s`, three-way scoring). The voice-agent drivers are under [`experiments/q4_o4_agent/`](experiments/); they address their data through the repo-relative layout in [`experiments/PATHS.md`](experiments/PATHS.md).

---

## Repository Contents

- [`native/o4/`](native/o4/README.md) — standalone `WAV → SVE3` encoder: GGUF package format, exporter, packer, numerical verifier, C++/CUDA implementation (AVX2/FMA CPU, sm_70 CUDA), resident-process wrapper.
- [`native/o4/integration/`](native/o4/integration/SVE3_CONTRACT.md) — the record contract, reference reader/validator (`sve3.py`), driver (`native_audio_subprocess.py`), **engine-side accepting code** (`engine_accept_code.md`) and `sve3_accept.patch` (`112` lines written against upstream `main`, `git apply --check`-clean on a fresh checkout — not compile-tested), acceptance test (`test_accept.py`).
- `bridge.py` — `OrthogonalBridge` ($SO(d)$ & Stiefel), `TokenDynOrthBridge` (rank-64 Lie gate), closed-form SVD Procrustes initializer.
- `graft_models.py`, `train_split_graft.py`, `infer_graft.py` — split-stream forward utilities, the end-to-end trainer, single-clip inference.
- `graft_qwen4.py`, `q4_multi.py`, `q4_procrustes.py`, `q4_train.py`, `q4_eval_core.py` — sparse-MoE path: four-stream bundle handling, placement guards (PLE in decoder layer 1, QSA indexing every 4th token), multi-boundary ladder write, seam training, `631`-item scoring.
- `hyperconn_bridge.py`, `temporal_group_bridge.py`, `vjp_tuner.py`, `tests/` — four-stream bridge classes and placement guards, `TemporalGroupOrth` (`8.95M` / `42.2 MB`), the engine-side VJP training tuner, CPU acceptance tests.
- `ple_disk_table.py`, `q4_nf4_experts.py` — disk-resident PLE n-gram table and NF4 expert storage that still yields routed input gradients.
- [`experiments/`](experiments/) — per-line drivers: `q4_o4_agent/` (data synthesis, SFT, evaluators, paired multi-voice, GRPO/DPO pools), `q4_audio_soft_token/` (`Q2` soft tokens, `O4`/`O8`/`O12` ablation), `q4_text_diagnostic/` (text-only seam probes), `q4_aut_legacy/` (`AuT`/`Omni` JEPA and VJP). They address their working directories with paths relative to the repository root, documented in [`experiments/PATHS.md`](experiments/PATHS.md).
- [`docs/`](docs/) and [`results/`](results/INDEX.md) — technical report, write-gate spec, data-cleaning checklist; run records and the record index.

**Not in this snapshot:** the small-donor drivers of the 2026-12-08 line (their run records are committed under [`results/q4_aut/`](results/q4_aut/)), the raw audio payload, the weight binaries, and the host engine itself. Engine requirements are published at the interface level only: [`native/o4/integration/engine_accept_code.md`](native/o4/integration/engine_accept_code.md).

---

## Acknowledgements & License

Inspired by **The Platonic Representation Hypothesis** (Huh et al., 2024), **Plato's Key** (Cheng et al., Stanford Hazy Research, 2026), and Jackie (`@latakian_`, Dec 2026). Narrative write-up with figures: [113636xfh.github.io](https://113636xfh.github.io/technical%20summary/platonic-grafting-capabilities-between-frozen-llms/); full technical record: [docs/TECHNICAL_REPORT.md](docs/TECHNICAL_REPORT.md).

**Code is released under the [MIT License](LICENSE).** Shipped **weights are not MIT**: every bridge and the native package were fitted against `Qwen/Qwen2.5-Omni-3B`, which is under the **Qwen Research License Agreement** — non-commercial, and redistributing a derivative requires shipping that agreement, prominent notices of what we changed, and a Qwen attribution `NOTICE`. Those three files are in [`legal/`](legal/NOTICE) and are mirrored next to the weights on HuggingFace; what the agreement obliges is worked out in [`RUNTIME.md`](RUNTIME.md) §4. The host LLM and the corpora we synthesized audio from (ESD, FSD50K, L2-ARCTIC, SpeechFC) are never bundled.
