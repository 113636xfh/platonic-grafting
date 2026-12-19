# Platonic Grafting: Cross-Model Knowledge Transfer and Model Stitching via Representation Alignment

> **Can we transplant a working capability from one frozen neural network into another with minimal training—instead of retraining monolithic models from scratch for every new skill?**

> **Status: experimental research prototype.** The best number we have ever measured per benchmark, and the two shortcomings you hit when you actually use it, are in **[STATUS.md](STATUS.md)** ([中文](STATUS.zh.md)).

Using **multimodal auditory understanding** as our stress test, **Platonic Grafting** transplants the early **`1/6`–`1/3`** layers of a frozen audio Self-Attention model (**`Qwen2.5-Omni-3B`**, `d=2048`, vocab `151,936`) onto completely frozen, audio-blind **Gated DeltaNet** text LLMs (**`Qwen3.5-2B`** `d=2048` and **`Qwen3.8-27B`** `64L, d=5120`, vocab `248,320`) using **one orthogonal / Stiefel matrix** ($y = s(x-\mu_x)Q+\mu_y$, $Q^\top Q=I$) and **`1,179` training examples**.

- **0% host weight updates & 0% text forgetting** — both backbones remain completely frozen.
- **Beats the monolithic donor (`+10.3%`)** — grafted **`Qwen3.8-27B` (`1/3`, `12` donor layers)** reaches **`70.3%`** on strictly zero-overlap `MMAU` CORE (vs. **`60.0%`** native `36L` `Qwen2.5-Omni-3B`), and **`60.1%`** on 47-task `MMSU` with only `7` donor layers.
- **Live `Qwen4-35B-A3B` Voice-Agent with `O4` (`0.94 GB` Q8) & `0.51M` trainable params (2026-12-15)** — moving injection from `Q6 → Q2` and adding `18` learned modality-boundary soft tokens + a `Rank-32` bridge delta unlocks **unconstrained free-generation ASR (`10.3%` WER, `51/96` exact match, `96/96` ended)** and **live OpenAI `input_audio` tool calling (`75.0%` unseen-speaker noisy/stuttered tool match, `97.5%` valid `<think>` CoT, `0/15` voice prompt injection, `0/10` noise hallucination)** via Strata `SVE3`, with **zero modification to `Qwen4-35B`**.
- **The seam can be tiny and label-free** — on a sparse-MoE host, a `42.2 MB` temporal+groupwise-orthogonal bridge trained with **zero audio labels** (pure JEPA against the host's own text-side hidden states) reaches **`45.5%`** on `bench_600` (**`+2.8%`** over the in-run blind baseline) and **`59.5%`** `MMAU`, using **0–8 donor LLM layers** instead of `12`.

![Architecture Overview — Modular Split-Stream Grafting](assets/fig_overview.gif)

---

## Documentation

| Document | What is in it |
| :-- | :-- |
| **[docs/TECHNICAL_REPORT.md](docs/TECHNICAL_REPORT.md)** | The full technical record: method and notation, bridge families, write mechanisms into dense vs four-stream hyper-connection hosts, training objectives, all result tables, the **failure-mode register** (§6), reproduction requirements (§8), and open questions ranked by leverage. |
| [docs/Q4_WRITE_GATE_SPEC.md](docs/Q4_WRITE_GATE_SPEC.md) | Specification of the graft write loci on `Qwen4-35B-A3B` (additive vs replace, frozen vs trainable 4-way gate), with the acceptance tests that pin it. |
| **[STATUS.md](STATUS.md)** | **Read first.** Best measured result per benchmark (voice-agent line and graft line), the two shortcomings in real use (audio turns perturb the host's own instruction following; recognition accuracy is not yet trustable as input), the measurement caveats, and which claims we consider solid. [中文](STATUS.zh.md). |
| **[results/q4_o4_agent/AUDIO_AGENT_20261219.md](results/q4_o4_agent/AUDIO_AGENT_20261219.md)** | **Latest (2026-12-17 → 12-19)**: the paired multi-voice Breeze suite and its synthesis/admission funnel, the `32`-step adapter update (`128 → 148/152`, McNemar `p ≈ 1.1e-5`), the standalone C++/CUDA `WAV → SVE3` encoder (`1.93 GB` F16, whole-clip cosine `0.999983` vs PyTorch FP32), the `39.8×` encoder speedup (`95 ms` for a `6.62 s` clip), the `200`-item port regression, and the two reinforcement experiments on the no-tool misfire. |
| 2026-12-15 audio-Agent log (`Q6 → Q2` root cause, `18`-soft-token free generation, `O4`/`O8`/`O12` compression ablation, `56`-min noisy/stuttered SFT) | Summarised in the row above. Dated internal logs for the audio-agent line stay out of git because they hard-code our host layout; the published record is machine-independent. |
| [results/q4_aut/EXPERIMENT_LOG.md](results/q4_aut/EXPERIMENT_LOG.md) | Dated lab log (2026-12-07 → 2026-12-08): run-by-run table with metrics and checkpoint paths, `bench_600` result and inference-scale sweep tables, and the bug register as it happened. |
| [results/q4/CORE631.md](results/q4/CORE631.md) | Sparse-MoE host run record on the `631`-item CORE suite. |
| **[results/INDEX.md](results/INDEX.md)** | Index of every experiment line: dates, the question it answered, headline number, which file is the published record, which scripts generated it, what stays out of git and how to regenerate it — plus the rules a new record must follow. |
| **[RUNTIME.md](RUNTIME.md)** | The second publication track: weights + runnable encoder. Asset manifest with byte counts and SHA-256, verification numbers, how to run standalone or attach to a host engine, and the licence gate on shipping donor-derived weights. |
| [Blog write-up](https://113636xfh.github.io/technical%20summary/platonic-grafting-capabilities-between-frozen-llms/) | Accessible narrative with the visual diagnostics (242-pair heatmap, `pos=0` sink analysis, Ridge vs Orthogonal). Start here if you are not implementing. |

**Two benchmark suites, not interchangeable.** `CORE-631` scores unconstrained greedy generation, where a blind host scores `0.0%`. `bench_600` scores constrained 1-step A/B/C/D argmax, where a blind host already scores `42.7–45.2%`, so those rows are reported as `Δ` against an **in-run** blind baseline. Never compare an absolute `CORE-631` number with an absolute `bench_600` number.

### Two publication tracks

| Track | Artifact | Where |
| :-- | :-- | :-- |
| **Research** (this repository) | Mechanism, run records, scoring and training code, failure register. No weights, no binaries, no raw payload | `README.md`, [`docs/`](docs/), [`results/`](results/INDEX.md), `experiments/` |
| **Runtime & weights** | The trained adapters, the standalone `WAV → SVE3` encoder (source + binaries + GGUF package), checksums and run instructions | [`RUNTIME.md`](RUNTIME.md), [`native/o4/`](native/o4/README.md), [`weights/README.md`](weights/README.md) |

---

## Core Design: Split-Stream Surgical Grafting

Naive cross-model stitching fails on L0 embeddings (`AuT` frames sit `85°–88°` off text vocab anchors), ill-conditioned Ridge projections (weights explode `410.1%`, `<0.4%` invertibility), and incompatible `pos=0` sinks (`4,241` in `Omni` vs. `10.8–23.3` in DeltaNet) / fractured `<think>` tags.

**Split-Stream Grafting** decouples text and donor modalities in parallel lanes ($\text{Audio}[:k] \to \text{Bridge} \parallel \text{Text}[:m] \to \text{Host}[m:]$):
1. **Mid-layer Audio Lane (`O06..O12`)**: Only audio frames traverse the frozen donor's early layers (`1/6`–`1/3`), pass through **one trainable orthogonal/Stiefel bridge** ($Q^\top Q=I$), and splice into causal RoPE positions inside the host.
2. **Untouched Native Text Lane**: System prompts, `pos=0` attention sinks, `<think>\n\n</think>\n\n`, and generated tokens flow exclusively through the frozen host's own early layers—guaranteeing **0% text degradation**.
3. **Causal Ordering (`Audio → Question`)**: Placing bridged audio tokens before the text question allows every question and option token to attend back to acoustic representations across all remaining frozen host layers.

Seams are initialised in **closed form**: an orthogonal Procrustes SVD fitted on aligned *text* spans only, with no audio at all. That initialisation alone transfers — a `0`-audio graft scores `44.3%` on `bench_600` (`+0.1%` vs blind) — which is why we treat training as a `~22%` rotational correction on an inherited geometry rather than as the source of the capability.

---

## Core Results (Strictly Zero-Overlap Benchmarks)

Evaluated on our **zero-overlap `631`-item CORE suite** (`195` unseen `MMAU` + `188` 47-task `MMSU` + `200` `VoiceBench OBQA` + `30` `ASR` + `18` `Emotion`):

| Model (Frozen Host + Donor Slice) | `Overall` (`631`) | `MMAU` (`195` Unseen) | `MMSU` (`188`, 47 Tasks) | Spoken `OBQA` (`200`) | `ASR` (`30`) | `Emotion` (`18`) |
|---|---|---|---|---|---|---|
| Blind `Qwen3.5-2B` / `Qwen3.8-27B` | `0.0%` | `0.0%` | `0.0%` / `0.5%` | `0.0%` | `0.0%` | `0.0%` |
| **Native `Qwen2.5-Omni-3B`** (Full 36L Donor) | `61.5%` | `60.0%` *(520: `63.8%`)* | `59.6%` | **`62.5%`** | **`86.7%`** | `44.4%` |
| **Grafted `2B` `1/6` (`TokenDynRot`)** | `46.7%` | `57.9%` *(520: **`65.2%`**)* | `51.6%` *(470: `51.3%`)* | `25.0%` | `76.7%` | `66.7%` |
| **Grafted `27B` `1/6` (`TokenDynRot`, `6` Donor L)** | `52.8%` | `62.6%` | `59.0%` *(Reason `65.2%`)* | `31.0%` | `80.0%` | `77.8%` |
| **Grafted `27B` `1/5` (Stiefel, `7` Donor L)** | `51.0%` | `63.6%` | **`60.1%`** *(Reason `71.7%`)* | `24.0%` | `70.0%` | **`88.9%`** |
| **Grafted `27B` `1/5` (`TokenDynRot`, `7` Donor L)** | `47.9%` | `60.0%` *(Music `63.1%`)* | `45.7%` | `32.0%` | `66.7%` | `83.3%` |
| **Grafted `27B` `1/4` (Stiefel, `9` Donor L)** | `53.4%` | `61.5%` | `51.6%` | `39.5%` | `83.3%` | **`88.9%`** |
| **Grafted `27B` `1/3` (Stiefel, `12` Donor L)** | **`58.0%`** | **`70.3%`** *(`+10.3%`)* | `58.5%` *(Percep **`53.1%`**)* | **`41.0%`** | `80.0%` | `72.2%` |
| **Grafted `27B` `1/3` (`TokenDynRot`, `12` Donor L)** | `53.1%` | `69.2%` *(Music **`75.4%`**)* | `47.3%` | `36.5%` | `76.7%` | `83.3%` |
| *Sparse MoE host — static bridges, NF4 host* | | | | | | |
| **Grafted `Qwen4-35B-A3B` `1/4` (Stiefel, `9` Donor L)** | `44.5%` | `50.3%` | `50.5%` | `27.0%` | `73.3%` | `66.7%` |
| **Grafted `Qwen4-35B-A3B` `1/3` (Stiefel, `12` Donor L)** | `43.3%` | `51.3%` | `49.5%` | `24.0%` | `66.7%` | `66.7%` |
| **Grafted `Qwen4-35B-A3B` four-boundary ladder (`Q6`/`Q8`/`Q10`/`Q13`)** | **`46.3%`** | `56.9%` | `51.1%` | `26.5%` | `66.7%` | `66.7%` |

`Overall` is total correct over all `631` items of the suite. The `Qwen4-35B-A3B` rows are a different host class — a sparse MoE (`512` experts, `~3`B active) with four-stream hyper-connections and PLE/QSA sparsity, frozen in NF4, with static bridges only; run records are in [`results/q4/CORE631.md`](results/q4/CORE631.md).

At matched depth, the token-dynamic bridge and the static Stiefel bridge are **within noise on aggregate `MMAU` at `1/3`** (`69.2%` vs. `70.3%`) but **not on its internals**: the dynamic bridge lifts the acoustic-attribute slices (`Music` `75.4%` vs. `70.8%`, `Emotion` `83.3%` vs. `72.2%`) while giving back `Sound` (`63.1%` vs. `69.2%`) and `MMSU` (`47.3%` vs. `58.5%`) — it redistributes what the seam preserves rather than lifting everything. At `1/5` the trade is not even neutral: the dynamic gate *loses* `MMAU` (`60.0%` vs. `63.6%`) and `MMSU` (`45.7%` vs. `60.1%`), the same over-parameterisation signature seen on `2B`, where ~100k extra gate weights overfit `1,179` examples by epoch 2. We therefore report per-slice numbers rather than a single aggregate when comparing bridge families, and treat `TokenDynRot` as a depth-`1/3`-only variant in this series.

**A sparse MoE host is a different regime, and two of our dense-host rules stop transferring there.** `Qwen4-35B-A3B` (`512` experts, `~3`B active, four-stream hyper-connections, PLE + QSA sparsity, frozen in NF4) takes the same donor slice and the same `1,179` examples. First, **depth stops helping**: the `1/4` and `1/3` single-bridge rows differ by `1.2` points on `631` items, inside the `~2`-point standard error of one run, so the monotone "deeper boundary is better" pattern from the dense hosts does not repeat. Second, **one seam is not enough**: writing the donor into four hyper-connection boundaries at once (learned per-boundary mix scalars, initialised at `0.5`, ending at `0.506` / `0.511` / `0.517`) reaches **`46.3%`** `Overall` and **`56.9%`** `MMAU`, and the gain lands where the single boundaries were weakest (`MMAU Speech` `+13.9` over the `1/4` row) instead of spreading evenly. The best sparse-host row still sits `6.5` points below the dense `27B` rows, and two variables remain confounded in that gap: these Qwen4 bridges are static while the reference rows carry the dynamic gate, and the Qwen4 host runs in NF4.

### Small-donor + Pure JEPA on the sparse-MoE host (`bench_600`, `Δ` vs in-run blind)

The `Qwen4` line was rebuilt around two constraints: a **small** seam and **no audio labels**. Best configuration — `TemporalGroupOrth` `2L d=512` (`8.95M`, `42.2 MB`, i.e. **32× smaller** than the `1.34 GB` bridges above), `Q6` four-stream replace + `Q8/Q10/Q13` add with a trainable 4-way write gate, pure-JEPA objective at host `L36 (−4)`, donor slice `O08`:

| Configuration | Bridge | Donor LLM L | `bench_600` Overall (`Δ`) | `MMAU` (`Δ`) | `MMSU` (`Δ`) |
| :-- | :--: | :--: | :--: | :--: | :--: |
| **`O08` TGO 2L + Q6-replace + trainable gate @`0.5x`** | `42.2 MB` | `8` | **`45.5%` (`+2.8%`)** | **`59.5%` (`+5.5%`)** | `49.5%` (`+3.0%`) |
| `O04` same recipe @`0.75x` | `42.2 MB` | `4` | `45.0%` (`+1.0%`) | `60.5%` (`+5.0%`) | `47.0%` (`−1.0%`) |
| `AuT 0L` TGO 2L JEPA @`0.75x` | `42.2 MB` | **`0`** | `44.3%` (`+0.8%`) | `58.5%` (`+6.0%`) | `47.0%` (`−3.5%`) |
| `O04` zero-audio Procrustes only @`0.75x` | `42.2 MB` | `4` | `44.3%` (`+0.1%`) | `55.0%` (`−1.5%`) | `50.0%` (`+1.5%`) |

Two findings from this line are load-bearing and documented in [docs/TECHNICAL_REPORT.md](docs/TECHNICAL_REPORT.md) §5–§6: **pure JEPA strictly beats next-token SFT, replicated twice** (one gentle SFT epoch on an already well-aligned seam dropped `bench_600` from `44.2%` to `39.2%`), and **constrained multiple-choice scoring hid a real bug** that only true free-run generation exposed (additive `Q6` write leaving `L0..L5` placeholder residue).

### Latest Breakthrough (2026-12-15): `Qwen4-35B` `Q2` Boundary Soft Tokens + `O4` Live Voice-Agent (`SVE3`)

Moving the 4-stream HC replacement from `Q6` to **`Q2`** and wrapping uncompressed **`Qwen2.5-Omni-3B O4`** (`0.94 GB` Q8, `-39.6%` smaller than `O12`) audio frames with **18 learned boundary soft tokens** + a **`0.51M`-param** bridge delta (`Rank-32` + zero-init depthwise `Conv1d`) unlocked unconstrained free generation and native Qwen4 Agent tool calling (`<think>` + XML `<tool_call>`), trained in **56.1 min** with **0 host weights updated**:

| Evaluation Suite | Metric | `O4` Voice-Agent (`0.51M` params) | Notes |
|---|---:|---:|---|
| **96 Held-Out L2-ARCTIC Free-Gen ASR** | Exact / **WER ↓** | **`51/96 (53.1%)` / `10.3%`** | `96/96` ended (beats `O12` 32-step `17.7%` WER) |
| **40 Unseen-Speaker Noisy/Stuttered Commands** | Tool Match / `<think>` CoT | **`30/40 (75.0%)` / `39/40 (97.5%)`** | Cloned Breeze-TTS-2 voices + electrical hum + ambient noise |
| **15 Same-Audio Disambiguation Pairs** | False `<tool_call>` ↓ | **`0/15 (0.0%)`** | No tool calls in these 15 trials |
| **10 Pure Noise / Electrical Hum Clips** | False `<tool_call>` ↓ | **`0/10 (0.0%)`** | Zero hallucinated tool calls |
| **Live Strata `SVE3` OpenAI API** | End-to-end latency | **`1.5–3.9s`** | `1,141 tok/s` prefill, `76–82 tok/s` decode, text regression pending |

Full details, training curve, and live API transcripts: [results/q4_o4_agent/AUDIO_AGENT_20261219.md](results/q4_o4_agent/AUDIO_AGENT_20261219.md). The `2026-12-19` native-encoder path replaced the PyTorch audio process: `95 ms` median encode of a `6.62 s` clip on a V100 and `643 ms` end-to-end for a short answer, with `0` host weights changed.

---

## Repository Contents

- `bridge.py` — `OrthogonalBridge` ($SO(d)$ & Stiefel $V_{d_{in}}(\mathbb{R}^{d_{out}})$), `TokenDynOrthBridge` (rank-64 Lie gate), and closed-form SVD Procrustes initializer.
- `graft_models.py` — Minimal Split-Stream forward utilities (`extract_donor_audio`, RoPE-gapped `run_host_prefix`, and `run_host_posterior`).
- `train_split_graft.py` — End-to-end trainer (Procrustes pure-text fit → donor feature cache → frozen host SFT on the bridge alone).
- `infer_graft.py` — Single-clip greedy inference demo.
- `graft_qwen4.py` — `Qwen4-35B-A3B` (`hc_count=4`) graft runner: treats the inter-layer residual state as a flat `4 × 2048` bundle, guards placement (PLE sits in decoder layer 1; QSA indexes every 4th token, so audio spans are kept 4-aligned), and writes the graft at a decoder-layer entry.
- `q4_multi.py`, `q4_procrustes.py`, `q4_train.py`, `q4_eval_core.py`, `q4_eval_all.py` — The sparse-MoE host path: multi-boundary static graft (four Stiefel bridges fitted jointly, ladder write with one learned scalar per boundary, audio rows identity-skipped below the first boundary), Procrustes initialisation against cached donor features, seam training, and the `631`-item CORE runners (left-padded generation batches plus a batch-invariance check before scoring).
- `hyperconn_bridge.py` — Four-stream (hyper-connection) bridge classes and placement guards. The companion helper that reuses the host's own frozen 4-way `block_inject` gate (zero-bundle fallback) is part of the write-gate work still in progress and is not in this snapshot; the design and its CPU acceptance criteria are in [docs/Q4_WRITE_GATE_SPEC.md](docs/Q4_WRITE_GATE_SPEC.md).
- `temporal_group_bridge.py` — `TemporalGroupOrth`: shared per-clip temporal context mixer + groupwise orthogonal rotation (`8.95M` params / `42.2 MB` at `2L d=512`).
- [`native/o4/`](native/o4/README.md) — Standalone C++/CUDA `WAV → SVE3` audio encoder (no PyTorch, no tokenizer, no ggml): GGUF package format, exporter, packer, numerical verifier, and a `worker.py` resident-subprocess wrapper. CPU (AVX2/FMA) and CUDA backends.
- `ple_disk_table.py`, `q4_nf4_experts.py` — Disk-resident PLE n-gram table (the `~38 GiB` embedding does not fit in host RAM on a 40 GB VM) and NF4 expert storage that still yields routed input gradients.
- `tests/test_hyperconn.py` — CPU acceptance tests: seam invariants, write loci, and frozen-gate routing.
- **Not in this snapshot yet:** the small-donor drivers (donor feature extraction, the text-only Procrustes fit, pure-JEPA and joint-objective training, `bench_600` constrained scoring with its inference-scale sweep, and the free-generation probe). Their **run records** are committed under [`results/q4_aut/`](results/q4_aut/), and [docs/TECHNICAL_REPORT.md](docs/TECHNICAL_REPORT.md) §6 documents the failure modes they exposed. The multi-GPU training infrastructure behind the 35B-host runs is outside this repository.
- [`experiments/`](experiments/) — Organized experiment drivers:
  - `experiments/q4_o4_agent/` — `O4` Voice-Agent data synthesis (Breeze-TTS-2 multi-voice cloning + realistic noise + On-Policy Qwen4 distillation), 1-hour SFT trainer, fast evaluator, and long-CoT multi-turn audio-analysis generator.
  - `experiments/q4_audio_soft_token/` — `Q2` 18-soft-token free-generation scripts and `O4`/`O8`/`O12` layer compression ablation.
  - `experiments/q4_text_diagnostic/` — `Q6`/`Q4`/`Q2` injection depth, 4-stream HC, MoE routing replay, and Procrustes/Rank-64 geometry diagnostics.
  - `experiments/q4_aut_legacy/` — Earlier `AuT` / `Omni` `Q6` JEPA & VJP drivers.
- [`docs/`](docs/) — Technical report, write-gate spec (see [Documentation](#documentation) above).
- [`results/`](results/INDEX.md) — Start at [`results/INDEX.md`](results/INDEX.md): which line produced which record, what is published and what stays local. Published records: `eval_27b_*_tokendyn_core631.json` (dense hosts), [`results/q4/`](results/q4/) (sparse-MoE CORE), [`results/q4_aut/`](results/q4_aut/) (small-donor JEPA line), [`results/q4_o4_agent/AUDIO_AGENT_20261219.md`](results/q4_o4_agent/AUDIO_AGENT_20261219.md) (voice-agent suite, native encoder, speed, no-tool misfire).
- [`weights/`](weights/README.md) — Download instructions for the pretrained `2B` (`48.9 MB`) and `27B` (`220.1 MB`) bridges from [Release `v0.1.0`](https://github.com/113636xfh/platonic-grafting/releases/tag/v0.1.0) and the `Qwen4-35B-A3B` bridges (`335 MB` x2, `1.34 GB`) from [Release `v0.2.0`](https://github.com/113636xfh/platonic-grafting/releases/tag/v0.2.0), plus the licence note that all of them were fitted against a research-licensed donor. The voice-agent adapters and native runtime assets are manifested in [`RUNTIME.md`](RUNTIME.md).

---

## Quickstart

### 1. Install
```bash
pip install -r requirements.txt
```

### 2. Download Pretrained Checkpoints & Run Inference (`Qwen3.5-2B` or `Qwen3.8-27B`)
Download either pretrained checkpoint from [GitHub Release `v0.1.0`](https://github.com/113636xfh/platonic-grafting/releases/tag/v0.1.0) into `weights/`:
```bash
# 2B (6 donor layers, TokenDynRot, 48.9 MB)
curl -L -o weights/q35_2b_1_6_tokendyn_O06_Q04.pt \
  https://github.com/113636xfh/platonic-grafting/releases/download/v0.1.0/q35_2b_1_6_tokendyn_O06_Q04.pt

python infer_graft.py \
  --ckpt weights/q35_2b_1_6_tokendyn_O06_Q04.pt \
  --audio path/to/clip.wav \
  --question "What sound is heard in this audio?"

# 27B (12 donor layers, Stiefel 2048->5120, loads 4-bit NF4 on 1x 24 GB GPU, 220.1 MB)
curl -L -o weights/q38_27b_1_3_O12_Q21_ep1.pt \
  https://github.com/113636xfh/platonic-grafting/releases/download/v0.1.0/q38_27b_1_3_O12_Q21_ep1.pt

python infer_graft.py \
  --ckpt weights/q38_27b_1_3_O12_Q21_ep1.pt \
  --audio path/to/clip.wav \
  --question "What sound is heard in this audio?"
```
*(Loads `Qwen/Qwen2.5-Omni-3B` and `Qwen/Qwen3.5-2B` or `Qwen/Qwen3.8-27B` from HuggingFace by default; pass `--donor_id` / `--host_id` for local model folders.)*

### 3. Train a Split-Stream Bridge (`2B` or `27B`)
Prepare train/eval JSONL files matching `example_data/sample_manifest.jsonl`:
```jsonl
{"audio_path": "/path/to/audio.wav", "question": "...", "answer": "..."}
```
Run **`Qwen3.5-2B` (`1/6`, `TokenDynRot`)**:
```bash
python train_split_graft.py \
  --host 2b --depth 1/6 --dynrot --epochs 1 \
  --train_jsonl train.jsonl --eval_jsonl eval.jsonl \
  --out weights/q35_2b_custom.pt
```
Run **`Qwen3.8-27B` (`1/3` Stiefel, 4-bit NF4 on 1× 24 GB GPU)**:
```bash
python train_split_graft.py \
  --host 27b --depth 1/3 --epochs 1 \
  --train_jsonl train.jsonl --eval_jsonl eval.jsonl \
  --out weights/q38_27b_1_3_custom.pt
```

### 4. Sparse-MoE host (`Qwen4-35B-A3B`)
Start from [`docs/TECHNICAL_REPORT.md`](docs/TECHNICAL_REPORT.md) §8.2 for the stage order (donor extraction → text-only Procrustes initialisation → pure-JEPA seam training → `CORE-631` / `bench_600` / free-generation scoring) and §8.4 for the measurement discipline required to reproduce the numbers (in-run blind baseline, left-padded generation, logged injection scale `s`, three-way scoring).

---

## Acknowledgements & License

Inspired by **The Platonic Representation Hypothesis** (Huh et al., 2024), **Plato's Key** (Cheng et al., Stanford Hazy Research, 2026), and Jackie (`@latakian_`, Dec 2026). Narrative write-up with figures: [113636xfh.github.io](https://113636xfh.github.io/technical%20summary/platonic-grafting-capabilities-between-frozen-llms/); full technical record: [docs/TECHNICAL_REPORT.md](docs/TECHNICAL_REPORT.md).

Released under the [MIT License](LICENSE).
