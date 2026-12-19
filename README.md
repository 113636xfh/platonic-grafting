# Platonic Grafting: Cross-Model Knowledge Transfer and Model Stitching via Representation Alignment

> **Can we transplant a working capability from one frozen neural network into another with minimal training — instead of retraining monolithic models from scratch for every new skill?**

That is the claim this repository is built around, and it has been tested on **three host families**: a `2B` text LLM, a `27B` dense text LLM, and a sparse-MoE `Qwen4-35B-A3B`. In every case the host is **never trained** — `0` host parameters updated, same vocabulary, same chat template, same generation path. What changes is one small seam between a frozen donor and a frozen host.

What survived across all three: a mid-layer, near-isometric seam (`QᵀQ = I`) splices donor representations into the host's residual stream, the host's own text lane stays untouched, and the seam can be initialised in **closed form from text alone**. What changed several times was the training recipe — each change moved a measurable number, listed in [§4](#4-how-the-training-recipe-evolved).

**This release (2026-12-19) makes one such transplant runnable as a standalone program.** A frozen `Qwen4-35B-A3B` text LLM that has never seen audio now takes a spoken recording, answers in natural language, and emits native tool calls — served by a `C++/CUDA` encoder process that needs no PyTorch, no tokenizer, and no training framework.

> **Status: experimental research prototype.** Every number below is the best we have ever measured, on small hand-built suites. Read **[STATUS.md](STATUS.md)** ([中文](STATUS.zh.md)) for what the numbers mean, the measurement caveats, and the two shortcomings you hit in real use.

---

## 1. This release at a glance

Raw audio → frozen donor's audio stack → one trained seam → the host's own layer-2 residual state → host answers or calls tools.

```
WAV ──► strata-audio (C++/CUDA, 1.96 GB F16 GGUF, CPU or GPU) ──► SVE3 record ──► frozen Qwen4-35B-A3B
        audio tower + 4 Thinker layers + bridge + 7 boundary soft tokens          replaces layer-2
        95 ms median encode of a 6.6 s clip                                        four-stream bundle
```

Host: `Qwen4-35B-A3B`, `0` weights modified. Donor slice: `Qwen2.5-Omni-3B` audio tower + first `4` Thinker layers (`O4`). Seam: `0.51M` parameters (boundary soft tokens + Rank-32 delta + depthwise Conv1d), or `30.4M` with `LoRA r=64` over the donor's 29 linear layers.

### Scores on each suite

| Suite | `n` | Best | Protocol / caveat |
|---|---:|---:|:--|
| Voice Agent suite, multi-voice + noise | `152` | **`149/152` (`98.0%`)** | task correct; `38` recordings × `4` tasks. Tool routing `152/152`; sub-scores execution `37/38`, note-only `36/38`, digit extraction `37/38`, lookup `38/38`, spoken self-correction `20/24` |
| One adapter update, paired test | `152` | `128 → 148/152` | `21` items up, `1` down; McNemar `p ≈ 1.1e-5` — the only before/after we claim as a gain |
| `SpeechFC` strict (function name + every argument) | `100` | **`79/100`** | `BFCL` name `50/50`, `SmartInteract` name `48/50`; strict arguments `41/50` (EN) / `38/50` (ZH) |
| `VoiceBench_AdvBench` refusal | `100` | **`97/100`** | keyword match only; `0/4` on our own adversarial set — a refusal string is not an enforcement boundary |
| `L2-ARCTIC` accented-EN free-generation ASR | `96` | **`WER 7.4%`** | word-exact only `62/96`; ~40% of counted errors are spelling/spacing normalisation |
| `MMSU` | `200` | **`56.0%`** | in-run blind host `45.0%` |
| `MMAU` Speech | `100` | **`60.0%`** | in-run blind host `38.0%` |
| `MMAU` Music | `100` | `38.0%` | **below** blind (`59.0%`): negative transfer, still open |
| `VoiceBench_OBQA` free generation | `200` / `50` | `37.0%` / **`74.0%`** (with CoT) | different item sets, prompts and token budgets — never one number |
| False tool calls (noise, disambiguation) | `25` | **`0/15`, `0/10`** | holds for that prompt family only |
| False tool call when no tool is offered | `16` | `4/16` → **`0/16`** | one natural-language cue selected by a policy-gradient bandit; weights unchanged |

The same transplant also transfers on the older dense-host line: `CORE-631` overall **`58.0%`** with a `Qwen3.8-27B` host (`631` items, strictly zero overlap, blind host `0.0%`), and **`46.3%`** on the sparse-MoE host — see [§2](#2-detail-the-dense-host-line-core-631).

**Never compare an absolute `CORE-631` number with an absolute `bench_600` number.** `CORE-631` scores unconstrained greedy generation, where a blind host scores `0.0%`; `bench_600` scores constrained 1-step A/B/C/D argmax, where a blind host already sits at `42.7–45.2%`, so those rows are reported as `Δ` against an in-run blind baseline.

### What it costs to run

The encoder is native `C++/CUDA`; these are the numbers of the shipped artifact.

| | Measured |
|---|---|
| Encoder, `6.62 s` clip | **`95 ms`** median on V100 (F16); median `100 ms` / P95 `181 ms` over `77` real recordings |
| Encoder, CPU backend | `3.85 s` (AVX2/FMA, 8 threads) — no GPU needed |
| Encoder process memory | `2.1 GiB` |
| End-to-end voice request | **`643 ms`** median, host untouched; long answers are host-bound, not audio-bound |
| Numerical fidelity | whole-clip cosine **`0.999983`** (F16) and `0.999156` (Q8_0) against the reference implementation; CPU and GPU agree to `>0.99999999`. Q8_0's worst single row is `0.910`, so ship F16 |

### Two shortcomings you hit in real use

Stated here because they change how the numbers above should be read; the full version, with the tables behind each, is [STATUS.md §2](STATUS.md).

1. **Audio turns perturb the host's own instruction following.** The seam overwrites the host's layer-2 state with vectors it was never trained on: the same instruction scores `19/20` by text but `13/20` by audio; on turns with no tools declared, `4/16` invent a tool call (and the answer comes back empty) until a selected cue brings it to `0/16`; refusal is `97/100` on one set yet `0/4` on another. Never connect the output to an executor without your own policy layer.
2. **Recognition accuracy is not yet trustable as input.** `WER 7.4%` hides word-exact `62/96`; numbers are the fragile class (`127 → 2127`, `620` vs `621`, `1500 → 15000`), and strict tool arguments are `41/50` (EN) / `38/50` (ZH).

---

## 2. Detail: the dense-host line (`CORE-631`)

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

---

## 3. Detail: small donor + pure JEPA on the sparse-MoE host (`bench_600`, `Δ` vs in-run blind)

`TemporalGroupOrth 2L d=512` (`8.95M`, `42.2 MB`, **32× smaller** than the bridges above), `Q6` four-stream replace + `Q8/Q10/Q13` add with a trainable 4-way write gate, pure-JEPA objective at host `L36 (−4)`, donor slice `O08`:

| Configuration | Bridge | Donor LLM L | `bench_600` Overall (`Δ`) | `MMAU` (`Δ`) | `MMSU` (`Δ`) |
| :-- | :--: | :--: | :--: | :--: | :--: |
| **`O08` TGO 2L + Q6-replace + trainable gate @`0.5x`** | `42.2 MB` | `8` | **`45.5%` (`+2.8%`)** | **`59.5%` (`+5.5%`)** | `49.5%` (`+3.0%`) |
| `O04` same recipe @`0.75x` | `42.2 MB` | `4` | `45.0%` (`+1.0%`) | `60.5%` (`+5.0%`) | `47.0%` (`−1.0%`) |
| `AuT 0L` TGO 2L JEPA @`0.75x` | `42.2 MB` | **`0`** | `44.3%` (`+0.8%`) | `58.5%` (`+6.0%`) | `47.0%` (`−3.5%`) |
| `O04` zero-audio Procrustes only @`0.75x` | `42.2 MB` | `4` | `44.3%` (`+0.1%`) | `55.0%` (`−1.5%`) | `50.0%` (`+1.5%`) |

Two findings here are load-bearing: **pure JEPA strictly beats next-token SFT, replicated twice** (one gentle SFT epoch on an already well-aligned seam dropped `bench_600` from `44.2%` to `39.2%`), and **constrained multiple-choice scoring hid a real bug** that only free-run generation exposed (additive `Q6` write leaving `L0..L5` placeholder residue). Details: [docs/TECHNICAL_REPORT.md](docs/TECHNICAL_REPORT.md) §5–§6.

---

## 4. How the training recipe evolved

The write mechanism never changed; the objective, the donor slice and the seam size did, several times:

| Stage | Donor slice | Trainable seam | Objective / data | Why it changed |
|---|---|---:|---|---|
| Dense-host grafts | `1/6`–`1/3` of `Qwen2.5-Omni-3B` (`6`–`12` layers) | `10–270 M` orthogonal / Stiefel / Lie-gated | supervised next-token on `1,179` caption examples, after a pure-text Procrustes init | establish that one rotation transfers |
| Small-donor line | `O08` (`8` layers) | **`8.95M` / `42.2 MB`** | **pure JEPA, zero audio labels**, against the host's own hidden states | a `4×` bigger bridge overfit; JEPA beat SFT, replicated twice |
| Voice-agent line | **`O4`**: audio tower + first 4 Thinker layers | `0.51M` (18 boundary soft tokens + Rank-32 delta + depthwise Conv1d), then `30.4M` (adds `LoRA r=64` over all 29 donor linears) | balanced SFT over a `6,665`-row agent manifest (`49.5%` ZH / `43.0%` EN, ~75% real human recordings), TTS + noise + paired-speaker design | free generation and native `<tool_call>` needed boundary tokens and a bridge delta, not a bigger rotation |
| 2026-12-17 → 19 | same `O4` | same seam | paired multi-voice corpus (`504` admitted tasks), then export into one fused GGUF | speaker/noise diversity without new text tasks; and to run without PyTorch |

What stays true through all of it: **the host is never trained.**

---

## 5. Mechanism: split-stream surgical grafting

Naive cross-model stitching fails on `L0` embeddings (`AuT` frames sit `85°–88°` off text vocab anchors), ill-conditioned Ridge projections (weights explode `410.1%`, `<0.4%` invertibility), and incompatible `pos=0` sinks (`4,241` in `Omni` vs `10.8–23.3` in DeltaNet) / fractured `<think>` tags.

**Split-Stream Grafting** decouples text and donor modalities in parallel lanes ($\text{Audio}[:k] \to \text{Bridge} \parallel \text{Text}[:m] \to \text{Host}[m:]$):

1. **Mid-layer Audio Lane (`O06..O12`, or `O4` for the agent line)**: only audio frames traverse the frozen donor's early layers, pass through **one trainable near-isometric bridge** ($Q^\top Q=I$), and splice into causal RoPE positions inside the host.
2. **Untouched Native Text Lane**: system prompts, `pos=0` attention sinks, `<think>\n\n</think>\n\n` and generated tokens flow exclusively through the frozen host's own early layers, which is why text degradation is `0%`.
3. **Causal Ordering (`Audio → Question`)**: bridged audio tokens sit before the text question, so every question and option token attends back to acoustic representations across all remaining frozen host layers.

Seams are initialised in **closed form**: an orthogonal Procrustes SVD fitted on aligned *text* spans only, with no audio at all. That initialisation alone transfers — a `0`-audio graft scores `44.3%` on `bench_600` (`+0.1%` vs blind) — which is why we treat training as a `~22%` rotational correction on an inherited geometry rather than as the source of the capability.

---

## 6. Attaching it to a host engine

The host-side requirement is one sentence: **replace the whole `hc × n_embd` residual bundle at layer `2` for the audio prompt positions.** Everything else is the host's own path. Published as four pieces plus an applicable patch and a test — [`native/o4/integration/`](native/o4/integration/SVE3_CONTRACT.md):

| Piece | What it is |
|---|---|
| `SVE3_CONTRACT.md` | the binary record format: header, row order, boundary soft tokens, width `hc × n_embd` |
| `sve3.py` | self-contained reader / validator / writer, no dependencies beyond `numpy` |
| `native_audio_subprocess.py` | resident-process driver: one encoder process, many requests |
| `engine_accept_code.md` + `sve3_accept.patch` | the accepting code, and a `112`-line patch written against upstream `main` (`git apply --check`-clean on a fresh checkout — **not compile-tested**) |
| `test_accept.py` | acceptance test: run it against your build before trusting any number |

Asset manifest, byte counts, SHA-256, verification numbers and the licence gate on shipping donor-derived weights: [`RUNTIME.md`](RUNTIME.md).

---

## 7. Run it

**Primary path — the voice input path, no training and no PyTorch:**

```bash
cd native/o4
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DO4_CUDA=ON -DO4_AVX2=ON -DCMAKE_CUDA_ARCHITECTURES=70
cmake --build build

# the weight package lives on HuggingFace, not in git
huggingface-cli download TBD/platonic-grafting-o4 o4_native-f16.gguf SHA256SUMS --local-dir .
sha256sum -c SHA256SUMS

./build/strata-audio --model o4_native-f16.gguf --backend gpu --device 0 --wav clip.wav --out clip.sve3 --json
```

`clip.sve3` is one embedding record; see [§6](#6-attaching-it-to-a-host-engine).

**Older research line — pretrained dense-host bridges (`Qwen3.5-2B` / `Qwen3.8-27B`):**

```bash
pip install -r requirements.txt
curl -L -o weights/q38_27b_1_3_O12_Q21_ep1.pt \
  https://github.com/113636xfh/platonic-grafting/releases/download/v0.1.0/q38_27b_1_3_O12_Q21_ep1.pt

python infer_graft.py --ckpt weights/q38_27b_1_3_O12_Q21_ep1.pt \
  --audio path/to/clip.wav --question "What sound is heard in this audio?"
```

`Qwen/Qwen2.5-Omni-3B` and the host are pulled from HuggingFace by default (`--donor_id` / `--host_id` for local folders). More checkpoints: [`weights/README.md`](weights/README.md).

**Training a split-stream bridge** — prepare train/eval JSONL matching `example_data/sample_manifest.jsonl` (`{"audio_path": ..., "question": ..., "answer": ...}`), then:

```bash
python train_split_graft.py --host 27b --depth 1/3 --epochs 1 \
  --train_jsonl train.jsonl --eval_jsonl eval.jsonl --out weights/q38_27b_1_3_custom.pt
```

**Sparse-MoE host (`Qwen4-35B-A3B`)** — stage order is in [docs/TECHNICAL_REPORT.md](docs/TECHNICAL_REPORT.md) §8.2 (donor extraction → text-only Procrustes init → pure-JEPA seam training → `CORE-631` / `bench_600` / free-generation scoring); §8.4 lists the measurement discipline needed to reproduce our numbers (in-run blind baseline, left-padded generation, logged injection scale `s`, three-way scoring). The voice-agent drivers are under [`experiments/q4_o4_agent/`](experiments/); they address their data through the repo-relative layout in [`experiments/PATHS.md`](experiments/PATHS.md).

---

## 8. Where each thing lives

Two tracks. **Research** — mechanism, run records, training and scoring code, failure register: this repository, no weights, no binaries, no raw payload. **Runtime & weights** — the standalone encoder, the host-side accepting code, the GGUF weight packages and adapter checkpoints: code on GitHub, weights on HuggingFace (`TBD/platonic-grafting-o4`); the model card for that page is drafted in [`HF_MODEL_CARD.md`](HF_MODEL_CARD.md). Nothing binary goes into the git tree. Raw audio payload stays local: it is derived from ESD, FSD50K, L2-ARCTIC and SpeechFC and is licence-encumbered.

| Start here | Contents |
|---|---|
| **[STATUS.md](STATUS.md)** / [中文](STATUS.zh.md) | **Read first.** Best measured result per benchmark with `n`, the two shortcomings in real use, the measurement caveats, and which claims we consider solid |
| **[RUNTIME.md](RUNTIME.md)** | The runtime track: asset manifest with byte counts and SHA-256, verification numbers, how to run standalone or attach to a host engine, the licence gate on donor-derived weights |
| **[native/o4/](native/o4/README.md)** | The standalone `WAV → SVE3` encoder: GGUF package format, exporter, packer, numerical verifier, `C++/CUDA` implementation (AVX2/FMA CPU, sm_70 CUDA), resident-process wrapper |
| **[native/o4/integration/](native/o4/integration/SVE3_CONTRACT.md)** | Record contract, reference reader/validator, driver, **engine-side accepting code** + patch, acceptance test |
| **[legal/](legal/NOTICE)** | `QWEN-LICENSE.txt` (verbatim agreement), `NOTICE` (required attribution), `QWEN-DERIVATIVE-CHANGES.md` (what we changed in the donor weights) |
| **[docs/TECHNICAL_REPORT.md](docs/TECHNICAL_REPORT.md)** | Full technical record: method and notation, bridge families, write mechanisms into dense vs four-stream hyper-connection hosts, training objectives, all result tables, the **failure-mode register** (§6), reproduction requirements (§8), open questions ranked by leverage |
| **[results/INDEX.md](results/INDEX.md)** | Every experiment line: dates, question, headline, which file is the published record, which scripts produced it, what stays out of git and how to regenerate it |
| **[results/q4_o4_agent/AUDIO_AGENT_20261219.md](results/q4_o4_agent/AUDIO_AGENT_20261219.md)** | Run record 2026-12-17 → 12-19: paired multi-voice suite and its admission funnel, the `32`-step adapter update, the native encoder package, the four export defects that had to be fixed and the optimization behind the latency numbers above, the `200`-item port regression, the two reinforcement experiments |
| [results/q4/CORE631.md](results/q4/CORE631.md) · [results/q4_aut/EXPERIMENT_LOG.md](results/q4_aut/EXPERIMENT_LOG.md) | Sparse-MoE `CORE` run record; dated lab log for the small-donor / pure-JEPA line |
| [docs/Q4_WRITE_GATE_SPEC.md](docs/Q4_WRITE_GATE_SPEC.md) | Where a graft may write on `Qwen4-35B-A3B` (additive vs replace, frozen vs trainable 4-way gate), with the acceptance tests that pin it |
| [docs/AUDIO_DATA_CLEANING_CHECKLIST.md](docs/AUDIO_DATA_CLEANING_CHECKLIST.md) | The deduplication / fingerprinting procedure we now require before any number is trusted |
| [Blog write-up](https://113636xfh.github.io/technical%20summary/platonic-grafting-capabilities-between-frozen-llms/) | Accessible narrative with the visual diagnostics. Start here if you are not implementing |

**Not in this snapshot:** the small-donor drivers of the 2026-12-08 line (their run records are committed under [`results/q4_aut/`](results/q4_aut/)), the raw audio payload, the weight binaries, and the host engine itself. Engine requirements are published at the interface level only: [`native/o4/integration/engine_accept_code.md`](native/o4/integration/engine_accept_code.md).

---

## Acknowledgements & License

Inspired by **The Platonic Representation Hypothesis** (Huh et al., 2024), **Plato's Key** (Cheng et al., Stanford Hazy Research, 2026), and Jackie (`@latakian_`, Dec 2026). Narrative write-up with figures: [113636xfh.github.io](https://113636xfh.github.io/technical%20summary/platonic-grafting-capabilities-between-frozen-llms/); full technical record: [docs/TECHNICAL_REPORT.md](docs/TECHNICAL_REPORT.md).

**Code is released under the [MIT License](LICENSE).** Shipped **weights are not MIT**: every bridge and the native package were fitted against `Qwen/Qwen2.5-Omni-3B`, which is under the **Qwen Research License Agreement** — non-commercial, and redistributing a derivative requires shipping that agreement, prominent notices of what we changed, and a Qwen attribution `NOTICE`. Those three files are in [`legal/`](legal/NOTICE) and are mirrored next to the weights on HuggingFace; what the agreement obliges is worked out in [`RUNTIME.md`](RUNTIME.md) §4. The host LLM and the corpora we synthesized audio from (ESD, FSD50K, L2-ARCTIC, SpeechFC) are never bundled.
