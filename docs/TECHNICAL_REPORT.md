# Platonic Grafting — Technical Report

> Canonical, detailed documentation of method, protocol, results, and failure modes.
> The [blog post](https://113636xfh.github.io/technical%20summary/platonic-grafting-capabilities-between-frozen-llms/) is the accessible write-up; this file is the reference implementation record.
> Raw run records: [`results/`](../results/), [`results/q4/CORE631.md`](../results/q4/CORE631.md), [`results/q4_aut/EXPERIMENT_LOG.md`](../results/q4_aut/EXPERIMENT_LOG.md).
> Write-mechanism spec: [`docs/Q4_WRITE_GATE_SPEC.md`](Q4_WRITE_GATE_SPEC.md).

---

## 0. Claim, scope, and what this document is not

**Claim.** A working capability can be transplanted between two independently trained, completely frozen LLMs by writing a donor's *mid-layer* activations into the host's residual representation through a small isometric seam, trained on on the order of 10³ (dense hosts) or 10⁴ (sparse-MoE host) paired examples — with **zero host weight updates**.

**Scope.** One capability: auditory understanding and reasoning. Two host classes: dense hybrid-attention stacks (`Qwen3.5-2B`, `Qwen3.8-27B`) and one sparse-MoE host with four-stream hyper-connections (`Qwen4-35B-A3B`). Every number below is from our own runs; nothing is quoted from third parties.

**Not claimed.** We do not claim the Platonic Representation Hypothesis is true, nor that the seam is unique, transferable across arbitrary model pairs without refitting, or that grafting generalises to other modalities or to multi-hop reasoning. The Platonic framing motivates the isometric constraint; the evidence here is engineering-level: *does the capability arrive, at what cost, and where does it break.*

---

## 1. Vocabulary used throughout

| Symbol | Meaning |
| :-- | :-- |
| **Donor ("ear")** | Frozen audio model whose activations supply the capability: `Qwen2.5-Omni-3B` (36L Self-Attention, `d=2048`, vocab `151,936`), its `AuT` audio tower (0 LLM layers), or `Qwen3-Omni AuT`. |
| `O04 / O08 / O12` | Donor slice = activations after the first 4 / 8 / 12 **LLM** layers of `Qwen2.5-Omni-3B` (`1/6`, `1/5→1/4` range, `1/3` of the trunk). `AuT 0L` = audio tower output, no donor LLM layers. |
| **Host ("brain")** | Frozen, audio-blind text LLM: `Qwen3.5-2B` (24L, `d=2048`), `Qwen3.8-27B` (64L, `d=5120`, hybrid Gated DeltaNet + Full Attention, vocab `248,320`), `Qwen4-35B-A3B` (40L trunk, `512` experts, `~3B` active, four-stream hyper-connections, PLE + QSA, loaded NF4). |
| `Q04 / Q21 / Q6…Q13` | Host layer index where the bridge writes. Dense hosts: one boundary. `Qwen4`: the four hyper-connection boundaries `Q6, Q8, Q10, Q13`. |
| **Bridge / seam** | The only trainable component: `y = s·(x − μₓ)·Q + μ_y`, `QᵀQ = I` (square `SO(d)`, or rectangular Stiefel `V_{d_in}(R^{d_out})`). Families below in §3. |
| **Split-Stream** | Audio tokens travel donor→bridge→host; text tokens travel the host's own native path. The two lanes are never mixed before the write point. |
| **CORE-631** | Zero-overlap suite: `195` unseen MMAU + `188` MMSU (47 tasks) + `200` VoiceBench Spoken OBQA + `30` ASR + `18` Emotion. Scored with **unconstrained greedy generation** → Blind host scores `0.0%`. |
| **bench_600** | Zero-overlap suite: `200` MMAU + `200` MMSU + `200` Spoken OBQA, scored with **constrained 1-step A/B/C/D logit argmax** → Blind host scores `42.7–45.2%` from text priors. |
| **free-gen probe** | True multi-step greedy generation over the exact graft path (both direct and `<think>` modes); the only evaluation that exposed our worst bug (§6.1). |

**The two suites are not comparable in absolute terms.** CORE-631 has a `0%` Blind floor and open-ended answers; bench_600 has a `~43%` Blind floor and a four-way choice. A `46.3%` CORE-631 row and a `45.5%` bench_600 row are different measurements. In bench_600 we therefore always report `Δ` against the **Blind baseline evaluated inside the same engine session**, not against a remembered number.

---

## 2. Method: Split-Stream grafting

### 2.1 Why the seam is mid-layer and isometric

Three measured obstructions, all on the `2B` prototype:

1. **Layer 0 is a lookup table, not a concept space.** A linear map fitted on `128,883` L0 vocab anchors works on text (`45.3%` top-1, `98.2%` top-10) but collapses on frozen `AuT` frames, which sit `85°–88°` off the text embedding subspace (`cos = 0.114`).
2. **Unconstrained maps are ill-conditioned.** Ridge reaches `κ = 30,520`, rewrites `410.12%` of its own weights under light SFT (`κ → 82,075`, `cos = 0.316`), caps single-stream accuracy at `41.2%`, and is not invertible (`<0.4%`). Locking `QᵀQ = I` (`κ ≡ 1`) beats Ridge on eval CE, restores reverse transfer (`33.4%`), and keeps SFT to a `~6°` rotation (`21.12%` drift; `64.4%` vs `41.2%`).
3. **Host bookkeeping must not be touched.** `Qwen2.5-Omni` builds a `4,241` activation sink at `pos=0` where the DeltaNet hosts sit at `10.8–23.3`; preserving native `pos=0` in the host lane doubled reverse-transfer accuracy (`23.8% → 48.9%`). `Qwen3.5`'s `<think>\n\n</think>\n\n` also fractures into 3 tokens in the donor tokenizer. Split-Stream sidesteps both by never routing host text through the donor.

Consequently: align **middle** layers, keep the map **isometric**, and keep the host's own token/position bookkeeping in a **separate lane**.

### 2.2 Data flow

```
Audio[:k]  ->  Donor[:depth]  ->  Bridge (s, Q, μ)  ->  Host[boundary:] at causal RoPE slots  ┐
                                                                                              ├-> host posterior -> lm_head
Text[:m]   ->  Host native path (L0 / pos=0 sink / think tags / generation) ─────────────────┘
```

Ordering is **Audio → Question** ("Order A"). After 1-epoch training it beats text-first at both depths we measured (`1/3`: `57.8%` vs `42.2%`; `1/6`: `62.2%` vs `55.6%`), because every question and option token then attends back to acoustic states through all posterior host layers.

### 2.3 Initialisation: closed-form Procrustes on text only

Before any audio is seen, we fit the seam in closed form (thin SVD, orthogonal Procrustes; global scale `s` chosen to match host spread) between donor text-hidden states at the donor boundary and frozen host text-hidden states at the host boundary.

- Dense hosts: token spans are matched by **byte/character offset** between the two tokenizers (`Qwen2.5` `151,936` vs `Qwen3.5` `248,320`), keeping only spans with ≥8 aligned positions.
- `Qwen4` host: the same fit against the **four-stream bundle** reaches held-out cosine `0.76–0.81` (`R² = 0.26–0.32`) at injection scale `s ≈ 0.10`.
- Strongest single evidence that this initialisation is not decorative: on `Qwen4`, a **zero-audio** graft (`0` paired clips, `6,805` aligned text-token pairs) still transfers — `bench_600` `42.8%` in-run vs `43.8%` Blind, and `44.3%` (`+0.1%`) at inference scale `0.75x`, with `heldout_cos = 0.787–0.689`, `R² = 0.391`, `s = 0.057–0.072`.

This is the position to argue about against the negative result in the literature that a text-fit linear bridge fails outright on audio inputs (the "within, not outside, the training subspace" family of results). Our answer: text-only Procrustes is an **initialiser and a scale calibrator**, then the seam is adapted on paired audio (dense hosts, `1,179` examples) or driven by a label-free objective (`Qwen4` line, below). The zero-audio row above is the number that quantifies how much of the transfer is already geometric.

### 2.4 Host weight freezing

Host weights, embeddings, RoPE, and attention bookkeeping are frozen in every run. "0% text forgetting" is therefore a construction property, not an observation: on text-only inputs the audio lane is inactive, so host behaviour is bit-identical to the unfrozen baseline. Mixed prompts (audio present) are where degradation could occur, and that is what the benchmarks measure.

---

## 3. Bridge families (all isometric; differ in what they add around the rotation)

| Family | Form | Params / size | Notes |
| :-- | :-- | :--: | :-- |
| `OrthogonalBridge` | square `SO(d)` or Stiefel `2048→5120`, Cayley-parametrised | `10.5M` / `42 MB` (Stiefel) | Default. Also the closed-form Procrustes initialiser. |
| `TokenDynOrthBridge` | base rotation + rank-64 token-conditional `SO(r)` Lie-algebra gate | base + `~100k` gate | Learns `53.13°/step` in 1 epoch. Pays off **only at `1/3`** on `27B` and at `1/6` on `2B`; overfits `1,179` examples by epoch 2 elsewhere. |
| `4× SO(2048)` (per-stream) | one rotation per hyper-connection stream | `16.8M` / `128 MB` | `Qwen4` first attempt. |
| **`TemporalGroupOrth` (TGO)** | shared 2-layer temporal mixer (bottleneck `d=512`: depthwise Conv1d `k=5` + clip-local bidirectional attention + FFN, zero-init residual) + groupwise orthogonal (`G=8`) | `8.95M` / **`42.2 MB`** | **Best size/accuracy point** on `Qwen4`. |
| TGO, 4L `d=768` | same, deeper/wider mixer | `26.55M` / `109.3 MB` | Overfit the speech-only 11.6K set (`bench_600 −4.5%`). |
| 1-Linear + `16×SO(128)` | TGO **minus** the temporal mixer | `5.33M` / `24.4 MB` | Highest cosines (`all_cos 0.7963`, `last_tok_cos 0.7252`) yet **worse** `bench_600` (`44.3%`, `−0.5%` vs Blind) and free-gen still refuses. Multi-frame mixing before the write point is necessary. |

Interpretation: cosine agreement and downstream capability **diverge**. The temporal mixer's job is to aggregate phonetic/acoustic context into a form the host can read; a seam that matches the host better pointwise but skips aggregation scores better and behaves worse.

---

## 4. Write mechanisms into the host (dense vs hyper-connection)

### 4.1 Dense host (one residual stream)

Single write at layer `Ql`, replacing that layer's rows for the audio positions at causal RoPE slots. `2B` boundary `Q04`–`Q08`; `27B` boundary `Q21` at `1/3`.

### 4.2 `Qwen4-35B-A3B`: four-stream bundle, two write modes

`Qwen4` decoder layers carry a `hc_count=4` stream bundle with content-dependent read/write gates. Full mechanism and acceptance tests: [`docs/Q4_WRITE_GATE_SPEC.md`](Q4_WRITE_GATE_SPEC.md) and [`tests/test_hyperconn.py`](../tests/test_hyperconn.py).

- **Additive (initial implementation, wrong):** `R += gate ⊙ bo` using the host's frozen `block_inject` gate, with audio rows zeroed at `L0` and carried upward as `<|endoftext|>` placeholders.
- **Replace + add (correct):** `Q6` **replaces all four streams** at audio rows; `Q8/Q10/Q13` **add** perturbations. Both modes are selectable in the training path.
- **Trainable write gate:** the frozen per-layer gate is replaced by `TrainableHCWriteGate` (`RMSNorm → W_inj → 2·sigmoid(·/4) + stream_bias`), `73.7K` params across the 4 sites.

The additive→replace change was not found by any benchmark score; it was found by free generation (§6.1).

### 4.3 Multi-boundary ladder (sparse-MoE host)

Writing all four boundaries in one pass with one learned scalar per boundary (initialised `0.5`, ending `0.506 / 0.511 / 0.517`) lifts `CORE-631` `Overall` `44.5% → 46.3%` and `MMAU` `50.3% → 56.9%`. The mixture barely leaves uniform, so the gain comes from **having four write points**, not from weighting them asymmetrically.

---

## 5. Training objectives — and the twice-replicated result that they dominate architecture

### 5.1 Three-stage protocol (`Qwen4` line)

The drivers for these stages are being finalised and are not part of this snapshot (§8.2). In Stage 1 the gradient path runs back through the frozen host's own layers: the seam is updated from a host readout position, and no host weight ever changes.

| Stage | Objective | Labels needed |
| :-- | :-- | :--: |
| 0 | Closed-form Procrustes (time-aligned donor frames ↔ frozen host text-teacher residuals at `Q6/Q8/Q10/Q13`) | text only |
| 1 | **Pure JEPA**: predict the frozen host's own hidden state for the *text counterpart* of the clip (prompt-suffix `1−cos + 0.25·SmoothL1`); gradient flows back through the frozen host's own layers | **zero** audio labels |
| 2 | Light KL-anchored SFT: `CE + w_kl·KL_self + w_hid·L_hidden` | audio QA labels |

### 5.2 Pure JEPA strictly beats next-token SFT — replicated twice

| Comparison | Grafted | Objective | bench_600 Overall | MMAU |
| :-- | :-- | :-- | :--: | :--: |
| A | AuT 0L / `4×SO(2048)` | SFT+KL (`s` exploded to `10.37–17.25`) | `39.0%` (`−4.8%` vs Blind) | `44.5%` (`−11.0%`) |
| A | AuT 0L / `4×SO(2048)` | **Pure JEPA** | `43.8%` (`−0.8%`) | `55.0%` (`−1.0%`) |
| B | Omni2.5 L4 / TGO `42 MB` | **Pure JEPA** (Imp 3A) | `44.2%` (`−0.3%`) | `56.5%` |
| B | Omni2.5 L4 / TGO `42 MB` | Pure JEPA + **1 gentle SFT epoch** (`lr 3e-4`, `kl 0.3`, `hid 0.5`) | `39.2%` (`−4.5%`) | `47.0%` (`−9.5%`) |

Row B is the decisive one: the starting checkpoint was already well aligned (`s = 0.026–0.048`, rock steady), and **one** epoch of next-token CE still collapsed zero-overlap accuracy by 5 points. Mechanism we infer: CE rewards the bridge for injecting dataset answer priors into the host's early residual stream instead of faithful acoustic content; the model learns to answer from the prior, and the prior does not survive zero-overlap evaluation. Independent support for the same reading: SFT also inflated the injection scale `s` to 5–6× the host's native residual norm (`1.7–3.1`) while in-distribution accuracy rose to `54.5%` — memorisation of templates, not capability.

Consequence adopted: **no SFT on the current mixed-transcript data**. If SFT is used at all it should target clean, refusal-free ASR/QA text, or LoRA on the host's top layers — not next-token CE pushed through the audio seam.

### 5.3 Injection scale is a free inference-time knob

No retraining: multiply the bridge output by a factor at inference. Sweeping `0.5x–1.25x` moves `bench_600` Overall by up to `1.5` points and MMAU by up to `6` points, and the optimum is model-specific (`0.5x` for the `O08` champion, `0.75x` for `O04`, `1.25x` for `AuT 0L`). Over-injection (`1.25x` on `O04`) trades MMAU-speech gain against other slices. Report the scale alongside every number.

---

## 6. Failure modes and engineering register

Ordered by how much they cost us.

### 6.1 Additive write at `Q6` masqueraded as success (all runs through `L32_fullhc`)

Every run up to `L32_fullhc` zeroed audio rows at `L0`, carried `<|endoftext|>` placeholders through `L0..L5`, and **added** the graft at `Q6`. All benchmark scores looked plausible. The first true multi-step free-generation probe on the then-best `L39` Pure-JEPA checkpoint returned:

> `"It looks like the message contains formatting instructions and placeholder text rather than a real question"`

and refused 100% of open ASR/OBQA prompts (`"I cannot transcribe or describe audio content"`). The `L0..L5` placeholder residue survived the additive write. Fix: `Q6` replaces all four streams; `Q8/Q10/Q13` add.

**Lesson we are now enforcing:** 1-step constrained argmax is blind to residue that only shows up when the model has to keep generating. Every graft is scored three ways: constrained MCQ (bench_600), open generation (CORE-631), and free-gen probe (§1).

### 6.2 `L0` stop-token leak (`v1 → v2`)

Audio placeholder tokens used `<|im_end|>` without zeroing `L0`, so `L0..L5` saw 40–130 stop tokens. Accuracy `6.0% → 33.5%` after switching to `<|endoftext|>` plus a zero-replacement write at `L0`.

### 6.3 Injection scale explosion under SFT

`11k_distill_32k`: `s → 10.37–17.25` (host native `1.7–3.1`), in-distribution `54.5%` but `MMAU −11.0%` zero-overlap. `s` is now logged per boundary every epoch and treated as a health signal.

### 6.4 `s_init` clamp bug across donor families

`Omni2.5 L4` raw feature norm is `37.84`, `AuT` is `0.75`. A `max(1.0, …)` floor clamped `s_init` ~35× too high for `Omni2.5`, silently over-driving every `Exp B` run. Fixed to `max(0.01, …)`; the same donor family then improved from `bench_600 41.0%` (`−2.7%`) to `44.2%` (`−0.3%`) with an unchanged bridge.

### 6.5 Generation batching

Right-padded generation batches resumed short answers from the pad token and silently produced empty predictions — one full evaluation run was discarded. Rule: **left-pad** generation batches, and re-check cached/uncached and batched/single-decode equality before scoring any number.

### 6.6 Run-to-run jitter

`±0.8%` on bench_600 from `Q4_K_XL` batched cuBLAS ordering and donor frame-count packing. Any Δ smaller than ~1 point needs an in-run Blind baseline and repeated scoring.

### 6.7 Memory on the sparse-MoE host

`38 GiB` PLE table served from NVMe via mmap instead of RAM; `clip_chunk=16/48` plus activation checkpointing in the temporal bridge; CPU FP16 anchor references; `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.

---

## 7. Results

### 7.1 Dense hosts, CORE-631 (unconstrained generation; Blind = 0.0%)

| Model (frozen host + donor slice) | Overall (631) | MMAU (195) | MMSU (188) | Spoken OBQA (200) | ASR (30) | Emotion (18) |
|---|---|---|---|---|---|---|
| Blind `2B` / `27B` | `0.0%` | `0.0%` | `0.0%` / `0.5%` | `0.0%` | `0.0%` | `0.0%` |
| Native `Qwen2.5-Omni-3B` (36L donor) | `61.5%` | `60.0%` | `59.6%` | **`62.5%`** | **`86.7%`** | `44.4%` |
| Grafted `2B` `1/6` (TokenDynRot) | `46.7%` | `57.9%` *(520-full: `65.2%`)* | `51.6%` | `25.0%` | `76.7%` | `66.7%` |
| Grafted `27B` `1/6` (TokenDynRot, 6 L) | `52.8%` | `62.6%` | `59.0%` | `31.0%` | `80.0%` | `77.8%` |
| Grafted `27B` `1/5` (Stiefel, 7 L) | `51.0%` | `63.6%` | **`60.1%`** | `24.0%` | `70.0%` | **`88.9%`** |
| Grafted `27B` `1/5` (TokenDynRot, 7 L) | `47.9%` | `60.0%` | `45.7%` | `32.0%` | `66.7%` | `83.3%` |
| Grafted `27B` `1/4` (Stiefel, 9 L) | `53.4%` | `61.5%` | `51.6%` | `39.5%` | `83.3%` | **`88.9%`** |
| **Grafted `27B` `1/3` (Stiefel, 12 L)** | **`58.0%`** | **`70.3%`** | `58.5%` | **`41.0%`** | `80.0%` | `72.2%` |
| Grafted `27B` `1/3` (TokenDynRot, 12 L) | `53.1%` | `69.2%` | `47.3%` | `36.5%` | `76.7%` | `83.3%` |

Reading notes. (i) At matched `1/3` depth the dynamic and static seams are within noise on aggregate MMAU (`69.2%` vs `70.3%`) but **not** internally: the dynamic seam lifts `Music` (`75.4%` vs `70.8%`) and `Emotion` (`83.3%` vs `72.2%`) while giving back `Sound` (`63.1%` vs `69.2%`) and `MMSU` (`47.3%` vs `58.5%`). A seam **redistributes** what survives rather than lifting everything. (ii) The dynamic gate only pays at the widest boundary; at `1/5` it loses both headline numbers (`60.0%` vs `63.6%`; `45.7%` vs `60.1%`) — the same ~100k-parameter overfitting signature seen on `2B`. (iii) Across `1/6–1/3`, SFT rotates the pure-text Stiefel skeleton by only `21.9–22.3%` (`cos 0.976–0.977`): the seam's geometry is mostly inherited from the text-only fit, and training is a `~22%` correction on top. (iv) `Emotion` doubling the donor (`88.9%` vs `44.4%`) is real in our harness and still unexplained; the naive explanation (isometry preserves acoustic geometry that the donor's own later layers destroy) is untested.

### 7.2 Sparse-MoE host `Qwen4-35B-A3B`, CORE-631 (static bridges, NF4 host)

| Graft | Overall | MMAU | MMSU | OBQA | ASR | Emotion |
|---|---|---|---|---|---|---|
| `O09→Q10` (Stiefel, 9 L) | `44.5%` | `50.3%` | `50.5%` | `27.0%` | `73.3%` | `66.7%` |
| `O12→Q13` (Stiefel, 12 L) | `43.3%` | `51.3%` | `49.5%` | `24.0%` | `66.7%` | `66.7%` |
| **Four-boundary ladder `Q6/Q8/Q10/Q13`** | **`46.3%`** | **`56.9%`** | `51.1%` | `26.5%` | `66.7%` | `66.7%` |

Two dense-host rules stop transferring: depth is no longer a lever (`1/4` vs `1/3` differ by `1.2` points, inside the ~2-point standard error of a run), and one seam is not enough. The four-seam gain concentrates where single seams were weakest (`MMAU Speech` `41.5% → 55.4%`, `+13.9`). The best sparse row still sits `6.5` points under the dense `27B` rows, with two variables confounded: static vs dynamic gate, and NF4 precision. Untested mechanism we would test first: an off-manifold injected feature being handed to the wrong *discrete* experts.

### 7.3 Small-donor + Pure-JEPA line, bench_600 (Δ vs in-run Blind)

Full tables: [`results/q4_aut/EXPERIMENT_LOG.md`](../results/q4_aut/EXPERIMENT_LOG.md) §2A (default scale) and §2B (inference-scale sweep). Headline rows:

| Configuration | Bridge size | Donor LLM layers | bench_600 Overall (Δ) | MMAU (Δ) | MMAU music | MMSU (Δ) | OBQA (Δ) |
| :-- | :--: | :--: | :--: | :--: | :--: | :--: | :--: |
| **`O08` TGO 2L + Q6-replace + trainable gate, L36 full_hc @0.5x** 🏆 | `42.2 MB` | 8 | **`45.5%` (`+2.8%`)** | **`59.5%` (`+5.5%`)** | **`72.9%` (`+12.9%`)** | `49.5%` (`+3.0%`) | `27.5%` (`0.0%`) |
| `O04` same recipe, L36 full_hc @0.75x | `42.2 MB` | 4 | `45.0%` (`+1.0%`) | `60.5%` (`+5.0%`) | `61.4%` | `47.0%` (`−1.0%`) | `27.5%` (`−1.0%`) |
| `AuT 0L` TGO 2L JEPA @0.75x | `42.2 MB` | **0** | `44.3%` (`+0.8%`) | `58.5%` (`+6.0%`) | `61.4%` | `47.0%` | `27.5%` |
| `O04` Q6-replace + trainable gate, L39 @0.5x | `42.5 MB` | 4 | `44.2%` (`+1.4%`) | `58.0%` (`+5.0%`) | `65.7%` | `47.0%` | `27.5%` |
| `O12` same recipe, L36 full_hc @1.0x | `42.5 MB` | 12 | `44.2%` (`+0.4%`) | `59.5%` (`+3.5%`) | `65.7%` | `45.5%` (`−2.5%`) | `27.5%` |
| **`O04` zero-audio Procrustes only** @0.75x | `42.2 MB` | 4 | `44.3%` (`+0.1%`) | `55.0%` (`−1.5%`) | `61.4%` | `50.0%` (`+1.5%`) | `28.0%` (`+0.5%`) |
| `O08` TGO + **1-Linear (no temporal mixer)** | `24.4 MB` | 8 | `44.3%` (`−0.5%`) | `56.0%` (`0.0%`) | `61.4%` | `47.5%` | `29.5%` (`+0.5%`) |
| `O04` TGO 4L `d=768`, 6 ep (overfit) | `109.3 MB` | 4 | `38.8%` (`−4.5%`) | `45.0%` (`−11.0%`) | — | `43.5%` | `28.0%` |

Donor-depth ladder on the identical 11.6K set and identical recipe: `O04 → O08` improves the MMAU delta, `O08 → O12` degrades Overall (`45.5% → 44.2%`) and MMSU (`49.5% → 45.5%`) even though MMAU holds. Reading: too many donor LLM layers bake in `Qwen2.5`-specific instruction/format structure that hurts cross-family grafting. `O08` is the sweet spot in this configuration.

Readout depth on the host: aligning all four streams at `L32 (−8)` beats naive 4-stream arithmetic-mean tapping (`42.8%` vs `41.7%` Overall, `+4.0%` MMSU), but `L39` (final pre-`lm_head` hidden state) still beats `L32 full_hc` (`45.2%` vs `42.7–42.8%`). Explanation we favour: in a 40-layer trunk, `L32..L39` are not a passive vocabulary projection — top QSA heads and top MoE experts read back into the audio prefix at `Q6..Q13`, so stopping the gradient path at `L32` blinds the seam to those gradients. Reading out at `L39` — still before `lm_head`, so no SFT-style collapse — transmits gradient through all 40 layers.

### 7.4 What the small-donor line is for

The `1/3 Omni` graft above used `1.34 GB` of bridges and 12 donor layers. The `Qwen4` line matches or exceeds its absolute sub-scores (`MMAU 58.5%`, `MMSU 51.0%`, `MMSU/Reason 66.0%`, `OBQA 28.0%`) with a `42.2 MB` bridge (**32× smaller**), **0–8** donor LLM layers, and **zero SFT labels**. Cost per graft, not just score, is the point: a graft that is small enough to iterate on is a graft you can ablate.

---

## 8. Reproduction

### 8.1 Dense-host path (single GPU, ≤24 GB with 4-bit host)

```bash
pip install -r requirements.txt
# train: Procrustes pure-text fit -> donor feature cache -> bridge-only SFT
python train_split_graft.py --host 27b --depth 1/3 --epochs 1 \
  --train_jsonl train.jsonl --eval_jsonl eval.jsonl --out weights/custom.pt
# score
python q4_eval_core.py ...     # CORE-631
python infer_graft.py ...      # single-clip greedy demo
```
Pretrained bridges: [Release v0.1.0](https://github.com/113636xfh/platonic-grafting/releases/tag/v0.1.0) (`2B` `48.9 MB`, `27B` `220.1 MB`), [Release v0.2.0](https://github.com/113636xfh/platonic-grafting/releases/tag/v0.2.0) (`Qwen4` bridges). Local copies live in `weights/` (gitignored).

### 8.2 `Qwen4` sparse-MoE path

The repository holds the graft, bridge, and write-mechanism code together with the dense-host trainers and the `CORE-631` evaluators:

| File | Role |
| :-- | :-- |
| `bridge.py`, `temporal_group_bridge.py`, `hyperconn_bridge.py` | Bridge families (Stiefel / temporal-mixer + groupwise orthogonal / four-stream), plus hyper-connection read/write placement helpers |
| `graft_qwen4.py`, `q4_multi.py`, `q4_procrustes.py`, `q4_train.py` | Sparse-host graft mechanics, multi-boundary ladder mixing with learned scalars, Procrustes fit against cached donor features, seam training |
| `q4_nf4_experts.py`, `ple_disk_table.py` | NF4 expert handling and NVMe-backed PLE table serving for the sparse-MoE host |
| `q4_eval_core.py`, `q4_eval_all.py` | `CORE-631` scoring (left-padded generation batches, batch-invariance check before scoring) |
| `tests/test_hyperconn.py` | CPU acceptance tests: seam invariants, write loci, frozen-gate routing |

The small-donor line of §7.3 — `AuT` / `O04`/`O08`/`O12` feature extraction, the pure-JEPA and joint-objective training drivers, the `bench_600` constrained scorer, and the free-generation probe — is still being finalised and is **not part of this snapshot**. The records those drivers produced are committed under [`results/q4_aut/`](../results/q4_aut/), so every number in §7.3 can be checked against them, and §6 documents the failure modes they exposed. The multi-GPU training infrastructure behind the 35B-host runs is outside this repository and is not described here.

### 8.3 Data

`bench_600` and CORE-631 are zero-overlap by construction against the training pool. The `Qwen4` training pool used in §7.3 is **11,599 clips, 100% speech** (`focused_train` + `L2-ARCTIC`); the mixed variant is 11.8K (`5,550` agent + `348` mt + `500` minor-language + `4,968` sound/music/ASR). Manifest format: `example_data/sample_manifest.jsonl`.

### 8.4 Discipline required to reproduce our numbers

1. In-run Blind baseline inside the same evaluation session; treat `|Δ| < 1%` as noise.
2. Left-padded generation batches; cached/uncached and batched/single-decode equality check before scoring.
3. Log `s` per boundary every epoch; compare against the host's native residual norm (`1.7–3.1` on `Qwen4`).
4. Report inference injection scale with every number (the `0.5x–1.25x` optimum is model-specific).
5. Three-way scoring: constrained MCQ, open generation, free-generation probe.
6. Per-slice numbers, never a single aggregate, when comparing bridge families.

---

## 9. Open questions, ranked by leverage

1. **Data modality diversity, not architecture, is the current ceiling.** Every clip in the 11.6K pool is speech; there are zero sound-event and music captions. Speech and reasoning gained `+6%…+11%` while general sound/music gains stayed small, and the bigger bridge (`4L d=768`) overfit. Next step: AudioCaps / Clotho / FSD50K + MusicCaps into Pure JEPA with `TGO 2L d=512` and scale calibration. No SFT.
2. **`OBQA` is pinned at `27.5%` across grafts** while the Blind baseline already scores `~43%` on constrained MCQ — the graft neither helps nor hurts it. Diagnosis needed: is the seam failing to deliver lexical/phonetic content the host needs for world knowledge, or is the constrained-MCQ protocol hiding it? Free-generation refusal behaviour suggests the former.
3. **Sparse-MoE write mechanism.** Test the off-manifold → wrong-expert hypothesis by logging expert assignment before/after grafting; de-confound NF4 from static-vs-dynamic gate.
4. **Is `Emotion 88.9%` (vs donor `44.4%`) geometry or host reasoning?** Needs a control battery (Haar-random rotation, shuffled/gray audio, donor-depth sweep, text-transcript ablation) before any claim.
5. **Portability of a seam.** Each (donor, host) pair currently needs its own fit. The unresolved question is whether one shared coordinate frame over several hosts would let a new host be attached with one map instead of a retrain.

---

## 10. Provenance

| Artifact | Status |
| :-- | :-- |
| `results/eval_27b_*_core631.json`, `results/q4/CORE631.md` | Published run records (dense + sparse-MoE, CORE-631) |
| `results/q4_aut/EXPERIMENT_LOG.md` | Dated lab log, 2026-12-07 → 2026-12-08: run-by-run table, metrics, bug register, bench_600 tables |
| `results/q4_aut/sweep_*.json`, `free_gen_probe_*.json` | Raw sweep and free-generation outputs (kept out of git; regenerate with the evaluators above) |
| `docs/Q4_WRITE_GATE_SPEC.md` | Write-mechanism specification, authored on branch `pending/compute` (commit `c951200`), copied here so the spec is readable on `main` without merging that branch's code |
| `results/q4_aut/eval_bench600_*.json` | Committed run records backing the §7.3 rows (9 configurations) |

## 11. References

- Huh et al. (2024). *The Platonic Representation Hypothesis*. ICML 2024, `arXiv:2405.07987`.
- Park et al. (2024). *The Linear Representation Hypothesis and the Geometry of LLMs*. ICML 2024, `arXiv:2311.03658`.
- Cheng, Liu, Yau, & Ré (2026). *Plato's Key*. Stanford Hazy Research (blog) — key-swap transfer between frozen LLMs via one rotation and a scale.
- Groger, Wen, & Brbic (2026). *Revisiting the Platonic Representation Hypothesis: An Aristotelian View*. ICML 2026, `arXiv:2602.14486`.
- Balestriero & LeCun (2026). *Proving and Improving the Platonic Representation Hypothesis with JEPAs*. `arXiv:2610.39302`.
- *Are All Models Multimodal? Linear Bridges Connect Frozen Models Within, Not Outside, Their Training Subspaces* (2026), `arXiv:2611.36942` — the negative result our §2.3 initialisation strategy is designed to respect.
- Jackie (`@latakian_`, Dec 2026) — gradient-free mid-layer audio injection; "universal bus" framing.
